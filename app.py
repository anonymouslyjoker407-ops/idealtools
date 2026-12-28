import os
# Keep native math/ONNX libraries from spawning many threads on small Render instances.
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "ORT_INTRA_OP_NUM_THREADS", "ORT_INTER_OP_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ.setdefault("MALLOC_ARENA_MAX", "2")

import io
import re
import json
import uuid
import base64
import gc
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from urllib.parse import quote

import cv2
import fitz
import numpy as np
import requests
from PIL import Image, ImageOps
from flask import Flask, request, jsonify, send_file, render_template_string

app = Flask(__name__)
cv2.setNumThreads(1)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
app.config["JSON_SORT_KEYS"] = False

# Required Render environment variables:
# GITHUB_TOKEN = fine-grained token with Contents: Read and write
# GITHUB_REPO  = owner/repository
# Optional: GITHUB_BRANCH (defaults to main)
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "").strip()
GITHUB_REPO = os.getenv("GITHUB_REPO", "").strip()
GITHUB_BRANCH = os.getenv("GITHUB_BRANCH", "main").strip() or "main"
GITHUB_API = "https://api.github.com"

_http = requests.Session()
_http.headers.update({
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
    "Authorization": f"Bearer {GITHUB_TOKEN}",
})
_repo_lock = threading.RLock()
_ocr_lock = threading.Lock()
_ocr_engine = None

_job_lock = threading.RLock()
_job_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="scandesk")
_jobs = {}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def check_config():
    if not GITHUB_TOKEN:
        raise RuntimeError("GITHUB_TOKEN is missing in Render Environment.")
    if not GITHUB_REPO or not re.fullmatch(r"[^/\s]+/[^/\s]+", GITHUB_REPO):
        raise RuntimeError("GITHUB_REPO must be in owner/repository format.")


def gh_request(method, path, **kwargs):
    check_config()
    url = f"{GITHUB_API}/repos/{GITHUB_REPO}/{path.lstrip('/')}"
    response = _http.request(method, url, timeout=60, **kwargs)
    if response.status_code >= 400:
        try:
            detail = response.json().get("message", response.text)
        except Exception:
            detail = response.text
        raise RuntimeError(f"GitHub API {response.status_code}: {detail}")
    if response.status_code == 204:
        return {}
    return response.json()


def gh_get_file(path):
    """Read a repository file, including images larger than 1 MB."""
    try:
        item = gh_request(
            "GET",
            f"contents/{quote(path, safe='/')}",
            params={"ref": GITHUB_BRANCH},
        )
    except RuntimeError as exc:
        if "GitHub API 404" in str(exc):
            return None, None
        raise

    sha = item.get("sha")
    content = item.get("content", "")
    if content:
        return base64.b64decode(content), sha

    # GitHub Contents API may omit base64 content for larger files.
    if not sha:
        raise RuntimeError(f"GitHub returned no content or SHA for {path}.")
    blob = gh_request("GET", f"git/blobs/{sha}")
    if blob.get("encoding") != "base64" or not blob.get("content"):
        raise RuntimeError(f"Could not download stored file: {path}")
    return base64.b64decode(blob["content"]), sha


def gh_put_file(path, content, message):
    with _repo_lock:
        _, old_sha = gh_get_file(path)
        payload = {
            "message": message[:200],
            "content": base64.b64encode(content).decode("ascii"),
            "branch": GITHUB_BRANCH,
        }
        if old_sha:
            payload["sha"] = old_sha
        return gh_request("PUT", f"contents/{quote(path, safe='/')}", json=payload)


def gh_delete_file(path, message):
    with _repo_lock:
        _, sha = gh_get_file(path)
        if not sha:
            return
        gh_request(
            "DELETE",
            f"contents/{quote(path, safe='/')}",
            json={"message": message[:200], "sha": sha, "branch": GITHUB_BRANCH},
        )


def get_branch_tree():
    """Resolve branch -> commit -> tree SHA (a branch name is not a tree SHA)."""
    branch_ref = quote(GITHUB_BRANCH, safe="")
    ref_data = gh_request("GET", f"git/ref/heads/{branch_ref}")
    commit_sha = ref_data["object"]["sha"]
    commit = gh_request("GET", f"git/commits/{commit_sha}")
    return commit["tree"]["sha"]


def folder_path(folder_id):
    if not re.fullmatch(r"[a-f0-9]{32}", folder_id or ""):
        raise ValueError("Invalid folder ID.")
    return f"scanner/{folder_id}"


def read_meta(folder_id):
    raw, _ = gh_get_file(f"{folder_path(folder_id)}/meta.json")
    if raw is None:
        raise ValueError("Folder not found.")
    meta = json.loads(raw.decode("utf-8"))
    if not isinstance(meta.get("pages"), list):
        meta["pages"] = []
    return meta


def save_meta(meta):
    meta["updated_at"] = utc_now()
    payload = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    gh_put_file(
        f"{folder_path(meta['id'])}/meta.json",
        payload,
        f"Update scanner folder: {meta['name']}",
    )


def list_folders():
    tree_sha = get_branch_tree()
    tree = gh_request("GET", f"git/trees/{tree_sha}", params={"recursive": "1"})
    if tree.get("truncated"):
        raise RuntimeError("GitHub repository tree is too large for one listing.")
    folders = []
    for item in tree.get("tree", []):
        path = item.get("path", "")
        if item.get("type") != "blob" or not path.startswith("scanner/") or not path.endswith("/meta.json"):
            continue
        try:
            blob = gh_request("GET", f"git/blobs/{item['sha']}")
            raw = base64.b64decode(blob["content"])
            meta = json.loads(raw.decode("utf-8"))
            if isinstance(meta.get("pages"), list):
                folders.append(meta)
        except Exception:
            app.logger.exception("Could not read folder metadata: %s", path)
    folders.sort(key=lambda value: value.get("updated_at", ""), reverse=True)
    return folders


def run_ocr(image):
    """Run local Tesseract OCR once, returning word-level boxes in saved-image pixels."""
    try:
        import pytesseract
        from pytesseract import Output
    except Exception as exc:
        raise RuntimeError(
            "Local OCR dependency is unavailable. Install pytesseract and Tesseract via apt.txt."
        ) from exc

    rgb = np.asarray(image.convert("RGB"))
    height, width = rgb.shape[:2]
    scale = min(1.5, 2400.0 / max(height, width))
    if scale < 1.0:
        rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    # Tesseract is local/offline. Use Hindi when its trained data is installed.
    try:
        langs = set(pytesseract.get_languages(config=""))
    except Exception as exc:
        raise RuntimeError(
            "Tesseract is not installed. Check Render apt.txt and rebuild the service."
        ) from exc
    language = "eng+hin" if {"eng", "hin"}.issubset(langs) else "eng"
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8)).apply(gray)
    data = pytesseract.image_to_data(
        gray, lang=language, config="--oem 1 --psm 3",
        output_type=Output.DICT, timeout=120
    )
    # Some single-page photos are laid out better with the uniform-block mode.
    if not any(str(value).strip() for value in data.get("text", [])):
        data = pytesseract.image_to_data(
            gray, lang=language, config="--oem 1 --psm 6",
            output_type=Output.DICT, timeout=120
        )
    output = []
    for i, raw_text in enumerate(data.get("text", [])):
        value = str(raw_text).strip()
        try:
            confidence = float(data["conf"][i])
            x, y = int(data["left"][i]), int(data["top"][i])
            w, h = int(data["width"][i]), int(data["height"][i])
        except (ValueError, TypeError, KeyError, IndexError):
            continue
        if not value or confidence < 0 or w <= 0 or h <= 0:
            continue
        # Scale OCR word boxes back to the original saved page dimensions.
        x0, y0, x1, y1 = x / scale, y / scale, (x + w) / scale, (y + h) / scale
        output.append({
            "box": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
            "text": value, "score": max(0.0, min(1.0, confidence / 100.0))
        })
    del rgb, gray, data
    gc.collect()
    return output


def enhance_document(source, auto_correct=False):
    """Preserve the full photo by default; perspective correction is opt-in."""
    image = ImageOps.exif_transpose(source).convert("RGB")
    rgb = np.asarray(image)
    height, width = rgb.shape[:2]

    # Bound processing size to control Render memory/CPU usage.
    max_dimension = 1600
    if max(height, width) > max_dimension:
        scale = max_dimension / max(height, width)
        rgb = cv2.resize(
            rgb,
            (max(1, int(width * scale)), max(1, int(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
        height, width = rgb.shape[:2]

    corners = None
    if auto_correct:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        smooth = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(smooth, 35, 120)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        for contour in contours[:35]:
            perimeter = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.018 * perimeter, True)
            area = cv2.contourArea(approx)
            if len(approx) == 4 and area > width * height * 0.10:
                corners = approx.reshape(4, 2).astype(np.float32)
                break

    if corners is not None:
        ordered = np.zeros((4, 2), dtype=np.float32)
        sums = corners.sum(axis=1)
        diffs = np.diff(corners, axis=1).reshape(-1)
        ordered[0] = corners[np.argmin(sums)]  # top-left
        ordered[2] = corners[np.argmax(sums)]  # bottom-right
        ordered[1] = corners[np.argmin(diffs)]  # top-right
        ordered[3] = corners[np.argmax(diffs)]  # bottom-left

        tl, tr, br, bl = ordered
        out_w = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
        out_h = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
        if 120 < out_w < 5000 and 120 < out_h < 7000:
            target = np.array(
                [[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
                dtype=np.float32,
            )
            transform = cv2.getPerspectiveTransform(ordered, target)
            rgb = cv2.warpPerspective(
                rgb, transform, (out_w, out_h), borderMode=cv2.BORDER_REPLICATE
            )

    # Mild local contrast enhancement; preserve colour and avoid harsh B/W conversion.
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    light, channel_a, channel_b = cv2.split(lab)
    light = cv2.createCLAHE(clipLimit=1.4, tileGridSize=(8, 8)).apply(light)
    enhanced = cv2.cvtColor(
        cv2.merge((light, channel_a, channel_b)), cv2.COLOR_LAB2RGB
    )
    return Image.fromarray(enhanced)


def image_to_jpeg(image):
    output = io.BytesIO()
    image.save(output, format="JPEG", quality=84, optimize=True, progressive=False)
    return output.getvalue()


def save_scanned_page(folder_id, meta, image, auto_correct=False):
    app.logger.info("Scan stage 1/4: image loaded (%sx%s); auto correction=%s", image.width, image.height, auto_correct)
    enhanced = enhance_document(image, auto_correct=auto_correct)
    app.logger.info("Scan stage 2/4: document enhancement complete (%sx%s)",
                    enhanced.width, enhanced.height)
    image_bytes = image_to_jpeg(enhanced)
    page_id = uuid.uuid4().hex
    image_path = f"{folder_path(folder_id)}/pages/{page_id}.jpg"
    page = {
        "id": page_id, "order": len(meta["pages"]), "ocr": [], "ocr_text": "",
        "created_at": utc_now(), "width": enhanced.width, "height": enhanced.height,
        "ocr_status": "processing",
    }
    # Commit the image/page first so a later OCR memory failure does not lose the scan.
    gh_put_file(image_path, image_bytes, f"Add scanned page to {meta['name']}")
    meta["pages"].append(page)
    save_meta(meta)
    app.logger.info("Scan stage 3/4: page image safely stored; starting OCR")
    try:
        ocr_items = run_ocr(enhanced)
        page["ocr"] = ocr_items
        page["ocr_text"] = "\n".join(item["text"] for item in ocr_items)
        page["ocr_status"] = "done"
        app.logger.info("Scan stage 4/4: OCR completed with %s text regions", len(ocr_items))
    except Exception as ocr_error:
        page["ocr_status"] = "failed"
        page["ocr_error"] = str(ocr_error)[:500]
        app.logger.exception("OCR failed for saved page %s", page_id)
    save_meta(meta)
    del image_bytes, enhanced
    gc.collect()
    return page


def load_page(folder_id, page_id):
    meta = read_meta(folder_id)
    page = next((item for item in meta["pages"] if item["id"] == page_id), None)
    if page is None:
        raise ValueError("Page not found.")
    raw, _ = gh_get_file(f"{folder_path(folder_id)}/pages/{page_id}.jpg")
    if raw is None:
        raise ValueError("Page image is missing from GitHub.")
    return meta, page, raw


def ocr_font_path():
    """Noto Sans supports Devanagari and Latin; fall back to DejaVu if unavailable."""
    candidates = [
        "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    return next((path for path in candidates if os.path.isfile(path)), None)


def add_ocr_layer(page, page_meta, page_width, page_height):
    """Embed invisible word-level Unicode text at the OCR word coordinates."""
    font_path = ocr_font_path()
    if not font_path:
        app.logger.error("No Unicode OCR font found; searchable text layer skipped.")
        return
    try:
        page.insert_font(fontname="ocrfont", fontfile=font_path)
    except Exception:
        app.logger.exception("Could not register Unicode OCR font")
        return

    for item in page_meta.get("ocr", []):
        points = item.get("box") or []
        if len(points) < 4:
            continue
        x0 = max(0.0, min(float(point[0]) for point in points))
        y0 = max(0.0, min(float(point[1]) for point in points))
        x1 = min(float(page_width), max(float(point[0]) for point in points))
        y1 = min(float(page_height), max(float(point[1]) for point in points))
        text_value = str(item.get("text", "")).strip()
        if not text_value or x1 <= x0 or y1 <= y0:
            continue
        # Tesseract returns word boxes; use the bottom edge as the text baseline.
        fontsize = max(5.0, min(32.0, (y1 - y0) * 0.88))
        baseline = min(float(page_height) - 1, y1 - max(1.0, (y1 - y0) * 0.08))
        try:
            page.insert_text(
                (x0, baseline), text_value, fontsize=fontsize,
                fontname="ocrfont", render_mode=3, overlay=True
            )
        except Exception:
            app.logger.exception("Could not insert OCR word into PDF")


def create_job(kind):
    job_id = uuid.uuid4().hex
    with _job_lock:
        # Bound process memory on long-running Render instances.
        if len(_jobs) > 40:
            for old_id in list(_jobs)[:20]:
                old = _jobs.pop(old_id, {})
                old_path = old.get("result", {}).get("pdf_path")
                if old_path and os.path.isfile(old_path):
                    try: os.remove(old_path)
                    except OSError: pass
        _jobs[job_id] = {"id": job_id, "kind": kind, "status": "queued",
                         "progress": 0, "message": "Waiting to start…",
                         "created_at": utc_now(), "result": None, "error": None}
    return job_id


def update_job(job_id, **values):
    with _job_lock:
        if job_id in _jobs:
            _jobs[job_id].update(values)


def read_job(job_id):
    with _job_lock:
        job = _jobs.get(job_id)
        return ({k: v for k, v in job.items() if k != "result"} if job else None)


def process_scan_job(job_id, folder_id, filename, raw, auto_correct=False):
    try:
        update_job(job_id, status="running", progress=2, message="Opening file…")
        meta = read_meta(folder_id)
        if filename.lower().endswith(".pdf") or raw[:5] == b"%PDF-":
            pdf = fitz.open(stream=raw, filetype="pdf")
            total = pdf.page_count
            if total > 100:
                pdf.close()
                raise ValueError("A single PDF import is limited to 100 pages. Split it and upload in parts.")
            pages = []
            for index, source_page in enumerate(pdf):
                update_job(job_id, progress=5 + int(index / max(total, 1) * 85),
                           message=f"Processing PDF page {index + 1} of {total}…")
                pix = source_page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
                image = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
                pages.append(save_scanned_page(folder_id, meta, image, auto_correct=auto_correct))
            pdf.close()
        else:
            image = Image.open(io.BytesIO(raw))
            image.load()
            update_job(job_id, progress=15, message="Enhancing page and running OCR…")
            pages = [save_scanned_page(folder_id, meta, image, auto_correct=auto_correct)]
        update_job(job_id, status="done", progress=100,
                   message=f"Completed: {len(pages)} page(s) saved.",
                   result={"pages": pages, "count": len(meta["pages"])})
        app.logger.info("Scan job %s completed successfully", job_id)
    except Exception as exc:
        app.logger.exception("Background scan job %s failed", job_id)
        update_job(job_id, status="error", message="Scan failed.", error=str(exc))


def process_ocr_job(job_id, folder_id, page_id):
    try:
        update_job(job_id, status="running", progress=10, message="Loading page for OCR…")
        meta, page, raw = load_page(folder_id, page_id)
        with Image.open(io.BytesIO(raw)) as image:
            image.load()
            update_job(job_id, progress=35, message="Running local Tesseract OCR…")
            words = run_ocr(image)
        page["ocr"] = words
        page["ocr_text"] = "\n".join(item["text"] for item in words)
        page["ocr_status"] = "done" if words else "empty"
        page.pop("ocr_error", None)
        save_meta(meta)
        update_job(job_id, status="done", progress=100, message=f"OCR complete: {len(words)} word(s) detected.", result={"words": len(words)})
    except Exception as exc:
        app.logger.exception("OCR retry job %s failed", job_id)
        update_job(job_id, status="error", message="OCR failed.", error=str(exc))


def build_pdf_bytes(folder_id):
    meta = read_meta(folder_id)
    if not meta["pages"]:
        raise ValueError("This folder has no scanned pages yet.")
    output = fitz.open()
    try:
        for index, item in enumerate(meta["pages"]):
            raw, _ = gh_get_file(f"{folder_path(folder_id)}/pages/{item['id']}.jpg")
            if raw is None:
                app.logger.warning("Missing page image: %s", item.get("id"))
                continue
            with Image.open(io.BytesIO(raw)) as image:
                width, height = image.size
            page = output.new_page(width=width, height=height)
            page.insert_image(fitz.Rect(0, 0, width, height), stream=raw)
            # Keep the original word-level OCR boxes so the invisible text stays
            # aligned with the photographed words. Manual corrections remain in metadata.
            add_ocr_layer(page, item, width, height)
        if output.page_count == 0:
            raise ValueError("No page images could be loaded from GitHub.")
        return output.tobytes(garbage=3, deflate=True, deflate_images=True, clean=True)
    finally:
        output.close()


def process_pdf_job(job_id, folder_id, name):
    try:
        update_job(job_id, status="running", progress=5, message="Loading pages from GitHub…")
        data = build_pdf_bytes(folder_id)
        meta = read_meta(folder_id)
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", name or meta["name"]).strip("._-")
        filename = (safe or "scanned_document")[:100] + ".pdf"
        with tempfile.NamedTemporaryFile(prefix="scandesk_", suffix=".pdf", delete=False) as temp_pdf:
            temp_pdf.write(data)
            pdf_path = temp_pdf.name
        del data
        gc.collect()
        update_job(job_id, status="done", progress=100, message="PDF is ready.",
                   result={"pdf_path": pdf_path, "filename": filename})
    except Exception as exc:
        app.logger.exception("Background PDF job %s failed", job_id)
        update_job(job_id, status="error", message="PDF export failed.", error=str(exc))


@app.errorhandler(413)
def request_too_large(_error):
    return jsonify({"error": "File is too large. Maximum upload size is 20 MB; please reduce the photo/PDF size."}), 413


@app.get("/")
def home():
    return render_template_string(PAGE)


@app.get("/api/health")
def health():
    try:
        check_config()
        try:
            import pytesseract
            languages = pytesseract.get_languages(config="")
            ocr_ready = "eng" in languages
            return jsonify({"ok": True, "storage": "GitHub configured", "ocr": {"ready": ocr_ready, "engine": "Tesseract", "languages": languages}, "message": "OCR ready" if ocr_ready else "Tesseract English language data is missing"})
        except Exception as ocr_exc:
            return jsonify({"ok": True, "storage": "GitHub configured", "ocr": {"ready": False, "error": str(ocr_exc)}, "message": "OCR engine is not available; check apt.txt and Render build logs"})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 503


@app.get("/api/folders")
def api_folders():
    try:
        return jsonify({"folders": list_folders()})
    except Exception as exc:
        app.logger.exception("Folder listing failed")
        return jsonify({"error": str(exc)}), 500


@app.post("/api/folders")
def create_folder():
    try:
        data = request.get_json(silent=True) or {}
        name = str(data.get("name", "")).strip()
        if not name or len(name) > 100:
            return jsonify({"error": "Folder name must be between 1 and 100 characters."}), 400
        folder_id = uuid.uuid4().hex
        meta = {
            "id": folder_id,
            "name": name,
            "created_at": utc_now(),
            "updated_at": utc_now(),
            "pages": [],
        }
        save_meta(meta)
        return jsonify({"folder": meta}), 201
    except Exception as exc:
        app.logger.exception("Folder creation failed")
        return jsonify({"error": str(exc)}), 500


@app.patch("/api/folders/<folder_id>")
def rename_folder(folder_id):
    try:
        meta = read_meta(folder_id)
        data = request.get_json(silent=True) or {}
        name = str(data.get("name", "")).strip()
        if not name or len(name) > 100:
            return jsonify({"error": "Folder name must be between 1 and 100 characters."}), 400
        meta["name"] = name
        save_meta(meta)
        return jsonify({"folder": meta})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.delete("/api/folders/<folder_id>")
def delete_folder(folder_id):
    try:
        meta = read_meta(folder_id)
        # Delete each page and metadata through GitHub Contents API.
        for item in list(meta.get("pages", [])):
            gh_delete_file(f"{folder_path(folder_id)}/pages/{item['id']}.jpg", f"Delete page from {meta['name']}")
        gh_delete_file(f"{folder_path(folder_id)}/meta.json", f"Delete scanner folder: {meta['name']}")
        return jsonify({"ok": True, "deleted": meta.get("name", "folder")})
    except Exception as exc:
        app.logger.exception("Folder deletion failed")
        return jsonify({"error": str(exc)}), 400


@app.post("/api/folders/<folder_id>/pages")
def add_page(folder_id):
    try:
        folder_path(folder_id)
        upload = request.files.get("image")
        if upload is None or not upload.filename:
            return jsonify({"error": "Select or capture an image/PDF first."}), 400
        raw = upload.read()
        if not raw:
            return jsonify({"error": "Uploaded file is empty."}), 400
        job_id = create_job("scan")
        app.logger.info("Queued scan job %s (%s bytes)", job_id, len(raw))
        _job_executor.submit(process_scan_job, job_id, folder_id, upload.filename, raw, request.form.get("auto_correct") == "true")
        return jsonify({"job_id": job_id, "status": "queued"}), 202
    except Exception as exc:
        app.logger.exception("Could not queue scan")
        return jsonify({"error": str(exc)}), 500


@app.get("/api/jobs/<job_id>")
def job_status(job_id):
    job = read_job(job_id)
    if not job:
        return jsonify({"error": "Job not found. Server may have restarted; retry the operation."}), 404
    return jsonify({"job": job})


@app.get("/api/jobs/<job_id>/download")
def job_download(job_id):
    with _job_lock:
        job = _jobs.get(job_id)
        if not job or job.get("status") != "done" or not job.get("result", {}).get("pdf_path"):
            return jsonify({"error": "PDF is not ready or the job expired."}), 404
        pdf_path, filename = job["result"]["pdf_path"], job["result"]["filename"]
    if not os.path.isfile(pdf_path):
        return jsonify({"error": "Temporary PDF file is no longer available. Please export again."}), 410
    response = send_file(pdf_path, mimetype="application/pdf", as_attachment=True, download_name=filename)
    response.call_on_close(lambda: os.path.exists(pdf_path) and os.remove(pdf_path))
    return response


@app.post("/api/folders/<folder_id>/export")
def start_export(folder_id):
    try:
        folder_path(folder_id)
        data = request.get_json(silent=True) or {}
        job_id = create_job("export")
        _job_executor.submit(process_pdf_job, job_id, folder_id, str(data.get("name", "")).strip())
        return jsonify({"job_id": job_id, "status": "queued"}), 202
    except Exception as exc:
        app.logger.exception("Could not queue PDF export")
        return jsonify({"error": str(exc)}), 500


@app.get("/api/folders/<folder_id>/pages/<page_id>/image")
def page_image(folder_id, page_id):
    try:
        _, _, raw = load_page(folder_id, page_id)
        return send_file(io.BytesIO(raw), mimetype="image/jpeg", max_age=0)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 404


@app.post("/api/folders/<folder_id>/pages/<page_id>/ocr")
def retry_page_ocr(folder_id, page_id):
    try:
        load_page(folder_id, page_id)
        job_id = create_job("ocr")
        _job_executor.submit(process_ocr_job, job_id, folder_id, page_id)
        return jsonify({"job_id": job_id, "status": "queued"}), 202
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.patch("/api/folders/<folder_id>/pages/order")
def reorder_pages(folder_id):
    try:
        meta = read_meta(folder_id)
        data = request.get_json(silent=True) or {}
        ids = data.get("page_ids", [])
        existing = {page["id"]: page for page in meta["pages"]}
        if not isinstance(ids, list) or len(ids) != len(existing) or set(ids) != set(existing):
            return jsonify({"error": "Page order does not match the pages in this folder."}), 400
        meta["pages"] = [existing[page_id] for page_id in ids]
        for index, page in enumerate(meta["pages"]):
            page["order"] = index
        save_meta(meta)
        return jsonify({"folder": meta})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.delete("/api/folders/<folder_id>/pages/<page_id>")
def delete_page(folder_id, page_id):
    try:
        meta = read_meta(folder_id)
        if not any(page["id"] == page_id for page in meta["pages"]):
            return jsonify({"error": "Page not found."}), 404
        gh_delete_file(
            f"{folder_path(folder_id)}/pages/{page_id}.jpg",
            f"Delete scanned page from {meta['name']}",
        )
        meta["pages"] = [page for page in meta["pages"] if page["id"] != page_id]
        for index, page in enumerate(meta["pages"]):
            page["order"] = index
        save_meta(meta)
        return jsonify({"folder": meta})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.patch("/api/folders/<folder_id>/pages/<page_id>")
def edit_ocr(folder_id, page_id):
    try:
        meta = read_meta(folder_id)
        page = next((item for item in meta["pages"] if item["id"] == page_id), None)
        if page is None:
            return jsonify({"error": "Page not found."}), 404
        data = request.get_json(silent=True) or {}
        page["ocr_text"] = str(data.get("ocr_text", ""))[:20000]
        page["text_override"] = True
        save_meta(meta)
        return jsonify({"ok": True})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.get("/api/folders/<folder_id>/export")
def export_pdf(folder_id):
    try:
        meta = read_meta(folder_id)
        if not meta["pages"]:
            return jsonify({"error": "This folder has no scanned pages yet."}), 400

        output = fitz.open()
        for page_meta in meta["pages"]:
            raw, _ = gh_get_file(
                f"{folder_path(folder_id)}/pages/{page_meta['id']}.jpg"
            )
            if raw is None:
                continue
            with Image.open(io.BytesIO(raw)) as image:
                width, height = image.size
            page = output.new_page(width=width, height=height)
            page.insert_image(fitz.Rect(0, 0, width, height), stream=raw)
            # Keep word-level OCR text at its detected coordinates for reliable selection.
            add_ocr_layer(page, page_meta, width, height)

        pdf_bytes = output.tobytes(
            garbage=4,
            deflate=True,
            deflate_images=True,
            deflate_fonts=True,
            clean=True,
        )
        output.close()

        requested_name = request.args.get("name", "").strip()
        base_name = requested_name or meta["name"]
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", base_name).strip("._-")
        safe_name = (safe_name or "scanned_document")[:100]
        return send_file(
            io.BytesIO(pdf_bytes),
            mimetype="application/pdf",
            as_attachment=True,
            download_name=f"{safe_name}.pdf",
        )
    except Exception as exc:
        app.logger.exception("PDF export failed")
        return jsonify({"error": str(exc)}), 500


PAGE = r"""
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="theme-color" content="#17243a">
<title>ScanDesk - Document Scanner</title>
<style>
:root{font-family:Inter,system-ui,-apple-system,Segoe UI,Arial,sans-serif;color:#172033;background:#f2f5fa}
*{box-sizing:border-box}body{margin:0}header{background:#17243a;color:#fff;padding:17px max(16px,calc((100% - 980px)/2))}
header h1{font-size:21px;margin:0}header p{margin:4px 0 0;color:#c5d0e2;font-size:12px}
main{max-width:980px;margin:auto;padding:14px}.grid{display:grid;grid-template-columns:1fr;gap:12px}
.panel{background:#fff;border:1px solid #e6eaf1;border-radius:15px;padding:15px;box-shadow:0 4px 16px #18243a08}
h2{font-size:16px;margin:0 0 12px}.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
button,.btn{border:0;border-radius:10px;padding:11px 14px;background:#285bd5;color:#fff;font-weight:650;font-size:14px;cursor:pointer}
button.secondary{background:#eaf0ff;color:#24458e}button.danger{background:#ffeded;color:#a12b2b}
button:disabled{opacity:.45;cursor:not-allowed}input,textarea{font:inherit;border:1px solid #d8deea;border-radius:10px;padding:11px;min-width:0}
input[type=text]{flex:1;width:100%}input[type=file]{width:100%;margin-top:8px}
.muted{color:#6d788b;font-size:12px;line-height:1.5}.folder{display:flex;align-items:center;justify-content:space-between;gap:8px;border:1px solid #e7ebf2;border-radius:11px;padding:10px;margin-top:8px}
.folder.active{border-color:#6c91ed;background:#f5f8ff}.folder-name{font-weight:700;overflow-wrap:anywhere}.folder-count{font-size:11px;color:#6d788b}
#camera{display:none;width:100%;max-height:62vh;object-fit:contain;background:#111;border-radius:12px}
.modal{display:none;position:fixed;inset:0;z-index:1000;background:#07101fee;padding:12px;align-items:center;justify-content:center}
.modal.open{display:flex}.camera-sheet{width:min(100%,760px);max-height:96dvh;overflow:auto;background:#fff;border-radius:18px;padding:12px;box-shadow:0 20px 70px #0008}
.camera-top{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:8px}
.camera-stage{position:relative;background:#101010;border-radius:12px;overflow:hidden;min-height:180px;display:flex;align-items:center;justify-content:center}
#capturedPreview{display:none;max-width:100%;max-height:62dvh;object-fit:contain;touch-action:none}
#cropCanvas{position:absolute;inset:0;width:100%;height:100%;touch-action:none;display:none}
.camera-actions{display:flex;gap:8px;flex-wrap:wrap;margin-top:10px}
.camera-actions button{flex:1;min-width:105px}
#status{min-height:20px;margin-top:9px;color:#285bd5;font-size:13px;overflow-wrap:anywhere}
.page{display:flex;align-items:center;gap:9px;padding:8px;border:1px solid #e7ebf2;border-radius:11px;margin-top:8px}
.page img{width:52px;height:68px;object-fit:cover;border-radius:6px;background:#eee}.page-info{flex:1;min-width:0}.page-info strong{display:block;font-size:13px}.page-info small{display:block;color:#6d788b;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;font-size:11px}
.page button{padding:8px 10px}.section-head{display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap}
textarea{width:100%;min-height:120px;margin-top:8px}.empty{padding:12px 0;color:#778195;font-size:13px}.option{display:flex;gap:8px;align-items:center;margin-top:10px;font-size:12px;color:#596579}.option input{width:auto}.viewer-sheet{background:#fff;color:#172033;width:min(96vw,900px);max-height:94dvh;overflow:auto;border-radius:16px;padding:12px}.viewer-stage{height:68dvh;display:flex;align-items:center;justify-content:center;background:#151923;border-radius:10px;margin:10px 0}.viewer-stage img{max-width:100%;max-height:100%;object-fit:contain}
@media(min-width:760px){.grid{grid-template-columns:1fr 1fr}}
</style>
</head>
<body>
<header><h1>ScanDesk</h1><p>Offline OCR · Document scanner · Folders · Searchable PDF</p></header>
<main>
<div class="grid">
<section class="panel">
<h2>1. Folders</h2>
<div class="row"><input id="folderName" type="text" maxlength="100" placeholder="Enter new folder name"><button id="createBtn">＋ Create folder</button></div>
<div id="folders" class="empty">Loading folders…</div>
</section>

<section class="panel">
<h2>2. Scan or import pages</h2>
<div id="selectedFolder" class="muted">Select or create a folder first.</div>
<div class="row" style="margin-top:12px">
<button id="backCamera">📷 Open back camera</button>
<button class="secondary" id="frontCamera">🤳 Open front camera</button>
</div>
<div class="muted" style="margin-top:7px">Camera opens in a popup. Capture a page, adjust its crop if needed, then scan with OCR.</div>
<div class="muted" style="margin-top:13px">Or import a photo or an existing PDF (multi-page PDFs are supported):</div>
<input id="uploadFile" type="file" accept="image/*,application/pdf">
<label class="option"><input id="autoCorrect" type="checkbox"> Optional: detect page edges and perspective-correct (may trim edges)</label><div class="row" style="margin-top:8px"><button class="secondary" id="uploadBtn">Scan / import selected file</button></div>
<div id="status" role="status"></div>
</section>
</div>

<section class="panel" style="margin-top:12px">
<div class="section-head"><h2 style="margin:0">3. Pages in selected folder</h2><button id="exportBtn">Export PDF ↓</button></div>
<p class="muted">Use arrows to reorder pages. OCR text can be reviewed and edited before export.</p>
<div id="pages" class="empty">Select a folder to view pages.</div>
</section>
</main>
<div class="modal" id="cameraModal" role="dialog" aria-modal="true" aria-label="Document camera">
<div class="camera-sheet">
<div class="camera-top"><strong id="cameraTitle">Document camera</strong><button class="secondary" id="closeCamera">✕ Close</button></div>
<div class="camera-stage" id="cameraStage">
<video id="camera" autoplay playsinline muted></video>
<img id="capturedPreview" alt="Captured page preview">
<canvas id="cropCanvas"></canvas>
</div>
<div class="muted" id="cameraHint">Keep all four page corners visible. Tap Capture when ready.</div>
<div class="camera-actions" id="liveActions"><button id="captureBtn" disabled>Capture page</button><button class="secondary" id="switchCamera">Switch camera</button></div>
<div class="camera-actions" id="previewActions" style="display:none"><button class="secondary" id="retakeBtn">Retake</button><button id="usePhotoBtn">Use photo & scan</button></div>
<div class="muted">Optional crop: drag across the preview to select the area to keep. Without a manual crop, the complete photo is preserved. Automatic edge correction is OFF by default.</div>
</div></div>
<div class="modal" id="viewerModal" role="dialog" aria-modal="true" aria-label="Page slideshow">
 <div class="viewer-sheet"><div class="camera-top"><strong id="viewerTitle">Page viewer</strong><button class="secondary" id="closeViewer">✕ Close</button></div>
 <div class="viewer-stage"><img id="viewerImage" alt="Scanned page"></div>
 <div class="camera-actions"><button class="secondary" id="viewerPrev">← Previous</button><span id="viewerCount" class="muted"></span><button id="viewerNext">Next →</button></div></div>
</div>
<script>
const $ = id => document.getElementById(id);
let folders = [], currentFolderId = null, cameraStream = null;

function showStatus(message){ $('status').textContent = message; }
async function api(url, options={}){
  let response;
  try { response = await fetch(url, options); }
  catch(error) { throw new Error('Network/connection error: '+error.message); }
  const raw = await response.text();
  let data = {};
  try { data = raw ? JSON.parse(raw) : {}; }
  catch(_){
    const excerpt = raw.replace(/\\s+/g,' ').slice(0,220);
    const kind = response.status ? `HTTP ${response.status}` : 'Unknown HTTP status';
    throw new Error(`Server returned a non-JSON response (${kind}). ${excerpt || 'Empty response. Check Render request logs.'}`);
  }
  if(!response.ok) throw new Error(data.error || `Request failed (${response.status})`);
  return data;
}
function jsonOptions(method, body){
  return {method, headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)};
}
function selectedFolder(){
  return folders.find(folder => folder.id === currentFolderId) || null;
}
async function refreshFolders(){
  try{
    const data = await api('/api/folders');
    folders = data.folders || [];
    renderFolders();
    const active = selectedFolder();
    if(active){ renderPages(active); $('selectedFolder').textContent = 'Saving into: ' + active.name; }
    else if(!currentFolderId){ $('pages').textContent = 'Select a folder to view pages.'; }
    else { currentFolderId = null; $('selectedFolder').textContent = 'Select or create a folder first.'; $('pages').textContent = 'Select a folder to view pages.'; }
  }catch(error){
    $('folders').textContent = 'Could not load folders: ' + error.message;
    showStatus(error.message);
  }
}
function renderFolders(){
  const host = $('folders'); host.replaceChildren();
  if(!folders.length){ host.textContent = 'No folders yet. Create your first folder.'; host.className='empty'; return; }
  host.className='';
  folders.forEach(folder=>{
    const row=document.createElement('div'); row.className='folder'+(folder.id===currentFolderId?' active':'');
    const info=document.createElement('div');
    const name=document.createElement('div'); name.className='folder-name'; name.textContent=folder.name;
    const count=document.createElement('div'); count.className='folder-count'; count.textContent=(folder.pages||[]).length+' page(s)';
    info.append(name,count);
    const actions=document.createElement('div'); actions.className='row';
    const open=document.createElement('button'); open.textContent='Open'; open.onclick=()=>selectFolder(folder.id);
    const rename=document.createElement('button'); rename.className='secondary'; rename.textContent='Rename';
    rename.onclick=()=>renameFolder(folder.id,folder.name);
    const remove=document.createElement('button');remove.className='danger';remove.textContent='Delete';remove.onclick=()=>deleteFolder(folder.id,folder.name);
    actions.append(open,rename,remove); row.append(info,actions); host.append(row);
  });
}
async function createFolder(){
  const name=$('folderName').value.trim();
  if(!name){alert('Enter a folder name.');return;}
  $('createBtn').disabled=true; showStatus('Creating folder…');
  try{
    const data=await api('/api/folders',jsonOptions('POST',{name}));
    $('folderName').value=''; await refreshFolders(); selectFolder(data.folder.id); showStatus('Folder created and saved.');
  }catch(error){showStatus('Folder error: '+error.message);alert(error.message);}
  finally{$('createBtn').disabled=false;}
}
async function renameFolder(id,oldName){
  const name=prompt('Enter the new folder name:',oldName);
  if(name===null || !name.trim())return;
  try{await api('/api/folders/'+id,jsonOptions('PATCH',{name:name.trim()}));await refreshFolders();showStatus('Folder renamed.');}
  catch(error){alert(error.message);}
}
async function deleteFolder(id,name){
  if(!confirm(`Permanently delete folder “${name}” and all its pages? This cannot be undone.`))return;
  try{await api('/api/folders/'+id,{method:'DELETE'});if(currentFolderId===id){currentFolderId=null;$('selectedFolder').textContent='Select or create a folder first.';$('pages').textContent='Select a folder to view pages.';}await refreshFolders();showStatus('Folder and its pages deleted.');}
  catch(error){alert('Folder deletion failed: '+error.message);}
}
function selectFolder(id){
  currentFolderId=id; const folder=selectedFolder();
  renderFolders();
  if(folder){$('selectedFolder').textContent='Saving into: '+folder.name;renderPages(folder);}
}
function renderPages(folder){
  const host=$('pages');host.replaceChildren();
  const pages=folder.pages||[];
  if(!pages.length){host.textContent='No pages in this folder yet. Scan a page or import a PDF above.';host.className='empty';return;}
  host.className='';
  pages.forEach((page,index)=>{
    const row=document.createElement('div');row.className='page';
    const image=document.createElement('img');image.loading='lazy';image.alt='Scanned page '+(index+1);
    image.src=`/api/folders/${folder.id}/pages/${page.id}/image`;image.onclick=()=>openViewer(index);
    const info=document.createElement('div');info.className='page-info';
    const title=document.createElement('strong');title.textContent='Page '+(index+1);
    const preview=document.createElement('small');preview.textContent=`OCR ${page.ocr_status||'unknown'} · `+((page.ocr_text||page.ocr_error||'No text detected').slice(0,100));
    info.append(title,preview);
    const up=document.createElement('button');up.className='secondary';up.textContent='↑';up.title='Move page up';up.disabled=index===0;up.onclick=()=>movePage(index,-1);
    const down=document.createElement('button');down.className='secondary';down.textContent='↓';down.title='Move page down';down.disabled=index===pages.length-1;down.onclick=()=>movePage(index,1);
    const edit=document.createElement('button');edit.className='secondary';edit.textContent='OCR text';edit.title='Review OCR text';edit.onclick=()=>editOcr(page);
    const retry=document.createElement('button');retry.className='secondary';retry.textContent='Run OCR';retry.onclick=()=>runOcrAgain(page.id);
    const del=document.createElement('button');del.className='danger';del.textContent='✕';del.title='Delete page';del.onclick=()=>deletePage(page.id);
    row.append(image,info,up,down,edit,retry,del);host.append(row);
  });
}
let viewerIndex=0;
function openViewer(index){viewerIndex=index;renderViewer();$('viewerModal').classList.add('open');}
function renderViewer(){const folder=selectedFolder();if(!folder||!folder.pages.length)return;viewerIndex=Math.max(0,Math.min(viewerIndex,folder.pages.length-1));const page=folder.pages[viewerIndex];$('viewerImage').src=`/api/folders/${folder.id}/pages/${page.id}/image`; $('viewerTitle').textContent=page.ocr_status==='done'?'Scanned page · OCR ready':'Scanned page';$('viewerCount').textContent=`${viewerIndex+1} / ${folder.pages.length}`;$('viewerPrev').disabled=viewerIndex===0;$('viewerNext').disabled=viewerIndex===folder.pages.length-1;}
$('closeViewer').addEventListener('click',()=>$('viewerModal').classList.remove('open'));
$('viewerModal').addEventListener('click',e=>{if(e.target===$('viewerModal'))$('viewerModal').classList.remove('open');});
$('viewerPrev').addEventListener('click',()=>{viewerIndex--;renderViewer();});$('viewerNext').addEventListener('click',()=>{viewerIndex++;renderViewer();});
async function runOcrAgain(pageId){try{showStatus('Starting OCR…');const queued=await api(`/api/folders/${currentFolderId}/pages/${pageId}/ocr`,{method:'POST'});const job=await waitForJob(queued.job_id,'OCR');await refreshFolders();showStatus(job.message);}catch(error){showStatus('OCR failed: '+error.message);alert(error.message);}}
async function movePage(index,delta){
  const folder=selectedFolder();if(!folder)return;
  const ids=folder.pages.map(page=>page.id);const target=index+delta;
  [ids[index],ids[target]]=[ids[target],ids[index]];
  try{await api(`/api/folders/${currentFolderId}/pages/order`,jsonOptions('PATCH',{page_ids:ids}));await refreshFolders();}
  catch(error){alert(error.message);}
}
async function deletePage(pageId){
  if(!confirm('Delete this page permanently from the folder?'))return;
  try{await api(`/api/folders/${currentFolderId}/pages/${pageId}`,{method:'DELETE'});await refreshFolders();showStatus('Page deleted.');}
  catch(error){alert(error.message);}
}
async function editOcr(page){
  const text=prompt('Review or correct OCR text for this page:',page.ocr_text||'');
  if(text===null)return;
  try{
    await api(`/api/folders/${currentFolderId}/pages/${page.id}`,jsonOptions('PATCH',{ocr_text:text}));
    await refreshFolders();showStatus('OCR text saved.');
  }catch(error){alert(error.message);}
}
let activeFacing = 'environment', capturedBlob = null, cropRect = null, cropStart = null, cropImage = null;
async function startCamera(facing){
  if(!currentFolderId){alert('Please create or open a folder first.');return;}
  stopCamera();
  if(!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia){alert('Camera needs HTTPS and a supported browser such as Chrome.');return;}
  activeFacing=facing;
  $('cameraModal').classList.add('open');
  $('cameraTitle').textContent=facing==='environment'?'Back camera':'Front camera';
  $('cameraHint').textContent='Allow camera access, keep the full page visible, then tap Capture page.';
  $('camera').style.display='block';$('capturedPreview').style.display='none';$('cropCanvas').style.display='none';
  $('liveActions').style.display='flex';$('previewActions').style.display='none';
  try{
    try{cameraStream=await navigator.mediaDevices.getUserMedia({audio:false,video:{facingMode:{exact:facing},width:{ideal:1920},height:{ideal:1440}}});}
    catch(e){cameraStream=await navigator.mediaDevices.getUserMedia({audio:false,video:{facingMode:{ideal:facing},width:{ideal:1920},height:{ideal:1440}}});}
    const video=$('camera');video.srcObject=cameraStream;
    await new Promise((resolve,reject)=>{
      if(video.readyState>=2&&video.videoWidth){resolve();return;}
      const timer=setTimeout(()=>reject(new Error('Camera did not become ready. Close and reopen it.')),10000);
      video.onloadedmetadata=()=>{clearTimeout(timer);resolve();};
    });
    await video.play();$('captureBtn').disabled=false;showStatus('Camera ready.');
  }catch(error){stopCamera();$('cameraModal').classList.remove('open');showStatus('Camera error: '+error.message);alert('Camera could not start: '+error.message+' Check browser permission and HTTPS.');}
}
function stopCamera(){
  if(cameraStream){cameraStream.getTracks().forEach(track=>track.stop());cameraStream=null;}
  const video=$('camera');if(video){video.pause();video.srcObject=null;video.style.display='none';}
  if($('captureBtn'))$('captureBtn').disabled=true;
}
function closeCamera(){stopCamera();$('cameraModal').classList.remove('open');capturedBlob=null;cropImage=null;cropRect=null;}
function capturePhoto(){
  const video=$('camera');
  if(!cameraStream||!video.videoWidth||!video.videoHeight){alert('Wait until the live camera picture appears, then capture.');return;}
  const canvas=document.createElement('canvas');canvas.width=video.videoWidth;canvas.height=video.videoHeight;
  canvas.getContext('2d',{alpha:false}).drawImage(video,0,0,canvas.width,canvas.height);
  canvas.toBlob(blob=>{
    if(!blob){alert('Photo capture failed. Please try again.');return;}
    capturedBlob=blob;const url=URL.createObjectURL(blob);const preview=$('capturedPreview');
    preview.onload=()=>{cropImage=preview;cropRect=null;setupCropCanvas();URL.revokeObjectURL(url);};
    preview.src=url;preview.style.display='block';video.style.display='none';$('cropCanvas').style.display='block';
    $('liveActions').style.display='none';$('previewActions').style.display='flex';
    $('cameraHint').textContent='Optional: drag over the page to select a crop, then tap Use crop & scan.';
    stopCamera();
  },'image/jpeg',0.96);
}
function setupCropCanvas(){
  const canvas=$('cropCanvas'),stage=$('cameraStage'),img=$('capturedPreview'),r=stage.getBoundingClientRect();
  canvas.width=Math.max(1,Math.round(r.width*devicePixelRatio));canvas.height=Math.max(1,Math.round(r.height*devicePixelRatio));
  const scale=Math.min(r.width/img.naturalWidth,r.height/img.naturalHeight),dw=img.naturalWidth*scale,dh=img.naturalHeight*scale;
  canvas.dataset.ox=(r.width-dw)/2;canvas.dataset.oy=(r.height-dh)/2;canvas.dataset.dw=dw;canvas.dataset.dh=dh;drawCrop();
}
function drawCrop(){
  const canvas=$('cropCanvas'),ctx=canvas.getContext('2d'),dpr=devicePixelRatio;
  ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,canvas.width/dpr,canvas.height/dpr);
  if(!cropRect)return;
  const x=Math.min(cropRect.x,cropRect.x+cropRect.w),y=Math.min(cropRect.y,cropRect.y+cropRect.h),w=Math.abs(cropRect.w),h=Math.abs(cropRect.h);
  ctx.fillStyle='rgba(0,0,0,.42)';ctx.fillRect(0,0,canvas.width/dpr,canvas.height/dpr);
  ctx.clearRect(x,y,w,h);ctx.strokeStyle='#36a3ff';ctx.lineWidth=3;ctx.strokeRect(x,y,w,h);
}
function cropPoint(e){const r=$('cropCanvas').getBoundingClientRect();return{x:Math.max(0,Math.min(r.width,e.clientX-r.left)),y:Math.max(0,Math.min(r.height,e.clientY-r.top))};}
$('cropCanvas').addEventListener('pointerdown',e=>{cropStart=cropPoint(e);cropRect={x:cropStart.x,y:cropStart.y,w:0,h:0};$('cropCanvas').setPointerCapture(e.pointerId);drawCrop();});
$('cropCanvas').addEventListener('pointermove',e=>{if(!cropStart)return;const q=cropPoint(e);cropRect={x:cropStart.x,y:cropStart.y,w:q.x-cropStart.x,h:q.y-cropStart.y};drawCrop();});
$('cropCanvas').addEventListener('pointerup',()=>{cropStart=null;});
async function useCapturedPhoto(){
  if(!capturedBlob)return;let output=capturedBlob;
  if(cropRect&&Math.abs(cropRect.w)>20&&Math.abs(cropRect.h)>20){
    const c=$('cropCanvas'),ox=+c.dataset.ox,oy=+c.dataset.oy,dw=+c.dataset.dw,dh=+c.dataset.dh;
    const left=Math.min(cropRect.x,cropRect.x+cropRect.w),top=Math.min(cropRect.y,cropRect.y+cropRect.h);
    const right=Math.max(cropRect.x,cropRect.x+cropRect.w),bottom=Math.max(cropRect.y,cropRect.y+cropRect.h);
    const sx=Math.max(0,(left-ox)/dw*cropImage.naturalWidth),sy=Math.max(0,(top-oy)/dh*cropImage.naturalHeight);
    const sw=Math.min(cropImage.naturalWidth-sx,(right-left)/dw*cropImage.naturalWidth),sh=Math.min(cropImage.naturalHeight-sy,(bottom-top)/dh*cropImage.naturalHeight);
    if(sw>20&&sh>20){const out=document.createElement('canvas');out.width=Math.round(sw);out.height=Math.round(sh);out.getContext('2d').drawImage(cropImage,sx,sy,sw,sh,0,0,out.width,out.height);output=await new Promise(resolve=>out.toBlob(resolve,'image/jpeg',0.96))||capturedBlob;}
  }
  closeCamera();await sendFile(new File([output],'camera-scan.jpg',{type:'image/jpeg'}),'camera-scan.jpg');
}

async function waitForJob(jobId,label){
  while(true){
    await new Promise(resolve=>setTimeout(resolve,1800));
    const data=await api(`/api/jobs/${jobId}`),job=data.job;
    showStatus(`${label}: ${job.message} (${job.progress||0}%)`);
    if(job.status==='done')return job;
    if(job.status==='error')throw new Error(job.error||`${label} failed.`);
  }
}
async function sendFile(file,name){
  if(!currentFolderId){alert('Select a folder first.');return;}
  const form=new FormData();form.append('image',file,name||'scan');form.append('auto_correct',$('autoCorrect').checked?'true':'false');
  showStatus('Uploading file and starting scan…');
  $('uploadBtn').disabled=true;$('captureBtn').disabled=true;
  try{
    const queued=await api(`/api/folders/${currentFolderId}/pages`,{method:'POST',body:form});
    const job=await waitForJob(queued.job_id,'Scanning');
    await refreshFolders();showStatus(job.message);
  }catch(error){showStatus('Scan failed: '+error.message);alert(error.message);}
  finally{$('uploadBtn').disabled=false;}
}
async function exportPdf(){
  if(!currentFolderId){alert('Select a folder first.');return;}
  const folder=selectedFolder();if(!folder||!folder.pages.length){alert('This folder has no pages.');return;}
  const name=prompt('PDF file name:',folder.name);if(name===null)return;
  showStatus('Starting PDF export…');$('exportBtn').disabled=true;
  try{
    const queued=await api(`/api/folders/${currentFolderId}/export`,jsonOptions('POST',{name}));
    const job=await waitForJob(queued.job_id,'Creating PDF');
    const response=await fetch(`/api/jobs/${queued.job_id}/download`);
    if(!response.ok){const data=await response.json().catch(()=>({}));throw new Error(data.error||`PDF download failed (${response.status}).`);}
    const blob=await response.blob(),url=URL.createObjectURL(blob);
    const link=document.createElement('a');link.href=url;link.download=(name.trim()||'scanned_document')+'.pdf';
    document.body.append(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(url),3000);
    showStatus('PDF exported and downloaded.');
  }catch(error){showStatus('PDF export error: '+error.message);alert(error.message);}
  finally{$('exportBtn').disabled=false;}
}

$('createBtn').addEventListener('click',createFolder);
$('backCamera').addEventListener('click',()=>startCamera('environment'));
$('frontCamera').addEventListener('click',()=>startCamera('user'));
$('closeCamera').addEventListener('click',closeCamera);
$('captureBtn').addEventListener('click',capturePhoto);
$('retakeBtn').addEventListener('click',()=>startCamera(activeFacing));
$('switchCamera').addEventListener('click',()=>startCamera(activeFacing==='environment'?'user':'environment'));
$('usePhotoBtn').addEventListener('click',useCapturedPhoto);
$('cameraModal').addEventListener('click',e=>{if(e.target===$('cameraModal'))closeCamera();});
window.addEventListener('resize',()=>{if(cropImage&&$('cameraModal').classList.contains('open'))setupCropCanvas();});
function openImportedImageForCrop(file){
  capturedBlob=file;cropRect=null;cropStart=null;
  $('cameraModal').classList.add('open');$('cameraTitle').textContent='Review imported photo';
  $('cameraHint').textContent='Optional: drag over the image to select only the area you want. Leave it untouched to keep the full photo.';
  $('camera').style.display='none';$('liveActions').style.display='none';$('previewActions').style.display='flex';
  const preview=$('capturedPreview');const url=URL.createObjectURL(file);
  preview.onload=()=>{cropImage=preview;$('cropCanvas').style.display='block';setupCropCanvas();URL.revokeObjectURL(url);};
  preview.src=url;preview.style.display='block';
}
$('uploadBtn').addEventListener('click',()=>{const file=$('uploadFile').files[0];if(!file){alert('Choose an image or PDF first.');return;}if(file.type.startsWith('image/')){openImportedImageForCrop(file);}else{sendFile(file,file.name);}});
$('exportBtn').addEventListener('click',exportPdf);
$('folderName').addEventListener('keydown',event=>{if(event.key==='Enter')createFolder();});
async function checkOcrHealth(){
  try{const health=await api('/api/health');const ocr=health.ocr||{};showStatus(ocr.ready?`OCR engine ready · ${ocr.languages.join(', ')}`:`OCR is unavailable: ${ocr.error||health.message||'Check Render build logs'}`);}
  catch(error){showStatus('Health check failed: '+error.message);}
}
refreshFolders();checkOcrHealth();
</script>
</body></html>
"""


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.logger.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
    app.logger.info("ScanDesk starting; GitHub repo configured=%s", bool(GITHUB_REPO))
    app.logger.info("Local OCR engine: Tesseract (eng + hin when installed)")
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
