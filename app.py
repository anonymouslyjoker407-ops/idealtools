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
import time
import shutil
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from html import escape
from urllib.parse import quote

import cv2
import fitz
import numpy as np
import pikepdf
import pypdfium2 as pdfium
import requests
from docx import Document
from PIL import Image, ImageOps
from flask import Flask, Response, request, jsonify, send_file

app = Flask(__name__)
cv2.setNumThreads(1)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
app.config["JSON_SORT_KEYS"] = False

# Required Render environment variables:
# GITHUB_TOKEN = fine-grained token with Contents: Read and write
# GITHUB_REPO  = owner/repository
# Optional: GITHUB_BRANCH (defaults to main)
#
# OCR runs in the user's browser (Tesseract.js: Hindi + English), so the server
# needs no Tesseract binary, no apt.txt and very little memory.
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "").strip()
GITHUB_REPO = os.getenv("GITHUB_REPO", "").strip()
GITHUB_BRANCH = os.getenv("GITHUB_BRANCH", "main").strip() or "main"
GITHUB_API = "https://api.github.com"
# Stops Render from redeploying when scans are saved into the app's own repository.
SKIP_DEPLOY = " [skip render]"
# Pixels per inch used for PDF page size (the browser OCR uses the same value).
PDF_DPI = 150

_http = requests.Session()
_http.headers.update({
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
    "Authorization": f"Bearer {GITHUB_TOKEN}",
})
_repo_lock = threading.RLock()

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
        for attempt in range(3):
            _, old_sha = gh_get_file(path)
            payload = {
                "message": message[:200] + SKIP_DEPLOY,
                "content": base64.b64encode(content).decode("ascii"),
                "branch": GITHUB_BRANCH,
            }
            if old_sha:
                payload["sha"] = old_sha
            try:
                return gh_request("PUT", f"contents/{quote(path, safe='/')}", json=payload)
            except RuntimeError as exc:
                # 409/422: the file changed between the read and the write.
                if attempt == 2 or not re.search(r"GitHub API (409|422)", str(exc)):
                    raise
                time.sleep(1 + attempt)


def gh_delete_file(path, message):
    with _repo_lock:
        _, sha = gh_get_file(path)
        if not sha:
            return
        gh_request(
            "DELETE",
            f"contents/{quote(path, safe='/')}",
            json={"message": message[:200] + SKIP_DEPLOY, "sha": sha, "branch": GITHUB_BRANCH},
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


def enhance_document(source, auto_correct=False):
    """Preserve the full photo by default; perspective correction is opt-in."""
    image = ImageOps.exif_transpose(source).convert("RGB")
    rgb = np.asarray(image)
    height, width = rgb.shape[:2]

    # Bound processing size to control Render memory/CPU usage.
    max_dimension = 2000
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


def page_file(folder_id, page_id, ext):
    if not re.fullmatch(r"[a-f0-9]{32}", page_id or ""):
        raise ValueError("Invalid page ID.")
    return f"{folder_path(folder_id)}/pages/{page_id}.{ext}"


def find_page(meta, page_id):
    page = next((item for item in meta["pages"] if item["id"] == page_id), None)
    if page is None:
        raise ValueError("Page not found.")
    return page


def save_scanned_page(folder_id, image, auto_correct=False):
    enhanced = enhance_document(image, auto_correct=auto_correct)
    image_bytes = image_to_jpeg(enhanced)
    page_id = uuid.uuid4().hex
    with _repo_lock:
        # Re-read inside the lock so OCR results saved meanwhile are not overwritten.
        meta = read_meta(folder_id)
        page = {
            "id": page_id, "order": len(meta["pages"]), "ocr_text": "",
            "ocr_status": "pending", "has_pdf": False, "created_at": utc_now(),
            "width": enhanced.width, "height": enhanced.height,
        }
        gh_put_file(page_file(folder_id, page_id, "jpg"), image_bytes,
                    f"Add scanned page to {meta['name']}")
        meta["pages"].append(page)
        save_meta(meta)
    del image_bytes, enhanced
    gc.collect()
    return page


_HELV = [278,278,355,556,556,889,667,191,333,333,389,584,278,333,278,278,556,556,556,556,556,556,556,556,556,556,278,278,584,584,584,556,1015,667,667,722,722,667,611,778,722,278,500,667,556,833,722,778,667,778,722,667,611,722,667,944,667,667,611,278,278,278,469,556,333,556,556,500,556,556,278,556,556,222,222,500,222,833,556,556,556,556,333,500,278,556,500,722,500,500,500,334,260,334,584]


def align_text_layer(pdf_bytes):
    """Make search highlights sit on the letters in a Tesseract searchable PDF.

    Tesseract gives every letter the same width and counts the space after a word
    as part of the word, which shifts highlights to the left. Use proportional
    widths for Latin text and stretch each word (without its space) over its box.
    Any problem leaves the original PDF untouched.
    """
    try:
        with pikepdf.open(io.BytesIO(pdf_bytes)) as pdf:
            page = pdf.pages[0]
            fonts = [f for f in page.Resources.Font.values() if str(f.get("/BaseFont")) == "/GlyphLessFont"]
            if len(fonts) != 1:
                return pdf_bytes
            fonts[0].DescendantFonts[0].W = pikepdf.Array([32, pikepdf.Array(_HELV)])

            def stretch(match):
                text = match.group(2)
                codes = [int(text[i:i + 4], 16) for i in range(0, len(text), 4)]
                width = sum(_HELV[c - 32] if 32 <= c <= 126 else 500 for c in codes if c != 32)
                if not width:
                    return match.group(0)
                scale = float(match.group(1)) * 500 * len(codes) / width
                return b"%.3f Tz [ <%s> ] TJ" % (scale, text)

            content = page.obj.Contents
            content.write(re.sub(rb"([\d.]+) Tz \[ <([0-9A-Fa-f]+)> \] TJ", stretch, content.read_bytes()))
            output = io.BytesIO()
            pdf.save(output)
            return output.getvalue()
    except Exception:
        app.logger.exception("Could not align the OCR text layer")
        return pdf_bytes


def create_job(kind):
    job_id = uuid.uuid4().hex
    with _job_lock:
        # Bound process memory on long-running Render instances.
        if len(_jobs) > 40:
            for old_id in list(_jobs)[:20]:
                old = _jobs.pop(old_id, {})
                old_path = (old.get("result") or {}).get("pdf_path")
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
        update_job(job_id, status="running", progress=2, message="फ़ाइल खुल रही है…")
        read_meta(folder_id)
        saved = 0
        if filename.lower().endswith(".pdf") or raw[:5] == b"%PDF-":
            with fitz.open(stream=raw, filetype="pdf") as pdf:
                total = pdf.page_count
                if total > 100:
                    raise ValueError("एक बार में PDF के 100 पेज तक ही। PDF को हिस्सों में बाँटें।")
                for index, source_page in enumerate(pdf):
                    update_job(job_id, progress=5 + int(index / max(total, 1) * 90),
                               message=f"PDF पेज {index + 1} / {total} सेव हो रहा है…")
                    # About 2000 px on the long side: sharp enough for OCR, bounded memory.
                    longest = max(source_page.rect.width, source_page.rect.height, 1)
                    zoom = min(3.0, 2000.0 / longest)
                    pix = source_page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
                    image = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
                    save_scanned_page(folder_id, image, auto_correct=auto_correct)
                    saved += 1
        else:
            image = Image.open(io.BytesIO(raw))
            image.load()
            update_job(job_id, progress=30, message="पेज सेव हो रहा है…")
            save_scanned_page(folder_id, image, auto_correct=auto_correct)
            saved = 1
        update_job(job_id, status="done", progress=100, message=f"{saved} पेज सेव हुए।")
    except Exception as exc:
        app.logger.exception("Background scan job %s failed", job_id)
        update_job(job_id, status="error", message="Scan failed.", error=str(exc))


def build_pdf_bytes(folder_id):
    meta = read_meta(folder_id)
    if not meta["pages"]:
        raise ValueError("इस फ़ोल्डर में कोई पेज नहीं है।")
    output = fitz.open()
    try:
        for item in meta["pages"]:
            # Searchable page made by the browser OCR: photo + invisible Unicode text.
            if item.get("has_pdf"):
                data, _ = gh_get_file(page_file(folder_id, item["id"], "pdf"))
                if data is not None:
                    with fitz.open(stream=data, filetype="pdf") as one:
                        output.insert_pdf(one)
                    continue
            # No OCR yet: keep the page as a plain image so nothing is lost.
            raw, _ = gh_get_file(page_file(folder_id, item["id"], "jpg"))
            if raw is None:
                app.logger.warning("Missing page image: %s", item.get("id"))
                continue
            with Image.open(io.BytesIO(raw)) as image:
                width, height = (side * 72 / PDF_DPI for side in image.size)
            page = output.new_page(width=width, height=height)
            page.insert_image(fitz.Rect(0, 0, width, height), stream=raw)
        if output.page_count == 0:
            raise ValueError("No page images could be loaded from GitHub.")
        return output.tobytes(garbage=3, deflate=True)
    finally:
        output.close()


def process_pdf_job(job_id, folder_id, name):
    try:
        update_job(job_id, status="running", progress=5, message="पेज GitHub से आ रहे हैं…")
        data = build_pdf_bytes(folder_id)
        with tempfile.NamedTemporaryFile(prefix="scandesk_", suffix=".pdf", delete=False) as temp_pdf:
            temp_pdf.write(data)
            pdf_path = temp_pdf.name
        del data
        gc.collect()
        safe = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", name or "").strip(" ._")
        update_job(job_id, status="done", progress=100, message="PDF तैयार है।",
                   result={"pdf_path": pdf_path, "filename": (safe or "scanned_document")[:100] + ".pdf"})
    except Exception as exc:
        app.logger.exception("Background PDF job %s failed", job_id)
        update_job(job_id, status="error", message="PDF export failed.", error=str(exc))


@app.errorhandler(413)
def request_too_large(_error):
    return jsonify({"error": "फ़ाइल बहुत बड़ी है (ज़्यादा से ज़्यादा 16 MB)।"}), 413


@app.get("/")
def home():
    # Sent as-is (not through Jinja) so JavaScript braces are never interpreted.
    return Response(PAGE, mimetype="text/html")


@app.get("/api/health")
def health():
    try:
        check_config()
        return jsonify({"ok": True, "storage": "GitHub configured", "ocr": "browser"})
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


@app.get("/api/folders/<folder_id>")
def get_folder(folder_id):
    try:
        return jsonify({"folder": read_meta(folder_id)})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 404


@app.patch("/api/folders/<folder_id>")
def rename_folder(folder_id):
    try:
        data = request.get_json(silent=True) or {}
        name = str(data.get("name", "")).strip()
        if not name or len(name) > 100:
            return jsonify({"error": "Folder name must be between 1 and 100 characters."}), 400
        with _repo_lock:
            meta = read_meta(folder_id)
            meta["name"] = name
            save_meta(meta)
        return jsonify({"folder": meta})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.delete("/api/folders/<folder_id>")
def delete_folder(folder_id):
    try:
        with _repo_lock:
            meta = read_meta(folder_id)
            for item in meta["pages"]:
                for ext in ("jpg", "pdf"):
                    gh_delete_file(page_file(folder_id, item["id"], ext), f"Delete page from {meta['name']}")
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
        if not job or job.get("status") != "done" or not (job.get("result") or {}).get("pdf_path"):
            return jsonify({"error": "PDF is not ready or the job expired."}), 404
        pdf_path, filename = job["result"]["pdf_path"], job["result"]["filename"]
        keep = job["result"].get("keep")
    if not os.path.isfile(pdf_path):
        return jsonify({"error": "Temporary PDF file is no longer available. Please export again."}), 410
    response = send_file(pdf_path, mimetype="application/pdf", as_attachment=True, download_name=filename)
    if not keep:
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
        raw, _ = gh_get_file(page_file(folder_id, page_id, "jpg"))
        if raw is None:
            raise ValueError("Page image is missing from GitHub.")
        # A page image never changes, so the browser may cache it.
        return send_file(io.BytesIO(raw), mimetype="image/jpeg", max_age=86400)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 404


@app.post("/api/folders/<folder_id>/pages/<page_id>/ocr")
def save_page_ocr(folder_id, page_id):
    """Store the OCR result produced by the browser (text + one-page searchable PDF)."""
    try:
        upload = request.files.get("pdf")
        pdf_bytes = upload.read() if upload else b""
        if pdf_bytes[:5] != b"%PDF-":
            return jsonify({"error": "OCR PDF missing or invalid."}), 400
        with fitz.open(stream=pdf_bytes, filetype="pdf") as check:
            if check.page_count != 1:
                return jsonify({"error": "OCR PDF must have exactly one page."}), 400
        text = request.form.get("text", "").strip()[:20000]
        pdf_bytes = align_text_layer(pdf_bytes)
        with _repo_lock:
            meta = read_meta(folder_id)
            page = find_page(meta, page_id)
            gh_put_file(page_file(folder_id, page_id, "pdf"), pdf_bytes, f"Save OCR for {meta['name']}")
            page["has_pdf"] = True
            page["ocr_status"] = "done" if text else "empty"
            if not page.get("text_override"):
                page["ocr_text"] = text
            page.pop("ocr", None)
            page.pop("ocr_error", None)
            save_meta(meta)
        return jsonify({"folder": meta})
    except Exception as exc:
        app.logger.exception("Saving OCR failed")
        return jsonify({"error": str(exc)}), 400


@app.patch("/api/folders/<folder_id>/pages/order")
def reorder_pages(folder_id):
    try:
        data = request.get_json(silent=True) or {}
        ids = data.get("page_ids", [])
        with _repo_lock:
            meta = read_meta(folder_id)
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
        with _repo_lock:
            meta = read_meta(folder_id)
            find_page(meta, page_id)
            for ext in ("jpg", "pdf"):
                gh_delete_file(page_file(folder_id, page_id, ext), f"Delete scanned page from {meta['name']}")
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
        data = request.get_json(silent=True) or {}
        with _repo_lock:
            meta = read_meta(folder_id)
            page = find_page(meta, page_id)
            page["ocr_text"] = str(data.get("ocr_text", ""))[:20000]
            page["text_override"] = True
            save_meta(meta)
        return jsonify({"folder": meta})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


# ---------------------------------------------------------------- PDF Tools ----
# Files here live only on the server's temporary disk (never in GitHub). They are
# read page by page from disk, and deleted automatically after two hours.
TOOL_DIR = os.path.join(tempfile.gettempdir(), "scandesk_tools")
TOOL_MAX_BYTES = 1024 * 1024 * 1024
TOOL_TTL = 2 * 60 * 60
_pdfium_lock = threading.RLock()  # PDFium is not thread-safe


def tool_cleanup():
    os.makedirs(TOOL_DIR, exist_ok=True)
    for name in os.listdir(TOOL_DIR):
        path = os.path.join(TOOL_DIR, name)
        try:
            if time.time() - os.path.getmtime(path) > TOOL_TTL:
                os.remove(path)
        except OSError:
            pass


def tool_path(fid):
    if not re.fullmatch(r"[a-f0-9]{32}", fid or ""):
        raise ValueError("Invalid file ID.")
    path = os.path.join(TOOL_DIR, fid + ".bin")
    if not os.path.isfile(path):
        raise ValueError("फ़ाइल सर्वर पर नहीं रही (restart या 2 घंटे)। दोबारा चुनें।")
    os.utime(path)
    return path


def open_pdf(fid, password=""):
    try:
        return pikepdf.open(tool_path(fid), password=password or "")
    except pikepdf.PasswordError:
        raise ValueError("PASSWORD")
    except pikepdf.PdfError:
        raise ValueError("यह PDF खराब है या PDF नहीं है।")


def tool_error(exc):
    if str(exc) == "PASSWORD":
        return jsonify({"error": "इस PDF का password चाहिए या password गलत है।", "password": True}), 401
    app.logger.warning("PDF tool request failed: %s", exc)
    return jsonify({"error": str(exc)}), 400


@app.post("/api/tools/upload")
def tool_upload_start():
    try:
        tool_cleanup()
        size = int((request.get_json(silent=True) or {}).get("size", 0))
        if size <= 0 or size > TOOL_MAX_BYTES:
            raise ValueError("फ़ाइल 1 GB तक की होनी चाहिए।")
        # Room is needed for both the upload and the result.
        if shutil.disk_usage(TOOL_DIR).free < size * 2.2:
            raise ValueError("सर्वर की disk पर इतनी जगह नहीं है।")
        fid = uuid.uuid4().hex
        with open(os.path.join(TOOL_DIR, fid + ".bin"), "wb"):
            pass
        return jsonify({"fid": fid})
    except Exception as exc:
        return tool_error(exc)


@app.post("/api/tools/upload/<fid>")
def tool_upload_chunk(fid):
    """Append one chunk. The offset makes a retried chunk safe."""
    try:
        path = tool_path(fid)
        offset = request.args.get("offset", type=int)
        data = request.get_data(cache=False)
        if offset is None or offset < 0 or offset > os.path.getsize(path):
            raise ValueError("Upload order error.")
        if offset + len(data) > TOOL_MAX_BYTES:
            raise ValueError("फ़ाइल 1 GB से बड़ी है।")
        with open(path, "r+b") as handle:
            handle.seek(offset)
            handle.write(data)
            handle.truncate()
        return jsonify({"size": offset + len(data)})
    except Exception as exc:
        return tool_error(exc)


@app.post("/api/tools/<fid>/info")
def tool_info(fid):
    try:
        password = str((request.get_json(silent=True) or {}).get("password", ""))
        with open_pdf(fid, password) as pdf:
            return jsonify({"pages": len(pdf.pages), "encrypted": pdf.is_encrypted})
    except Exception as exc:
        return tool_error(exc)


@app.post("/api/tools/<fid>/thumb/<int:index>")
def tool_thumb(fid, index):
    try:
        data = request.get_json(silent=True) or {}
        width = max(100, min(1600, int(data.get("width", 300))))
        with _pdfium_lock:
            doc = pdfium.PdfDocument(tool_path(fid), password=str(data.get("password", "")) or None)
            try:
                page = doc[index]
                scale = min(width / max(page.get_width(), 1), 2400 / max(page.get_height(), 1))
                image = page.render(scale=scale).to_pil().convert("RGB")
            finally:
                doc.close()
        output = io.BytesIO()
        image.save(output, "JPEG", quality=78)
        output.seek(0)
        return send_file(output, mimetype="image/jpeg")
    except Exception as exc:
        return tool_error(exc)


def is_blank(page):
    """No text, and (ignoring the outer margins) practically no dark pixels."""
    textpage = page.get_textpage()
    if textpage.get_text_bounded().strip():
        return False
    scale = 300 / max(page.get_width(), page.get_height(), 1)
    gray = np.asarray(page.render(scale=scale).to_pil().convert("L"))
    h, w = gray.shape
    core = gray[int(h * .04):int(h * .96), int(w * .04):int(w * .96)]
    if core.size == 0 or np.median(core) < 160:
        return False
    return float(np.mean(core < float(np.median(core)) - 45)) < 0.0008


def process_blank_job(job_id, fid, password):
    try:
        blanks = []
        with _pdfium_lock:
            doc = pdfium.PdfDocument(tool_path(fid), password=password or None)
            total = len(doc)
        try:
            for index in range(total):
                # Lock per page, so thumbnails keep loading during a long scan.
                with _pdfium_lock:
                    page = doc[index]
                    if is_blank(page):
                        blanks.append(index)
                    page.close()
                if index % 10 == 0:
                    update_job(job_id, status="running", progress=int(index * 100 / total),
                               message=f"ब्लैंक पेज खोज रहे हैं… {index + 1} / {total}")
        finally:
            with _pdfium_lock:
                doc.close()
        update_job(job_id, status="done", progress=100, message=f"{len(blanks)} ब्लैंक पेज मिले।",
                   data={"blank": blanks})
    except Exception as exc:
        app.logger.exception("Blank page job failed")
        update_job(job_id, status="error", message="Failed.", error=str(exc))


def shrink_images(pdf, max_side, quality):
    """Downscale and re-encode large photos; skip anything that could be damaged."""
    for obj in pdf.objects:
        try:
            if not isinstance(obj, pikepdf.Stream) or obj.get("/Subtype") != "/Image":
                continue
            if any(key in obj for key in ("/SMask", "/Mask", "/ImageMask", "/Decode")):
                continue
            if int(obj.get("/BitsPerComponent", 8)) != 8 or str(obj.get("/ColorSpace")) not in ("/DeviceRGB", "/DeviceGray"):
                continue
            image = pikepdf.PdfImage(obj).as_pil_image()
            if image.mode not in ("RGB", "L"):
                continue
            image.thumbnail((max_side, max_side), Image.LANCZOS)
            output = io.BytesIO()
            image.save(output, "JPEG", quality=quality, optimize=True)
            if output.tell() >= int(obj.get("/Length", 0)):
                continue
            obj.write(output.getvalue(), filter=pikepdf.Name.DCTDecode)
            obj.Width, obj.Height = image.size
        except Exception:
            app.logger.warning("Skipped one image while compressing", exc_info=True)


def result_name(name, extension):
    safe = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", str(name or "")).strip(" ._")
    if safe.lower().endswith(extension):
        safe = safe[:-len(extension)]
    return (safe or "document")[:100] + extension


def process_build_job(job_id, files, pages, compress, new_password, name):
    """One builder for rotate, delete, reorder, merge, extract, compress, lock and unlock."""
    opened = {}
    try:
        update_job(job_id, status="running", progress=5, message="PDF बन रहा है…")
        for fid, password in files.items():
            opened[fid] = open_pdf(fid, password)
        out = pikepdf.Pdf.new()
        for number, item in enumerate(pages):
            out.pages.append(opened[item["f"]].pages[item["i"]])
            if item["r"]:
                out.pages[-1].rotate(item["r"], relative=True)
            if number % 50 == 0:
                update_job(job_id, progress=5 + int(number * 60 / len(pages)),
                           message=f"पेज {number + 1} / {len(pages)}…")
        if compress in ("medium", "strong"):
            update_job(job_id, progress=70, message="फ़ोटो compress हो रही हैं…")
            shrink_images(out, *((2000, 70) if compress == "medium" else (1300, 50)))
        update_job(job_id, progress=85, message="सेव हो रहा है…")
        tool_cleanup()
        target = os.path.join(TOOL_DIR, job_id + ".out")
        out.save(target, compress_streams=True,
                 object_stream_mode=pikepdf.ObjectStreamMode.generate,
                 encryption=pikepdf.Encryption(user=new_password, owner=new_password, R=6) if new_password else False)
        out.close()
        megabytes = os.path.getsize(target) / 1048576
        update_job(job_id, status="done", progress=100, message=f"तैयार है ({megabytes:.2f} MB)।",
                   result={"pdf_path": target, "filename": result_name(name, ".pdf"), "keep": True})
    except Exception as exc:
        app.logger.exception("PDF build job failed")
        message = "password गलत है" if str(exc) == "PASSWORD" else str(exc)
        update_job(job_id, status="error", message="Failed.", error=message)
    finally:
        for pdf in opened.values():
            pdf.close()


@app.post("/api/tools/<fid>/blank")
def tool_blank(fid):
    try:
        password = str((request.get_json(silent=True) or {}).get("password", ""))
        tool_path(fid)
        job_id = create_job("blank")
        _job_executor.submit(process_blank_job, job_id, fid, password)
        return jsonify({"job_id": job_id}), 202
    except Exception as exc:
        return tool_error(exc)


@app.post("/api/tools/build")
def tool_build():
    try:
        data = request.get_json(silent=True) or {}
        files = {str(k): str(v or "") for k, v in dict(data.get("files", {})).items()}
        counts = {}
        for fid, password in files.items():
            with open_pdf(fid, password) as pdf:
                counts[fid] = len(pdf.pages)
        pages = [{"f": str(p["f"]), "i": int(p["i"]), "r": int(p.get("r", 0)) % 360} for p in data.get("pages", [])]
        if not pages:
            raise ValueError("कम से कम एक पेज चाहिए।")
        if any(p["f"] not in counts or not 0 <= p["i"] < counts[p["f"]] or p["r"] % 90 for p in pages):
            raise ValueError("Invalid page list.")
        job_id = create_job("build")
        _job_executor.submit(process_build_job, job_id, files, pages, str(data.get("compress", "")),
                             str(data.get("new_password", "")), data.get("name"))
        return jsonify({"job_id": job_id}), 202
    except Exception as exc:
        return tool_error(exc)


@app.post("/api/tools/<fid>/word")
def tool_pdf_to_word(fid):
    """Text of a PDF (digital, or already OCR'd) as an editable .docx."""
    try:
        data = request.get_json(silent=True) or {}
        with _pdfium_lock:
            doc = pdfium.PdfDocument(tool_path(fid), password=str(data.get("password", "")) or None)
            try:
                if len(doc) > 500:
                    raise ValueError("Word के लिए 500 पेज तक। पहले PDF को हिस्सों में बाँटें।")
                texts = [doc[i].get_textpage().get_text_bounded() for i in range(len(doc))]
            finally:
                doc.close()
        if not any(t.strip() for t in texts):
            raise ValueError("इस PDF में टेक्स्ट नहीं है (सिर्फ़ फ़ोटो)। पहले 'स्कैन' tab में OCR करें, वहाँ से PDF बनाएँ।")
        word = Document()
        for number, text in enumerate(texts):
            if number:
                word.add_page_break()
            for line in text.replace("\r", "").split("\n"):
                word.add_paragraph(re.sub(r"[^\t\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]", "", line))
        output = io.BytesIO()
        word.save(output)
        output.seek(0)
        return send_file(output, as_attachment=True, download_name=result_name(data.get("name"), ".docx"),
                         mimetype="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
    except Exception as exc:
        return tool_error(exc)


@app.post("/api/tools/word-to-html")
def tool_word_to_html():
    """Word text, headings and tables as HTML; the browser then saves it as PDF."""
    try:
        upload = request.files.get("file")
        if upload is None:
            raise ValueError("Word (.docx) फ़ाइल चुनें।")
        try:
            word = Document(io.BytesIO(upload.read()))
        except Exception:
            raise ValueError("सिर्फ़ .docx फ़ाइल चलेगी (पुरानी .doc नहीं)।")
        parts = []
        for block in word.iter_inner_content():
            if hasattr(block, "rows"):
                rows = "".join("<tr>" + "".join(f"<td>{escape(c.text)}</td>" for c in row.cells) + "</tr>"
                               for row in block.rows)
                parts.append(f"<table>{rows}</table>")
                continue
            style = block.style.name if block.style is not None else ""
            tag = "h2" if style.startswith(("Heading", "Title")) else "p"
            bullet = "• " if style.startswith("List") else ""
            parts.append(f"<{tag}>{bullet}{escape(block.text) or '&nbsp;'}</{tag}>")
        return jsonify({"html": "".join(parts)})
    except Exception as exc:
        return tool_error(exc)


PAGE = r"""<!doctype html>
<html lang="hi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="theme-color" content="#17243a">
<title>ScanDesk - Document Scanner</title>
<style>
:root{font-family:system-ui,-apple-system,Segoe UI,Arial,sans-serif;color:#172033;background:#f2f5fa}
*{box-sizing:border-box}body{margin:0;padding-bottom:90px}
header{background:#17243a;color:#fff;padding:14px max(14px,calc((100% - 760px)/2))}
header h1{font-size:20px;margin:0}header p{margin:3px 0 0;color:#c5d0e2;font-size:12px}
main{max-width:760px;margin:auto;padding:12px}
.panel{background:#fff;border:1px solid #e6eaf1;border-radius:16px;padding:14px;margin-bottom:12px}
h2{font-size:15px;margin:0 0 10px}.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
button,.btn{border:0;border-radius:11px;padding:11px 14px;background:#285bd5;color:#fff;font:650 14px system-ui,sans-serif;cursor:pointer}
button.secondary{background:#eaf0ff;color:#24458e}button.danger{background:#ffeded;color:#a12b2b}
button:disabled{opacity:.45;cursor:not-allowed}
input,select,textarea{font:inherit;border:1px solid #d8deea;border-radius:10px;padding:10px;min-width:0;background:#fff;color:inherit}
.muted{color:#6d788b;font-size:12px;line-height:1.5}
#folders{display:flex;gap:8px;overflow-x:auto;padding-bottom:4px}
.chip{flex:0 0 auto;background:#eef1f7;color:#24314d;max-width:220px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.chip.active{background:#285bd5;color:#fff}
.big{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.big button{padding:20px 8px;font-size:16px}
.options{display:flex;gap:14px;flex-wrap:wrap;margin-top:10px;font-size:13px;color:#596579;align-items:center}
.options select{padding:6px}
#status{position:fixed;left:0;right:0;bottom:0;z-index:1500;background:#17243a;color:#fff;padding:11px 14px calc(11px + env(safe-area-inset-bottom));font-size:13px;text-align:center;overflow-wrap:anywhere}
#bar{height:4px;background:#ffffff30;border-radius:4px;margin-top:7px;display:none}
#bar i{display:block;height:100%;width:0;background:#5fe0a0;border-radius:4px;transition:width .2s}
#search{width:100%;margin-bottom:8px}
#pages{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:10px}
.page{border:1px solid #e7ebf2;border-radius:12px;padding:8px;min-width:0}
.page img{width:100%;aspect-ratio:3/4;object-fit:cover;border-radius:8px;background:#eee;cursor:pointer;display:block}
.page strong{display:flex;justify-content:space-between;font-size:13px;margin:7px 0 4px}
.badge{font-size:11px;font-weight:600;color:#a26400}.badge.ok{color:#15803d}.badge.bad{color:#a12b2b}
.page small{display:block;color:#6d788b;font-size:11px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.page .row{gap:4px;margin-top:7px}.page .row button{flex:1;padding:7px 4px}
.empty{color:#778195;font-size:13px;grid-column:1/-1}
.modal{display:none;position:fixed;inset:0;z-index:1000;background:#07101fee;padding:10px 10px 60px;align-items:center;justify-content:center}
.modal.open{display:flex}.sheet{width:min(100%,760px);max-height:100%;overflow:auto;background:#fff;border-radius:18px;padding:12px}
.top{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:8px}
.stage{position:relative;background:#101010;border-radius:12px;overflow:hidden;height:58dvh;display:flex;align-items:center;justify-content:center}
.stage video,.stage img{max-width:100%;max-height:100%;width:100%;height:100%;object-fit:contain}
#cropCanvas{position:absolute;inset:0;width:100%;height:100%;touch-action:none}
.actions{display:flex;gap:8px;flex-wrap:wrap;margin-top:10px}.actions button{flex:1;min-width:100px}
.viewer-stage{height:42dvh}
#viewerText{width:100%;min-height:22dvh;margin-top:10px}
[hidden]{display:none!important}
nav{display:flex;gap:6px;max-width:760px;margin:10px auto 0;padding:0 12px}
nav button{flex:1;background:#e3e8f2;color:#24314d}nav button.active{background:#285bd5;color:#fff}
#tGrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(100px,1fr));gap:8px}
.tcard{border:3px solid #e7ebf2;border-radius:10px;padding:4px;text-align:center;cursor:pointer}
.tcard.sel{border-color:#285bd5;background:#eaf0ff}
.tcard img{width:100%;aspect-ratio:1;object-fit:contain;display:block}
#printArea{display:none}
@media print{body{padding:0;background:#fff}body>*{display:none!important}body>#printArea{display:block!important;font-size:12pt}
#printArea table{border-collapse:collapse;width:100%}#printArea td{border:1px solid #777;padding:4px}#printArea p,#printArea h2{white-space:pre-wrap}}
</style>
</head>
<body>
<header><h1>ScanDesk</h1><p>फ़ोटो लो · OCR अपने आप (हिन्दी + English) · Searchable PDF</p></header>
<nav><button data-tab="Scan" class="active">📷 स्कैन</button><button data-tab="Tools">🧰 PDF Tools</button><button data-tab="Help">✨ फ़ीचर</button></nav>
<main>
<div id="tabScan">
<section class="panel">
  <div class="top"><h2 style="margin:0">📁 फ़ोल्डर</h2><button id="createBtn" class="secondary">＋ नया फ़ोल्डर</button></div>
  <div id="folders" class="muted">लोड हो रहा है…</div>
  <div class="row" id="folderTools" style="margin-top:8px" hidden>
    <button class="secondary" id="renameBtn">✏️ नाम बदलें</button>
    <button class="danger" id="deleteFolderBtn">🗑️ फ़ोल्डर हटाएँ</button>
  </div>
</section>

<section class="panel">
  <div class="big">
    <button id="cameraBtn">📷<br>कैमरा से स्कैन</button>
    <button id="uploadBtn" class="secondary">🖼️<br>फ़ोटो / PDF चुनें</button>
  </div>
  <input id="uploadFile" type="file" accept="image/*,application/pdf" multiple hidden>
  <div class="options">
    <label>OCR भाषा <select id="lang"><option value="hin+eng">हिन्दी + English</option><option value="eng">सिर्फ़ English</option><option value="hin">सिर्फ़ हिन्दी</option><option value="mar+eng">मराठी + English</option><option value="guj+eng">ગુજરાતી + English</option><option value="ben+eng">বাংলা + English</option><option value="pan+eng">ਪੰਜਾਬੀ + English</option><option value="tam+eng">தமிழ் + English</option><option value="tel+eng">తెలుగు + English</option><option value="kan+eng">ಕನ್ನಡ + English</option><option value="mal+eng">മലയാളം + English</option><option value="ori+eng">ଓଡ଼ିଆ + English</option><option value="urd+eng">اردو + English</option><option value="nep+eng">नेपाली + English</option><option value="san+eng">संस्कृत + English</option><option value="ara+eng">العربية + English</option><option value="chi_sim+eng">中文 + English</option><option value="jpn+eng">日本語 + English</option><option value="kor+eng">한국어 + English</option><option value="rus+eng">Русский + English</option><option value="spa+eng">Español + English</option><option value="fra+eng">Français + English</option><option value="deu+eng">Deutsch + English</option><option value="por+eng">Português + English</option></select></label>
    <label><input id="autoCorrect" type="checkbox"> पेज के किनारे पहचान कर सीधा करें</label>
  </div>
</section>

<section class="panel">
  <div class="top"><h2 style="margin:0" id="pagesTitle">पेज</h2><button id="exportBtn">⬇ PDF डाउनलोड</button></div>
  <div class="row" style="margin-bottom:8px">
    <button class="secondary" id="copyAllBtn">📋 सारा टेक्स्ट कॉपी</button>
    <button class="secondary" id="txtBtn">📄 .txt डाउनलोड</button>
  </div>
  <input id="search" type="text" placeholder="🔍 इस फ़ोल्डर के टेक्स्ट में खोजें">
  <div id="pages"><div class="empty">कोई फ़ोल्डर चुनें, या सीधे स्कैन शुरू करें।</div></div>
</section>
</div>
<div id="tabTools" hidden>
<section class="panel">
  <h2>🧰 PDF Tools</h2>
  <div class="big"><button id="toolPick">📂<br>PDF चुनें / जोड़ें</button><button id="wordPick" class="secondary">📝<br>Word → PDF</button></div>
  <input id="toolFile" type="file" accept="application/pdf,.pdf" multiple hidden>
  <input id="wordFile" type="file" accept=".docx" hidden>
  <p class="muted">यहाँ की फ़ाइलें GitHub में सेव नहीं होतीं; सर्वर से 2 घंटे बाद हट जाती हैं। एक से ज़्यादा PDF चुनने पर वे जुड़ (merge) जाती हैं।</p>
</section>
<section class="panel" id="toolWork" hidden>
  <div class="row">
    <button class="secondary" id="tAll">सब चुनें</button>
    <button class="secondary" id="tBlank">⬜ ब्लैंक चुनें</button>
    <button class="secondary" id="tAuto">🧭 सब सीधा करें</button>
    <button class="secondary" id="tLeft">⟲</button>
    <button class="secondary" id="tRight">⟳</button>
    <button class="secondary" id="tUp">← पहले</button>
    <button class="secondary" id="tDown">बाद में →</button>
    <button class="danger" id="tDelete">🗑️ हटाएँ</button>
    <button class="secondary" id="tOnly">✂️ सिर्फ़ चुने रखें</button>
    <button class="danger" id="tClear">साफ़ करें</button>
  </div>
  <p class="muted" id="tInfo"></p>
  <div id="tGrid"></div>
  <div class="row" style="justify-content:center;margin-top:8px"><button class="secondary" id="tPrev">←</button><span class="muted" id="tPager"></span><button class="secondary" id="tNext">→</button></div>
</section>
<section class="panel" id="toolSave" hidden>
  <h2>सेव करें</h2>
  <div class="row"><input id="tName" type="text" placeholder="फ़ाइल का नया नाम" style="flex:1"></div>
  <div class="row" style="margin-top:8px">
    <label class="muted">Compress <select id="tCompress"><option value="">नहीं</option><option value="medium">ठीक-ठाक</option><option value="strong">ज़्यादा छोटा</option></select></label>
    <input id="tPassword" type="password" placeholder="नया password (खाली = बिना lock)" autocomplete="new-password" style="flex:1">
  </div>
  <div class="actions"><button id="tSave">⬇ PDF बनाएँ</button><button class="secondary" id="tWord">📝 PDF → Word</button></div>
</section>
</div>

<div id="tabHelp" hidden>
<section class="panel"><h2>📷 स्कैन</h2><p class="muted">कैमरा या फ़ोटो से स्कैन, अपने आप OCR, टेक्स्ट में खोज, कॉपी, सुधार, .txt और searchable PDF। छपा हुआ टेक्स्ट अच्छा पढ़ा जाता है; हाथ की लिखावट भरोसे से नहीं पढ़ी जाती।</p></section>
<section class="panel"><h2>🧰 PDF Tools</h2><p class="muted">ब्लैंक पेज खोजकर हटाना · अपने आप और हाथ से rotate · पेज आगे-पीछे करना · पेज अलग निकालना (split) · कई PDF जोड़ना · compress · नाम बदलना · password लगाना · password जानने पर हटाना (unlock) · PDF → Word (टेक्स्ट वाली PDF) · Word → PDF (टेक्स्ट और table; फ़ोटो और design नहीं)।</p></section>
<section class="panel"><h2>बड़ी फ़ाइलें</h2><p class="muted">Upload की सीमा 1 GB है और फ़ाइल टुकड़ों में जाती है। बहुत बड़ी फ़ाइल छोटे (free) सर्वर पर अटक सकती है; तब उसे हिस्सों में बाँटें। पेज बंद न करें।</p></section>
</div>
</main>

<div class="modal" id="cameraModal" role="dialog" aria-modal="true" aria-label="Document camera">
<div class="sheet">
  <div class="top"><strong id="cameraTitle">कैमरा</strong><button class="secondary" id="closeCamera">✕ बंद</button></div>
  <div class="stage" id="stage">
    <video id="camera" autoplay playsinline muted></video>
    <img id="preview" alt="Captured page preview" hidden>
    <canvas id="cropCanvas" hidden></canvas>
  </div>
  <div class="muted" id="cameraHint"></div>
  <div class="actions" id="liveActions"><button id="captureBtn" disabled>⚪ फ़ोटो खींचें</button><button class="secondary" id="switchCamera">🔄 कैमरा बदलें</button></div>
  <div class="actions" id="previewActions" hidden>
    <button class="secondary" id="retakeBtn">दोबारा</button>
    <button class="secondary" id="rotateBtn">⟳ घुमाएँ</button>
    <button class="secondary" id="useNextBtn">सेव + अगला पेज</button>
    <button id="useBtn">✓ सेव करें</button>
  </div>
</div></div>

<div class="modal" id="viewerModal" role="dialog" aria-modal="true" aria-label="Page viewer">
<div class="sheet">
  <div class="top"><strong id="viewerTitle">पेज</strong><button class="secondary" id="closeViewer">✕ बंद</button></div>
  <div class="stage viewer-stage"><img id="viewerImage" alt="Scanned page"></div>
  <textarea id="viewerText" placeholder="OCR का टेक्स्ट यहाँ आएगा"></textarea>
  <div class="actions">
    <button class="secondary" id="viewerPrev">← पिछला</button>
    <button id="saveTextBtn">सेव</button>
    <button class="secondary" id="copyBtn">कॉपी</button>
    <button class="secondary" id="reocrBtn">OCR दोबारा</button>
    <button class="secondary" id="viewerNext">अगला →</button>
  </div>
  <div class="muted">ध्यान दें: यहाँ किया सुधार कॉपी और .txt में आता है; PDF के अंदर खोजने वाली परत OCR के मूल टेक्स्ट से बनती है।</div>
</div></div>

<div id="status" role="status"><span id="statusText">तैयार</span><div id="bar"><i></i></div></div>

<script src="https://cdn.jsdelivr.net/npm/tesseract.js@5.1.1/dist/tesseract.min.js"></script>
<script>
const $ = id => document.getElementById(id);
let folders = [], currentId = null, viewerIndex = 0;

/* ---------- basics ---------- */
function status(message, percent){
  $('statusText').textContent = message;
  $('bar').style.display = percent == null ? 'none' : 'block';
  if(percent != null) $('bar').firstElementChild.style.width = Math.max(0, Math.min(100, percent)) + '%';
}
function fail(prefix, error){ const message = prefix + ': ' + (error && error.message || error); status(message); alert(message); }
async function api(url, options={}){
  let response;
  try { response = await fetch(url, options); }
  catch(error){ throw new Error('इंटरनेट/कनेक्शन की दिक्कत: ' + error.message); }
  const raw = await response.text();
  let data = {};
  try { data = raw ? JSON.parse(raw) : {}; }
  catch(_){ throw new Error(`सर्वर से गलत जवाब आया (HTTP ${response.status})। Render logs देखें।`); }
  if(!response.ok) throw new Error(data.error || `Request failed (${response.status})`);
  return data;
}
const jsonOptions = (method, body) => ({method, headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
const current = () => folders.find(folder => folder.id === currentId) || null;
const imageUrl = (folderId, pageId) => `/api/folders/${folderId}/pages/${pageId}/image`;
function remember(key, value){ try{ localStorage.setItem(key, value); }catch(_){} }
function recall(key){ try{ return localStorage.getItem(key); }catch(_){ return null; } }
function button(label, className, onClick){
  const element = document.createElement('button');
  element.textContent = label; element.className = className; element.onclick = onClick;
  return element;
}

/* ---------- folders ---------- */
function putFolder(folder){
  const index = folders.findIndex(item => item.id === folder.id);
  if(index < 0) folders.unshift(folder); else folders[index] = folder;
  renderFolders();
  if(folder.id === currentId) renderPages();
}
function renderFolders(){
  const host = $('folders'); host.replaceChildren();
  host.className = folders.length ? '' : 'muted';
  if(!folders.length) host.textContent = 'अभी कोई फ़ोल्डर नहीं। स्कैन करते ही अपने आप बन जाएगा।';
  folders.forEach(folder => host.append(button(`${folder.name} (${folder.pages.length})`,
    'chip' + (folder.id === currentId ? ' active' : ''), () => selectFolder(folder.id))));
  $('folderTools').hidden = !current();
}
function selectFolder(id){
  currentId = id; remember('scandesk-folder', id || '');
  $('search').value = '';
  renderFolders(); renderPages();
  queuePending();
}
async function loadFolders(){
  try{
    folders = (await api('/api/folders')).folders || [];
    const saved = recall('scandesk-folder');
    selectFolder(folders.some(f => f.id === saved) ? saved : (folders[0] ? folders[0].id : null));
  }catch(error){ $('folders').textContent = 'फ़ोल्डर लोड नहीं हुए: ' + error.message; status(error.message); }
}
async function createFolder(name){
  const folder = (await api('/api/folders', jsonOptions('POST', {name}))).folder;
  putFolder(folder); selectFolder(folder.id);
  return folder;
}
function defaultName(){
  const d = new Date(), two = n => String(n).padStart(2,'0');
  return `Scan ${two(d.getDate())}-${two(d.getMonth()+1)}-${d.getFullYear()} ${two(d.getHours())}.${two(d.getMinutes())}`;
}
$('createBtn').onclick = async () => {
  const name = prompt('नए फ़ोल्डर का नाम:', defaultName());
  if(!name || !name.trim()) return;
  try{ status('फ़ोल्डर बन रहा है…'); await createFolder(name.trim()); status('फ़ोल्डर बन गया।'); }
  catch(error){ fail('फ़ोल्डर नहीं बना', error); }
};
$('renameBtn').onclick = async () => {
  const folder = current(); if(!folder) return;
  const name = prompt('नया नाम:', folder.name);
  if(!name || !name.trim()) return;
  try{ putFolder((await api('/api/folders/' + folder.id, jsonOptions('PATCH', {name:name.trim()}))).folder); status('नाम बदल गया।'); }
  catch(error){ fail('नाम नहीं बदला', error); }
};
$('deleteFolderBtn').onclick = async () => {
  const folder = current(); if(!folder) return;
  if(!confirm(`“${folder.name}” और उसके सारे पेज हमेशा के लिए हटाएँ?`)) return;
  try{
    status('हटा रहे हैं…');
    await api('/api/folders/' + folder.id, {method:'DELETE'});
    folders = folders.filter(item => item.id !== folder.id);
    selectFolder(folders[0] ? folders[0].id : null);
    status('फ़ोल्डर हट गया।');
  }catch(error){ fail('हटाया नहीं जा सका', error); }
};

/* ---------- OCR (runs on this device) ---------- */
let worker = null, workerLang = '', ocrChain = Promise.resolve(), ocrLabel = '';
const queued = new Set(), failed = new Set();

function withTimeout(promise, ms, message){
  let timer;
  return Promise.race([promise, new Promise((_, reject) => timer = setTimeout(() => reject(new Error(message)), ms))])
    .finally(() => clearTimeout(timer));
}
async function getWorker(){
  const lang = $('lang').value;
  if(worker && workerLang === lang) return worker;
  if(!window.Tesseract) throw new Error('OCR लाइब्रेरी लोड नहीं हुई। इंटरनेट जाँचें और पेज reload करें।');
  if(worker){ await worker.terminate(); worker = null; }
  status('OCR तैयार हो रहा है (पहली बार भाषा डाउनलोड होगी)…', 0);
  const created = await withTimeout(Tesseract.createWorker(lang.split('+'), 1, {
    logger: m => { if(m.status === 'recognizing text') status(ocrLabel, m.progress * 100); }
  }), 180000, 'OCR भाषा डाउनलोड नहीं हो पाई। इंटरनेट जाँचें।');
  // 3 = automatic page layout (columns, headings, paragraphs).
  await created.setParameters({tessedit_pageseg_mode:'3', user_defined_dpi:'150'});
  worker = created; workerLang = lang;
  return worker;
}
async function ocrPage(folderId, pageId, label){
  ocrLabel = label;
  const response = await fetch(imageUrl(folderId, pageId));
  if(!response.ok) throw new Error('पेज की फ़ोटो नहीं मिली।');
  const image = await response.blob();
  const engine = await getWorker();
  status(label, 0);
  const {data} = await withTimeout(engine.recognize(image, {pdfTitle:'ScanDesk'}, {text:true, pdf:true}),
    240000, 'OCR में बहुत समय लग गया।');
  if(!data.pdf) throw new Error('OCR से PDF नहीं बना।');
  const form = new FormData();
  form.append('text', data.text || '');
  form.append('pdf', new Blob([new Uint8Array(data.pdf)], {type:'application/pdf'}), 'page.pdf');
  status('OCR सेव हो रहा है…');
  putFolder((await api(`/api/folders/${folderId}/pages/${pageId}/ocr`, {method:'POST', body:form})).folder);
}
function queueOcr(folderId, pageId){
  if(queued.has(pageId)) return ocrChain;
  queued.add(pageId); failed.delete(pageId); renderPages();
  ocrChain = ocrChain.then(async () => {
    const folder = folders.find(item => item.id === folderId);
    const index = folder ? folder.pages.findIndex(page => page.id === pageId) : -1;
    if(index < 0){ queued.delete(pageId); return; }  // deleted meanwhile
    try{
      await ocrPage(folderId, pageId, `पेज ${index+1} पढ़ा जा रहा है…`);
      status('✅ OCR पूरा हुआ।');
    }catch(error){
      failed.add(pageId);
      if(worker){ try{ await worker.terminate(); }catch(_){} worker = null; }
      status('OCR नहीं हुआ: ' + (error && error.message || error));
    }
    queued.delete(pageId); renderPages();
  });
  return ocrChain;
}
/* Every page without a searchable layer is read automatically, including old ones. */
function queuePending(){
  const folder = current(); if(!folder) return ocrChain;
  folder.pages.filter(page => !page.has_pdf && !failed.has(page.id)).forEach(page => queueOcr(folder.id, page.id));
  return ocrChain;
}

/* ---------- upload ---------- */
let uploadChain = Promise.resolve();
async function waitForJob(jobId){
  while(true){
    await new Promise(resolve => setTimeout(resolve, 1500));
    const {job} = await api(`/api/jobs/${jobId}`);
    if(job.status === 'done') return job;
    if(job.status === 'error') throw new Error(job.error || 'Job failed');
    status(job.message, job.progress);
  }
}
async function ensureFolder(){
  if(!current()) await createFolder(defaultName());
  return currentId;
}
function upload(file, folderId){
  uploadChain = uploadChain.then(async () => {
    try{
      const form = new FormData();
      form.append('image', file, file.name || 'scan.jpg');
      form.append('auto_correct', $('autoCorrect').checked ? 'true' : 'false');
      status('अपलोड हो रहा है…');
      const {job_id} = await api(`/api/folders/${folderId}/pages`, {method:'POST', body:form});
      let problem = null;
      try{ await waitForJob(job_id); }catch(error){ problem = error; }
      putFolder((await api('/api/folders/' + folderId)).folder);  // keeps pages saved before any error
      if(problem) throw problem;
      status('पेज सेव हो गया।');
      queuePending();
    }catch(error){ fail('अपलोड नहीं हुआ', error); }
  });
  return uploadChain;
}

/* ---------- camera and crop ---------- */
let stream = null, facing = 'environment', shot = null, cropRect = null, cropStart = null, targetFolder = null, fromCamera = true;

function canvasBlob(canvas){
  return new Promise((resolve, reject) => canvas.toBlob(blob => blob ? resolve(blob) : reject(new Error('फ़ोटो नहीं बन पाई।')), 'image/jpeg', 0.92));
}
function loadImage(blob){
  return new Promise((resolve, reject) => {
    const image = new Image(), url = URL.createObjectURL(blob);
    image.onload = () => { URL.revokeObjectURL(url); resolve(image); };
    image.onerror = () => { URL.revokeObjectURL(url); reject(new Error('यह फ़ोटो format नहीं खुला। JPG/PNG चुनें।')); };
    image.src = url;
  });
}
/* Shrinks big phone photos before upload (faster, and never over the size limit). */
async function toCanvas(blob){
  const image = await loadImage(blob);
  const scale = Math.min(1, 2400 / Math.max(image.naturalWidth, image.naturalHeight));
  const canvas = document.createElement('canvas');
  canvas.width = Math.max(1, Math.round(image.naturalWidth * scale));
  canvas.height = Math.max(1, Math.round(image.naturalHeight * scale));
  canvas.getContext('2d').drawImage(image, 0, 0, canvas.width, canvas.height);
  return canvas;
}
function stopCamera(){
  if(stream){ stream.getTracks().forEach(track => track.stop()); stream = null; }
  $('camera').srcObject = null; $('captureBtn').disabled = true;
}
function closeCamera(){ stopCamera(); shot = null; cropRect = null; $('cameraModal').classList.remove('open'); }
let cameraRun = 0;
async function startCamera(){
  const run = ++cameraRun;
  stopCamera(); shot = null; cropRect = null; fromCamera = true;
  $('cameraModal').classList.add('open');
  $('camera').hidden = false; $('preview').hidden = true; $('cropCanvas').hidden = true;
  $('liveActions').hidden = false; $('previewActions').hidden = true; $('useNextBtn').hidden = false;
  $('cameraTitle').textContent = facing === 'environment' ? 'पीछे का कैमरा' : 'सामने का कैमरा';
  $('cameraHint').textContent = 'पूरा पेज फ़्रेम में रखें, रोशनी अच्छी हो, हाथ स्थिर रखें।';
  try{
    if(!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) throw new Error('HTTPS और नया browser चाहिए।');
    const opened = await navigator.mediaDevices.getUserMedia({audio:false, video:{facingMode:{ideal:facing}, width:{ideal:2560}, height:{ideal:1920}}});
    if(run !== cameraRun || !$('cameraModal').classList.contains('open')){ opened.getTracks().forEach(t => t.stop()); return; }
    stream = opened; $('camera').srcObject = stream;
    await $('camera').play(); $('captureBtn').disabled = false;
  }catch(error){
    // Closing or restarting the camera while it was starting is not an error.
    if(run !== cameraRun || !$('cameraModal').classList.contains('open')) return;
    closeCamera(); fail('कैमरा शुरू नहीं हुआ', error);
  }
}
async function showPreview(canvas){
  shot = canvas; cropRect = null; cropStart = null;
  stopCamera();
  $('cameraModal').classList.add('open');
  $('camera').hidden = true; $('liveActions').hidden = true; $('previewActions').hidden = false;
  $('preview').src = canvas.toDataURL('image/jpeg', 0.85);
  $('preview').hidden = false; $('cropCanvas').hidden = false;
  $('cameraHint').textContent = 'चाहें तो उँगली खींचकर crop करें। कुछ न करें तो पूरी फ़ोटो सेव होगी।';
  await $('preview').decode().catch(() => {});
  setupCrop();
}
function setupCrop(){
  if(!shot) return;
  const canvas = $('cropCanvas'), box = $('stage').getBoundingClientRect(), dpr = devicePixelRatio || 1;
  canvas.width = Math.round(box.width * dpr); canvas.height = Math.round(box.height * dpr);
  cropRect = null; drawCrop();
}
function drawCrop(){
  const canvas = $('cropCanvas'), ctx = canvas.getContext('2d'), dpr = devicePixelRatio || 1;
  ctx.setTransform(dpr,0,0,dpr,0,0);
  const width = canvas.width/dpr, height = canvas.height/dpr;
  ctx.clearRect(0,0,width,height);
  if(!cropRect) return;
  const x = Math.min(cropRect.x, cropRect.x+cropRect.w), y = Math.min(cropRect.y, cropRect.y+cropRect.h);
  const w = Math.abs(cropRect.w), h = Math.abs(cropRect.h);
  ctx.fillStyle = 'rgba(0,0,0,.45)'; ctx.fillRect(0,0,width,height); ctx.clearRect(x,y,w,h);
  ctx.strokeStyle = '#36a3ff'; ctx.lineWidth = 3; ctx.strokeRect(x,y,w,h);
}
function cropPoint(event){
  const r = $('cropCanvas').getBoundingClientRect();
  return {x:Math.max(0, Math.min(r.width, event.clientX-r.left)), y:Math.max(0, Math.min(r.height, event.clientY-r.top))};
}
$('cropCanvas').onpointerdown = event => { cropStart = cropPoint(event); cropRect = {...cropStart, w:0, h:0}; $('cropCanvas').setPointerCapture(event.pointerId); drawCrop(); };
$('cropCanvas').onpointermove = event => { if(!cropStart) return; const p = cropPoint(event); cropRect = {...cropStart, w:p.x-cropStart.x, h:p.y-cropStart.y}; drawCrop(); };
$('cropCanvas').onpointerup = $('cropCanvas').onpointercancel = () => { cropStart = null; };

function croppedShot(){
  if(!cropRect || Math.abs(cropRect.w) <= 20 || Math.abs(cropRect.h) <= 20) return shot;
  const box = $('cropCanvas').getBoundingClientRect();
  const scale = Math.min(box.width/shot.width, box.height/shot.height);
  const ox = (box.width - shot.width*scale)/2, oy = (box.height - shot.height*scale)/2;
  const left = Math.max(0, (Math.min(cropRect.x, cropRect.x+cropRect.w)-ox)/scale);
  const top = Math.max(0, (Math.min(cropRect.y, cropRect.y+cropRect.h)-oy)/scale);
  const right = Math.min(shot.width, (Math.max(cropRect.x, cropRect.x+cropRect.w)-ox)/scale);
  const bottom = Math.min(shot.height, (Math.max(cropRect.y, cropRect.y+cropRect.h)-oy)/scale);
  if(right-left <= 20 || bottom-top <= 20) return shot;
  const out = document.createElement('canvas');
  out.width = Math.round(right-left); out.height = Math.round(bottom-top);
  out.getContext('2d').drawImage(shot, left, top, right-left, bottom-top, 0, 0, out.width, out.height);
  return out;
}
async function useShot(next){
  if(!shot) return;
  const picked = croppedShot(), folderId = targetFolder, again = next && fromCamera;
  shot = null;
  try{
    const file = new File([await canvasBlob(picked)], 'scan.jpg', {type:'image/jpeg'});
    if(again) startCamera(); else closeCamera();
    upload(file, folderId);
  }catch(error){ fail('सेव नहीं हुआ', error); }
}
$('cameraBtn').onclick = async () => {
  try{ targetFolder = await ensureFolder(); await startCamera(); }
  catch(error){ fail('शुरू नहीं हो पाया', error); }
};
$('captureBtn').onclick = () => {
  const video = $('camera');
  if(!video.videoWidth) return;
  const canvas = document.createElement('canvas');
  canvas.width = video.videoWidth; canvas.height = video.videoHeight;
  canvas.getContext('2d').drawImage(video, 0, 0);
  showPreview(canvas);
};
$('rotateBtn').onclick = () => {
  if(!shot) return;
  const out = document.createElement('canvas');
  out.width = shot.height; out.height = shot.width;
  const ctx = out.getContext('2d');
  ctx.translate(out.width, 0); ctx.rotate(Math.PI/2); ctx.drawImage(shot, 0, 0);
  showPreview(out);
};
$('useBtn').onclick = () => useShot(false);
$('useNextBtn').onclick = () => useShot(true);
$('retakeBtn').onclick = () => { if(fromCamera) startCamera(); else { closeCamera(); $('uploadFile').click(); } };
$('switchCamera').onclick = () => { facing = facing === 'environment' ? 'user' : 'environment'; startCamera(); };
$('closeCamera').onclick = closeCamera;
window.addEventListener('resize', () => { if(shot && $('cameraModal').classList.contains('open')) setupCrop(); });

$('uploadBtn').onclick = () => $('uploadFile').click();
$('uploadFile').onchange = async () => {
  const files = [...$('uploadFile').files]; $('uploadFile').value = '';
  if(!files.length) return;
  try{
    const folderId = await ensureFolder();
    if(files.length === 1 && files[0].type.startsWith('image/')){
      targetFolder = folderId; fromCamera = false;
      $('cameraTitle').textContent = 'फ़ोटो जाँचें'; $('useNextBtn').hidden = true;
      await showPreview(await toCanvas(files[0]));
      return;
    }
    for(const file of files){
      if(file.type.startsWith('image/')){
        upload(new File([await canvasBlob(await toCanvas(file))], 'scan.jpg', {type:'image/jpeg'}), folderId);
      }else upload(file, folderId);
    }
  }catch(error){ fail('फ़ाइल नहीं खुली', error); }
};

/* ---------- pages ---------- */
function badge(page){
  if(queued.has(page.id)) return ['⏳ पढ़ रहा है', 'badge'];
  if(failed.has(page.id)) return ['⚠️ OCR फ़ेल', 'badge bad'];
  if(!page.has_pdf) return ['बाकी', 'badge'];
  return page.ocr_text ? ['✅ OCR', 'badge ok'] : ['टेक्स्ट नहीं मिला', 'badge'];
}
function renderPages(){
  const host = $('pages'), folder = current(); host.replaceChildren();
  $('pagesTitle').textContent = folder ? `पेज (${folder.pages.length})` : 'पेज';
  const query = $('search').value.trim().toLocaleLowerCase();
  const pages = folder ? folder.pages : [];
  pages.forEach((page, index) => {
    if(query && !(page.ocr_text || '').toLocaleLowerCase().includes(query)) return;
    const card = document.createElement('div'); card.className = 'page';
    const image = document.createElement('img'); image.loading = 'lazy'; image.alt = 'पेज ' + (index+1);
    image.src = imageUrl(folder.id, page.id); image.onclick = () => openViewer(index);
    const title = document.createElement('strong'), name = document.createElement('span'), state = document.createElement('span');
    name.textContent = 'पेज ' + (index+1); [state.textContent, state.className] = badge(page); title.append(name, state);
    const preview = document.createElement('small'); preview.textContent = page.ocr_text || '—';
    const actions = document.createElement('div'); actions.className = 'row';
    const up = button('↑', 'secondary', () => movePage(index, -1)); up.disabled = index === 0; up.title = 'ऊपर';
    const down = button('↓', 'secondary', () => movePage(index, 1)); down.disabled = index === pages.length-1; down.title = 'नीचे';
    const text = button('टेक्स्ट', 'secondary', () => openViewer(index));
    const remove = button('✕', 'danger', () => deletePage(page.id)); remove.title = 'हटाएँ';
    actions.append(up, down, text, remove);
    card.append(image, title, preview, actions); host.append(card);
  });
  if(!host.children.length){
    const empty = document.createElement('div'); empty.className = 'empty';
    empty.textContent = query ? 'कुछ नहीं मिला।' : 'अभी कोई पेज नहीं। ऊपर से स्कैन करें।';
    host.append(empty);
  }
}
$('search').oninput = renderPages;
async function movePage(index, delta){
  const folder = current(); if(!folder) return;
  const ids = folder.pages.map(page => page.id), target = index + delta;
  [ids[index], ids[target]] = [ids[target], ids[index]];
  try{ status('क्रम बदल रहा है…'); putFolder((await api(`/api/folders/${folder.id}/pages/order`, jsonOptions('PATCH', {page_ids:ids}))).folder); status('क्रम बदल गया।'); }
  catch(error){ fail('क्रम नहीं बदला', error); }
}
async function deletePage(pageId){
  const folder = current(); if(!folder || !confirm('यह पेज हमेशा के लिए हटाएँ?')) return;
  try{ status('हटा रहे हैं…'); putFolder((await api(`/api/folders/${folder.id}/pages/${pageId}`, {method:'DELETE'})).folder); status('पेज हट गया।'); }
  catch(error){ fail('पेज नहीं हटा', error); }
}

/* ---------- viewer and text ---------- */
function openViewer(index){ viewerIndex = index; renderViewer(); $('viewerModal').classList.add('open'); }
function viewerPage(){ const folder = current(); return folder && folder.pages[viewerIndex]; }
function renderViewer(){
  const folder = current(), page = viewerPage(); if(!page) return;
  $('viewerImage').src = imageUrl(folder.id, page.id);
  $('viewerTitle').textContent = `पेज ${viewerIndex+1} / ${folder.pages.length} · ${badge(page)[0]}`;
  $('viewerText').value = page.ocr_text || '';
  $('viewerPrev').disabled = viewerIndex === 0; $('viewerNext').disabled = viewerIndex === folder.pages.length-1;
}
$('closeViewer').onclick = () => $('viewerModal').classList.remove('open');
$('viewerPrev').onclick = () => { viewerIndex--; renderViewer(); };
$('viewerNext').onclick = () => { viewerIndex++; renderViewer(); };
$('saveTextBtn').onclick = async () => {
  const page = viewerPage(); if(!page) return;
  try{ status('सेव हो रहा है…'); putFolder((await api(`/api/folders/${currentId}/pages/${page.id}`, jsonOptions('PATCH', {ocr_text:$('viewerText').value}))).folder); status('टेक्स्ट सेव हो गया।'); }
  catch(error){ fail('सेव नहीं हुआ', error); }
};
$('reocrBtn').onclick = async () => {
  const page = viewerPage(); if(!page) return;
  const folderId = currentId;
  $('viewerModal').classList.remove('open');
  await queueOcr(folderId, page.id);
};
async function copyText(text){
  if(!text.trim()){ status('कॉपी करने के लिए टेक्स्ट नहीं है।'); return; }
  try{ await navigator.clipboard.writeText(text); status('📋 कॉपी हो गया।'); }
  catch(error){ fail('कॉपी नहीं हुआ', error); }
}
const folderText = () => { const f = current(); return f ? f.pages.map((p, i) => p.ocr_text ? `--- पेज ${i+1} ---\n${p.ocr_text}` : '').filter(Boolean).join('\n\n') : ''; };
$('copyBtn').onclick = () => copyText($('viewerText').value);
$('copyAllBtn').onclick = () => copyText(folderText());
function download(blob, name){
  const url = URL.createObjectURL(blob), link = document.createElement('a');
  link.href = url; link.download = name; document.body.append(link); link.click(); link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}
$('txtBtn').onclick = () => {
  const text = folderText();
  if(!text){ status('अभी टेक्स्ट नहीं है।'); return; }
  download(new Blob(['\ufeff' + text], {type:'text/plain;charset=utf-8'}), current().name + '.txt');
};

/* ---------- PDF ---------- */
$('exportBtn').onclick = async () => {
  const folder = current();
  if(!folder || !folder.pages.length){ alert('पहले कोई पेज स्कैन करें।'); return; }
  const name = prompt('PDF का नाम:', folder.name); if(name === null) return;
  $('exportBtn').disabled = true;
  try{
    await uploadChain;
    await queuePending();  // finish OCR first so the PDF is searchable
    const left = folders.find(f => f.id === folder.id).pages.filter(p => !p.has_pdf).length;
    if(left && !confirm(`${left} पेज का OCR नहीं हुआ है। फिर भी PDF बनाएँ?`)){ status('PDF रद्द।'); return; }
    status('PDF बन रहा है…');
    const {job_id} = await api(`/api/folders/${folder.id}/export`, jsonOptions('POST', {name}));
    await waitForJob(job_id);
    const response = await fetch(`/api/jobs/${job_id}/download`);
    if(!response.ok) throw new Error((await response.json().catch(() => ({}))).error || 'PDF download failed');
    download(await response.blob(), (name.trim() || 'scanned_document') + '.pdf');
    status('✅ PDF डाउनलोड हो गया।');
  }catch(error){ fail('PDF नहीं बना', error); }
  finally{ $('exportBtn').disabled = false; }
};

$('lang').value = recall('scandesk-lang') || 'hin+eng';
if(!$('lang').value) $('lang').value = 'hin+eng';
$('lang').onchange = () => remember('scandesk-lang', $('lang').value);
window.addEventListener('beforeunload', event => { if(queued.size) event.preventDefault(); });
// Load the OCR engine in the background so the first page is read sooner.
ocrChain = ocrChain.then(() => getWorker()).then(() => status('तैयार'), error => status(error.message));
loadFolders();
</script>
<script>
/* ---------- tabs ---------- */
function showTab(name){
  ['Scan','Tools','Help'].forEach(t => $('tab'+t).hidden = t !== name);
  document.querySelectorAll('nav button').forEach(b => b.classList.toggle('active', b.dataset.tab === name));
}
document.querySelectorAll('nav button').forEach(b => b.onclick = () => showTab(b.dataset.tab));

/* ---------- PDF tools ---------- */
const tool = {files:{}, pages:[], view:0, busy:false};
const PER_PAGE = 24, CHUNK = 4 * 1024 * 1024;
let thumbChain = Promise.resolve(), osdWorker = null;
const thumbs = new Map();

async function busy(work){
  if(tool.busy){ status('पिछला काम पूरा होने दें।'); return; }
  tool.busy = true;
  try{ await work(); }catch(error){ fail('काम नहीं हुआ', error); }
  finally{ tool.busy = false; }
}
async function uploadBig(file){
  const {fid} = await api('/api/tools/upload', jsonOptions('POST', {size:file.size}));
  for(let offset = 0; offset < file.size; offset += CHUNK){
    for(let attempt = 1; ; attempt++){
      try{ await api(`/api/tools/upload/${fid}?offset=${offset}`, {method:'POST', body:file.slice(offset, offset+CHUNK)}); break; }
      catch(error){ if(attempt >= 4) throw error; await new Promise(r => setTimeout(r, 1500*attempt)); }
    }
    status(`अपलोड: ${file.name}`, (offset + CHUNK) * 100 / file.size);
  }
  return fid;
}
async function addPdf(file){
  const fid = await uploadBig(file);
  let password = '', info;
  while(true){
    try{ info = await api(`/api/tools/${fid}/info`, jsonOptions('POST', {password})); break; }
    catch(error){
      if(!/password/i.test(error.message)) throw error;
      password = prompt(`“${file.name}” locked है। इसका password:`) || '';
      if(!password) return [];
    }
  }
  tool.files[fid] = password;
  const added = Array.from({length:info.pages}, (_, i) => ({f:fid, i, r:0, sel:false}));
  tool.pages.push(...added);
  if(!$('tName').value) $('tName').value = file.name.replace(/\.pdf$/i, '');
  return added;
}
$('toolPick').onclick = () => $('toolFile').click();
$('toolFile').onchange = () => {
  const files = [...$('toolFile').files]; $('toolFile').value = '';
  busy(async () => {
    let added = [];
    for(const file of files) added = added.concat(await addPdf(file));
    if(!added.length) return;
    renderTool();
    await findBlank();
    // Straighten automatically for normal sized files; the button handles the rest.
    if(added.length <= 60) await straighten(added);
    else status('बड़ी फ़ाइल है: सीधा करने के लिए “सब सीधा करें” दबाएँ।');
  });
};

async function thumbBlob(page, width){
  const response = await fetch(`/api/tools/${page.f}/thumb/${page.i}`, jsonOptions('POST', {width, password:tool.files[page.f]}));
  if(!response.ok) throw new Error((await response.json().catch(() => ({}))).error || 'Preview नहीं बना');
  return response.blob();
}
function renderTool(){
  const some = tool.pages.length > 0;
  $('toolWork').hidden = $('toolSave').hidden = !some;
  const last = Math.max(0, Math.ceil(tool.pages.length / PER_PAGE) - 1);
  tool.view = Math.min(tool.view, last);
  const chosen = tool.pages.filter(p => p.sel).length;
  $('tInfo').textContent = `${tool.pages.length} पेज · ${chosen} चुने हुए। पेज पर टैप करके चुनें।`;
  $('tPager').textContent = `${tool.view+1} / ${last+1}`;
  $('tPrev').disabled = tool.view === 0; $('tNext').disabled = tool.view === last;
  const grid = $('tGrid'); grid.replaceChildren();
  tool.pages.slice(tool.view*PER_PAGE, (tool.view+1)*PER_PAGE).forEach((page, n) => {
    const card = document.createElement('div'); card.className = 'tcard' + (page.sel ? ' sel' : '');
    const image = document.createElement('img'); image.style.transform = `rotate(${page.r}deg)`;
    const label = document.createElement('small');
    label.textContent = `${tool.view*PER_PAGE+n+1}${page.blank ? ' · ब्लैंक' : ''}${page.r ? ' · ' + page.r + '°' : ''}`;
    card.onclick = () => { page.sel = !page.sel; renderTool(); };
    card.append(image, label); grid.append(card);
    const key = page.f + ':' + page.i;
    if(thumbs.has(key)) image.src = thumbs.get(key);
    else thumbChain = thumbChain.then(async () => {
      if(!image.isConnected) return;
      if(!thumbs.has(key)) thumbs.set(key, URL.createObjectURL(await thumbBlob(page, 260)));
      image.src = thumbs.get(key);
    }).catch(() => { label.textContent += ' · preview नहीं'; });
  });
}
async function findBlank(){
  for(const fid of Object.keys(tool.files)){
    const {job_id} = await api(`/api/tools/${fid}/blank`, jsonOptions('POST', {password:tool.files[fid]}));
    const job = await waitForJob(job_id);
    const blank = new Set(job.data.blank);
    tool.pages.filter(p => p.f === fid).forEach(p => { p.blank = blank.has(p.i); });
  }
  renderTool();
  const count = tool.pages.filter(p => p.blank).length;
  status(count ? `${count} ब्लैंक पेज मिले। “ब्लैंक चुनें” → “हटाएँ”।` : 'कोई ब्लैंक पेज नहीं मिला।');
}

/* Orientation is detected on this device. Each guess is verified by detecting again. */
async function detectTurn(blob){
  if(!osdWorker){
    status('पेज की दिशा पहचानने वाला हिस्सा डाउनलोड हो रहा है…');
    osdWorker = await withTimeout(Tesseract.createWorker('osd', 0, {legacyCore:true, legacyLang:true}), 180000, 'डाउनलोड नहीं हुआ।');
  }
  const read = async image => {
    try{ return (await withTimeout(osdWorker.detect(image), 60000, 'timeout')).data; }
    catch(_){ return {}; }
  };
  const first = await read(blob);
  const angle = first.orientation_degrees;
  if(!angle || !(first.orientation_confidence > 1.5)) return 0;
  const source = await loadImage(blob);
  for(const turn of [angle, 360 - angle]){
    const canvas = document.createElement('canvas'), side = turn % 180 !== 0;
    canvas.width = side ? source.height : source.width; canvas.height = side ? source.width : source.height;
    const ctx = canvas.getContext('2d');
    ctx.translate(canvas.width/2, canvas.height/2); ctx.rotate(turn * Math.PI/180);
    ctx.drawImage(source, -source.width/2, -source.height/2);
    if((await read(await canvasBlob(canvas))).orientation_degrees === 0) return turn % 360;
  }
  return 0;
}
async function straighten(pages){
  let turned = 0;
  for(let n = 0; n < pages.length; n++){
    const page = pages[n];
    if(page.blank) continue;
    status(`पेज सीधे कर रहे हैं… ${n+1} / ${pages.length}`, n * 100 / pages.length);
    const turn = await detectTurn(await thumbBlob(page, 1400));
    // Thumbnail shows the original page, so this replaces any earlier rotation.
    if(turn){ page.r = turn; turned++; renderTool(); }
  }
  status(`✅ ${turned} पेज घुमाए। जो गलत रहे उन्हें चुनकर ⟲ ⟳ से ठीक करें।`);
}
function onSelected(change){
  if(!tool.pages.some(p => p.sel)){ status('पहले पेज पर टैप करके चुनें।'); return; }
  change(); renderTool();
}
$('tAll').onclick = () => { const all = tool.pages.every(p => p.sel); tool.pages.forEach(p => p.sel = !all); renderTool(); };
$('tBlank').onclick = () => { tool.pages.forEach(p => p.sel = !!p.blank); renderTool(); };
$('tAuto').onclick = () => busy(() => straighten(tool.pages.some(p => p.sel) ? tool.pages.filter(p => p.sel) : tool.pages));
$('tLeft').onclick = () => onSelected(() => tool.pages.filter(p => p.sel).forEach(p => p.r = (p.r+270)%360));
$('tRight').onclick = () => onSelected(() => tool.pages.filter(p => p.sel).forEach(p => p.r = (p.r+90)%360));
function shift(delta){
  const list = tool.pages, order = [...list.keys()];
  if(delta > 0) order.reverse();
  order.forEach(i => { const j = i + delta; if(list[i].sel && list[j] && !list[j].sel) [list[i], list[j]] = [list[j], list[i]]; });
}
$('tUp').onclick = () => onSelected(() => shift(-1));
$('tDown').onclick = () => onSelected(() => shift(1));
$('tDelete').onclick = () => onSelected(() => { tool.pages = tool.pages.filter(p => !p.sel); });
$('tOnly').onclick = () => onSelected(() => { tool.pages = tool.pages.filter(p => p.sel); });
$('tClear').onclick = () => { tool.files = {}; tool.pages = []; tool.view = 0; thumbs.clear(); $('tName').value = ''; $('tPassword').value = ''; renderTool(); };
$('tPrev').onclick = () => { tool.view--; renderTool(); };
$('tNext').onclick = () => { tool.view++; renderTool(); };

$('tSave').onclick = () => busy(async () => {
  const used = new Set(tool.pages.map(p => p.f));
  const files = Object.fromEntries(Object.entries(tool.files).filter(([fid]) => used.has(fid)));
  const {job_id} = await api('/api/tools/build', jsonOptions('POST', {files, pages:tool.pages.map(({f,i,r}) => ({f,i,r})),
    compress:$('tCompress').value, new_password:$('tPassword').value, name:$('tName').value}));
  const job = await waitForJob(job_id);
  status('✅ ' + job.message);
  // A direct link streams big files to disk instead of holding them in memory.
  const link = document.createElement('a'); link.href = `/api/jobs/${job_id}/download`; link.download = '';
  document.body.append(link); link.click(); link.remove();
});
$('tWord').onclick = () => busy(async () => {
  const ids = [...new Set(tool.pages.map(p => p.f))];
  status('Word बन रहा है…');
  for(const fid of ids){
    const response = await fetch(`/api/tools/${fid}/word`, jsonOptions('POST', {password:tool.files[fid], name:$('tName').value}));
    if(!response.ok) throw new Error((await response.json().catch(() => ({}))).error || 'Word नहीं बना');
    download(await response.blob(), ($('tName').value.trim() || 'document') + '.docx');
  }
  status('✅ Word डाउनलोड हो गया (पूरी अपलोड की गई PDF का टेक्स्ट)।');
});
$('wordPick').onclick = () => $('wordFile').click();
$('wordFile').onchange = () => {
  const file = $('wordFile').files[0]; $('wordFile').value = '';
  if(!file) return;
  busy(async () => {
    const form = new FormData(); form.append('file', file);
    status('Word पढ़ रहे हैं…');
    const {html} = await api('/api/tools/word-to-html', {method:'POST', body:form});
    let area = $('printArea');
    if(!area){ area = document.createElement('div'); area.id = 'printArea'; document.body.append(area); }
    area.innerHTML = html;  // text is escaped by the server
    const title = document.title; document.title = file.name.replace(/\.docx$/i, '');
    window.addEventListener('afterprint', () => { document.title = title; }, {once:true});
    status('Print स्क्रीन में “Save as PDF” चुनें।');
    window.print();
  });
};
</script>
</body></html>
"""


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.logger.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
    app.logger.info("ScanDesk starting; GitHub repo configured=%s", bool(GITHUB_REPO))
    app.logger.info("OCR engine: Tesseract.js in the browser (hin + eng)")
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
