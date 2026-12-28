import os
import io
import re
import json
import uuid
import base64
import threading
from datetime import datetime, timezone

import cv2
import fitz
import numpy as np
import requests
from PIL import Image, ImageOps
from flask import Flask, request, jsonify, send_file, render_template_string

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024

# Persistent storage is the configured GitHub repository. No database/API service is used.
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "").strip()
GITHUB_REPO = os.getenv("GITHUB_REPO", "").strip()  # owner/repository
GITHUB_BRANCH = os.getenv("GITHUB_BRANCH", "main").strip() or "main"
GITHUB_API = "https://api.github.com"
_http = requests.Session()
_http.headers.update({
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
    "Authorization": f"Bearer {GITHUB_TOKEN}"
})
_repo_lock = threading.RLock()

_ocr_engine = None
_ocr_lock = threading.Lock()


def check_config():
    if not GITHUB_TOKEN or not GITHUB_REPO or "/" not in GITHUB_REPO:
        raise RuntimeError("GitHub storage is not configured. Set GITHUB_TOKEN and GITHUB_REPO=owner/repository.")


def gh_request(method, path, **kwargs):
    check_config()
    url = f"{GITHUB_API}/repos/{GITHUB_REPO}/{path.lstrip('/')}"
    response = _http.request(method, url, timeout=45, **kwargs)
    if response.status_code >= 400:
        try:
            message = response.json().get("message", response.text)
        except Exception:
            message = response.text
        raise RuntimeError(f"GitHub storage error ({response.status_code}): {message}")
    if response.status_code == 204:
        return {}
    return response.json()


def gh_get_file(path):
    try:
        data = gh_request("GET", f"contents/{path}", params={"ref": GITHUB_BRANCH})
        raw = base64.b64decode(data["content"])
        return raw, data.get("sha")
    except RuntimeError as exc:
        if "404" in str(exc):
            return None, None
        raise


def gh_put_file(path, content, message):
    # GitHub Contents API creates or updates one file per commit.
    with _repo_lock:
        _, sha = gh_get_file(path)
        payload = {
            "message": message,
            "content": base64.b64encode(content).decode("ascii"),
            "branch": GITHUB_BRANCH
        }
        if sha:
            payload["sha"] = sha
        return gh_request("PUT", f"contents/{path}", json=payload)


def gh_delete_file(path, message):
    with _repo_lock:
        _, sha = gh_get_file(path)
        if not sha:
            return
        gh_request("DELETE", f"contents/{path}", json={
            "message": message, "sha": sha, "branch": GITHUB_BRANCH
        })


def folder_path(folder_id):
    if not re.fullmatch(r"[a-f0-9]{32}", folder_id or ""):
        raise ValueError("Invalid folder ID.")
    return f"scanner/{folder_id}"


def read_meta(folder_id):
    raw, _ = gh_get_file(f"{folder_path(folder_id)}/meta.json")
    if raw is None:
        raise ValueError("Folder not found.")
    return json.loads(raw.decode("utf-8"))


def save_meta(meta):
    raw = json.dumps(meta, ensure_ascii=False, indent=2).encode("utf-8")
    gh_put_file(f"{folder_path(meta['id'])}/meta.json", raw, f"Update scan folder: {meta['name']}")


def list_folders():
    # One recursive tree request lists every folder metadata file.
    tree = gh_request("GET", f"git/trees/{GITHUB_BRANCH}", params={"recursive": "1"})
    folders = []
    for item in tree.get("tree", []):
        path = item.get("path", "")
        if path.startswith("scanner/") and path.endswith("/meta.json"):
            try:
                raw, _ = gh_get_file(path)
                if raw:
                    folders.append(json.loads(raw.decode("utf-8")))
            except Exception:
                continue
    folders.sort(key=lambda x: x.get("updated_at", ""), reverse=True)
    return folders


def get_ocr_engine():
    global _ocr_engine
    with _ocr_lock:
        if _ocr_engine is None:
            # RapidOCR runs locally using ONNX Runtime; no OCR API or API key.
            from rapidocr_onnxruntime import RapidOCR
            _ocr_engine = RapidOCR()
    return _ocr_engine


def enhance_document(image):
    """Auto-orient, detect the largest page contour and apply perspective correction."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    rgb = np.array(image)
    h, w = rgb.shape[:2]
    if max(h, w) > 2400:
        scale = 2400 / max(h, w)
        rgb = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        h, w = rgb.shape[:2]

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 45, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    page = None
    for contour in contours[:20]:
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(approx) == 4 and cv2.contourArea(approx) > (w * h * 0.12):
            page = approx.reshape(4, 2).astype("float32")
            break

    if page is not None:
        points = np.zeros((4, 2), dtype="float32")
        sums = page.sum(axis=1)
        diffs = np.diff(page, axis=1).reshape(-1)
        points[0] = page[np.argmin(sums)]
        points[2] = page[np.argmax(sums)]
        points[1] = page[np.argmin(diffs)]
        points[3] = page[np.argmax(diffs)]
        tl, tr, br, bl = points
        width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
        height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
        if width > 100 and height > 100:
            target = np.array([[0, 0], [width - 1, 0],
                               [width - 1, height - 1], [0, height - 1]], dtype="float32")
            matrix = cv2.getPerspectiveTransform(points, target)
            rgb = cv2.warpPerspective(rgb, matrix, (width, height),
                                      borderMode=cv2.BORDER_REPLICATE)

    # Light document enhancement while preserving colour and avoiding aggressive thresholding.
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8)).apply(l)
    rgb = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)
    return Image.fromarray(rgb)


def run_ocr(image):
    engine = get_ocr_engine()
    result, _ = engine(np.array(image.convert("RGB")))
    items = []
    for row in (result or []):
        try:
            box, text_value, score = row
            if str(text_value).strip():
                points = [[float(p[0]), float(p[1])] for p in box]
                items.append({"box": points, "text": str(text_value), "score": float(score)})
        except Exception:
            continue
    return items


def page_to_pdf(image_bytes, ocr_items):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    width, height = image.size
    doc = fitz.open()
    page = doc.new_page(width=width, height=height)
    page.insert_image(fitz.Rect(0, 0, width, height), stream=image_bytes, keep_proportion=False)
    # Invisible text layer makes printed OCR results searchable/selectable.
    for item in ocr_items:
        pts = item["box"]
        x0 = max(0, min(p[0] for p in pts))
        y0 = max(0, min(p[1] for p in pts))
        x1 = min(width, max(p[0] for p in pts))
        y1 = min(height, max(p[1] for p in pts))
        if x1 <= x0 or y1 <= y0:
            continue
        text_value = item["text"]
        fontsize = max(5, min(22, (y1 - y0) * 0.78))
        try:
            page.insert_text((x0, min(height - 1, y1 - 1)), text_value,
                             fontsize=fontsize, fontname="helv",
                             render_mode=3, overlay=True)
        except Exception:
            pass
    output = doc.tobytes(deflate=True, garbage=4)
    doc.close()
    return output


def load_page(folder_id, page_id):
    meta = read_meta(folder_id)
    page = next((p for p in meta["pages"] if p["id"] == page_id), None)
    if not page:
        raise ValueError("Page not found.")
    raw, _ = gh_get_file(f"{folder_path(folder_id)}/pages/{page_id}.jpg")
    if raw is None:
        raise ValueError("Page image is missing from GitHub.")
    return meta, page, raw


@app.get("/")
def home():
    return render_template_string(PAGE)


@app.get("/api/health")
def health():
    return jsonify({"ok": True, "storage": "GitHub repository", "ocr": "RapidOCR local"})


@app.get("/api/folders")
def api_folders():
    try:
        return jsonify({"folders": list_folders()})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.post("/api/folders")
def create_folder():
    try:
        name = (request.json or {}).get("name", "").strip()
        if not name or len(name) > 100:
            return jsonify({"error": "Folder name must be 1–100 characters."}), 400
        folder_id = uuid.uuid4().hex
        now = datetime.now(timezone.utc).isoformat()
        meta = {"id": folder_id, "name": name, "created_at": now,
                "updated_at": now, "pages": []}
        save_meta(meta)
        return jsonify({"folder": meta})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.patch("/api/folders/<folder_id>")
def rename_folder(folder_id):
    try:
        meta = read_meta(folder_id)
        name = (request.json or {}).get("name", "").strip()
        if not name or len(name) > 100:
            return jsonify({"error": "Invalid folder name."}), 400
        meta["name"] = name
        meta["updated_at"] = datetime.now(timezone.utc).isoformat()
        save_meta(meta)
        return jsonify({"folder": meta})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.post("/api/folders/<folder_id>/pages")
def add_page(folder_id):
    try:
        meta = read_meta(folder_id)
        upload = request.files.get("image")
        if not upload:
            return jsonify({"error": "Choose or capture an image first."}), 400
        raw_input = upload.read()
        if not raw_input:
            return jsonify({"error": "Empty image."}), 400
        source = Image.open(io.BytesIO(raw_input))
        processed = enhance_document(source)
        buffer = io.BytesIO()
        processed.save(buffer, format="JPEG", quality=91, optimize=True)
        image_bytes = buffer.getvalue()

        ocr_items = run_ocr(processed)
        page_id = uuid.uuid4().hex
        image_path = f"{folder_path(folder_id)}/pages/{page_id}.jpg"
        gh_put_file(image_path, image_bytes, f"Add scanned page to {meta['name']}")
        page = {"id": page_id, "order": len(meta["pages"]), "ocr": ocr_items,
                "ocr_text": "\n".join(x["text"] for x in ocr_items),
                "created_at": datetime.now(timezone.utc).isoformat()}
        meta["pages"].append(page)
        meta["updated_at"] = datetime.now(timezone.utc).isoformat()
        save_meta(meta)
        return jsonify({"page": page, "count": len(meta["pages"])})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.get("/api/folders/<folder_id>/pages/<page_id>/image")
def page_image(folder_id, page_id):
    try:
        _, _, raw = load_page(folder_id, page_id)
        return send_file(io.BytesIO(raw), mimetype="image/jpeg")
    except Exception as exc:
        return jsonify({"error": str(exc)}), 404


@app.patch("/api/folders/<folder_id>/pages/order")
def reorder_pages(folder_id):
    try:
        meta = read_meta(folder_id)
        ids = (request.json or {}).get("page_ids", [])
        existing = {p["id"]: p for p in meta["pages"]}
        if len(ids) != len(existing) or set(ids) != set(existing):
            return jsonify({"error": "Page order does not match folder pages."}), 400
        meta["pages"] = [existing[pid] for pid in ids]
        for index, page in enumerate(meta["pages"]):
            page["order"] = index
        meta["updated_at"] = datetime.now(timezone.utc).isoformat()
        save_meta(meta)
        return jsonify({"folder": meta})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.delete("/api/folders/<folder_id>/pages/<page_id>")
def delete_page(folder_id, page_id):
    try:
        meta = read_meta(folder_id)
        if not any(p["id"] == page_id for p in meta["pages"]):
            return jsonify({"error": "Page not found."}), 404
        gh_delete_file(f"{folder_path(folder_id)}/pages/{page_id}.jpg",
                       f"Delete scanned page from {meta['name']}")
        meta["pages"] = [p for p in meta["pages"] if p["id"] != page_id]
        for index, page in enumerate(meta["pages"]):
            page["order"] = index
        meta["updated_at"] = datetime.now(timezone.utc).isoformat()
        save_meta(meta)
        return jsonify({"folder": meta})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.patch("/api/folders/<folder_id>/pages/<page_id>")
def edit_ocr(folder_id, page_id):
    try:
        meta = read_meta(folder_id)
        page = next((p for p in meta["pages"] if p["id"] == page_id), None)
        if not page:
            return jsonify({"error": "Page not found."}), 404
        page["ocr_text"] = (request.json or {}).get("ocr_text", "")
        # Keep a text override for the searchable PDF; OCR boxes remain available for reference.
        page["text_override"] = True
        meta["updated_at"] = datetime.now(timezone.utc).isoformat()
        save_meta(meta)
        return jsonify({"ok": True})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.get("/api/folders/<folder_id>/export")
def export_pdf(folder_id):
    try:
        meta = read_meta(folder_id)
        if not meta["pages"]:
            return jsonify({"error": "This folder has no pages yet."}), 400
        doc = fitz.open()
        for p in meta["pages"]:
            raw, _ = gh_get_file(f"{folder_path(folder_id)}/pages/{p['id']}.jpg")
            if raw is None:
                continue
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            w, h = img.size
            page = doc.new_page(width=w, height=h)
            page.insert_image(fitz.Rect(0, 0, w, h), stream=raw)
            if p.get("text_override"):
                text_value = p.get("ocr_text", "")
                # Add edited text as selectable text at the bottom of the page.
                if text_value.strip():
                    page.insert_textbox(fitz.Rect(18, h - 90, w - 18, h - 12),
                                        text_value[:5000], fontsize=8,
                                        fontname="helv", color=(0, 0, 0), overlay=True)
            else:
                for item in p.get("ocr", []):
                    pts = item.get("box", [])
                    if not pts:
                        continue
                    x0, y0 = min(v[0] for v in pts), min(v[1] for v in pts)
                    x1, y1 = max(v[0] for v in pts), max(v[1] for v in pts)
                    try:
                        page.insert_text((x0, min(h - 1, y1 - 1)), item["text"],
                                         fontsize=max(5, min(22, (y1-y0)*0.78)),
                                         fontname="helv", render_mode=3)
                    except Exception:
                        pass
        pdf_bytes = doc.tobytes(deflate=True, garbage=4)
        doc.close()
        filename = re.sub(r"[^A-Za-z0-9._-]+", "_", meta["name"]).strip("_") or "scanned_document"
        return send_file(io.BytesIO(pdf_bytes), mimetype="application/pdf",
                         as_attachment=True, download_name=f"{filename}.pdf")
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


PAGE = r"""
<!doctype html><html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>ScanDesk — Document Scanner</title>
<style>
:root{font-family:Inter,system-ui,Arial;color:#172033;background:#f3f5f9}
*{box-sizing:border-box}body{margin:0}header{background:#172033;color:white;padding:17px 18px}
header h1{font-size:20px;margin:0}header p{font-size:12px;color:#c9d1df;margin:4px 0 0}
main{max-width:900px;margin:auto;padding:14px}.panel{background:white;border-radius:16px;padding:15px;margin:12px 0;box-shadow:0 3px 15px #1720330c}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}button,.btn{border:0;border-radius:10px;padding:11px 14px;background:#2457d6;color:white;font-weight:650;font-size:14px;cursor:pointer}
button.secondary{background:#e9eefb;color:#24458e}button.danger{background:#ffe9e9;color:#a52828}button:disabled{opacity:.5}
input,select,textarea{font:inherit;border:1px solid #d8deea;border-radius:10px;padding:11px;min-width:0}input{flex:1}
h2{font-size:16px;margin:0 0 12px}.muted{color:#69758a;font-size:12px}.folder{padding:11px;border:1px solid #e5e9f1;border-radius:12px;margin:8px 0;display:flex;justify-content:space-between;gap:8px;align-items:center}
.folder.active{border-color:#4778ef;background:#f5f8ff}.folder strong{display:block}.folder small{color:#69758a}
#camera{width:100%;max-height:55vh;object-fit:contain;background:#111;border-radius:12px;display:none}
#preview{width:100%;max-height:45vh;object-fit:contain;border-radius:10px}
.page{display:flex;gap:10px;align-items:center;padding:8px;border:1px solid #e8ebf1;border-radius:10px;margin:7px 0}
.page img{width:54px;height:68px;object-fit:cover;border-radius:5px;background:#eee}.page .info{flex:1;min-width:0}.page .info strong{font-size:13px}.page .info small{display:block;color:#69758a;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
#status{font-size:13px;margin:8px 0;color:#2457d6;min-height:18px}.hidden{display:none!important}
@media(min-width:700px){.columns{display:grid;grid-template-columns:1fr 1fr;gap:12px}}
</style></head><body>
<header><h1>ScanDesk</h1><p>Camera scanner · OCR · organised folders · searchable PDF</p></header>
<main>
<div class="columns">
<section class="panel"><h2>1. Your folders</h2>
<div class="row"><input id="newFolder" placeholder="New folder name"><button onclick="createFolder()">＋ Create</button></div>
<div id="folders" class="muted" style="margin-top:10px">Loading folders…</div></section>
<section class="panel"><h2>2. Scan pages</h2>
<div id="selected" class="muted">Choose a folder first.</div>
<div class="row" style="margin:12px 0"><button onclick="startCamera('environment')">📷 Back camera</button><button class="secondary" onclick="startCamera('user')">🤳 Front camera</button></div>
<video id="camera" autoplay playsinline></video>
<div class="row" style="margin:8px 0"><button id="capture" onclick="capture()" disabled>Capture & OCR</button><button class="secondary" onclick="stopCamera()">Stop camera</button></div>
<div class="muted">Or choose an existing photo / image file:</div>
<input type="file" id="file" accept="image/*" capture="environment" style="width:100%;margin-top:8px">
<div class="row" style="margin-top:8px"><button class="secondary" onclick="uploadFile()">Scan selected image</button></div>
<div id="status"></div></section></div>
<section class="panel"><div class="row" style="justify-content:space-between"><h2 style="margin:0">3. Folder pages</h2><button onclick="exportPdf()">Export searchable PDF ↓</button></div>
<div class="muted" style="margin:8px 0">Use ↑ / ↓ to arrange pages before export. New scans are added to the selected folder.</div>
<div id="pages" class="muted">Select a folder to view pages.</div>
</section>
</main>
<script>
let folders=[], current=null, stream=null;
const $=id=>document.getElementById(id);
function status(s){$('status').textContent=s}
async function api(url,opts={}){let r=await fetch(url,opts);let d=await r.json();if(!r.ok)throw Error(d.error||'Request failed');return d}
async function refresh(){try{let d=await api('/api/folders');folders=d.folders;renderFolders();if(current){let f=folders.find(x=>x.id===current);if(f)renderPages(f);else{current=null;$('pages').textContent='Select a folder.'}}}catch(e){$('folders').textContent=e.message}}
function renderFolders(){$('folders').innerHTML='';if(!folders.length){$('folders').textContent='No folders yet. Create your first folder.';return}
folders.forEach(f=>{let el=document.createElement('div');el.className='folder'+(f.id===current?' active':'');let left=document.createElement('div');left.innerHTML='<strong></strong><small></small>';left.querySelector('strong').textContent=f.name;left.querySelector('small').textContent=f.pages.length+' page(s)';let right=document.createElement('div');right.className='row';let open=document.createElement('button');open.textContent='Open';open.onclick=()=>selectFolder(f.id);let ren=document.createElement('button');ren.textContent='Rename';ren.className='secondary';ren.onclick=()=>renameFolder(f.id,f.name);right.append(open,ren);el.append(left,right);$('folders').append(el)})}
async function createFolder(){let name=$('newFolder').value.trim();if(!name)return alert('Enter a folder name.');try{let d=await api('/api/folders',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name})});$('newFolder').value='';await refresh();selectFolder(d.folder.id)}catch(e){alert(e.message)}}
async function renameFolder(id,old){let name=prompt('New folder name:',old);if(!name||!name.trim())return;try{await api('/api/folders/'+id,{method:'PATCH',headers:{'Content-Type':'application/json'},body:JSON.stringify({name:name.trim()})});await refresh()}catch(e){alert(e.message)}}
function selectFolder(id){current=id;let f=folders.find(x=>x.id===id);$('selected').textContent='Saving scans into: '+f.name;renderFolders();renderPages(f)}
function renderPages(f){$('pages').innerHTML='';if(!f.pages.length){$('pages').textContent='No pages yet. Start scanning above.';return}
f.pages.forEach((p,i)=>{let el=document.createElement('div');el.className='page';let img=document.createElement('img');img.src='/api/folders/'+f.id+'/pages/'+p.id+'/image';let info=document.createElement('div');info.className='info';let title=document.createElement('strong');title.textContent='Page '+(i+1);let small=document.createElement('small');small.textContent=(p.ocr_text||'No text detected').slice(0,110);info.append(title,small);let up=document.createElement('button');up.textContent='↑';up.className='secondary';up.disabled=i===0;up.onclick=()=>movePage(i,-1);let down=document.createElement('button');down.textContent='↓';down.className='secondary';down.disabled=i===f.pages.length-1;down.onclick=()=>movePage(i,1);let del=document.createElement('button');del.textContent='✕';del.className='danger';del.onclick=()=>removePage(p.id);el.append(img,info,up,down,del);$('pages').append(el)})}
async function movePage(i,delta){let f=folders.find(x=>x.id===current),ids=f.pages.map(p=>p.id);let j=i+delta;[ids[i],ids[j]]=[ids[j],ids[i]];try{await api('/api/folders/'+current+'/pages/order',{method:'PATCH',headers:{'Content-Type':'application/json'},body:JSON.stringify({page_ids:ids})});await refresh()}catch(e){alert(e.message)}}
async function removePage(id){if(!confirm('Delete this scanned page?'))return;try{await api('/api/folders/'+current+'/pages/'+id,{method:'DELETE'});await refresh()}catch(e){alert(e.message)}}
async function startCamera(facing){if(!current)return alert('Create or select a folder first.');try{stopCamera();stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:{ideal:facing},width:{ideal:1920},height:{ideal:1440}},audio:false});$('camera').srcObject=stream;$('camera').style.display='block';$('capture').disabled=false}catch(e){alert('Camera could not start. Allow camera permission and open this site over HTTPS. '+e.message)}}
function stopCamera(){if(stream){stream.getTracks().forEach(t=>t.stop());stream=null}$('camera').style.display='none';$('capture').disabled=true}
async function sendImage(blob,name){if(!current)return alert('Select a folder first.');status('Enhancing page and running local OCR…');let fd=new FormData();fd.append('image',blob,name||'scan.jpg');try{await api('/api/folders/'+current+'/pages',{method:'POST',body:fd});status('Page saved to GitHub and OCR completed.');$('file').value='';await refresh()}catch(e){status('Error: '+e.message)}}
function capture(){let v=$('camera'),c=document.createElement('canvas');c.width=v.videoWidth;c.height=v.videoHeight;c.getContext('2d').drawImage(v,0,0);c.toBlob(b=>sendImage(b,'camera-scan.jpg'),'image/jpeg',.94)}
function uploadFile(){let f=$('file').files[0];if(!f)return alert('Choose an image first.');sendImage(f,f.name)}
async function exportPdf(){if(!current)return alert('Select a folder first.');status('Building PDF…');try{let r=await fetch('/api/folders/'+current+'/export');if(!r.ok){let d=await r.json();throw Error(d.error)}let blob=await r.blob(),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='scanned-document.pdf';a.click();URL.revokeObjectURL(url);status('PDF exported.')}catch(e){status('Export error: '+e.message)}}
refresh();
</script></body></html>
"""

if __name__ == "__main__":
    # Render supplies PORT. Flask's built-in server is suitable for this small app;
    # set a production WSGI server only if you later choose to add one.
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")), debug=False)
