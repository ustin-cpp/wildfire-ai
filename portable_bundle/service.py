"""Browser and REST service for local wildfire inference."""
from __future__ import annotations

import json
import os
import shutil
import stat
import tarfile
import tempfile
import uuid
import zipfile
from datetime import date
from pathlib import Path
from pathlib import PurePosixPath

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from upload_pipeline import analyze_upload, verify_model
from wildfire.submission import read_manifests
from wildfire.pipeline import run


ROOT = Path(__file__).resolve().parent
JOBS_ROOT = Path(os.getenv("JOBS_DIR", "/tmp/wildfire-jobs"))
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(2 * 1024**3)))
DEFAULT_THREADS = max(1, int(os.getenv("MODEL_THREADS", "4")))

app = FastAPI(
    title="Wildfire local analytics service",
    version="0.7546",
    description="Upload a correctly prepared AF or BS satellite scene and run the local model.",
)


@app.on_event("startup")
def startup() -> None:
    JOBS_ROOT.mkdir(parents=True, exist_ok=True)
    verify_model()


@app.get("/health")
def health() -> dict[str, object]:
    try:
        verify_model()
        ready = True
        error = None
    except Exception as exc:  # health must still return a useful response
        ready = False
        error = str(exc)
    return {"status": "ok" if ready else "error", "model_ready": ready, "model_version": "0.7546",
            "bs_model_variant": os.getenv("BS_MODEL_VARIANT", "original"), "error": error}


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return INDEX_HTML


@app.post("/api/analyze")
def analyze(
    file: UploadFile | None = File(None, description="ZIP or one scene file"),
    files: list[UploadFile] | None = File(None, description="Several GeoTIFF/image files"),
    kind: str = Form("auto", description="auto, af or bs"),
    observed_date: str = Form("", description="YYYY-MM-DD, optional for an anonymous scene"),
    threads: int = Form(DEFAULT_THREADS),
) -> JSONResponse:
    if kind not in {"auto", "af", "bs"}:
        raise HTTPException(status_code=400, detail="kind must be auto, af or bs")
    if threads < 1 or threads > 64:
        raise HTTPException(status_code=400, detail="threads must be between 1 and 64")
    if observed_date:
        try:
            date.fromisoformat(observed_date)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="observed_date must be YYYY-MM-DD") from exc
    uploads = ([file] if file is not None else []) + (files or [])
    if not uploads:
        raise HTTPException(status_code=400, detail="Upload a ZIP or one or more GeoTIFF/image files")

    job_id = uuid.uuid4().hex
    job = JOBS_ROOT / job_id
    incoming = job / "incoming"
    dataset = job / "dataset"
    output = job / "output"
    incoming.mkdir(parents=True, exist_ok=False)
    try:
        archive = _uploads_to_archive(uploads, incoming / "upload.zip")
        result = analyze_upload(archive, dataset, output, kind, observed_date or None, threads)
    except HTTPException:
        shutil.rmtree(job, ignore_errors=True)
        raise
    except (ValueError, OSError, RuntimeError) as exc:
        shutil.rmtree(job, ignore_errors=True)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        for upload in uploads:
            upload.file.close()

    result["job_id"] = job_id
    (job / "public-result.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return JSONResponse(result)


def _uploads_to_archive(uploads: list[UploadFile], destination: Path) -> Path:
    """Persist one ZIP or package uploaded raster/metadata files into a safe ZIP."""
    upload_name = (uploads[0].filename or "").lower() if len(uploads) == 1 else ""
    if len(uploads) == 1 and upload_name.endswith(".zip"):
        size = 0
        with destination.open("wb") as stream:
            while chunk := uploads[0].file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Uploaded ZIP is too large")
                stream.write(chunk)
        return destination
    if len(uploads) == 1 and (upload_name.endswith(".tar") or upload_name.endswith(".tar.gz") or upload_name.endswith(".tgz")):
        temporary_tar = destination.with_suffix(".tar")
        size = 0
        with temporary_tar.open("wb") as stream:
            while chunk := uploads[0].file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Uploaded archive is too large")
                stream.write(chunk)
        try:
            with tarfile.open(temporary_tar, "r:*") as source, zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
                unpacked = 0
                for member in source.getmembers():
                    normalized = member.name.replace("\\", "/")
                    path = PurePosixPath(normalized)
                    if path.is_absolute() or ".." in path.parts or ":" in normalized:
                        raise HTTPException(status_code=400, detail="Archive contains an unsafe path")
                    if member.isdir():
                        continue
                    if not member.isfile() or member.issym() or member.islnk():
                        raise HTTPException(status_code=400, detail="Archive must contain regular files only")
                    stream = source.extractfile(member)
                    if stream is None:
                        raise HTTPException(status_code=400, detail="Could not read archive member")
                    payload = stream.read()
                    unpacked += len(payload)
                    if unpacked > MAX_UPLOAD_BYTES:
                        raise HTTPException(status_code=413, detail="Unpacked archive is too large")
                    archive.writestr(str(path), payload)
        except tarfile.ReadError as exc:
            raise HTTPException(status_code=400, detail="Invalid TAR archive") from exc
        finally:
            temporary_tar.unlink(missing_ok=True)
        return destination
    allowed = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".csv", ".json"}
    total = 0
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        for upload in uploads:
            filename = upload.filename or ""
            if filename.lower().endswith((".zip", ".tar", ".tar.gz", ".tgz")):
                raise HTTPException(status_code=400, detail="Archive must be uploaded alone")
            normalized = filename.replace("\\", "/")
            path = PurePosixPath(normalized)
            if path.is_absolute() or ".." in path.parts or path.suffix.lower() not in allowed:
                raise HTTPException(status_code=400, detail="Files must be raster images or CSV/JSON with safe relative paths")
            payload = bytearray()
            while chunk := upload.file.read(1024 * 1024):
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Uploaded data is too large")
                payload.extend(chunk)
            archive.writestr(str(path), payload)
    return destination


def _find_full_dataset(root: Path) -> Path:
    candidates = [root, *[path for path in root.rglob("*") if path.is_dir()]]
    for candidate in candidates:
        if (candidate / "meta.csv").is_file() and (candidate / "sample_submission.csv").is_file():
            return candidate
    raise HTTPException(status_code=400, detail="Dataset must contain meta.csv and sample_submission.csv")


@app.post("/api/predict")
def predict_submission(
    file: UploadFile | None = File(None, description="Complete test ZIP"),
    files: list[UploadFile] | None = File(None, description="Complete test files with relative paths"),
    threads: int = Form(DEFAULT_THREADS),
) -> FileResponse:
    """Run the competition pipeline and return submission.csv directly."""
    uploads = ([file] if file is not None else []) + (files or [])
    if not uploads:
        raise HTTPException(status_code=400, detail="Upload a complete test ZIP or file set")
    if threads < 1 or threads > 64:
        raise HTTPException(status_code=400, detail="threads must be between 1 and 64")
    job_id = uuid.uuid4().hex
    job = JOBS_ROOT / job_id
    incoming, extracted, output = job / "incoming", job / "dataset", job / "output"
    incoming.mkdir(parents=True, exist_ok=False)
    try:
        archive = _uploads_to_archive(uploads, incoming / "upload.zip")
        from upload_pipeline import safe_extract
        safe_extract(archive, extracted)
        dataset = _find_full_dataset(extracted)
        output.mkdir(parents=True, exist_ok=True)
        variant = os.getenv("BS_MODEL_VARIANT", "original").lower()
        if variant == "improved":
            model_root = ROOT / "service_models" / "bs_improved"
            decision = json.loads((model_root / "decisions.json").read_text(encoding="utf-8"))
            run(dataset, output / "submission.csv", ROOT / "wildfire-07546", threads=threads, overwrite=True,
                bs_model_root=model_root / "pixel", bs_object_model_root=model_root / "object",
                bs_decision=decision, model_version="0.7546-service-improved")
        elif variant == "original":
            run(dataset, output / "submission.csv", ROOT / "wildfire-07546", threads=threads, overwrite=True, model_version="0.7546")
        else:
            raise ValueError("BS_MODEL_VARIANT must be original or improved")
    except HTTPException:
        shutil.rmtree(job, ignore_errors=True)
        raise
    except (ValueError, OSError, RuntimeError) as exc:
        shutil.rmtree(job, ignore_errors=True)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        for upload in uploads:
            upload.file.close()
    return FileResponse(output / "submission.csv", media_type="text/csv", filename="submission.csv")


@app.get("/api/jobs/{job_id}/result.json")
def result(job_id: str) -> FileResponse:
    return _file_for(job_id, "public-result.json", "application/json")


@app.get("/api/jobs/{job_id}/contours.geojson")
def contours(job_id: str) -> FileResponse:
    return _file_for(job_id, "output/contours.geojson", "application/geo+json")


@app.get("/api/jobs/{job_id}/hotspots.geojson")
def hotspots(job_id: str) -> FileResponse:
    return _file_for(job_id, "output/hotspots.geojson", "application/geo+json")


@app.get("/api/jobs/{job_id}/results.zip")
def result_zip(job_id: str) -> FileResponse:
    return _file_for(job_id, "output/results.zip", "application/zip", "wildfire-results.zip")


@app.get("/api/jobs/{job_id}/files/{filename}")
def asset(job_id: str, filename: str) -> FileResponse:
    if Path(filename).name != filename or not filename.lower().endswith(".png"):
        raise HTTPException(status_code=404, detail="Asset not found")
    job = _job(job_id)
    asset_path = job / "output" / filename
    if not asset_path.is_file():
        raise HTTPException(status_code=404, detail="Asset not found")
    return FileResponse(asset_path)


@app.get("/api/jobs/{job_id}/map")
def map_data(
    job_id: str,
    min_lon: float | None = Query(None),
    min_lat: float | None = Query(None),
    max_lon: float | None = Query(None),
    max_lat: float | None = Query(None),
    date_from: date | None = Query(None),
    date_to: date | None = Query(None),
) -> JSONResponse:
    job = _job(job_id)
    result_path = job / "output/result.json"
    if not result_path.is_file():
        raise HTTPException(status_code=404, detail="Result not found")
    from analytics import query_result
    result = json.loads(result_path.read_text(encoding="utf-8"))
    bbox = None
    values = [min_lon, min_lat, max_lon, max_lat]
    if any(value is not None for value in values):
        if any(value is None for value in values) or min_lon >= max_lon or min_lat >= max_lat:
            raise HTTPException(status_code=400, detail="Provide a valid bbox: min_lon,min_lat,max_lon,max_lat")
        bbox = values
    return JSONResponse(query_result(result, bbox, date_from, date_to))


def _job(job_id: str) -> Path:
    if len(job_id) != 32 or any(c not in "0123456789abcdef" for c in job_id):
        raise HTTPException(status_code=404, detail="Job not found")
    job = JOBS_ROOT / job_id
    if not job.is_dir():
        raise HTTPException(status_code=404, detail="Job not found")
    return job


def _file_for(job_id: str, relative: str, media_type: str, filename: str | None = None) -> FileResponse:
    path = _job(job_id) / relative
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Result not found")
    return FileResponse(path, media_type=media_type, filename=filename)


INDEX_HTML = r"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Wildfire AI</title><link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<style>
:root{font-family:Inter,Arial,sans-serif;color:#17212b;background:#f5f7fa}body{margin:0}.wrap{max-width:1180px;margin:0 auto;padding:28px 18px}.card{background:#fff;border:1px solid #dfe5eb;border-radius:14px;padding:20px;box-shadow:0 4px 18px #17212b0d}h1{margin:0 0 6px;font-size:28px}.muted{color:#657381}.grid{display:grid;grid-template-columns:370px 1fr;gap:18px;margin-top:18px}.field{margin:14px 0}.field label{display:block;font-weight:600;margin-bottom:6px}.field input,.field select{box-sizing:border-box;width:100%;padding:10px;border:1px solid #cbd5df;border-radius:8px;background:#fff}.drop{border:2px dashed #b9c6d3;border-radius:10px;padding:18px;text-align:center}.drop input{margin-top:9px}.btn{border:0;border-radius:8px;padding:11px 16px;background:#cb3a32;color:#fff;font-weight:700;cursor:pointer}.btn:disabled{opacity:.5;cursor:wait}.status{margin-top:12px;min-height:22px}.error{color:#ad211b}.summary{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin:14px 0}.metric{background:#f2f5f8;border-radius:8px;padding:10px}.metric b{display:block;font-size:18px;margin-top:4px}.visuals{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}.visuals img{width:100%;border-radius:8px;background:#e7ebef;min-height:150px;object-fit:contain}.downloads{display:flex;gap:9px;flex-wrap:wrap;margin-top:13px}.downloads a{color:#b32822;text-decoration:none;font-weight:600}.hint{font-size:13px;line-height:1.45}.hidden{display:none}#map{height:490px;border-radius:9px;margin-top:12px}.legend{font-size:13px;margin-top:8px}.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:4px}.orange{background:#f4bb3a}.red{background:#f06c2e}.darkred{background:#cd3034}.blue{background:#2274c4}@media(max-width:850px){.grid{grid-template-columns:1fr}.summary{grid-template-columns:repeat(2,1fr)}.visuals{grid-template-columns:1fr}}
</style></head><body><main class="wrap"><div class="card"><h1>Wildfire AI</h1><div class="muted">Локальный анализ спутниковых снимков моделью внутри Docker</div>
<div class="grid"><section><div class="drop"><b>Загрузите ZIP, TAR или набор снимков</b><div class="hint">Поддерживаются ZIP/TAR-архивы (.zip, .tar, .tar.gz, .tgz) и несколько GeoTIFF-файлов. Для конкурса полный тестовый набор загружается через API <code>/api/predict</code>.</div><input id="file" type="file" multiple accept=".zip,.tar,.tar.gz,.tgz,.tif,.tiff,.png,.jpg,.jpeg,.csv,.json"></div>
<div class="field"><label for="kind">Тип данных</label><select id="kind"><option value="auto">Определить автоматически</option><option value="af">AF — активное горение</option><option value="bs">BS — гарь и степень поражения</option></select></div>
<div class="field"><label for="when">Дата наблюдения (необязательно)</label><input id="when" type="date"></div><div class="field"><label for="threads">Потоки CPU</label><input id="threads" type="number" min="1" max="64" value="4"></div>
<button class="btn" id="run" onclick="analyze()">Запустить анализ сцены</button><button class="btn" id="submission" onclick="predictSubmission()" style="margin-left:8px;background:#2274c4">Получить submission.csv</button><div id="status" class="status muted"></div><div class="hint"><b>Анализ сцены:</b> один комплект или до 50 сцен.<br><b>submission.csv:</b> полный тестовый TAR/ZIP через отдельный режим.<br><b>AF:</b> VIIRS I1–I5 + AUX.<br><b>BS:</b> Sentinel‑2 pre/post + Sentinel‑1 pre/post + AUX.</div></section>
<section><div id="empty" class="muted">После анализа здесь появятся карта, маски и расчёт площадей.</div><div id="result" class="hidden"><div id="summary" class="summary"></div><div id="visuals" class="visuals"></div><div class="downloads"><a id="zip">Скачать все результаты</a><a id="geo">GeoJSON контуров</a><a id="hot">GeoJSON термоточек</a><a id="json">JSON отчёт</a></div><div class="legend"><span class="dot orange"></span>степень 1&nbsp;&nbsp;<span class="dot red"></span>степень 2&nbsp;&nbsp;<span class="dot darkred"></span>степень 3&nbsp;&nbsp;<span class="dot blue"></span>активное горение</div><div id="map"></div></div></section></div></div></main>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script><script>
let map, contourLayer, hotspotLayer;
const $=id=>document.getElementById(id);
function money(x){return x==null?'—':Number(x).toLocaleString('ru-RU',{maximumFractionDigits:2})+' га'}
async function analyze(){const selected=$("file").files;if(!selected.length){$("status").textContent='Сначала выберите ZIP, TAR или снимки.';$("status").className='status error';return}const btn=$("run");btn.disabled=true;$("status").textContent='Загружаю снимки и запускаю модель…';$("status").className='status muted';const form=new FormData();for(const f of selected)form.append('files',f);form.append('kind',$("kind").value);form.append('observed_date',$("when").value);form.append('threads',$("threads").value);try{const response=await fetch('/api/analyze',{method:'POST',body:form});const data=await response.json();if(!response.ok)throw Error(data.detail||'Ошибка анализа');render(data);$("status").textContent='Готово.';$("status").className='status';}catch(e){$("status").textContent=e.message;$("status").className='status error';}finally{btn.disabled=false}}
async function predictSubmission(){const selected=$("file").files;if(!selected.length){$("status").textContent='Сначала выберите полный тестовый ZIP или TAR.';$("status").className='status error';return}const btn=$("submission");btn.disabled=true;$("status").textContent='Генерирую submission.csv, это может занять несколько минут…';$("status").className='status muted';const form=new FormData();for(const f of selected)form.append('files',f);form.append('threads',$("threads").value);try{const response=await fetch('/api/predict',{method:'POST',body:form});if(!response.ok){const data=await response.json().catch(()=>({}));throw Error(data.detail||'Ошибка генерации submission.csv')}const blob=await response.blob();const link=document.createElement('a');link.href=URL.createObjectURL(blob);link.download='submission.csv';link.click();URL.revokeObjectURL(link.href);$("status").textContent='submission.csv готов.';$("status").className='status';}catch(e){$("status").textContent=e.message;$("status").className='status error';}finally{btn.disabled=false}}
function render(data){$("empty").className='hidden';$("result").className='';const s=data.summary||{};$("summary").innerHTML=`<div class="metric">Сцен<div><b>${data.scenes.length}</b></div></div><div class="metric">Активное горение<div><b>${s.fire_pixels||0} пикс.</b></div></div><div class="metric">Гарь<div><b>${money(s.burn_total_ha)}</b></div></div><div class="metric">Контуры<div><b>${s.contour_count||0}</b></div></div>`;$("visuals").innerHTML=data.scenes.map(x=>`<div><b>${x.chip_id}</b><img src="/api/jobs/${data.job_id}/files/${x.before||x.thermal}"><img src="/api/jobs/${data.job_id}/files/${x.mask}"></div>`).join('');$("zip").href=`/api/jobs/${data.job_id}/results.zip`;$("geo").href=`/api/jobs/${data.job_id}/contours.geojson`;$("hot").href=`/api/jobs/${data.job_id}/hotspots.geojson`;$("json").href=`/api/jobs/${data.job_id}/result.json`;if(!data.georeferenced){$("map").innerHTML='<div class="muted" style="padding:18px">В этом комплекте нет CRS. Маска сохранена в PNG/TIFF, географическая карта строится только для GeoTIFF с геопривязкой.</div>';return}if(!map)map=L.map('map').setView([55.75,37.6],8);L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',{attribution:'© OpenStreetMap'}).addTo(map);fetch(`/api/jobs/${data.job_id}/map`).then(r=>r.json()).then(g=>{if(contourLayer)contourLayer.remove();if(hotspotLayer)hotspotLayer.remove();contourLayer=L.geoJSON(g,{style:f=>({color:['#f4bb3a','#f06c2e','#cd3034'][(f.properties.severity||1)-1],weight:2,fillOpacity:.35}),onEachFeature:(f,l)=>l.bindPopup(`Степень ${f.properties.severity}<br>${money(f.properties.area_ha)}`)}).addTo(map);hotspotLayer=L.geoJSON(g.hotspots,{pointToLayer:(f,ll)=>L.circleMarker(ll,{radius:6,color:'#2274c4'}),onEachFeature:(f,l)=>l.bindPopup('Активное горение')}).addTo(map);if(contourLayer.getBounds().isValid())map.fitBounds(contourLayer.getBounds())})}
</script></body></html>"""
