"""Servidor web local (FastAPI)."""

from __future__ import annotations

import html
import re
import shutil
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import __version__, config, pipeline, upload, voice

STATIC_DIR = Path(__file__).resolve().parent / "static"
YT_RE = re.compile(
    r"^(https?://)?(www\.|m\.|music\.)?(youtube\.com/(watch\?|shorts/|live/|embed/)|youtu\.be/)[^\s]+$",
    re.IGNORECASE,
)
MEDIA_RE = re.compile(r"^[a-zA-Z0-9_.-]+\.(mp4|ass|json|jpg|webp|png|mp3)$")

app = FastAPI(title="Viral Clips", version=__version__)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class JobRequest(BaseModel):
    url: str
    subtitle_lang: str | None = None
    voiceover: bool | None = None
    auto_upload: bool | None = None


class BatchRequest(BaseModel):
    urls: list[str]
    subtitle_lang: str | None = None
    voiceover: bool | None = None
    auto_upload: bool | None = None


class RerenderRequest(BaseModel):
    hook: str | None = None
    title: str | None = None
    layout: str | None = None


class UploadRequest(BaseModel):
    privacy: str | None = None
    title: str | None = None


def _public_job(job: dict) -> dict:
    clips = []
    for c in job.get("clips") or []:
        item = dict(c)
        item["video_url"] = f"/media/{job['id']}/{c['file']}?v={c.get('revision', 1)}"
        clips.append(item)
    out = {k: v for k, v in job.items() if k not in ("clips",)}
    out["clips"] = clips
    return out


def _clean_url(raw: str) -> str:
    url = (raw or "").strip()
    if not YT_RE.match(url):
        raise HTTPException(status_code=400, detail=f"Enlace no válido de YouTube: {url}")
    if not url.lower().startswith("http"):
        url = "https://" + url
    return url


def _check_ffmpeg() -> None:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise HTTPException(status_code=500, detail="FFmpeg/ffprobe no está instalado o no está en el PATH.")


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html", media_type="text/html; charset=utf-8")


@app.get("/api/health")
def health():
    return {
        "version": __version__,
        "engine": config.ai_engine_available(),
        "transcriber": config.transcribe_engine_available(),
        "whisper_model": config.WHISPER_MODEL,
        "clips_per_video": config.CLIPS_PER_VIDEO,
        "subtitle_lang": config.SUBTITLE_LANG,
        "voiceover": voice.available(),
        "youtube": {"configured": upload.configured(), "connected": upload.connected()},
        "youtube_privacy": config.YOUTUBE_PRIVACY,
        "ffmpeg": bool(shutil.which("ffmpeg")),
        "max_concurrent_jobs": 1,
        "data_dir": str(config.DATA_DIR),
    }


@app.post("/api/jobs")
def new_job(req: JobRequest):
    url = _clean_url(req.url)
    _check_ffmpeg()
    job = pipeline.create_job(
        url,
        subtitle_lang=req.subtitle_lang,
        voiceover=req.voiceover,
        auto_upload=req.auto_upload,
    )
    return _public_job(pipeline.load_job(job["id"]) or job)


@app.post("/api/jobs/batch")
def new_batch(req: BatchRequest):
    urls = [_clean_url(u) for u in (req.urls or []) if (u or "").strip()]
    if not urls:
        raise HTTPException(status_code=400, detail="Pega al menos un enlace de YouTube.")
    if len(urls) > 20:
        raise HTTPException(status_code=400, detail="Máximo 20 enlaces por lote.")
    _check_ffmpeg()
    jobs = [
        pipeline.create_job(
            url,
            subtitle_lang=req.subtitle_lang,
            voiceover=req.voiceover,
            auto_upload=req.auto_upload,
        )
        for url in urls
    ]
    return {"jobs": [_public_job(pipeline.load_job(j["id"]) or j) for j in jobs]}


@app.get("/api/jobs")
def jobs_list():
    return {
        "jobs": [
            {
                "id": j["id"],
                "url": j.get("url"),
                "title": j.get("title"),
                "status": j.get("status"),
                "progress": j.get("progress"),
                "created_at": j.get("created_at"),
                "clips_count": len(j.get("clips") or []),
            }
            for j in pipeline.list_jobs(30)
        ]
    }


@app.get("/api/jobs/{job_id}")
def job_detail(job_id: str):
    job = pipeline.load_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Trabajo no encontrado.")
    return _public_job(job)


@app.post("/api/jobs/{job_id}/cancel")
def cancel(job_id: str):
    try:
        job = pipeline.cancel_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Trabajo no encontrado.") from exc
    return _public_job(job)


@app.post("/api/jobs/{job_id}/clips/{index}/rerender")
def rerender(job_id: str, index: int, req: RerenderRequest):
    job = pipeline.load_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Trabajo no encontrado.")
    if job.get("status") != "done":
        raise HTTPException(status_code=409, detail="El trabajo todavía no ha terminado.")
    try:
        clip = pipeline.rerender_clip(job_id, index, hook=req.hook, title=req.title, layout=req.layout)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"No se pudo regenerar el clip: {exc}") from exc
    item = dict(clip)
    item["video_url"] = f"/media/{job_id}/{clip['file']}?v={clip.get('revision', 1)}"
    return item


@app.post("/api/jobs/{job_id}/clips/{index}/upload")
def upload_one(job_id: str, index: int, req: UploadRequest):
    job = pipeline.load_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Trabajo no encontrado.")
    if job.get("status") != "done":
        raise HTTPException(status_code=409, detail="El trabajo todavía no ha terminado.")
    if not upload.configured():
        raise HTTPException(
            status_code=400,
            detail="Falta configurar YouTube: añade YOUTUBE_CLIENT_ID y YOUTUBE_CLIENT_SECRET en .env.",
        )
    if not upload.connected():
        raise HTTPException(status_code=400, detail="YouTube no está conectado. Pulsa «Conectar YouTube».")
    try:
        clip = pipeline.upload_clip(job_id, index, privacy=req.privacy, title=req.title)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"No se pudo subir el clip: {exc}") from exc
    item = dict(clip)
    item["video_url"] = f"/media/{job_id}/{clip['file']}?v={clip.get('revision', 1)}"
    return item


@app.get("/api/youtube/status")
def youtube_status():
    return {
        "configured": upload.configured(),
        "connected": upload.connected(),
        "privacy": config.YOUTUBE_PRIVACY,
    }


@app.get("/api/youtube/auth")
def youtube_auth():
    if not upload.configured():
        raise HTTPException(
            status_code=400,
            detail="Falta configurar YouTube: añade YOUTUBE_CLIENT_ID y YOUTUBE_CLIENT_SECRET en .env.",
        )
    state = upload.new_state()
    return JSONResponse({"url": upload.auth_url(state)}, headers={"Cache-Control": "no-store"})


@app.get("/api/youtube/callback")
def youtube_callback(code: str | None = None, state: str | None = None, error: str | None = None):
    def page(title: str, body: str, ok: bool = True) -> HTMLResponse:
        doc = f"""<!doctype html><html lang="es"><head><meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>body{{font-family:system-ui,sans-serif;background:#0b0f15;color:#eef2f8;display:grid;place-items:center;min-height:100vh;margin:0}}
.card{{max-width:460px;padding:34px 30px;border-radius:24px;background:rgba(255,255,255,.07);border:1px solid rgba(255,255,255,.14);text-align:center}}
a{{color:#45e6ff}}</style></head>
<body><div class="card"><h2>{html.escape(title)}</h2><p>{body}</p>
<p><a href="/">Volver a Viral Clips</a></p></div></body></html>"""
        return HTMLResponse(doc, status_code=200 if ok else 400)

    if error:
        return page("No se conectó YouTube", f"Google devolvió: <b>{html.escape(error)}</b>.", ok=False)
    if not code:
        return page("Falta el código", "Google no envió el permiso. Pulsa «Conectar YouTube» otra vez.", ok=False)
    try:
        upload.exchange_code(code, state)
    except Exception as exc:  # noqa: BLE001
        return page("No se conectó YouTube", html.escape(str(exc)), ok=False)
    return page(
        "YouTube conectado",
        "Ya puedes subir clips. Puedes cerrar esta pestaña y volver a Viral Clips.",
    )


@app.get("/media/{job_id}/{filename}")
def media(job_id: str, filename: str):
    if not re.fullmatch(r"[a-f0-9]{6,24}", job_id) or not MEDIA_RE.match(filename):
        raise HTTPException(status_code=400, detail="Ruta no válida.")
    path = (config.JOBS_DIR / job_id / filename).resolve()
    if not str(path).startswith(str(config.JOBS_DIR.resolve())) or not path.exists():
        raise HTTPException(status_code=404, detail="Archivo no encontrado.")
    if filename.endswith(".mp4"):
        return FileResponse(path, media_type="video/mp4")
    if filename.endswith(".mp3"):
        return FileResponse(path, media_type="audio/mpeg")
    return FileResponse(path)


@app.exception_handler(HTTPException)
def http_error(_request, exc: HTTPException):
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
