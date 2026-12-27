"""Servidor web local (FastAPI)."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import __version__, config, pipeline

STATIC_DIR = Path(__file__).resolve().parent / "static"
YT_RE = re.compile(
    r"^(https?://)?(www\.|m\.|music\.)?(youtube\.com/(watch\?|shorts/|live/|embed/)|youtu\.be/)[^\s]+$",
    re.IGNORECASE,
)
MEDIA_RE = re.compile(r"^[a-zA-Z0-9_.-]+\.(mp4|ass|json|jpg|webp|png)$")

app = FastAPI(title="Viral Clips", version=__version__)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class JobRequest(BaseModel):
    url: str
    subtitle_lang: str | None = None


class RerenderRequest(BaseModel):
    hook: str | None = None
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
        "ffmpeg": bool(shutil.which("ffmpeg")),
        "max_concurrent_jobs": 1,
        "data_dir": str(config.DATA_DIR),
    }


@app.post("/api/jobs")
def new_job(req: JobRequest):
    url = (req.url or "").strip()
    if not YT_RE.match(url):
        raise HTTPException(status_code=400, detail="Pega un enlace válido de YouTube (youtube.com o youtu.be).")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise HTTPException(status_code=500, detail="FFmpeg/ffprobe no está instalado o no está en el PATH.")
    if not url.lower().startswith("http"):
        url = "https://" + url
    job = pipeline.create_job(url, subtitle_lang=req.subtitle_lang)
    return _public_job(pipeline.load_job(job["id"]) or job)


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


@app.post("/api/jobs/{job_id}/clips/{index}/rerender")
def rerender(job_id: str, index: int, req: RerenderRequest):
    job = pipeline.load_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Trabajo no encontrado.")
    if job.get("status") != "done":
        raise HTTPException(status_code=409, detail="El trabajo todavía no ha terminado.")
    try:
        clip = pipeline.rerender_clip(job_id, index, hook=req.hook, title=req.title)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"No se pudo regenerar el clip: {exc}") from exc
    item = dict(clip)
    item["video_url"] = f"/media/{job_id}/{clip['file']}?v={clip.get('revision', 1)}"
    return item


@app.get("/media/{job_id}/{filename}")
def media(job_id: str, filename: str):
    if not re.fullmatch(r"[a-f0-9]{6,24}", job_id) or not MEDIA_RE.match(filename):
        raise HTTPException(status_code=400, detail="Ruta no válida.")
    path = (config.JOBS_DIR / job_id / filename).resolve()
    if not str(path).startswith(str(config.JOBS_DIR.resolve())) or not path.exists():
        raise HTTPException(status_code=404, detail="Archivo no encontrado.")
    if filename.endswith(".mp4"):
        return FileResponse(path, media_type="video/mp4")
    return FileResponse(path)


@app.exception_handler(HTTPException)
def http_error(_request, exc: HTTPException):
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
