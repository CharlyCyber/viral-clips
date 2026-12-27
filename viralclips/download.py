"""Descarga de YouTube con yt-dlp: primero solo el audio (rápido), luego solo los tramos elegidos.

Así un video de 1-2 horas no obliga a bajar varios GB: se baja el audio (~30-100 MB), se eligen
los 2 momentos y después solo se descargan esos 2 tramos de video (~25-40 s cada uno).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import config
from .probe import ffmpeg_bin

AUDIO_FMT = "ba[ext=m4a][abr<=64]/ba[ext=m4a]/ba/b"
KEEP_FIELDS = ("title", "webpage_url", "id", "uploader", "duration", "thumbnail", "view_count")


class DownloadError(RuntimeError):
    pass


def _base_cmd(url: str) -> list[str]:
    cmd = [sys.executable, "-m", "yt_dlp", "--no-playlist", "--newline", "--no-warnings"]
    if shutil.which("node"):
        # yt-dlp moderno usa un runtime de JavaScript (node) para resolver retos de YouTube
        cmd += ["--js-runtimes", "node"]
    return cmd


def _run(cmd: list[str], timeout: int, what: str, retries: int = 2) -> subprocess.CompletedProcess:
    """Ejecuta yt-dlp. Si YouTube responde 403 o hay un corte de red, reintenta con URL nueva."""
    last_tail = ""
    for attempt in range(retries + 1):
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout
            )
        except FileNotFoundError as exc:
            raise DownloadError("yt-dlp no está instalado en el entorno.") from exc
        except subprocess.TimeoutExpired as exc:
            raise DownloadError(f"{what}: tardó demasiado (> {timeout // 60} min).") from exc
        if proc.returncode == 0:
            return proc
        out = (proc.stderr or proc.stdout or "").strip()
        last_tail = "\n".join(out.splitlines()[-6:])
        retryable = any(mark in out for mark in ("403", "timed out", "HTTP Error 5", "Connection reset", "Temporary failure"))
        if attempt < retries and retryable:
            time.sleep(3 + attempt * 4)
            continue
        break
    hint = ""
    if "403" in last_tail:
        hint = (
            "\nYouTube bloqueó la descarga un momento (403). Si usas VPN, prueba otro servidor de salida"
            " o espera unos minutos y reintenta."
        )
    raise DownloadError(f"{what} falló.\n{last_tail}{hint}")


def _read_info(meta_file: Path, url: str, fallback: dict | None = None) -> dict:
    info: dict = dict(fallback or {"title": url, "webpage_url": url})
    if meta_file.exists():
        try:
            raw = json.loads(meta_file.read_text(encoding="utf-8"))
            for key in KEEP_FIELDS:
                if raw.get(key) not in (None, ""):
                    info[key] = raw[key]
        except Exception:
            pass
    info.setdefault("title", url)
    info.setdefault("webpage_url", url)
    return info


def download_audio(url: str, out_dir: Path, log=print) -> tuple[Path, dict]:
    """Descarga solo el audio (m4a) y los metadatos. Reutiliza una descarga previa."""
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_file = out_dir / "audio.info.json"
    for ext in ("m4a", "webm", "mp3", "opus"):
        existing = out_dir / f"audio.{ext}"
        if existing.exists() and existing.stat().st_size > 0 and meta_file.exists():
            info = _read_info(meta_file, url)
            info["filepath"] = str(existing)
            log("Audio ya descargado; se reutiliza.")
            return existing, info

    cmd = _base_cmd(url) + [
        "-f",
        AUDIO_FMT,
        "--write-info-json",
        "--no-mtime",
        "-o",
        str(out_dir / "audio.%(ext)s"),
        url,
    ]
    log("Descargando audio de YouTube...")
    _run(cmd, 900, "La descarga del audio")
    audio = None
    for ext in ("m4a", "webm", "mp3", "opus", "mp4", "mkv"):
        candidate = out_dir / f"audio.{ext}"
        if candidate.exists() and candidate.stat().st_size > 0:
            audio = candidate
            break
    if audio is None:
        raise DownloadError("No se encontró el audio descargado.")
    info = _read_info(meta_file, url)
    info["filepath"] = str(audio)
    log(f"Audio descargado: {audio.name} ({audio.stat().st_size / 1e6:.1f} MB)")
    return audio, info


def _mux_audio(video: Path, audio: Path, start: float, dur: float, out_path: Path) -> bool:
    """Pega al tramo de video el audio ya descargado (corte en `start`). Video sin recodificar."""
    cmd = [
        ffmpeg_bin(),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{float(start):.3f}",
        "-t",
        f"{dur:.3f}",
        "-i",
        str(audio),
        "-i",
        str(video),
        "-map",
        "0:a:0",
        "-map",
        "1:v:0",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-t",
        f"{dur:.3f}",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    except Exception:
        return False
    return proc.returncode == 0 and out_path.exists() and out_path.stat().st_size > 0


def download_section(
    url: str,
    start: float,
    end: float,
    out_path: Path,
    audio_src: Path | None = None,
    log=print,
) -> Path:
    """Descarga solo el tramo [start, end] en video (hasta YT_MAX_HEIGHT) con su audio.

    Si hay `audio_src` (el audio completo ya bajado), primero baja solo el video y le pega ese
audio: es mucho más rápido que dejar que FFmpeg baje video y audio a la vez.
    """
    out_path = Path(out_path)
    if out_path.exists() and out_path.stat().st_size > 0:
        log(f"Tramo ya descargado; se reutiliza: {out_path.name}")
        return out_path
    tmp_dir = out_path.parent / (out_path.stem + "_tmp")
    height = config.YT_MAX_HEIGHT
    dur = max(0.5, float(end) - float(start))
    attempts: list[tuple[str, str]] = []
    if audio_src is not None and Path(audio_src).exists():
        attempts.append(
            (
                "video",
                f"bv*[ext=mp4][vcodec^=avc1][height<={height}][protocol^=http]/"
                f"bv*[ext=mp4][height<={height}][protocol^=http]/bv*[height<={height}][protocol^=http]",
            )
        )
    attempts.append(
        ("full", f"bv*[ext=mp4][height<={height}]+ba[ext=m4a]/bv*[height<={height}]+ba/b[height<={height}]/b")
    )
    last_error: Exception | None = None
    for mode, fmt in attempts:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        cmd = _base_cmd(url) + [
            "-f",
            fmt,
            "--merge-output-format",
            "mp4",
            "--download-sections",
            f"*{start:.2f}-{end:.2f}",
            "--no-mtime",
            "-o",
            str(tmp_dir / "section.%(ext)s"),
            url,
        ]
        log(f"Descargando el tramo {start:.1f}-{end:.1f}s del video...")
        try:
            _run(cmd, 1200, "La descarga del tramo de video")
            result = None
            for ext in ("mp4", "mkv", "webm"):
                candidate = tmp_dir / f"section.{ext}"
                if candidate.exists() and candidate.stat().st_size > 0:
                    result = candidate
                    break
            if result is None:
                raise DownloadError("No se encontró el tramo descargado.")
            if mode == "video":
                muxed = tmp_dir / "muxed.mp4"
                if not _mux_audio(result, Path(audio_src), start, dur, muxed):
                    raise DownloadError("No se pudo pegar el audio al tramo.")
                result = muxed
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            log(f"Fallo en la descarga del tramo ({str(exc).splitlines()[0][:160]}); se probará otra vía.")
            continue
        if result.suffix.lower() != ".mp4":
            out_path = out_path.with_suffix(result.suffix)
        shutil.move(str(result), str(out_path))
        shutil.rmtree(tmp_dir, ignore_errors=True)
        log(f"Tramo descargado: {out_path.name} ({out_path.stat().st_size / 1e6:.1f} MB)")
        return out_path
    shutil.rmtree(tmp_dir, ignore_errors=True)
    raise last_error or DownloadError("No se pudo descargar el tramo de video.")
