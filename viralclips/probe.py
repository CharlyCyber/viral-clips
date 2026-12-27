"""Utilidades de ffprobe / ffmpeg."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path


def ffmpeg_bin() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("FFmpeg no está instalado o no está en el PATH.")
    return exe


def ffprobe_bin() -> str:
    exe = shutil.which("ffprobe")
    if not exe:
        raise RuntimeError("ffprobe no está instalado o no está en el PATH.")
    return exe


def probe_video(path: str | Path) -> dict:
    """Devuelve {width, height, duration, fps, has_audio}."""
    cmd = [
        ffprobe_bin(),
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    if out.returncode != 0:
        raise RuntimeError(f"ffprobe falló: {out.stderr.strip()[:300]}")
    data = json.loads(out.stdout or "{}")
    v = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    a = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)
    if not v:
        raise RuntimeError("El archivo no tiene pista de video.")
    duration = float(data.get("format", {}).get("duration") or v.get("duration") or 0)
    fps = 30.0
    rate = v.get("avg_frame_rate") or v.get("r_frame_rate") or "30/1"
    try:
        num, den = rate.split("/")
        if float(den) != 0:
            fps = float(num) / float(den)
    except Exception:
        pass
    return {
        "width": int(v["width"]),
        "height": int(v["height"]),
        "duration": duration,
        "fps": fps,
        "has_audio": a is not None,
    }


def extract_wav(video: str | Path, wav_path: str | Path, sample_rate: int = 16000) -> Path:
    """Extrae audio mono 16 kHz para análisis / transcripción."""
    wav_path = Path(wav_path)
    cmd = [
        ffmpeg_bin(),
        "-y",
        "-v",
        "error",
        "-i",
        str(video),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "wav",
        str(wav_path),
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1800)
    if out.returncode != 0 or not wav_path.exists():
        raise RuntimeError(f"No se pudo extraer el audio: {out.stderr.strip()[:300]}")
    return wav_path


def extract_frame(video: str | Path, t: float) -> "object":
    """Devuelve un frame BGR (numpy) en el segundo t, o None."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000.0)
        ok, frame = cap.read()
        if not ok:
            return None
        return frame
    finally:
        cap.release()
