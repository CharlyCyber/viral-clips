"""Registro de procesos activos por trabajo, para poder cancelar un trabajo en curso."""

from __future__ import annotations

import subprocess
import threading

_LOCK = threading.Lock()
_PROCS: dict[str, set[subprocess.Popen]] = {}


def register(job_id: str, proc: subprocess.Popen) -> None:
    with _LOCK:
        _PROCS.setdefault(job_id, set()).add(proc)


def unregister(job_id: str, proc: subprocess.Popen) -> None:
    with _LOCK:
        procs = _PROCS.get(job_id)
        if procs is not None:
            procs.discard(proc)
            if not procs:
                _PROCS.pop(job_id, None)


def kill_job(job_id: str) -> int:
    """Mata los procesos (yt-dlp, ffmpeg) del trabajo. Devuelve cuántos intentó matar."""
    with _LOCK:
        procs = list(_PROCS.get(job_id, ()))
    killed = 0
    for proc in procs:
        try:
            proc.kill()
            killed += 1
        except Exception:  # noqa: BLE001
            pass
    return killed
