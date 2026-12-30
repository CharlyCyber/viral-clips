"""Registro de procesos activos por trabajo, para poder cancelar un trabajo en curso."""

from __future__ import annotations

import os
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
            if os.name == "nt":
                # En Windows yt-dlp lanza ffmpeg como hijo; se mata el árbol completo.
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True,
                    timeout=15,
                )
            else:
                proc.kill()
            killed += 1
        except Exception:  # noqa: BLE001
            try:
                proc.kill()
                killed += 1
            except Exception:  # noqa: BLE001
                pass
    return killed
