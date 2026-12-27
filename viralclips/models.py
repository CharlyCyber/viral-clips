"""Descarga paralela y reanudable de modelos Whisper (CTranslate2) desde HuggingFace.

En redes lentas o inestables la descarga de un archivo grande en una sola conexión
se corta o se cuelga. Aquí se baja `model.bin` en varios fragmentos con reanudación.
"""

from __future__ import annotations

import os
import re
import shutil
import threading
import time
from pathlib import Path

from . import config

MODEL_REPOS = {
    "tiny": "Systran/faster-whisper-tiny",
    "tiny.en": "Systran/faster-whisper-tiny.en",
    "base": "Systran/faster-whisper-base",
    "base.en": "Systran/faster-whisper-base.en",
    "small": "Systran/faster-whisper-small",
    "small.en": "Systran/faster-whisper-small.en",
    "medium": "Systran/faster-whisper-medium",
    "large-v3": "Systran/faster-whisper-large-v3",
    "large-v3-turbo": "deepdml/faster-whisper-large-v3-turbo-ct2",
}
SMALL_FILES = ("config.json", "tokenizer.json", "vocabulary.txt")
BIG_FILE = "model.bin"
PARTS = int(os.environ.get("MODEL_DOWNLOAD_PARTS", "6"))


def _endpoint() -> str:
    return (os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")


def _headers() -> dict:
    token = os.environ.get("HF_TOKEN", "").strip()
    return {"Authorization": f"Bearer {token}"} if token else {}


def _model_complete(dest: Path, big_size: int | None = None) -> bool:
    if not (dest / BIG_FILE).exists() or (dest / BIG_FILE).stat().st_size == 0:
        return False
    for name in SMALL_FILES:
        if not (dest / name).exists() or (dest / name).stat().st_size == 0:
            return False
    if big_size is not None and (dest / BIG_FILE).stat().st_size != big_size:
        return False
    return True


def _download_small(url: str, dest: Path, log=print) -> None:
    import httpx

    for attempt in range(6):
        try:
            with httpx.Client(timeout=60, follow_redirects=True, headers=_headers()) as client:
                with client.stream("GET", url) as resp:
                    resp.raise_for_status()
                    tmp = dest.with_suffix(dest.suffix + ".tmp")
                    with tmp.open("wb") as fh:
                        for chunk in resp.iter_bytes(65536):
                            fh.write(chunk)
                    tmp.replace(dest)
            if dest.exists() and dest.stat().st_size > 0:
                return
        except Exception as exc:  # noqa: BLE001
            log(f"Reintento descarga {dest.name} ({attempt + 1}/6): {exc}")
            time.sleep(2 + attempt * 2)
    raise RuntimeError(f"No se pudo descargar {dest.name}")


def _download_big(url: str, dest: Path, log=print, parts: int | None = None) -> None:
    import httpx

    parts = max(1, parts or PARTS)
    total = 0
    for attempt in range(8):
        try:
            with httpx.Client(timeout=30, follow_redirects=True, headers=_headers()) as client:
                head = client.head(url)
                total = int(head.headers.get("content-length") or 0)
            if total > 0:
                break
        except Exception as exc:  # noqa: BLE001
            log(f"Consulta de tamaño falló ({attempt + 1}/8), reintentando: {exc}")
            time.sleep(3 + attempt * 3)
    if total <= 0:
        # Sin tamaño: descarga directa en un solo flujo
        log("Sin tamaño remoto; descargando modelo en un solo flujo...")
        _download_small(url, dest, log=log)
        return

    chunk = (total + parts - 1) // parts
    ranges = []
    for i in range(parts):
        s = i * chunk
        e = min(total - 1, (i + 1) * chunk - 1)
        if s <= e:
            ranges.append((i, s, e))

    lock = threading.Lock()
    progress = {i: 0 for i, _, _ in ranges}
    errors: list[str] = []
    stop_flag = threading.Event()

    def worker(i: int, s: int, e: int) -> None:
        part_path = dest.with_suffix(dest.suffix + f".part{i}")
        expected = e - s + 1
        for attempt in range(12):
            if stop_flag.is_set():
                return
            done = part_path.stat().st_size if part_path.exists() else 0
            if done >= expected:
                with lock:
                    progress[i] = expected
                return
            if done > expected:
                part_path.unlink(missing_ok=True)
                done = 0
            try:
                headers = dict(_headers())
                headers["Range"] = f"bytes={s + done}-{e}"
                with httpx.Client(timeout=45, follow_redirects=True, headers=headers) as client:
                    with client.stream("GET", url) as resp:
                        if resp.status_code not in (200, 206):
                            raise RuntimeError(f"HTTP {resp.status_code}")
                        mode = "ab" if resp.status_code == 206 else "wb"
                        if mode == "wb":
                            done = 0
                        with part_path.open(mode) as fh:
                            for data in resp.iter_bytes(131072):
                                fh.write(data)
                                done += len(data)
                                with lock:
                                    progress[i] = min(done, expected)
                if done >= expected:
                    with lock:
                        progress[i] = expected
                    return
            except Exception as exc:  # noqa: BLE001
                with lock:
                    progress[i] = min(done, expected)
                log(f"Fragmento {i + 1}/{parts} reintento ({attempt + 1}/12): {exc}")
                time.sleep(min(15, 2 + attempt * 2))
        errors.append(f"fragmento {i + 1} incompleto")

    threads = [threading.Thread(target=worker, args=(i, s, e), daemon=True) for i, s, e in ranges]
    t0 = time.time()
    last_log = 0.0
    started = False
    while True:
        if not started:
            for t in threads:
                t.start()
            started = True
        alive = any(t.is_alive() for t in threads)
        with lock:
            done_bytes = sum(progress.values())
        now = time.time()
        if now - last_log >= 3.0 or not alive:
            last_log = now
            elapsed = max(0.01, now - t0)
            rate = done_bytes / elapsed / 1e6
            pct = 100.0 * done_bytes / total
            log(
                f"Modelo {dest.parent.name}: {pct:5.1f}% "
                f"({done_bytes / 1e6:.1f}/{total / 1e6:.1f} MB, {rate:.2f} MB/s)"
            )
        if not alive:
            break
        if now - t0 > 3600:
            stop_flag.set()
            errors.append("tiempo agotado")
            break
        time.sleep(0.3)

    if errors:
        raise RuntimeError("Descarga del modelo incompleta: " + ", ".join(errors))

    # Unir fragmentos
    tmp = dest.with_suffix(dest.suffix + ".merge")
    with tmp.open("wb") as out:
        for i, s, e in ranges:
            part_path = dest.with_suffix(dest.suffix + f".part{i}")
            with part_path.open("rb") as fh:
                shutil.copyfileobj(fh, out, length=4 * 1024 * 1024)
            part_path.unlink(missing_ok=True)
    if tmp.stat().st_size != total:
        tmp.unlink(missing_ok=True)
        raise RuntimeError("El tamaño del modelo descargado no coincide.")
    tmp.replace(dest)
    log(f"Modelo descargado en {time.time() - t0:.0f}s: {dest}")


def ensure_model(name: str, log=print) -> Path | None:
    """Garantiza el modelo local. Devuelve la carpeta o None si no se puede resolver."""
    raw = (name or "").strip()
    if not raw:
        return None
    candidate = Path(raw).expanduser()
    if candidate.is_dir():
        return candidate if (candidate / BIG_FILE).exists() else None
    repo = MODEL_REPOS.get(raw)
    if repo is None:
        clean = re.sub(r"[^a-zA-Z0-9_.-]", "_", raw)
        dest = config.MODELS_DIR / clean
        if _model_complete(dest):
            return dest
        if "/" in raw:
            repo = raw
        else:
            return None  # dejar que faster-whisper use su resolvedor por defecto
    else:
        dest = config.MODELS_DIR / re.sub(r"[^a-zA-Z0-9_.-]", "_", raw)

    base = f"{_endpoint()}/{repo}/resolve/main/"
    if _model_complete(dest):
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    log(f"Preparando modelo Whisper '{raw}' en {dest}...")
    for fname in SMALL_FILES:
        target = dest / fname
        if not target.exists() or target.stat().st_size == 0:
            _download_small(base + fname, target, log=log)
    big = dest / BIG_FILE
    if not big.exists() or big.stat().st_size == 0:
        _download_big(base + BIG_FILE, big, log=log)
    return dest if _model_complete(dest) else None
