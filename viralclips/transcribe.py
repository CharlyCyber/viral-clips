"""Transcripción: rápido con Gemini (opcional, API key gratis) o Whisper local (faster-whisper).

Modo local rápido (por defecto):
  - 1ª pasada: todo el audio sin marcas de palabra y con beam=1 (mucho más rápido).
  - 2ª pasada: solo los 2 momentos elegidos, con marcas de palabra para los subtítulos.
Modo Gemini (si hay GEMINI_API_KEY y GEMINI_TRANSCRIBE=1):
  - parte el audio en trozos, sube cada trozo en línea y pide palabras con tiempos
    al modelo gemini-transcribe-1 (capa gratuita: 8 h por archivo, 30 peticiones/min).
  - si algo falla, se usa el modo local sin interrumpir el trabajo.
"""

from __future__ import annotations

import base64
import os
import subprocess
import time
import wave
from collections import Counter
from pathlib import Path

from . import config, models

# En algunas redes el protocolo Xet de HuggingFace se cuelga; la descarga HTTP normal es más fiable.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

_MODEL_CACHE: dict = {}

GEMINI_API = "https://generativelanguage.googleapis.com/v1beta"


def _load_model(model_name: str | None = None, log=print):
    name = model_name or config.WHISPER_MODEL
    key = (name, config.WHISPER_DEVICE, config.WHISPER_COMPUTE)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    from faster_whisper import WhisperModel

    resolved = models.ensure_model(name, log=log) or name
    kwargs = {}
    if config.WHISPER_DEVICE == "cpu":
        # CTranslate2 usa por defecto solo los núcleos físicos; usar todos los hilos acelera ~20%
        kwargs["cpu_threads"] = max(1, int(os.environ.get("WHISPER_THREADS") or (os.cpu_count() or 4)))
    try:
        model = WhisperModel(str(resolved), device=config.WHISPER_DEVICE, compute_type=config.WHISPER_COMPUTE, **kwargs)
    except Exception:
        # Reintento seguro en CPU float32 (p. ej. si int8 no está soportado)
        model = WhisperModel(str(resolved), device="cpu", compute_type="float32", **kwargs)
    _MODEL_CACHE[key] = model
    return model


def _read_wav(wav_path: str | Path) -> "object":
    """Lee el WAV (mono 16 kHz s16) como float32 para no depender de PyAV."""
    import numpy as np

    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if not raw:
        raise RuntimeError("El audio está vacío.")
    if width == 2:
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif width == 4:
        audio = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        audio = np.frombuffer(raw, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0
    if channels > 1:
        audio = audio[: (audio.size // channels) * channels].reshape(-1, channels).mean(axis=1)
    if sr != 16000 and sr > 0 and audio.size > 1:
        n_out = int(round(audio.size * 16000.0 / sr))
        audio = np.interp(np.linspace(0, audio.size - 1, n_out), np.arange(audio.size), audio).astype(np.float32)
    return np.ascontiguousarray(audio, dtype=np.float32)


def _collect_segments(segments_iter) -> list[dict]:
    segments = []
    for seg in segments_iter:
        words = []
        for w in seg.words or []:
            word = (w.word or "").strip()
            if not word:
                continue
            words.append(
                {
                    "start": float(w.start),
                    "end": float(w.end),
                    "word": word,
                    "prob": float(getattr(w, "probability", 1.0) or 1.0),
                }
            )
        segments.append(
            {
                "start": float(seg.start),
                "end": float(seg.end),
                "text": (seg.text or "").strip(),
                "words": words,
            }
        )
    return segments


def _finish(segments: list[dict], language: str, language_prob: float, duration: float, engine: str, log=print) -> dict:
    if not segments:
        raise RuntimeError(
            "No se detectó voz en el video. Esta herramienta necesita audio con conversación."
        )
    all_words = [w for s in segments for w in s["words"]]
    log(
        f"Transcripción lista ({engine}): {len(segments)} segmentos, {len(all_words)} palabras, "
        f"idioma '{language}' ({language_prob * 100:.0f}%)."
    )
    return {
        "language": language,
        "language_probability": language_prob,
        "duration": duration,
        "engine": engine,
        "segments": segments,
    }


# --------------------------- Whisper local ---------------------------


def transcribe_fast(wav_path: str | Path, model_name: str | None = None, log=print) -> dict:
    """Pasada rápida de todo el audio: sin marcas de palabra y con beam=1."""
    model = _load_model(model_name, log=log)
    log(f"Transcribiendo con Whisper '{model_name or config.WHISPER_MODEL}' (local, modo rápido)...")
    audio = _read_wav(wav_path)
    segments_iter, info = model.transcribe(
        audio,
        beam_size=1,
        temperature=0.0,
        word_timestamps=False,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
        condition_on_previous_text=False,
    )
    segments = _collect_segments(segments_iter)
    language = getattr(info, "language", "") or ""
    language_prob = float(getattr(info, "language_probability", 0.0) or 0.0)
    duration = float(getattr(info, "duration", 0.0) or 0.0)
    return _finish(segments, language, language_prob, duration, "local-fast", log=log)


def transcribe_window(
    wav_path: str | Path,
    t0: float,
    t1: float,
    model_name: str | None = None,
    language: str | None = None,
    log=print,
) -> list[dict]:
    """Transcribe solo el tramo [t0, t1] con marcas de palabra (tiempos absolutos)."""
    import numpy as np

    model = _load_model(model_name, log=log)
    audio = _read_wav(wav_path)
    sr = 16000.0
    i0 = max(0, int(round(t0 * sr)))
    i1 = min(int(audio.size), int(round(t1 * sr)))
    if i1 - i0 < int(0.4 * sr):
        return []
    chunk = np.ascontiguousarray(audio[i0:i1])
    kwargs: dict = {
        "beam_size": 5,
        "word_timestamps": True,
        "vad_filter": True,
        "vad_parameters": {"min_silence_duration_ms": 300},
        "condition_on_previous_text": False,
    }
    lang = (language or "").strip().lower()
    if len(lang) >= 2:
        kwargs["language"] = lang[:2]
    segments_iter, _info = model.transcribe(chunk, **kwargs)
    offset = i0 / sr
    out = []
    for seg in _collect_segments(segments_iter):
        seg["start"] = round(seg["start"] + offset, 3)
        seg["end"] = round(seg["end"] + offset, 3)
        for w in seg["words"]:
            w["start"] = round(w["start"] + offset, 3)
            w["end"] = round(w["end"] + offset, 3)
        out.append(seg)
    return out


def merge_segments(transcript: dict, window_segments: list[dict], t0: float, t1: float) -> dict:
    """Sustituye los segmentos dentro de [t0, t1] por la versión con palabras."""
    kept = []
    for s in transcript.get("segments", []):
        mid = (float(s["start"]) + float(s["end"])) / 2.0
        if mid < t0 - 0.02 or mid > t1 + 0.02:
            kept.append(s)
    merged = sorted(kept + list(window_segments), key=lambda s: float(s["start"]))
    out = dict(transcript)
    out["segments"] = merged
    return out


def add_window_words(
    transcript: dict,
    wav_path: str | Path,
    t0: float,
    t1: float,
    log=print,
) -> dict:
    """Garantiza palabras con tiempos dentro de [t0, t1] (solo si faltan)."""
    has_words = any(
        s.get("words")
        for s in transcript.get("segments", [])
        if float(s["end"]) > t0 + 0.15 and float(s["start"]) < t1 - 0.15
    )
    if has_words:
        return transcript
    segs = transcribe_window(
        wav_path,
        max(0.0, t0 - 0.25),
        t1 + 0.25,
        language=transcript.get("language"),
        log=log,
    )
    if segs:
        transcript = merge_segments(transcript, segs, t0 - 0.25, t1 + 0.25)
        log(f"Palabras con tiempos añadidas para {t0:.1f}-{t1:.1f}s ({len(segs)} segmentos).")
    return transcript


# --------------------------- Gemini (opcional) ---------------------------


def _duration_seconds(value) -> float:
    """Convierte '4.640s', '4.64s', {'seconds': '4', 'nanos': 640000000} o número a segundos."""
    if value is None:
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, dict):
        try:
            return float(value.get("seconds", 0) or 0) + float(value.get("nanos", 0) or 0) / 1e9
        except Exception:
            return 0.0
    text = str(value).strip().lower().rstrip("s")
    try:
        return float(text)
    except Exception:
        return 0.0


def _gemini_post(api_key: str, model: str, payload: dict, log=print) -> dict:
    import httpx

    url = f"{GEMINI_API}/models/{model}:generateContent"
    last_exc: Exception | None = None
    for attempt in range(4):
        try:
            with httpx.Client(timeout=300.0) as client:
                resp = client.post(
                    url,
                    headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                    json=payload,
                )
            if resp.status_code in (429, 500, 502, 503, 504):
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
            if resp.status_code >= 400:
                # Error del pedido (clave, modelo, formato): reintentar no sirve
                raise ValueError(f"HTTP {resp.status_code}: {resp.text[:300]}") from None
            return resp.json()
        except ValueError:
            raise
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt < 3:
                wait = 2 ** (attempt + 1)
                log(f"Gemini reintento ({attempt + 1}/4) en {wait}s: {exc}")
                time.sleep(wait)
    raise RuntimeError(f"Gemini falló: {last_exc}")


def _chunk_audio(audio_path: Path, out_dir: Path, t0: float, length: float, index: int) -> Path:
    from .probe import ffmpeg_bin

    out = out_dir / f"gchunk_{index:02d}.m4a"
    cmd = [
        ffmpeg_bin(),
        "-y",
        "-v",
        "error",
        "-ss",
        f"{t0:.2f}",
        "-t",
        f"{length:.2f}",
        "-i",
        str(audio_path),
        "-vn",
        "-ac",
        "1",
        "-c:a",
        "aac",
        "-b:a",
        "48k",
        "-movflags",
        "+faststart",
        str(out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
    if proc.returncode != 0 or not out.exists() or out.stat().st_size == 0:
        raise RuntimeError(f"No se pudo preparar el trozo de audio para Gemini: {proc.stderr.strip()[:200]}")
    return out


def _parse_gemini_response(data: dict, start: float, length: float, langs: Counter) -> tuple[list[dict], int]:
    """Convierte la respuesta de gemini-transcribe-1 en segmentos con palabras y tiempos absolutos."""
    cands = data.get("candidates") or []
    if not cands:
        raise RuntimeError(f"respuesta sin candidatos: {str(data)[:200]}")
    parts = (cands[0].get("content") or {}).get("parts") or []
    segments: list[dict] = []
    missing_words = 0
    cursor = start
    for part in parts:
        tx = part.get("audioTranscription") or {}
        text = (tx.get("text") or part.get("text") or "").strip()
        words = []
        for w in tx.get("words") or []:
            if not isinstance(w, dict):
                continue
            word = str(w.get("word") or "").strip()
            if not word:
                continue
            ws = start + _duration_seconds(w.get("startOffset"))
            we = start + _duration_seconds(w.get("endOffset"))
            if we <= ws:
                we = ws + 0.12
            words.append({"start": round(ws, 3), "end": round(we, 3), "word": word, "prob": 1.0})
        if tx.get("languageCode"):
            langs[str(tx["languageCode"])] += 1
        if not text and not words:
            continue
        if words:
            words.sort(key=lambda x: x["start"])
            s_start, s_end = words[0]["start"], max(w["end"] for w in words)
            cursor = s_end
        else:
            missing_words += 1
            s_start = cursor
            s_end = min(start + length, cursor + max(1.0, 0.35 * len(text.split())))
            cursor = s_end
        segments.append(
            {"start": round(s_start, 3), "end": round(s_end, 3), "text": text, "words": words}
        )
    return segments, missing_words


def gemini_transcribe(audio_path: str | Path, duration: float, log=print, cancelled=None) -> dict | None:
    """Transcribe con gemini-transcribe-1 (capa gratuita). Devuelve None si no está disponible."""
    api_key = config.GEMINI_API_KEY
    if not api_key or not config.GEMINI_TRANSCRIBE:
        return None
    model = config.GEMINI_TRANSCRIBE_MODEL or "gemini-transcribe-1"
    audio_path = Path(audio_path)
    duration = float(duration or 0.0)
    if duration <= 0:
        return None
    chunk_len = max(120.0, float(config.GEMINI_TRANSCRIBE_CHUNK))
    n_chunks = int(duration // chunk_len) + (1 if duration % chunk_len > 1.0 else 0)
    log(f"Transcribiendo con Gemini '{model}' en {n_chunks} trozo(s) de {chunk_len:.0f}s...")
    t0_wall = time.time()
    out_dir = audio_path.parent
    segments: list[dict] = []
    langs: Counter = Counter()
    ok_chunks = 0
    missing_words = 0
    import concurrent.futures as cf

    def _do_chunk(i: int):
        start = i * chunk_len
        length = min(chunk_len, max(0.5, duration - start))
        chunk_path = _chunk_audio(audio_path, out_dir, start, length, i)
        try:
            data_b64 = base64.b64encode(chunk_path.read_bytes()).decode("ascii")
            payload = {
                "contents": [{"parts": [{"inlineData": {"mimeType": "audio/m4a", "data": data_b64}}]}],
                "generationConfig": {"audioTranscriptionConfig": {"wordTimestamp": True}},
            }
            data = _gemini_post(api_key, model, payload, log=log)
            chunk_segments, chunk_missing = _parse_gemini_response(data, start, length, langs)
            if not chunk_segments:
                raise RuntimeError("trozo sin texto")
            log(
                f"Gemini trozo {i + 1}/{n_chunks} listo ({len(chunk_segments)} partes, "
                f"{time.time() - t0_wall:.0f}s)"
            )
            return chunk_segments, chunk_missing
        finally:
            try:
                chunk_path.unlink(missing_ok=True)
            except Exception:
                pass

    workers = max(1, min(n_chunks, config.GEMINI_TRANSCRIBE_WORKERS))
    results: dict[int, tuple[list[dict], int]] = {}
    pool = cf.ThreadPoolExecutor(max_workers=workers)
    futures = [pool.submit(_do_chunk, i) for i in range(n_chunks)]
    try:
        for fut in cf.as_completed(futures):
            idx = futures.index(fut)
            results[idx] = fut.result()
            if cancelled is not None and cancelled():
                raise RuntimeError("Transcripción cancelada por el usuario.")
    except Exception:
        for fut in futures:
            fut.cancel()
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown(wait=True)
    for i in range(n_chunks):
        if i in results:
            segs, miss = results[i]
            segments.extend(segs)
            missing_words += miss
            ok_chunks += 1
    if ok_chunks == 0:
        raise RuntimeError("Gemini no devolvió transcripción")
    if ok_chunks < n_chunks:
        log(f"Aviso: Gemini transcribió {ok_chunks}/{n_chunks} trozos; se usará Whisper local.")
        return None
    if missing_words > 0.3 * max(1, len(segments)):
        log("Aviso: Gemini no devolvió tiempos de palabra suficientes; se usará Whisper local.")
        return None
    segments.sort(key=lambda s: s["start"])
    lang_code = langs.most_common(1)[0][0] if langs else ""
    language = lang_code[:2].lower() if lang_code else ""
    transcript = {
        "language": language,
        "language_probability": 1.0 if language else 0.0,
        "duration": duration,
        "engine": "gemini",
        "segments": segments,
    }
    all_words = [w for s in segments for w in s["words"]]
    log(
        f"Transcripción lista (gemini): {len(segments)} segmentos, {len(all_words)} palabras, "
        f"idioma '{lang_code or '?'}' en {time.time() - t0_wall:.0f}s."
    )
    return transcript
