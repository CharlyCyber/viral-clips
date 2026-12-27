"""Selección de los 2 mejores momentos del video.

Motor local (siempre disponible, gratis):
  - puntúa ventanas de 18-55 s alineadas con frases
  - señales de texto (preguntas, exclamaciones, palabras gancho, cifras, ritmo, muletillas)
  - señales de audio (energía y variación de volumen)
Mejora opcional con IA (si hay GEMINI_API_KEY o LLM_BASE_URL):
  - un modelo propone y ordena los momentos; si falla, se usa el motor local.
"""

from __future__ import annotations

import json
import math
import re
import wave
from pathlib import Path

import numpy as np

from . import config

try:
    import httpx
except Exception:  # pragma: no cover
    httpx = None

# --------------------------- Palabras gancho ---------------------------

HOOK_WORDS = {
    # Español
    "secreto", "secretos", "nadie", "nunca", "siempre", "error", "errores", "verdad", "mentira",
    "dinero", "gratis", "rapido", "rápido", "mejor", "peor", "truco", "trucos", "increible",
    "increíble", "brutal", "imagina", "mira", "atencion", "atención", "importante", "clave",
    "resultado", "cambio", "cambió", "perdi", "perdí", "gane", "gané", "fracaso", "exito", "éxito",
    "consejo", "consejos", "peligro", "miedo", "amor", "odio", "sorpresa", "dato", "prueba",
    "historia", "gratis", "ahorra", "ahorrar", "ganar", "viral", "bomba", "impacto", "descubre",
    "nadie sabe", "no sabes", "tienes que", "debes", "evita", "deja de", "por que", "por qué",
    "como", "cómo", "que pasa", "qué pasa", "esto", "aqui", "aquí", "ahora", "hoy", "gente",
    "millones", "secreto", "revelo", "cambia", "funciona", "real", "realidad", "miente",
    # Inglés
    "secret", "nobody", "never", "always", "mistake", "mistakes", "truth", "lie", "money", "free",
    "fast", "best", "worst", "hack", "insane", "crazy", "imagine", "look", "attention", "important",
    "key", "result", "changed", "lost", "won", "failure", "success", "tip", "tips", "danger",
    "fear", "surprise", "fact", "proof", "story", "viral", "shocking", "discover", "you need",
    "stop", "avoid", "why", "how", "what happens", "million", "billion", "reveal", "works",
    "actually", "really", "warning", "warning",
}

FILLER_WORDS = {
    "eh", "ehh", "em", "emm", "mmm", "este", "bueno", "o sea", "pues", "like", "um", "uh", "uhh",
    "you know", "i mean", "kind of", "sort of", "digamos", "vale",
}

STRONG_OPENERS = (
    "nadie", "nunca", "siempre", "el secreto", "la verdad", "esto", "si quieres", "deja de",
    "no hagas", "no cometas", "mira", "imagina", "atención", "atencion", "escucha",
    "how ", "why ", "the secret", "the truth", "stop ", "never ", "nobody ", "listen",
)

_WORD_RE = re.compile(r"[a-záéíóúüñç]+", re.IGNORECASE)
_HOOK_PHRASES = [w for w in HOOK_WORDS if " " in w]
_HOOK_SINGLES = {w for w in HOOK_WORDS if " " not in w}


# --------------------------- Audio ---------------------------

def rms_envelope(wav_path: str | Path, hop_seconds: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve (tiempos, rms 0..1) del audio."""
    try:
        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate()
            n = wf.getnframes()
            raw = wf.readframes(n)
    except Exception:
        return np.array([0.0]), np.array([0.0])
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    if audio.size == 0:
        return np.array([0.0]), np.array([0.0])
    audio /= 32768.0
    hop = max(1, int(sr * hop_seconds))
    count = max(1, audio.size // hop)
    trimmed = audio[: count * hop].reshape(count, hop)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12)
    ref = float(np.percentile(rms, 95)) or float(rms.max()) or 1.0
    env = np.clip(rms / ref, 0.0, 1.0)
    times = np.arange(count) * hop_seconds
    return times, env


def _window_audio_score(times: np.ndarray, env: np.ndarray, start: float, end: float) -> dict:
    mask = (times >= start) & (times <= end)
    if not np.any(mask):
        return {"level": 0.5, "dynamics": 0.5, "score": 10.0}
    seg = env[mask]
    level = float(seg.mean())
    dynamics = float(seg.std()) * 2.0 + float(np.percentile(seg, 90) - np.percentile(seg, 10))
    dynamics = min(1.0, dynamics)
    score = 20.0 * (0.35 * level + 0.65 * dynamics)
    return {"level": round(level, 3), "dynamics": round(dynamics, 3), "score": round(score, 2)}


# --------------------------- Frases ---------------------------

def build_sentences(transcript: dict) -> list[dict]:
    """Agrupa palabras en frases usando puntuación y pausas."""
    words = [w for s in transcript.get("segments", []) for w in s.get("words", [])]
    if not words:
        return [
            {"start": float(s["start"]), "end": float(s["end"]), "text": s["text"], "words": []}
            for s in transcript.get("segments", [])
            if s.get("text")
        ]
    sentences: list[dict] = []
    current: list[dict] = []
    for i, w in enumerate(words):
        if current and w["start"] - current[-1]["end"] > 0.75:
            sentences.append(_make_sentence(current))
            current = []
        current.append(w)
        text = w["word"].strip()
        if re.search(r"[.!?…]$", text) or (i + 1 < len(words) and words[i + 1]["start"] - w["end"] > 0.75):
            sentences.append(_make_sentence(current))
            current = []
    if current:
        sentences.append(_make_sentence(current))
    return [s for s in sentences if s["text"]]


def _make_sentence(words: list[dict]) -> dict:
    return {
        "start": float(words[0]["start"]),
        "end": float(words[-1]["end"]),
        "text": " ".join(w["word"].strip() for w in words).strip(),
        "words": words,
    }


# --------------------------- Ventanas candidatas ---------------------------

def _candidate_windows(
    sentences: list[dict], duration: float, min_len: float = 18.0, max_len: float = 55.0, target: float = 34.0
) -> list[dict]:
    if not sentences:
        return []
    total_end = max(sentences[-1]["end"], duration)
    if total_end <= min_len + 3:
        return [
            {
                "start": max(0.0, sentences[0]["start"]),
                "end": min(total_end, duration or total_end),
                "text": " ".join(s["text"] for s in sentences),
                "sentences": list(range(len(sentences))),
            }
        ]
    windows: list[dict] = []
    n = len(sentences)
    for i in range(n):
        best = None
        for j in range(i, n):
            start = sentences[i]["start"]
            end = sentences[j]["end"]
            length = end - start
            if length > max_len:
                break
            if length < min_len:
                continue
            # Preferir la duración más cercana al objetivo dentro del rango
            dist = abs(length - target)
            if best is None or dist < best[0]:
                best = (dist, i, j, start, end, length)
        if best is not None:
            _, i2, j2, start, end, length = best
            windows.append(
                {
                    "start": round(max(0.0, start), 2),
                    "end": round(min(duration or end, end), 2),
                    "text": " ".join(s["text"] for s in sentences[i2 : j2 + 1]),
                    "sentences": list(range(i2, j2 + 1)),
                    "first_sentence": sentences[i2]["text"],
                }
            )
    # Deduplicar ventanas idénticas
    seen = set()
    unique = []
    for w in windows:
        key = (w["start"], w["end"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(w)
    return unique


# --------------------------- Puntuación local ---------------------------

def _score_window(win: dict, sentences: list[dict], times: np.ndarray, env: np.ndarray) -> dict:
    text = win["text"]
    low = text.lower()
    tokens = _WORD_RE.findall(low)
    word_count = max(1, len(tokens))
    length = max(1.0, win["end"] - win["start"])
    wps = word_count / length

    exclam = text.count("!")
    quest = text.count("?")
    digits = len(re.findall(r"\d", text))
    hook_hits = sum(1 for t in tokens if t in _HOOK_SINGLES)
    hook_hits += sum(low.count(p) for p in _HOOK_PHRASES)
    filler_hits = sum(low.count(f) for f in FILLER_WORDS)
    first = (win.get("first_sentence") or text).lower()

    text_score = 0.0
    # Preguntas y exclamaciones abren bucles de atención
    text_score += min(18.0, quest * 9.0 + exclam * 6.0)
    # Palabras gancho, normalizado por densidad
    density = hook_hits / max(1.0, word_count / 20.0)  # por 20 palabras
    text_score += min(26.0, density * 5.0)
    # Cifras / datos concretos
    text_score += min(8.0, digits * 2.0)
    # Apertura fuerte de la primera frase
    if "?" in first or any(first.lstrip("¡¿\"' ").startswith(op) for op in STRONG_OPENERS):
        text_score += 8.0
    if any(t in _HOOK_SINGLES for t in _WORD_RE.findall(first)):
        text_score += 4.0
    # Ritmo de habla cómodo (2.0 - 3.6 palabras/s)
    if 1.9 <= wps <= 3.8:
        text_score += 6.0
    elif wps < 1.2:
        text_score -= 4.0
    # Muletillas / relleno
    text_score -= min(10.0, filler_hits * 1.5)
    # Duración ideal 25-42 s
    len_fit = max(0.0, 10.0 - abs(length - 33.0) * 0.45)
    text_score = max(0.0, min(70.0, text_score))

    audio = _window_audio_score(times, env, win["start"], win["end"])
    total = max(0.0, min(100.0, text_score + audio["score"] * 0.75 + len_fit * 0.9))
    return {
        "score": round(total, 1),
        "text_score": round(text_score, 1),
        "audio": audio,
        "len_fit": round(len_fit, 1),
        "wps": round(wps, 2),
        "hook_hits": hook_hits,
        "questions": quest,
        "exclamations": exclam,
    }


def _overlap_ratio(a: dict, b: dict) -> float:
    inter = max(0.0, min(a["end"], b["end"]) - max(a["start"], b["start"]))
    shorter = max(0.1, min(a["end"] - a["start"], b["end"] - b["start"]))
    return inter / shorter


def _pick_non_overlapping(candidates: list[dict], n: int, max_overlap: float = 0.25) -> list[dict]:
    picked: list[dict] = []
    for c in sorted(candidates, key=lambda x: x["score"], reverse=True):
        if all(_overlap_ratio(c, p) <= max_overlap for p in picked):
            picked.append(c)
        if len(picked) >= n:
            break
    if len(picked) < n:
        # Rellenar con las siguientes mejores (permitiendo solape parcial)
        for c in sorted(candidates, key=lambda x: x["score"], reverse=True):
            if c in picked:
                continue
            picked.append(c)
            if len(picked) >= n:
                break
    return sorted(picked, key=lambda x: x["start"])


def _clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text


def make_title(text: str, max_chars: int = 72) -> str:
    text = _clean_text(text)
    # Cortar en fin de frase si ya es corta
    m = re.split(r"(?<=[.!?])\s+", text)
    title = m[0] if m else text
    title = title.strip(" .,;:-")
    if len(title) > max_chars:
        title = title[:max_chars].rsplit(" ", 1)[0].rstrip(",;:-") + "…"
    if title:
        title = title[0].upper() + title[1:]
    return title or "Momento destacado"


def make_hook(text: str, max_chars: int = 42) -> str:
    """Gancho corto y editable a partir de la primera frase del clip."""
    text = _clean_text(text)
    if not text:
        return "MIRA ESTO"
    # Quitar muletillas iniciales
    parts = text.split()
    while parts and _WORD_RE.findall(parts[0].lower())[:1] and _WORD_RE.findall(parts[0].lower())[0] in {
        "eh", "ehh", "em", "emm", "mmm", "este", "bueno", "pues", "um", "uh", "like", "so", "well", "ok", "okay",
    }:
        parts.pop(0)
    text = " ".join(parts) if parts else text
    # Cortar en límite de frase o de palabras
    first = re.split(r"(?<=[.!?])\s+", text)[0].strip(" .,;:-¡!¿?\"'")
    candidate = first
    if len(candidate) < 12 and len(text) > len(first):
        candidate = text[: max_chars + 8]
    if len(candidate) > max_chars:
        candidate = candidate[:max_chars].rsplit(" ", 1)[0].rstrip(",;:-")
    candidate = candidate.strip(" .,;:-¡!¿?\"'")
    return (candidate or "MIRA ESTO").upper()


def _finalize_moment(raw: dict, transcript_sentences: list[dict], source: str, idx: int) -> dict:
    start = float(raw["start"])
    end = float(raw["end"])
    text = raw.get("text")
    # Recortar a frases reales de la transcripción dentro del rango
    inside = [s for s in transcript_sentences if s["end"] > start + 0.1 and s["start"] < end - 0.1]
    if inside:
        start = min(start, inside[0]["start"])
        end = max(end, inside[-1]["end"])
        if not text:
            text = " ".join(s["text"] for s in inside)
    text = _clean_text(text or "")
    title = _clean_text(raw.get("title") or "") or make_title(text)
    hook = (raw.get("hook") or "").strip().upper() or make_hook(text)
    score = float(raw.get("score") or 0.0)
    return {
        "index": idx,
        "start": round(max(0.0, start), 2),
        "end": round(end, 2),
        "duration": round(end - max(0.0, start), 2),
        "score": round(max(0.0, min(100.0, score)), 1),
        "title": title,
        "hook": hook,
        "reason": _clean_text(raw.get("reason") or ""),
        "text": text,
        "source": source,
        "signals": raw.get("signals") or {},
    }


# --------------------------- IA opcional ---------------------------

def _extract_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except Exception:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return json.loads(text[start : end + 1])
    raise ValueError("La IA no devolvió JSON válido")


def _build_prompt(transcript: dict, sentences: list[dict], n: int, max_chars: int = 140000) -> str:
    lines = [f"[{s['start']:.1f} - {s['end']:.1f}] {s['text']}" for s in sentences]
    total_chars = sum(len(l) + 1 for l in lines)
    if total_chars > max_chars and len(lines) > 40:
        # Video muy largo: conservar frases repartidas por toda la transcripción
        stride = total_chars / max_chars
        kept, acc = [], 0.0
        for i, line in enumerate(lines):
            acc += 1.0
            if acc >= stride or i == len(lines) - 1:
                kept.append(line)
                acc = 0.0
        lines = kept
    transcript_text = "\n".join(lines)
    lang = transcript.get("language") or "del video"
    return (
        "Eres un editor de clips virales para TikTok, Reels y YouTube Shorts.\n"
        f"Lee la transcripción con marcas de tiempo (en segundos) y elige los {max(n, 2)} momentos "
        "con MÁS potencial de vistas. Cada momento debe durar entre 18 y 55 segundos, empezar con "
        "una frase que enganche y terminar con una idea completa. No repitas momentos.\n"
        f"Escribe title, hook y reason en el idioma de la transcripción ({lang}).\n"
        "hook: frase corta en MAYÚSCULAS de 4 a 8 palabras para poner arriba en el video.\n"
        "Devuelve SOLO JSON válido con esta forma exacta:\n"
        '{"moments":[{"start":12.3,"end":47.0,"score":92,"title":"...","hook":"...","reason":"..."}]}\n'
        "Ordena de mayor a menor score (0-100).\n\n"
        "TRANSCRIPCIÓN:\n" + transcript_text
    )


def gemini_text(prompt: str) -> str:
    """Petición de texto a Gemini con un modelo Flash/Lite de la capa gratuita."""
    if httpx is None:
        raise RuntimeError("httpx no disponible")
    key = config.GEMINI_API_KEY
    base = "https://generativelanguage.googleapis.com/v1beta"
    model = config.GEMINI_MODEL
    # Modelos que no sirven para texto (voz, imagen, video, transcripción, embebidos...)
    bad_bits = (
        "tts", "live", "audio", "image", "imagen", "veo", "embed", "transcribe", "robotics",
        "computer", "native", "lyria", "magpie", "guardian", "diarization",
    )

    def rank(name: str) -> tuple:
        version = 0.0
        m = re.search(r"gemini-(\d+(?:\.\d+)?)", name)
        if m:
            try:
                version = float(m.group(1))
            except ValueError:
                version = 0.0
        is_preview = any(x in name for x in ("preview", "exp", "experimental"))
        lite = "flash-lite" in name
        return (1 if is_preview else 0, 0 if lite else 1, -version, len(name))

    with httpx.Client(timeout=240.0) as client:
        if not model:
            r = client.get(f"{base}/models", params={"key": key, "pageSize": 400})
            r.raise_for_status()
            models = [
                m["name"].split("/")[-1]
                for m in r.json().get("models", [])
                if "generateContent" in (m.get("supportedGenerationMethods") or [])
                and "flash" in m.get("name", "")
                and "thinking" not in m.get("name", "")
                and not any(bit in m.get("name", "").lower() for bit in bad_bits)
            ]
            models.sort(key=rank)
            if not models:
                raise RuntimeError("No se encontró un modelo Flash en tu clave de Gemini")
            model = models[0]
        resp = client.post(
            f"{base}/models/{model}:generateContent",
            headers={"x-goog-api-key": key},
            json={
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.3, "responseMimeType": "application/json"},
            },
        )
        resp.raise_for_status()
        data = resp.json()
    parts = data["candidates"][0]["content"]["parts"]
    return "".join(p.get("text", "") for p in parts)


def _ai_gemini(prompt: str) -> str:
    return gemini_text(prompt)


def _ai_openai_compatible(prompt: str) -> str:
    if httpx is None:
        raise RuntimeError("httpx no disponible")
    base = config.LLM_BASE_URL
    headers = {"Content-Type": "application/json"}
    if config.LLM_API_KEY:
        headers["Authorization"] = f"Bearer {config.LLM_API_KEY}"
    model = config.LLM_MODEL
    with httpx.Client(timeout=240.0) as client:
        if not model:
            r = client.get(f"{base}/models", headers=headers)
            r.raise_for_status()
            ids = [m.get("id") for m in r.json().get("data", []) if m.get("id")]
            if not ids:
                raise RuntimeError("El servidor LLM no tiene modelos disponibles")
            model = ids[0]
        resp = client.post(
            f"{base}/chat/completions",
            headers=headers,
            json={
                "model": model,
                "temperature": 0.3,
                "messages": [
                    {"role": "system", "content": "Responde siempre con JSON válido y nada más."},
                    {"role": "user", "content": prompt},
                ],
            },
        )
        resp.raise_for_status()
        data = resp.json()
    return data["choices"][0]["message"]["content"]


def _ai_pick(transcript: dict, sentences: list[dict], n: int, log=print) -> list[dict] | None:
    engine = config.ai_engine_available()
    if engine == "local":
        return None
    prompt = _build_prompt(transcript, sentences, n)
    try:
        log(f"Consultando IA opcional ({engine}) para elegir los momentos...")
        raw_text = _ai_gemini(prompt) if engine == "gemini" else _ai_openai_compatible(prompt)
        data = _extract_json(raw_text)
        moments = data.get("moments") or data.get("clips") or []
        duration = float(transcript.get("duration") or sentences[-1]["end"])
        valid = []
        for m in moments:
            try:
                s = max(0.0, min(float(m["start"]), duration - 1.0))
                e = max(s + 1.0, min(float(m["end"]), duration))
            except Exception:
                continue
            if e - s < 6.0:
                continue
            valid.append(
                {
                    "start": s,
                    "end": e,
                    "score": float(m.get("score") or 0.0),
                    "title": str(m.get("title") or ""),
                    "hook": str(m.get("hook") or ""),
                    "reason": str(m.get("reason") or ""),
                }
            )
        valid.sort(key=lambda x: x["score"], reverse=True)
        picked = _pick_non_overlapping(valid, n)
        out = []
        for i, m in enumerate(picked):
            text = " ".join(
                s["text"] for s in sentences if s["end"] > m["start"] and s["start"] < m["end"]
            )
            m["text"] = text
            out.append(_finalize_moment(m, sentences, engine, i + 1))
        if len(out) == n:
            log(f"IA ({engine}) eligió {len(out)} momentos.")
            return out
        log(f"La IA ({engine}) devolvió solo {len(out)} momentos válidos; se completa con el motor local.")
        return out or None
    except Exception as exc:  # fallback silencioso al motor local
        log(f"IA opcional ({engine}) no disponible, se usa el motor local: {exc}")
        return None


# --------------------------- API principal ---------------------------

def select_moments(
    transcript: dict,
    wav_path: str | Path,
    n: int | None = None,
    use_ai: bool = True,
    log=print,
) -> list[dict]:
    """Devuelve los `n` mejores momentos ordenados por inicio."""
    n = n or config.CLIPS_PER_VIDEO
    sentences = build_sentences(transcript)
    if not sentences:
        raise RuntimeError("La transcripción no tiene texto utilizable.")
    duration = float(transcript.get("duration") or sentences[-1]["end"])
    times, env = rms_envelope(wav_path)
    windows = _candidate_windows(sentences, duration)
    scored: list[dict] = []
    for w in windows:
        sc = _score_window(w, sentences, times, env)
        item = dict(w)
        item.update(sc)
        scored.append(item)

    ai_moments = _ai_pick(transcript, sentences, n, log=log) if use_ai else None
    if ai_moments and len(ai_moments) >= n:
        # Complementar el score de la IA con su duración/coherencia si viene vacío
        for i, m in enumerate(sorted(ai_moments, key=lambda x: x["start"])):
            m["index"] = i + 1
        return sorted(ai_moments[:n], key=lambda x: x["start"])

    local = _pick_non_overlapping(scored, n)
    result = [
        _finalize_moment(
            {
                "start": w["start"],
                "end": w["end"],
                "score": w["score"],
                "title": make_title(w.get("first_sentence") or w["text"]),
                "hook": make_hook(w.get("first_sentence") or w["text"]),
                "reason": _reason_from_signals(w),
                "text": w["text"],
                "signals": {
                    "text_score": w["text_score"],
                    "audio": w["audio"],
                    "wps": w["wps"],
                    "hook_hits": w["hook_hits"],
                },
            },
            sentences,
            "local",
            i + 1,
        )
        for i, w in enumerate(local)
    ]
    if ai_moments:
        # La IA dio menos momentos que los pedidos: completar con locales sin duplicar
        for m in result:
            if len(ai_moments) >= n:
                break
            if all(_overlap_ratio(m, a) <= 0.25 for a in ai_moments):
                ai_moments.append(m)
    moments = ai_moments if ai_moments and len(ai_moments) >= n else result
    moments = sorted(moments, key=lambda x: x["start"])
    for i, m in enumerate(moments):
        m["index"] = i + 1
    if len(moments) < n:
        log(f"Aviso: el video solo permite {len(moments)} momento(s) sin solaparse.")
    return moments


def _reason_from_signals(w: dict) -> str:
    bits = []
    if w.get("questions"):
        bits.append("hace preguntas que abren un bucle de atención")
    if w.get("hook_hits"):
        bits.append(f"usa palabras de alto impacto ({w['hook_hits']})")
    audio = w.get("audio") or {}
    if audio.get("dynamics", 0) > 0.45:
        bits.append("tiene cambios de energía en el audio")
    if not bits:
        bits.append("es una idea completa y bien delimitada")
    return "; ".join(bits).capitalize() + "."
