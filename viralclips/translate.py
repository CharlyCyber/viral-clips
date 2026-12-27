"""Traducción de subtítulos con Gemini (capa gratuita), manteniendo los tiempos.

El texto se traduce por bloques ya cortados (cada uno con su inicio y fin): así los subtítulos
traducidos conservan exactamente los mismos tiempos que los originales.
"""

from __future__ import annotations

import json
import re
import time

from . import config
from .analyze import gemini_text

try:
    import httpx
except Exception:  # pragma: no cover
    httpx = None

# Errores pasajeros de Gemini: conviene reintentar el mismo lote
_TRANSIENT_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
_RETRY_DELAYS = (2, 5, 12, 20)
_BATCH_SIZE = 50


def _is_transient(exc: Exception) -> bool:
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status in _TRANSIENT_STATUS:
        return True
    return httpx is not None and isinstance(exc, (httpx.TimeoutException, httpx.TransportError))

LANG_NAMES = {"es": "español", "en": "inglés"}
ALIASES = {
    "es": "es",
    "esp": "es",
    "español": "es",
    "espanol": "es",
    "spanish": "es",
    "en": "en",
    "eng": "en",
    "inglés": "en",
    "ingles": "en",
    "english": "en",
}


def normalize_lang(value) -> str:
    """Devuelve 'original', 'es' o 'en'."""
    return ALIASES.get(str(value or "").strip().lower(), "original")


def _extract(text: str) -> list[str]:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
    except Exception:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("La IA no devolvió JSON válido")
        data = json.loads(text[start : end + 1])
    items = data.get("translations") if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise ValueError("La IA no devolvió traducciones")
    return [str(x) for x in items]


def translate_texts(texts: list[str], target: str, log=print) -> list[str] | None:
    """Traduce una lista de textos manteniendo el orden. Devuelve None (y avisa) si falla."""
    target = normalize_lang(target)
    if target not in LANG_NAMES or not texts:
        return None
    if not config.GEMINI_API_KEY:
        log("Traducción no disponible: falta GEMINI_API_KEY; los subtítulos quedan en el idioma original.")
        return None
    out: list[str] = []
    for start in range(0, len(texts), _BATCH_SIZE):
        batch = texts[start : start + _BATCH_SIZE]
        numbered = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(batch))
        prompt = (
            f"Traduce al {LANG_NAMES[target]} estos subtítulos de un clip vertical. "
            "Cada línea numerada es un subtítulo independiente y están en orden. "
            "Conserva el sentido, el tono y la concisión (deben caber en dos líneas cortas). "
            "No expliques nada y no juntes líneas. "
            f'Devuelve SOLO JSON válido con esta forma: {{"translations": ["texto 1", "texto 2"]}} '
            f"con exactamente {len(batch)} elementos en el mismo orden.\n\nLÍNEAS:\n{numbered}"
        )
        res: list[str] | None = None
        last_err = ""
        for attempt in range(1 + len(_RETRY_DELAYS)):
            try:
                res = _extract(gemini_text(prompt))
                if len(res) != len(batch):
                    raise ValueError(f"llegó incompleta ({len(res)} de {len(batch)})")
                break
            except Exception as exc:  # noqa: BLE001
                res = None
                last_err = (str(exc).splitlines() or [exc.__class__.__name__])[0][:120]
                retryable = _is_transient(exc) or isinstance(exc, ValueError)
                if retryable and attempt < len(_RETRY_DELAYS):
                    delay = _RETRY_DELAYS[attempt]
                    log(f"Gemini dio un error pasajero ({last_err}); reintento en {delay} s...")
                    time.sleep(delay)
                    continue
                break
        if res is None:
            log(f"La traducción con Gemini falló ({last_err}); los subtítulos quedan en el idioma original.")
            return None
        out.extend(x.strip() for x in res)
    return out
