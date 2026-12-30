"""Voz con IA: comentario breve con Gemini y narración con edge-tts (gratis, sin cuenta).

La voz se mezcla encima del audio original (que baja de volumen) al renderizar el clip.
"""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
from pathlib import Path

from . import config
from .analyze import gemini_text
from .probe import ffprobe_bin

LANG_NAMES = {"es": "español", "en": "inglés"}


def available() -> bool:
    try:
        import edge_tts  # noqa: F401

        return True
    except Exception:
        return False


def voice_lang_for(wanted_lang, source_lang) -> str:
    """Idioma de la voz: el de los subtítulos si es es/en; si no, el hablado; si no, inglés."""
    for lang in (wanted_lang, source_lang):
        code = (lang or "").strip().lower()[:2]
        if code in LANG_NAMES:
            return code
    return "en"


def _voice_name(lang: str) -> str:
    return config.VOICE_ES if lang == "es" else config.VOICE_EN


def _base_rate() -> int:
    m = re.search(r"[+-]?\d+", config.VOICE_RATE or "")
    return int(m.group(0)) if m else 0


def _duration(path: Path) -> float:
    out = subprocess.run(
        [ffprobe_bin(), "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    try:
        return float((out.stdout or "").strip())
    except Exception:
        return 0.0


def _clean(text: str) -> str:
    text = re.sub(r"^```(?:\w+)?\s*", "", (text or "").strip())
    text = re.sub(r"\s*```$", "", text)
    text = text.strip().strip('"').strip()
    return re.sub(r"\s+", " ", text)


def _extract_script(raw: str) -> str:
    """Si Gemini devuelve un objeto JSON, saca el texto del comentario."""
    txt = (raw or "").strip()
    if txt.startswith("{"):
        try:
            data = json.loads(txt)
        except Exception:
            data = None
        if isinstance(data, dict):
            for key in ("comentario", "texto", "text", "script", "guion", "narracion"):
                v = data.get(key)
                if isinstance(v, str) and v.strip():
                    return v.strip()
            for v in data.values():
                if isinstance(v, str) and v.strip():
                    return v.strip()
    return txt


def make_script(clip_text: str, lang: str, duration: float, hook: str = "", log=print) -> str | None:
    """Pide a Gemini un comentario breve para narrar encima del clip. Devuelve None si no hay IA."""
    if not config.GEMINI_API_KEY:
        log("Voz IA: falta GEMINI_API_KEY para escribir el comentario; el clip va sin voz.")
        return None
    clip_text = _clean(clip_text)
    if not clip_text:
        return None
    words = max(12, min(100, int(max(6.0, duration) * 2.1)))
    prompt = (
        "Eres guionista de Shorts y Reels. Escribe un comentario breve para narrar con voz encima de un clip. "
        f"El clip dura {duration:.0f} segundos y la narración debe durar eso: escribe unas {words} palabras. "
        f"Escribe SOLO el texto que se va a leer en voz alta, en {LANG_NAMES.get(lang, 'inglés')}, "
        "en tono cercano y con energía, sin muletillas, sin emojis, sin acotaciones y sin comillas. "
        "Empieza con una frase que enganche y cierra con una idea clara. No describas solo lo que se ve en "
        "pantalla: aporta contexto, opinión o un dato que haga el clip más interesante.\n"
        f"Gancho del clip: {hook or '(sin gancho)'}\n"
        f"Lo que se dice en el clip: {clip_text}"
    )
    try:
        script = _clean(_extract_script(gemini_text(prompt)))
    except Exception as exc:  # noqa: BLE001
        log(f"Voz IA: Gemini no pudo escribir el comentario ({str(exc).splitlines()[0][:120]}); el clip va sin voz.")
        return None
    if not script:
        return None
    if len(script) > 900:
        script = script[:900].rsplit(" ", 1)[0]
    return script


def _tts(text: str, voice: str, rate: int, out: Path) -> None:
    import edge_tts

    async def run() -> None:
        comm = edge_tts.Communicate(text, voice, rate=f"{rate:+d}%")
        await comm.save(str(out))

    asyncio.run(run())


def synthesize(
    script: str, lang: str, out_path: Path, max_duration: float | None = None, log=print
) -> tuple[Path, float]:
    """Genera el audio de la voz (mp3). Si se pasa del clip, lo regenera más rápido."""
    out = Path(out_path)
    voice = _voice_name(lang)
    rate = _base_rate()
    dur = 0.0
    for attempt in range(3):
        _tts(script, voice, rate, out)
        dur = _duration(out)
        if not max_duration or dur <= 0 or dur <= max_duration + 0.15 or attempt == 2:
            break
        speedup = dur / max(1.0, max_duration - 0.25)
        rate = min(70, int(rate * speedup) + 6)
        log(f"La voz dura {dur:.1f}s y el clip {max_duration:.1f}s; se acelera a {rate:+d}%.")
    return out, dur
