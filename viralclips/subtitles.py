"""Generación de subtítulos ASS (subtítulos palabra a palabra + texto de gancho)."""

from __future__ import annotations

from . import config


def ass_time(t: float) -> str:
    t = max(0.0, t)
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = t % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def _esc(text: str) -> str:
    # ASS trata { } como etiquetas y \N como salto de línea
    text = text.replace("\\", " ")
    text = text.replace("{", "(").replace("}", ")")
    return text


def _wrap(text: str, max_chars: int, max_lines: int = 2) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        candidate = (cur + " " + w).strip()
        if cur and len(candidate) > max_chars:
            lines.append(cur)
            cur = w
        else:
            cur = candidate
    if cur:
        lines.append(cur)
    if len(lines) > max_lines:
        # Unir el desbordamiento en la última línea
        lines = lines[: max_lines - 1] + [" ".join(lines[max_lines - 1 :])]
    return lines


def wrap_hook(hook: str, max_chars: int = 15, max_lines: int = 3) -> list[str]:
    hook = " ".join((hook or "").split())
    return _wrap(hook, max_chars, max_lines) if hook else []


def clip_words(transcript: dict, t0: float, t1: float) -> list[dict]:
    """Palabras dentro de [t0, t1] con tiempos relativos al clip."""
    out: list[dict] = []
    for seg in transcript.get("segments", []):
        for w in seg.get("words", []):
            start = float(w["start"])
            end = float(w["end"])
            if end <= t0 + 0.02 or start >= t1 - 0.02:
                continue
            word = (w.get("word") or "").strip()
            if not word:
                continue
            rel_start = max(0.0, start - t0)
            rel_end = min(t1 - t0, end - t0)
            if rel_end - rel_start < 0.04:
                rel_end = rel_start + 0.12
            out.append({"start": rel_start, "end": rel_end, "word": word})
    # Ordenar y evitar solapes
    out.sort(key=lambda x: x["start"])
    for i in range(1, len(out)):
        if out[i]["start"] < out[i - 1]["end"]:
            out[i]["start"] = out[i - 1]["end"]
            if out[i]["end"] <= out[i]["start"]:
                out[i]["end"] = out[i]["start"] + 0.1
    return out


def chunk_words(words: list[dict], max_words: int = 4, max_chars: int = 26, pause_split: float = 0.65) -> list[dict]:
    """Agrupa palabras en bloques cortos de subtítulo."""
    chunks: list[dict] = []
    cur: list[dict] = []
    for w in words:
        boundary = ".,!?…:;" in w["word"]
        if cur:
            pause = w["start"] - cur[-1]["end"]
            char_count = sum(len(x["word"]) + 1 for x in cur)
            if (
                len(cur) >= max_words
                or char_count + len(w["word"]) > max_chars
                or pause > pause_split
                or cur[-1]["word"].endswith((".", "!", "?", "…"))
            ):
                chunks.append(_make_chunk(cur))
                cur = []
        cur.append(w)
        if boundary and len(cur) >= 2:
            chunks.append(_make_chunk(cur))
            cur = []
    if cur:
        chunks.append(_make_chunk(cur))
    return chunks


def _make_chunk(words: list[dict]) -> dict:
    text = " ".join(w["word"] for w in words).strip().upper()
    return {"start": words[0]["start"], "end": max(w["end"] for w in words), "text": text}


def build_ass(
    transcript: dict,
    t0: float,
    t1: float,
    hook: str,
    caption_font: str | None = None,
    hook_font: str | None = None,
    chunks: list[dict] | None = None,
) -> str:
    """Devuelve el contenido de un archivo .ass con subtítulos y gancho.

    `chunks` permite pasar bloques ya preparados (tiempos relativos al clip y texto final, por
    ejemplo traducido). Si es None, se calculan desde las palabras de la transcripción.
    """
    duration = max(0.5, t1 - t0)
    cap_font = caption_font or config.CAPTION_FONT
    hk_font = hook_font or config.HOOK_FONT
    words = clip_words(transcript, t0, t1)
    if chunks is None:
        chunks = chunk_words(words)

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {config.TARGET_W}
PlayResY: {config.TARGET_H}
WrapStyle: 2
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Caption,{cap_font},78,&H00FFFFFF,&H0000D4FF,&H00000000,&H99000000,-1,0,0,0,100,100,0,0,1,7,3,2,55,55,470,1
Style: Hook,{hk_font},88,&H0000D4FF,&H0000FFFFFF,&H00000000,&H99000000,-1,0,0,0,100,100,2,0,1,10,4,8,70,70,170,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: list[str] = []

    # Gancho arriba durante los primeros 3.8 segundos
    hook_text = " ".join((hook or "").split()).upper()
    if hook_text:
        lines = wrap_hook(hook_text)
        if lines:
            hook_end = min(3.8, duration)
            text = r"{\fad(120,280)\fscx88\fscy88\t(0,110,\fscx100\fscy100)}" + r"\N".join(_esc(l) for l in lines)
            events.append(f"Dialogue: 1,{ass_time(0.05)},{ass_time(hook_end)},Hook,,0,0,0,,{text}")

    # Subtítulos por bloques, con pequeño pop de entrada
    for i, c in enumerate(chunks):
        start = max(0.0, c["start"] - 0.04)
        end = min(duration, max(c["end"] + 0.12, start + 0.35))
        if c["start"] > duration:
            break
        # No dejar que un bloque pise al siguiente (se verían dos subtítulos a la vez)
        if i + 1 < len(chunks):
            next_start = max(0.0, chunks[i + 1]["start"] - 0.04)
            if end > next_start:
                end = max(start + 0.05, next_start - 0.01)
        lines = _wrap(c["text"], 17, 2)
        text = r"{\an2\fscx92\fscy92\t(0,90,\fscx100\fscy100)}" + r"\N".join(_esc(l) for l in lines)
        events.append(f"Dialogue: 0,{ass_time(start)},{ass_time(end)},Caption,,0,0,0,,{text}")

    # Si no hubo palabras (raro): mostrar una nota discreta
    if not chunks and words == []:
        pass
    return header + "\n".join(events) + "\n"
