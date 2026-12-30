"""Render de clips con FFmpeg: recorte 9:16, subtítulos y gancho en una sola pasada."""

from __future__ import annotations

import subprocess
from pathlib import Path

from . import config, procs
from .probe import ffmpeg_bin


def _run(cmd: list[str], cwd: Path | None = None, log=print, job_id: str | None = None, cancelled=None) -> None:
    log("ffmpeg " + " ".join(str(c) for c in cmd[:6]) + " ...")
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if job_id:
        procs.register(job_id, proc)
    try:
        out, err = proc.communicate(timeout=3600)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        raise RuntimeError("FFmpeg tardó demasiado.") from None
    finally:
        if job_id:
            procs.unregister(job_id, proc)
    if cancelled is not None and cancelled():
        raise RuntimeError("Trabajo cancelado.")
    if proc.returncode != 0:
        tail = "\n".join((err or out or "").strip().splitlines()[-8:])
        raise RuntimeError(f"FFmpeg falló:\n{tail}")


def _segments_chain(segments: list[dict]) -> str:
    """Filter_complex que aplica a cada tramo su encuadre y los une en un solo video 1080x1920 a 30 fps."""
    tw, th = config.TARGET_W, config.TARGET_H
    parts: list[str] = []
    labels: list[str] = []
    for i, seg in enumerate(segments):
        s, e = float(seg.get("start", 0.0)), float(seg.get("end", 0.0))
        head = f"[0:v]trim=start={s:.3f}:end={e:.3f},setpts=PTS-STARTPTS,"
        layout = seg.get("layout", "crop")
        if layout == "crop":
            cw, ch = int(seg["crop_w"]), int(seg["crop_h"])
            cx, cy = int(seg["crop_x"]), int(seg["crop_y"])
            parts.append(head + f"crop={cw}:{ch}:{cx}:{cy},scale={tw}:{th}:flags=lanczos,setsar=1,fps=30[v{i}]")
        elif layout == "fit":
            parts.append(
                head
                + f"scale={tw}:{th}:force_original_aspect_ratio=increase:flags=lanczos,"
                + f"crop={tw}:{th},setsar=1,fps=30[v{i}]"
            )
        else:
            cw, ch = int(seg.get("crop_w") or 0), int(seg.get("crop_h") or 0)
            cx, cy = int(seg.get("crop_x") or 0), int(seg.get("crop_y") or 0)
            pre = f"crop={cw}:{ch}:{cx}:{cy}," if cw > 0 and ch > 0 else ""
            parts.append(head + f"{pre}split=2[bgs{i}][fgs{i}]")
            parts.append(
                f"[bgs{i}]scale={tw}:{th}:force_original_aspect_ratio=increase,crop={tw}:{th},boxblur=30:2[bgb{i}]"
            )
            parts.append(f"[fgs{i}]scale={tw}:{th}:force_original_aspect_ratio=decrease:flags=lanczos[fgs{i}2]")
            parts.append(
                f"[bgb{i}][fgs{i}2]overlay=(W-w)/2:(H-h)/2:shortest=1,setsar=1,fps=30[v{i}]"
            )
        labels.append(f"[v{i}]")
    parts.append("".join(labels) + f"concat=n={len(labels)}:v=1:a=0[v]")
    return ";".join(parts)


def _video_chain(plan: dict) -> tuple[str | None, str | None]:
    """Devuelve (filtro simple -vf, filter_complex) para llevar el tramo a 1080x1920 a 30 fps."""
    tw, th = config.TARGET_W, config.TARGET_H
    segments = plan.get("segments") or []
    if len(segments) > 1:
        return None, _segments_chain(segments)
    if len(segments) == 1:
        plan = segments[0]
    layout = plan.get("layout", "crop")
    if layout == "crop":
        cw, ch = int(plan["crop_w"]), int(plan["crop_h"])
        cx, cy = int(plan["crop_x"]), int(plan["crop_y"])
        return f"crop={cw}:{ch}:{cx}:{cy},scale={tw}:{th}:flags=lanczos,setsar=1,fps=30", None
    if layout == "fit":
        vf = (
            f"scale={tw}:{th}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={tw}:{th},setsar=1,fps=30"
        )
        return vf, None
    # Fondo desenfocado: se usa la región indicada por el plan (source_w x source_h, en 0,0)
    cw = int(plan.get("crop_w") or 0)
    ch = int(plan.get("crop_h") or 0)
    cx = int(plan.get("crop_x") or 0)
    cy = int(plan.get("crop_y") or 0)
    pre = ""
    if cw > 0 and ch > 0:
        pre = f"crop={cw}:{ch}:{cx}:{cy},"
    fc = (
        f"[0:v]{pre}split=2[bgs][fgs];"
        f"[bgs]scale={tw}:{th}:force_original_aspect_ratio=increase,crop={tw}:{th},boxblur=30:2[bgb];"
        f"[fgs]scale={tw}:{th}:force_original_aspect_ratio=decrease:flags=lanczos[fgs2];"
        f"[bgb][fgs2]overlay=(W-w)/2:(H-h)/2:shortest=1,setsar=1,fps=30[v]"
    )
    return None, fc


def render_clip(
    source: str | Path,
    t0: float,
    t1: float,
    plan: dict,
    out_path: str | Path,
    ass_name: str | None = None,
    work_dir: Path | None = None,
    has_audio: bool = True,
    voiceover: str | Path | None = None,
    log=print,
    job_id: str | None = None,
    cancelled=None,
) -> None:
    """Corta [t0, t1] del `source`, lo encuadra a 1080x1920 y quema subtítulos/gancho en una pasada.

    `ass_name` es relativo a `work_dir` (el clip empieza en t=0, igual que los subtítulos).
    Si se pasa `voiceover` (audio de voz IA), se mezcla encima y el audio original baja de volumen.
    """
    out_path = Path(out_path)
    dur = max(0.5, float(t1) - float(t0))
    voice_path = Path(voiceover) if voiceover else None
    if voice_path and not voice_path.exists():
        voice_path = None
    cmd: list[str] = [
        ffmpeg_bin(),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{float(t0):.3f}",
        "-t",
        f"{dur:.3f}",
        "-i",
        str(source),
    ]
    if not has_audio:
        cmd += ["-f", "lavfi", "-t", f"{dur:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
    voice_idx = None
    if voice_path:
        voice_idx = 1 if has_audio else 2
        cmd += ["-i", str(voice_path)]

    vf, fc = _video_chain(plan)
    if voice_idx is not None:
        # Un solo filter_complex para video y audio (voz encima del audio original atenuado)
        if fc is not None:
            if ass_name:
                vparts = fc + f";[v]ass={ass_name}[vout]"
            else:
                vparts = fc.rsplit("[v]", 1)[0] + "[vout]"
        else:
            vparts = f"[0:v]{vf}" + (f",ass={ass_name}" if ass_name else "") + "[vout]"
        fo = max(0.0, dur - 0.15)
        if has_audio:
            aparts = (
                f"[0:a]volume={config.VOICE_DUCK:.2f}[a0];"
                f"[{voice_idx}:a]adelay=250|250,volume=1.7,atrim=0:{dur:.3f},afade=t=in:st=0:d=0.08[a1];"
                f"[a0][a1]amix=inputs=2:duration=first:normalize=0,"
                f"afade=t=in:st=0:d=0.06,afade=t=out:st={fo:.3f}:d=0.15,alimiter=limit=1[aout]"
            )
        else:
            aparts = (
                f"[{voice_idx}:a]adelay=250|250,volume=1.4,atrim=0:{dur:.3f},"
                f"afade=t=in:st=0:d=0.06,afade=t=out:st={fo:.3f}:d=0.15,alimiter=limit=1[aout]"
            )
        cmd += [
            "-filter_complex",
            vparts + ";" + aparts,
            "-map",
            "[vout]",
            "-map",
            "[aout]",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
        ]
    elif fc is not None:
        if ass_name:
            fc = fc + f";[v]ass={ass_name}[vout]"
            cmd += ["-filter_complex", fc, "-map", "[vout]"]
        else:
            cmd += ["-filter_complex", fc, "-map", "[v]"]
    else:
        if ass_name:
            vf = f"{vf},ass={ass_name}"
        cmd += ["-vf", vf, "-map", "0:v:0"]

    if voice_idx is None:
        if has_audio:
            fade_out_start = max(0.0, dur - 0.15)
            af = f"afade=t=in:st=0:d=0.06,afade=t=out:st={fade_out_start:.3f}:d=0.15"
            cmd += ["-map", "0:a:0", "-af", af, "-c:a", "aac", "-b:a", "192k", "-ar", "48000"]
        else:
            cmd += ["-map", "1:a:0", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-shortest"]

    cmd += [
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-r",
        "30",
        "-movflags",
        "+faststart",
        "-t",
        f"{dur:.3f}",
        str(out_path.resolve()),
    ]
    _run(cmd, cwd=work_dir, log=log, job_id=job_id, cancelled=cancelled)
    if cancelled is not None and cancelled():
        raise RuntimeError("Trabajo cancelado.")
    if not out_path.exists() or out_path.stat().st_size == 0:
        raise RuntimeError("FFmpeg no generó el clip.")
