"""Render de clips con FFmpeg: recorte 9:16, subtítulos y gancho en una sola pasada."""

from __future__ import annotations

import subprocess
from pathlib import Path

from . import config
from .probe import ffmpeg_bin


def _run(cmd: list[str], cwd: Path | None = None, log=print) -> None:
    log("ffmpeg " + " ".join(str(c) for c in cmd[:6]) + " ...")
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=3600,
    )
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or proc.stdout or "").strip().splitlines()[-8:])
        raise RuntimeError(f"FFmpeg falló:\n{tail}")


def _video_chain(plan: dict) -> tuple[str | None, str | None]:
    """Devuelve (filtro simple -vf, filter_complex) para llevar el tramo a 1080x1920 a 30 fps."""
    tw, th = config.TARGET_W, config.TARGET_H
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
    fc = (
        f"[0:v]split=2[bgs][fgs];"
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
    log=print,
) -> None:
    """Corta [t0, t1] del `source`, lo encuadra a 1080x1920 y quema subtítulos/gancho en una pasada.

    `ass_name` es relativo a `work_dir` (el clip empieza en t=0, igual que los subtítulos).
    """
    out_path = Path(out_path)
    dur = max(0.5, float(t1) - float(t0))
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

    vf, fc = _video_chain(plan)
    if fc is not None:
        if ass_name:
            fc = fc + f";[v]ass={ass_name}[vout]"
            cmd += ["-filter_complex", fc, "-map", "[vout]"]
        else:
            cmd += ["-filter_complex", fc, "-map", "[v]"]
    else:
        if ass_name:
            vf = f"{vf},ass={ass_name}"
        cmd += ["-vf", vf, "-map", "0:v:0"]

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
    _run(cmd, cwd=work_dir, log=log)
    if not out_path.exists() or out_path.stat().st_size == 0:
        raise RuntimeError("FFmpeg no generó el clip.")
