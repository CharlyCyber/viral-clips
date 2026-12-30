"""Orquesta el procesado completo de un video y guarda el estado de cada trabajo.

Flujo rápido para videos largos:
  1. Baja solo el audio (~30-100 MB) y lo transcribe (Gemini si hay clave; si no, Whisper local).
  2. Elige los 2 momentos con más potencial (IA opcional o motor local).
  3. Baja solo esos 2 tramos de video (~25-40 s cada uno) y los renderiza en una sola pasada.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
import traceback
import uuid
import wave
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from . import analyze, config, download, probe, procs, reframe, render, subtitles, transcribe, translate, upload, voice

_JOBS_LOCK = threading.RLock()
_JOB_LOCKS: dict[str, threading.RLock] = {}
_EXECUTOR = ThreadPoolExecutor(max_workers=max(1, int(os.environ.get("MAX_CONCURRENT_JOBS", "1"))))
_CANCEL: set[str] = set()


class JobCancelled(Exception):
    """El usuario canceló el trabajo."""


def _is_cancelled(job_id: str) -> bool:
    with _JOBS_LOCK:
        return job_id in _CANCEL


def _check_cancel(job_id: str) -> None:
    if _is_cancelled(job_id):
        raise JobCancelled("cancelado")


def _cleanup_cancelled(jd: Path) -> None:
    """Borra temporales de un trabajo cancelado (partes de descarga y trozos a medias)."""
    for pat in ("*.part", "*.temp.*", "*.ytdl", "audio.wav"):
        for f in jd.glob(pat):
            try:
                f.unlink(missing_ok=True)
            except Exception:
                pass
    for d in jd.glob("*_tmp"):
        shutil.rmtree(d, ignore_errors=True)
    for f in jd.glob("clip_*.mp4.part"):
        try:
            f.unlink(missing_ok=True)
        except Exception:
            pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _job_dir(job_id: str) -> Path:
    return config.JOBS_DIR / job_id


def _job_file(job_id: str) -> Path:
    return _job_dir(job_id) / "job.json"


def _job_lock(job_id: str) -> threading.RLock:
    with _JOBS_LOCK:
        if job_id not in _JOB_LOCKS:
            _JOB_LOCKS[job_id] = threading.RLock()
        return _JOB_LOCKS[job_id]


def save_job(job: dict) -> None:
    job["updated_at"] = _now()
    path = _job_file(job["id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load_job(job_id: str) -> dict | None:
    if not re.fullmatch(r"[a-f0-9]{6,24}", job_id or ""):
        return None
    path = _job_file(job_id)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _update(job_id: str, **fields) -> dict:
    with _job_lock(job_id):
        job = load_job(job_id)
        if job is None:
            raise KeyError(job_id)
        job.update(fields)
        save_job(job)
        return job


def list_jobs(limit: int = 20) -> list[dict]:
    if not config.JOBS_DIR.exists():
        return []
    jobs = []
    for d in config.JOBS_DIR.iterdir():
        f = d / "job.json"
        if f.exists():
            try:
                jobs.append(json.loads(f.read_text(encoding="utf-8")))
            except Exception:
                continue
    jobs.sort(key=lambda j: j.get("created_at", ""), reverse=True)
    return jobs[:limit]


def _append_log(job_id: str, message: str) -> None:
    try:
        with (_job_dir(job_id) / "job.log").open("a", encoding="utf-8") as fh:
            fh.write(f"[{datetime.now().strftime('%H:%M:%S')}] {message}\n")
    except Exception:
        pass
    lines = message.strip().splitlines() or [""]
    last = lines[-1]
    _update(job_id, message=last[:300])


def cancel_job(job_id: str) -> dict:
    """Cancela un trabajo en cola o en curso: marca la bandera, mata sus procesos y guarda el estado."""
    with _job_lock(job_id):
        job = load_job(job_id)
        if job is None:
            raise KeyError("Trabajo no encontrado")
        if job.get("status") in ("done", "error", "cancelled"):
            return job
        with _JOBS_LOCK:
            _CANCEL.add(job_id)
        try:
            procs.kill_job(job_id)
        except Exception:
            pass
        job.update(
            status="cancelled",
            stage="Cancelado",
            message="Trabajo cancelado.",
            finished_at=_now(),
        )
        save_job(job)
        return job


def create_job(
    url: str,
    subtitle_lang: str | None = None,
    voiceover: bool | None = None,
    auto_upload: bool | None = None,
) -> dict:
    job_id = uuid.uuid4().hex[:10]
    job = {
        "id": job_id,
        "url": url.strip(),
        "status": "queued",
        "progress": 0,
        "stage": "En cola",
        "message": "Esperando turno...",
        "title": url.strip(),
        "duration": None,
        "language": None,
        "engine": config.ai_engine_available(),
        "transcriber": config.transcribe_engine_available(),
        "subtitle_lang": translate.normalize_lang(config.SUBTITLE_LANG if subtitle_lang is None else subtitle_lang),
        "voiceover": config.VOICEOVER if voiceover is None else bool(voiceover),
        "auto_upload": config.YOUTUBE_AUTO_UPLOAD if auto_upload is None else bool(auto_upload),
        "created_at": _now(),
        "updated_at": _now(),
        "error": None,
        "clips": [],
        "clips_per_video": config.CLIPS_PER_VIDEO,
    }
    _job_dir(job_id).mkdir(parents=True, exist_ok=True)
    with _job_lock(job_id):
        save_job(job)
    _EXECUTOR.submit(run_job, job_id)
    return job


def submit_url(url: str) -> dict:
    """Alias de create_job (se usa desde la web y la CLI)."""
    return create_job(url)


def _wav_duration(wav_path: Path) -> float:
    try:
        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate() or 16000
            return wf.getnframes() / float(sr)
    except Exception:
        return 0.0


def _transcribe_job(job_id: str, audio: Path, wav: Path, duration: float, log) -> dict:
    """Gemini si hay clave (rápido en la nube); si no o si falla, Whisper local rápido."""
    transcript = None
    _check_cancel(job_id)
    if config.GEMINI_API_KEY and config.GEMINI_TRANSCRIBE:
        model = config.GEMINI_TRANSCRIBE_MODEL or "gemini-transcribe-1"
        _update(
            job_id,
            status="transcribing",
            progress=16,
            stage="Transcribiendo (Gemini)",
            message=f"Transcribiendo voz con Gemini '{model}' (capa gratuita)...",
        )
        try:
            transcript = transcribe.gemini_transcribe(
                audio, duration, log=log, cancelled=lambda: _is_cancelled(job_id)
            )
        except Exception as exc:  # noqa: BLE001
            if _is_cancelled(job_id):
                raise JobCancelled("cancelado") from exc
            log(f"Gemini no pudo transcribir ({exc}); se usa Whisper local.")
            transcript = None
    _check_cancel(job_id)
    if transcript is None:
        _update(
            job_id,
            status="transcribing",
            progress=16,
            stage="Transcribiendo (local)",
            message=f"Transcribiendo voz con Whisper local ({config.WHISPER_MODEL})...",
        )
        transcript = transcribe.transcribe_fast(wav, log=log)
    return transcript


def run_job(job_id: str) -> None:
    jd = _job_dir(job_id)

    def log(msg: str) -> None:
        _append_log(job_id, str(msg))

    try:
        url = _load_url(job_id)
        _check_cancel(job_id)
        _update(
            job_id,
            status="downloading",
            progress=3,
            stage="Descargando audio",
            message="Descargando solo el audio de YouTube...",
        )
        audio, info = download.download_audio(
            url,
            jd,
            log=log,
            progress=_download_progress(job_id, 3, 4),
            job_id=job_id,
            cancelled=lambda: _is_cancelled(job_id),
        )
        _check_cancel(job_id)
        duration = float(info.get("duration") or 0.0)
        _update(
            job_id,
            title=info.get("title") or url,
            duration=round(duration, 1) if duration else None,
            uploader=info.get("uploader"),
            webpage_url=info.get("webpage_url") or url,
        )

        _update(
            job_id,
            status="transcribing",
            progress=9,
            stage="Extrayendo audio",
            message="Extrayendo audio para transcribir...",
        )
        wav = probe.extract_wav(audio, jd / "audio.wav")
        if not duration:
            duration = _wav_duration(wav)
            _update(job_id, duration=round(duration, 1))

        _check_cancel(job_id)
        t_start = time.time()
        transcript = _transcribe_job(job_id, audio, wav, duration, log)
        _update(job_id, language=transcript.get("language"), transcriber=transcript.get("engine"))
        (jd / "transcript.json").write_text(json.dumps(transcript, ensure_ascii=False), encoding="utf-8")
        log(f"Transcripción en {time.time() - t_start:.1f}s ({transcript.get('engine')})")

        _update(
            job_id,
            status="analyzing",
            progress=55,
            stage="Eligiendo momentos",
            message=f"Eligiendo los {config.CLIPS_PER_VIDEO} momentos con más potencial...",
        )
        _check_cancel(job_id)
        moments = analyze.select_moments(
            transcript, wav, n=config.CLIPS_PER_VIDEO, use_ai=True, log=log
        )
        _check_cancel(job_id)
        eng = moments[0]["source"] if moments else "local"
        _update(job_id, engine=eng, moments=moments)

        # Idioma final de los subtítulos (original / es / en). Solo se traduce si hace falta.
        job_now = load_job(job_id) or {}
        wanted_lang = translate.normalize_lang(job_now.get("subtitle_lang") or config.SUBTITLE_LANG)
        source_lang = translate.normalize_lang(transcript.get("language"))
        need_translation = wanted_lang in translate.LANG_NAMES and wanted_lang != source_lang
        want_voice = bool(job_now.get("voiceover")) and voice.available()
        want_upload = bool(job_now.get("auto_upload"))
        if bool(job_now.get("voiceover")) and not voice.available():
            log("Voz IA no disponible: falta instalar edge-tts (pip install edge-tts).")
        if want_voice and not config.GEMINI_API_KEY:
            log("Voz IA: falta GEMINI_API_KEY para escribir el comentario; los clips van sin voz.")
            want_voice = False
        if want_upload and not (upload.configured() and upload.connected()):
            log("Subida automática omitida: configura YouTube y pulsa «Conectar YouTube».")
            want_upload = False

        clips: list[dict] = []
        total = max(1, len(moments))
        for i, m in enumerate(moments):
            idx = i + 1
            _check_cancel(job_id)
            m_start, m_end = float(m["start"]), float(m["end"])
            base_pct = 58 + int(40 * i / total)
            _update(
                job_id,
                status="rendering",
                progress=base_pct,
                stage=f"Clip {idx}/{total}: descargando tramo",
                message=f"Descargando el tramo {m_start:.0f}-{m_end:.0f}s del video...",
            )
            # Palabras con tiempos solo para este trozo (si la transcripción no las trae)
            transcript = transcribe.add_window_words(transcript, wav, m_start, m_end, log=log)
            section = download.download_section(
                url,
                m_start,
                m_end,
                jd / f"section_{idx}.mp4",
                audio_src=audio,
                log=log,
                progress=_download_progress(job_id, base_pct, 6),
                job_id=job_id,
                cancelled=lambda: _is_cancelled(job_id),
            )
            _check_cancel(job_id)
            sinfo = probe.probe_video(section)
            seg_dur = max(0.5, m_end - m_start)
            if sinfo["duration"] and sinfo["duration"] < seg_dur - 0.5:
                seg_dur = sinfo["duration"]
                m_end = round(m_start + seg_dur, 2)
            offset = 0.0
            plan = reframe.plan_layout(section, offset, offset + seg_dur, sinfo, log=log)

            # Subtítulos del clip; si se pidió otro idioma, se traducen los bloques sin tocar sus tiempos
            chunks = subtitles.chunk_words(subtitles.clip_words(transcript, m_start, m_end))
            captions = None
            if need_translation and chunks:
                _update(
                    job_id,
                    message=f"Traduciendo subtítulos al {translate.LANG_NAMES[wanted_lang]} con Gemini...",
                )
                t_tr = time.time()
                texts = [m["hook"]] + [c["text"] for c in chunks]
                res = translate.translate_texts(texts, wanted_lang, log=log)
                if res:
                    if res[0].strip():
                        m["hook"] = res[0].strip().upper()
                    captions = [dict(c, text=txt.upper()) for c, txt in zip(chunks, res[1:])]
                    log(
                        f"Subtítulos traducidos al {translate.LANG_NAMES[wanted_lang]} "
                        f"({len(captions)} bloques) en {time.time() - t_tr:.1f}s"
                    )
            elif wanted_lang in translate.LANG_NAMES and chunks:
                log(f"Los subtítulos ya están en {translate.LANG_NAMES[wanted_lang]}; no se traducen.")

            # Voz con IA: comentario breve (Gemini) narrado con edge-tts encima del clip
            voice_info = None
            voice_path = None
            if want_voice and chunks:
                vlang = voice.voice_lang_for(wanted_lang, transcript.get("language"))
                _update(job_id, message=f"Creando la voz con IA del clip {idx}/{total}...")
                t_v = time.time()
                try:
                    script = voice.make_script(
                        " ".join(c["text"] for c in chunks), vlang, seg_dur, m.get("hook", ""), log=log
                    )
                    if script:
                        voice_path, vdur = voice.synthesize(
                            script, vlang, jd / f"voice_{idx}.mp3", max_duration=seg_dur, log=log
                        )
                        voice_info = {
                            "text": script,
                            "file": voice_path.name,
                            "lang": vlang,
                            "duration": round(vdur, 1),
                        }
                        log(f"Voz IA lista ({len(script.split())} palabras, {vdur:.1f}s) en {time.time() - t_v:.1f}s")
                except Exception as exc:  # noqa: BLE001
                    log(f"No se pudo crear la voz IA ({str(exc).splitlines()[0][:160]}); el clip va sin voz.")
                    voice_info = None
                    voice_path = None

            ass_path = jd / f"clip_{idx}.ass"
            ass_path.write_text(
                subtitles.build_ass(transcript, m_start, m_end, m["hook"], chunks=captions),
                encoding="utf-8",
            )
            final_path = jd / f"clip_{idx}.mp4"
            _check_cancel(job_id)
            _update(
                job_id,
                progress=base_pct + int(17 / total),
                stage=f"Clip {idx}/{total}: renderizando",
                message=f"Encuadrando y añadiendo subtítulos al clip {idx}/{total}...",
            )
            render.render_clip(
                section,
                offset,
                offset + seg_dur,
                plan,
                final_path,
                ass_name=ass_path.name,
                work_dir=jd,
                has_audio=sinfo["has_audio"],
                voiceover=voice_path,
                log=log,
                job_id=job_id,
                cancelled=lambda: _is_cancelled(job_id),
            )
            _check_cancel(job_id)

            clip = {
                "index": idx,
                "start": round(m_start, 2),
                "end": round(m_end, 2),
                "duration": round(m_end - m_start, 2),
                "score": m.get("score", 0),
                "title": m.get("title", ""),
                "hook": m.get("hook", ""),
                "captions": captions,
                "subtitle_lang": wanted_lang if captions else "original",
                "voiceover": voice_info,
                "reason": m.get("reason", ""),
                "text": m.get("text", ""),
                "source": m.get("source", "local"),
                "signals": m.get("signals", {}),
                "layout": plan["layout"],
                "layout_mode": "auto",
                "face_found": plan["face_found"],
                "face_center": plan["face_center"],
                "plan": plan,
                "section": section.name,
                "section_offset": round(offset, 3),
                "file": final_path.name,
                "ass": ass_path.name,
                "size_mb": round(final_path.stat().st_size / 1e6, 1),
                "revision": 1,
                "rendered_at": _now(),
            }
            clips.append(clip)
            _update(job_id, clips=clips, progress=base_pct + int(20 / total))
            log(f"Clip {idx} listo: {m_start:.1f}-{m_end:.1f}s, score {clip['score']}, layout {plan['layout']}")

            # Subida automática a YouTube (si está conectada y el trabajo lo pidió)
            if want_upload:
                _check_cancel(job_id)
                try:
                    _update(job_id, message=f"Subiendo el clip {idx}/{total} a YouTube...")
                    desc = f"{clip.get('hook', '')}\n\n#Shorts"
                    if voice_info:
                        desc += f"\n\nVoz: {voice_info['text']}"
                    up = upload.upload_video(final_path, title=clip.get("title") or f"Clip {idx}", description=desc, log=log)
                    clip["youtube_url"] = up["url"]
                    clip["youtube_id"] = up["id"]
                    clips[-1] = clip
                    _update(job_id, clips=clips)
                except Exception as exc:  # noqa: BLE001
                    log(f"No se pudo subir el clip {idx} a YouTube: {str(exc).splitlines()[0][:200]}")

        # Guardar transcripción final (con palabras de los tramos elegidos) y limpiar temporales
        (jd / "transcript.json").write_text(json.dumps(transcript, ensure_ascii=False), encoding="utf-8")
        for tmp in (wav,):
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass
        if not config.KEEP_SOURCE:
            try:
                audio.unlink(missing_ok=True)
            except Exception:
                pass
        _update(
            job_id,
            status="done",
            progress=100,
            stage="Listo",
            message=f"{len(clips)} clips listos para escoger.",
            clips=clips,
            finished_at=_now(),
        )
        log("Trabajo terminado.")
    except Exception as exc:  # noqa: BLE001
        if isinstance(exc, JobCancelled) or _is_cancelled(job_id):
            _cleanup_cancelled(jd)
            log("Trabajo cancelado por el usuario.")
            with _job_lock(job_id):
                job = load_job(job_id) or {}
                job.update(
                    status="cancelled",
                    stage="Cancelado",
                    message="Trabajo cancelado por el usuario.",
                    error=None,
                    finished_at=_now(),
                )
                save_job(job)
        else:
            log("ERROR: " + str(exc))
            log(traceback.format_exc())
            _update(job_id, status="error", stage="Error", progress=100, error=str(exc), message=str(exc))
    finally:
        with _JOBS_LOCK:
            _CANCEL.discard(job_id)


def _download_progress(job_id: str, base: int, span: int):
    """Callback de avance para yt-dlp: actualiza el mensaje y la barra como máximo una vez por segundo."""
    last = {"t": 0.0}

    def cb(pct: float, text: str) -> None:
        now = time.time()
        if now - last["t"] < 1.0:
            return
        last["t"] = now
        clamped = max(0.0, min(100.0, float(pct)))
        try:
            _update(job_id, progress=base + int(span * clamped / 100), message=text[:300])
        except Exception:
            pass

    return cb


def _load_url(job_id: str) -> str:
    job = load_job(job_id) or {}
    return job.get("url", "")


def rerender_clip(
    job_id: str, index: int, hook: str | None = None, title: str | None = None, layout: str | None = None
) -> dict:
    """Regenera un clip ya renderizado con un gancho (y opcionalmente título) nuevo."""
    with _job_lock(job_id):
        job = load_job(job_id)
        if job is None:
            raise KeyError("Trabajo no encontrado")
        clips = job.get("clips") or []
        if index < 1 or index > len(clips):
            raise KeyError("Clip no encontrado")
        clip = clips[index - 1]
        jd = _job_dir(job_id)
        section = jd / clip.get("section", "")
        ass_path = jd / clip["ass"]
        final_path = jd / clip["file"]
        if not clip.get("section") or not section.exists():
            raise RuntimeError("Falta el tramo de video para regenerar.")
        transcript_path = jd / "transcript.json"
        if not transcript_path.exists():
            raise RuntimeError("Falta la transcripción para regenerar subtítulos.")
        transcript = json.loads(transcript_path.read_text(encoding="utf-8"))

        new_hook = clip.get("hook", "")
        if hook is not None:
            new_hook = " ".join(str(hook).split())[:90]
        if title is not None:
            new_title = " ".join(str(title).split())[:120]
            clip["title"] = new_title or clip.get("title", "")

        log = lambda msg: _append_log(job_id, msg)  # noqa: E731
        log(f"Regenerando clip {index} con gancho: {new_hook!r}")
        ass_path.write_text(
            subtitles.build_ass(
                transcript,
                float(clip["start"]),
                float(clip["end"]),
                new_hook,
                chunks=clip.get("captions"),
            ),
            encoding="utf-8",
        )
        voice_file = (clip.get("voiceover") or {}).get("file")
        voice_path = (jd / voice_file) if voice_file and (jd / voice_file).exists() else None
        offset = float(clip.get("section_offset", 0.0))
        # Recalcular el encuadre con la versión actual (permite arreglar clips antiguos al regenerar)
        mode = layout if layout in ("auto", "crop", "blur") else clip.get("layout_mode", "auto")
        sinfo = probe.probe_video(section)
        dur = float(clip["duration"])
        plan = reframe.plan_layout(section, offset, offset + dur, sinfo, log=log, layout_mode=mode)
        clip["plan"] = plan
        clip["layout"] = plan["layout"]
        clip["layout_mode"] = mode
        clip["face_found"] = plan.get("face_found", False)
        clip["face_center"] = plan.get("face_center")
        render.render_clip(
            section,
            offset,
            offset + float(clip["duration"]),
            plan,
            final_path,
            ass_name=ass_path.name,
            work_dir=jd,
            has_audio=True,
            voiceover=voice_path,
            log=log,
        )
        clip["hook"] = new_hook
        clip["revision"] = int(clip.get("revision", 1)) + 1
        clip["size_mb"] = round(final_path.stat().st_size / 1e6, 1)
        clip["rendered_at"] = _now()
        clips[index - 1] = clip
        job["clips"] = clips
        save_job(job)
        return clip


def upload_clip(
    job_id: str, index: int, privacy: str | None = None, title: str | None = None, log=None
) -> dict:
    """Sube a YouTube un clip ya renderizado y guarda su enlace en el trabajo."""
    with _job_lock(job_id):
        job = load_job(job_id)
        if job is None:
            raise KeyError("Trabajo no encontrado")
        clips = job.get("clips") or []
        if index < 1 or index > len(clips):
            raise KeyError("Clip no encontrado")
        clip = clips[index - 1]
        jd = _job_dir(job_id)
        final_path = jd / clip["file"]
        if not final_path.exists():
            raise RuntimeError("Falta el archivo del clip para subirlo.")
        if title is not None:
            clip["title"] = " ".join(str(title).split())[:100] or clip.get("title", "")
        logger = log or (lambda msg: _append_log(job_id, msg))
        desc = f"{clip.get('hook', '')}\n\n#Shorts"
        vo = clip.get("voiceover") or {}
        if vo.get("text"):
            desc += f"\n\nVoz: {vo['text']}"
        up = upload.upload_video(
            final_path,
            title=clip.get("title") or f"Clip {index}",
            description=desc,
            privacy=privacy,
            log=logger,
        )
        clip["youtube_url"] = up["url"]
        clip["youtube_id"] = up["id"]
        clip["uploaded_at"] = _now()
        clips[index - 1] = clip
        job["clips"] = clips
        save_job(job)
        return clip


def process_url_cli(
    url: str,
    out_dir: Path | None = None,
    clips: int | None = None,
    subtitle_lang: str | None = None,
    voiceover: bool | None = None,
    auto_upload: bool | None = None,
    log=print,
) -> list[Path]:
    """Procesa un video de forma síncrona y copia los clips a `out_dir`."""
    if clips:
        config.CLIPS_PER_VIDEO = max(1, int(clips))
    job = create_job(url, subtitle_lang=subtitle_lang, voiceover=voiceover, auto_upload=auto_upload)
    job_id = job["id"]
    last_line = ""
    while True:
        j = load_job(job_id) or {}
        msg = f"[{j.get('progress', 0):3d}%] {j.get('stage', '')}: {j.get('message', '')}"
        if j.get("message") != last_line:
            log(msg)
            last_line = j.get("message")
        if j.get("status") in ("done", "error"):
            break
        time.sleep(1.0)
    if j.get("status") == "error":
        raise RuntimeError(j.get("error") or "Error desconocido")
    result: list[Path] = []
    dest = out_dir or (config.ROOT / "output")
    dest.mkdir(parents=True, exist_ok=True)
    for c in j.get("clips", []):
        src = _job_dir(job_id) / c["file"]
        name = f"{job_id}_clip_{c['index']}.mp4"
        target = dest / name
        shutil.copy2(src, target)
        result.append(target)
    return result
