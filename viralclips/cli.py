"""CLI de Viral Clips: `python -m viralclips serve` y `python -m viralclips clip URL [URL...]`."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from . import __version__, config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="viralclips",
        description="Convierte videos de YouTube en 2 clips verticales 9:16 con subtítulos y gancho editable.",
    )
    parser.add_argument("--version", action="version", version=f"viralclips {__version__}")
    sub = parser.add_subparsers(dest="command")

    p_serve = sub.add_parser("serve", help="Abre la interfaz web local.")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    p_serve.add_argument("--reload", action="store_true")

    p_clip = sub.add_parser("clip", help="Procesa uno o varios enlaces de YouTube y guarda los 2 clips de cada uno.")
    p_clip.add_argument("url", nargs="+", help="Uno o varios enlaces de YouTube")
    p_clip.add_argument("--out", default=str(config.ROOT / "output"), help="Carpeta de salida (default: output)")
    p_clip.add_argument("--clips", type=int, default=config.CLIPS_PER_VIDEO, help="Cuántos clips generar (default: 2)")
    p_clip.add_argument(
        "--subs",
        choices=["original", "es", "en"],
        default=None,
        help="Idioma de los subtítulos: original, es o en (default: el de SUBTITLE_LANG o original)",
    )
    voice_group = p_clip.add_mutually_exclusive_group()
    voice_group.add_argument(
        "--voice", action="store_true", help="Añade una voz con IA (comentario de Gemini + edge-tts) encima del clip."
    )
    voice_group.add_argument("--no-voice", action="store_true", help="Quita la voz IA aunque VOICEOVER=1.")
    p_clip.add_argument(
        "--upload",
        action="store_true",
        help="Sube los clips a YouTube al terminar (requiere YOUTUBE_CLIENT_ID/SECRET y conectar una vez en la web).",
    )

    args = parser.parse_args(argv)
    if args.command == "serve":
        import uvicorn

        uvicorn.run("viralclips.web:app", host=args.host, port=args.port, reload=args.reload, log_level="info")
        return 0
    if args.command == "clip":
        from . import pipeline

        config.CLIPS_PER_VIDEO = max(1, int(args.clips))
        voiceover = True if args.voice else (False if args.no_voice else None)
        auto_upload = True if args.upload else None
        all_files: list[Path] = []
        exit_code = 0
        for url in args.url:
            print(f"Procesando {url}", flush=True)
            try:
                files = pipeline.process_url_cli(
                    url,
                    Path(args.out),
                    clips=args.clips,
                    subtitle_lang=args.subs,
                    voiceover=voiceover,
                    auto_upload=auto_upload,
                    log=lambda m: print(m, flush=True),
                )
            except Exception as exc:  # noqa: BLE001
                print(f"Error con {url}: {exc}", file=sys.stderr, flush=True)
                exit_code = 1
                continue
            all_files.extend(files)
        if all_files:
            print("\nClips generados:")
            for f in all_files:
                print(f"  - {f}")
        return exit_code
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
