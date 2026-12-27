"""CLI de Viral Clips: `python -m viralclips serve` y `python -m viralclips clip URL`."""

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

    p_clip = sub.add_parser("clip", help="Procesa un enlace de YouTube y guarda los 2 clips.")
    p_clip.add_argument("url", help="Enlace de YouTube")
    p_clip.add_argument("--out", default=str(config.ROOT / "output"), help="Carpeta de salida (default: output)")
    p_clip.add_argument("--clips", type=int, default=config.CLIPS_PER_VIDEO, help="Cuántos clips generar (default: 2)")
    p_clip.add_argument(
        "--subs",
        choices=["original", "es", "en"],
        default=None,
        help="Idioma de los subtítulos: original, es o en (default: el de SUBTITLE_LANG o original)",
    )

    args = parser.parse_args(argv)
    if args.command == "serve":
        import uvicorn

        uvicorn.run("viralclips.web:app", host=args.host, port=args.port, reload=args.reload, log_level="info")
        return 0
    if args.command == "clip":
        from . import pipeline

        config.CLIPS_PER_VIDEO = max(1, int(args.clips))
        print(f"Procesando {args.url}")
        try:
            files = pipeline.process_url_cli(
                args.url,
                Path(args.out),
                clips=args.clips,
                subtitle_lang=args.subs,
                log=lambda m: print(m, flush=True),
            )
        except Exception as exc:  # noqa: BLE001
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print("\nClips generados:")
        for f in files:
            print(f"  - {f}")
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
