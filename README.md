# Viral Clips

Alternativa libre y gratuita a OpenShorts: pega un enlace de YouTube y obtén **los 2 momentos con más potencial viral** convertidos en clips verticales 9:16 con encuadre automático, subtítulos palabra a palabra y un gancho editable para escoger.

Todo corre en tu máquina. No hay cuentas obligatorias, marca de agua ni límites.

## Qué hace

1. **Descarga solo el audio** de YouTube con `yt-dlp` (~30–100 MB aunque el video dure 2 horas). Después baja únicamente los 2 tramos de video elegidos (~25–40 s cada uno, hasta 1080p).
2. **Transcribe** la voz: con Gemini (`GEMINI_API_KEY`, capa gratuita, muy rápido para videos largos) o en local con `faster-whisper` (primera pasada rápida sin marcas de palabra; la segunda pasada con palabras solo en los 2 momentos elegidos).
3. **Elige los 2 mejores momentos** (18–55 s) con un motor local: preguntas, exclamaciones, palabras gancho, cifras, ritmo de habla, muletillas y energía del audio. Si defines una IA opcional (Gemini gratis o un LLM local), la usa y cae al motor local si falla.
4. **Encuadra en 9:16**: detecta la cara con OpenCV y centra el recorte; si el video ya es estrecho, usa fondo desenfocado.
5. **Añade subtítulos** (ASS quemados con FFmpeg) y un **texto de gancho** arriba, en una sola pasada de render.
6. **Muestra los 2 clips** en una interfaz web local para reproducir, **editar el gancho y regenerar**, copiar el título y descargar el MP4.

## Requisitos

- Python 3.11+ (probado en 3.12 / 3.14)
- `ffmpeg` y `ffprobe` en el PATH (FFmpeg 6+)
- Internet solo para descargar el video y, la primera vez, el modelo de Whisper

## Instalación

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows (bash: source .venv/Scripts/activate)
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Uso

### Interfaz web local

```bash
python -m viralclips serve
```

Abre http://127.0.0.1:8000, pega el enlace de YouTube y pulsa **Generar 2 clips**.
Cada clip se reproduce en la página; puedes cambiar el gancho y pulsar **Aplicar** para regenerarlo al instante (sin volver a descargar ni transcribir).

### Línea de comandos

```bash
python -m viralclips clip "https://www.youtube.com/watch?v=..." --out output
```

Genera los clips y los copia a `output/`. Con `--subs es`, `--subs en` o `--subs original` eliges el idioma de los subtítulos (por defecto, el de `SUBTITLE_LANG`).

## IA opcional (Gemini, capa gratuita)

Sin configuración funciona el motor local. Con una clave gratuita de Google AI Studio (`GEMINI_API_KEY=...`) se activan dos mejoras:

- **Transcripción rápida** con `gemini-transcribe-1` (gratis: hasta 8 h por archivo, palabras con tiempos, 30 peticiones/min). El audio se manda en trozos de 8 min (`GEMINI_TRANSCRIBE_CHUNK`). Para desactivarla: `GEMINI_TRANSCRIBE=0`.
- **Selección de los momentos** (y títulos/ganchos) con el mejor modelo Flash/Flash-Lite disponible (`GEMINI_MODEL` lo fuerza).
- **Traducción de subtítulos** al español o al inglés (selector «Subtítulos» de la web, `--subs` en la CLI o `SUBTITLE_LANG=es|en`): traduce cada bloque y conserva sus tiempos; el gancho también se traduce.

También puedes usar un LLM local (Ollama, LM Studio, vLLM, llama.cpp): `LLM_BASE_URL=http://localhost:11434/v1` (opcional `LLM_MODEL`, `LLM_API_KEY`).

Puedes copiar la clave en un archivo `.env` en la raíz del proyecto (`GEMINI_API_KEY=...`) o como variable de entorno antes de arrancar.

Si la IA falla o responde mal, se usa el motor local automáticamente.

## Variables de entorno

| Variable | Default | Descripción |
|---|---|---|
| `GEMINI_API_KEY` | — | Activa Gemini (gratis): transcripción y selección de momentos |
| `GEMINI_MODEL` | auto | Fuerza un modelo Gemini concreto para elegir momentos |
| `GEMINI_TRANSCRIBE` | `1` | `0` desactiva la transcripción con Gemini (usa Whisper local) |
| `GEMINI_TRANSCRIBE_MODEL` | `gemini-transcribe-1` | Modelo de transcripción de Gemini |
| `GEMINI_TRANSCRIBE_CHUNK` | `480` | Segundos de audio por petición a Gemini |
| `SUBTITLE_LANG` | `original` | Idioma de los subtítulos: `original`, `es` (español) o `en` (inglés) |
| `LLM_BASE_URL` | — | URL compatible con OpenAI (Ollama, LM Studio…) |
| `LLM_MODEL` / `LLM_API_KEY` | auto / — | Modelo y clave del LLM local |
| `WHISPER_MODEL` | `small` | Modelo de Whisper (`tiny`, `base`, `small`, `medium`, `large-v3-turbo`) |
| `WHISPER_DEVICE` | `cpu` | `cpu` o `cuda` |
| `WHISPER_COMPUTE` | `int8` | `int8`, `float16`, `float32` |
| `CLIPS_PER_VIDEO` | `2` | Cuántos clips generar por video |
| `YT_MAX_HEIGHT` | `1080` | Altura máxima de descarga |
| `KEEP_SOURCE` | `0` | `1` conserva el video descargado |
| `SOURCE_BOTTOM_CROP` | `0.27` | Franja inferior del video fuente que se descarta (oculta subtítulos propios del video; `0` la conserva) |
| `MAX_CONCURRENT_JOBS` | `1` | Trabajos en paralelo |
| `VIRALCLIPS_DATA` | `data` | Carpeta de trabajos y clips |
| `PORT` | `8000` | Puerto de la web local |

## Estructura

```
viralclips/
  download.py    descarga audio y tramos de video con yt-dlp
  transcribe.py  transcripción (Gemini opcional + Whisper local rápido)
  analyze.py     selección de los 2 mejores momentos + IA opcional
  reframe.py     detección de cara y plan de encuadre
  subtitles.py   generación de subtítulos y gancho en ASS
  translate.py   traducción de subtítulos con Gemini manteniendo los tiempos
  render.py      FFmpeg: recorte 9:16 + subtítulos + gancho en una pasada
  pipeline.py    orquestación, trabajos y re-render con gancho nuevo
  web.py         API + servidor local (FastAPI)
  cli.py         comandos `serve` y `clip`
  static/index.html  interfaz web
```

Cada trabajo guarda en `data/jobs/<id>/`: `transcript.json`, `section_1.mp4` (tramo descargado, se usa para regenerar el gancho), `clip_1.ass`, `clip_1.mp4`, `job.json` y `job.log`.

## Velocidad

- Un video de 90 min: se baja ~35 MB de audio (no 3 GB de video) y 2 tramos de ~20 MB. Con `GEMINI_API_KEY` la transcripción tarda ~1–2 min; con Whisper `tiny` en CPU, varios minutos (el modelo `small` es más lento en CPUs antiguas).
- El render del clip es una sola pasada de FFmpeg (~20–35 s por clip en un i5).
- Regenerar el gancho re-renderiza solo ese clip desde su tramo (~15–30 s).

## Notas

- La herramienta trabaja con enlaces de YouTube (según lo pedido). Respetá los términos de YouTube y los derechos del contenido que procesas.
- El primer trabajo descarga el modelo de Whisper (~500 MB para `small`); después funciona sin internet (salvo la descarga del video).
- Los clips duran entre 18 y 55 s, alineados con frases completas para no cortar ideas.
