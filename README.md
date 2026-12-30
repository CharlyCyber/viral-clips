# Viral Clips

Alternativa libre y gratuita a OpenShorts: pega uno o varios enlaces de YouTube y obtén **los 2 momentos con más potencial viral** convertidos en clips verticales 9:16 con encuadre automático, subtítulos palabra a palabra y un gancho editable para escoger.

Todo corre en tu máquina. No hay cuentas obligatorias, marca de agua ni límites. Opcionalmente añade **voz con IA**, procesa **varios videos en cola** y **sube los clips a YouTube**.

## Qué hace

1. **Descarga solo el audio** de YouTube con `yt-dlp` (~30–100 MB aunque el video dure 2 horas). Después baja únicamente los 2 tramos de video elegidos (~25–40 s cada uno, hasta 1080p).
2. **Transcribe** la voz: con Gemini (`GEMINI_API_KEY`, capa gratuita, muy rápido para videos largos) o en local con `faster-whisper` (primera pasada rápida sin marcas de palabra; la segunda pasada con palabras solo en los 2 momentos elegidos).
3. **Elige los 2 mejores momentos** (18–55 s) con un motor local: preguntas, exclamaciones, palabras gancho, cifras, ritmo de habla, muletillas y energía del audio. Si defines una IA opcional (Gemini gratis o un LLM local), la usa y cae al motor local si falla.
4. **Encuadra en 9:16**: detecta la cara con OpenCV y centra el recorte; si el video ya es estrecho, usa fondo desenfocado.
5. **Añade subtítulos** (ASS quemados con FFmpeg) y un **texto de gancho** arriba, en una sola pasada de render.
6. **Muestra los clips** en una interfaz web local para reproducir, **editar el gancho y regenerar**, copiar el título y descargar el MP4.

Extras opcionales:

- **Voz con IA**: escribe un comentario breve con Gemini y lo narra con `edge-tts` (gratis) encima del clip; el audio original baja de volumen (`VOICE_DUCK`). Requiere `GEMINI_API_KEY` y `edge-tts`.
- **Varios videos en cola**: pega varios enlaces en la web (uno por línea o separados por espacio) o pásalos a la CLI; se procesan uno detrás de otro.
- **Subida a YouTube**: conecta tu cuenta una vez (OAuth de Google) y sube cada clip desde la tarjeta o automáticamente al terminar. Privacidad por defecto: `private`.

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

Abre http://127.0.0.1:8000, pega uno o varios enlaces de YouTube y pulsa **Generar 2 clips**.
Cada clip se reproduce en la página; puedes cambiar el gancho y pulsar **Aplicar** para regenerarlo al instante (sin volver a descargar ni transcribir).

- Activa **Voz IA** para que cada clip lleve un comentario narrado. Si no hay `GEMINI_API_KEY`, el clip va sin voz.
- Con varios enlaces, la web muestra el video que está en curso y añade los resultados de cada video cuando termina.
- Con YouTube configurado, aparece **Conectar YouTube** arriba; tras conectar, cada tarjeta muestra **Subir a YouTube** y el interruptor **Subir a YouTube** sube los clips al terminar.

### Línea de comandos

```bash
python -m viralclips clip "https://www.youtube.com/watch?v=..." --out output
```

Genera los clips y los copia a `output/`. Varias URLs a la vez:

```bash
python -m viralclips clip "URL_1" "URL_2" --subs es --voice --upload
```

- `--subs es|en|original`: idioma de los subtítulos (por defecto, el de `SUBTITLE_LANG`).
- `--voice` / `--no-voice`: activa o quita la voz con IA.
- `--upload`: sube los clips a YouTube al terminar.

## IA opcional (Gemini, capa gratuita)

Sin configuración funciona el motor local. Con una clave gratuita de Google AI Studio (`GEMINI_API_KEY=...`) se activan estas mejoras:

- **Transcripción rápida** con `gemini-transcribe-1` (gratis: hasta 8 h por archivo, palabras con tiempos, 30 peticiones/min). El audio se manda en trozos de 8 min (`GEMINI_TRANSCRIBE_CHUNK`). Para desactivarla: `GEMINI_TRANSCRIBE=0`.
- **Selección de los momentos** (y títulos/ganchos) con el mejor modelo Flash/Flash-Lite disponible (`GEMINI_MODEL` lo fuerza).
- **Traducción de subtítulos** al español o al inglés (selector «Subtítulos» de la web, `--subs` en la CLI o `SUBTITLE_LANG=es|en`): traduce cada bloque y conserva sus tiempos; el gancho también se traduce.
- **Voz con IA**: escribe el comentario que se narra encima del clip.

También puedes usar un LLM local (Ollama, LM Studio, vLLM, llama.cpp): `LLM_BASE_URL=http://localhost:11434/v1` (opcional `LLM_MODEL`, `LLM_API_KEY`).

Puedes copiar la clave en un archivo `.env` en la raíz del proyecto (`GEMINI_API_KEY=...`) o como variable de entorno antes de arrancar.

Si la IA falla o responde mal, se usa el motor local automáticamente.

## Voz con IA

La voz usa un comentario breve escrito por Gemini a partir de lo que se dice en el clip y lo narra con `edge-tts` (gratis, sin cuenta). Se mezcla encima del audio original, que baja al 30 % (`VOICE_DUCK`).

- Idioma de la voz: el de los subtítulos si es `es` o `en`; si no, el hablado en el clip; si no, inglés.
- Voces: `VOICE_ES` (`es-ES-AlvaroNeural`) y `VOICE_EN` (`en-US-GuyNeural`). Ajusta la velocidad con `VOICE_RATE` (por ejemplo `+8`).
- Si la voz dura más que el clip, se regenera más rápido.
- Si falta `GEMINI_API_KEY` o `edge-tts`, el clip se genera sin voz y se avisa en el registro.

## Subida a YouTube (opcional)

La subida usa la API de YouTube con OAuth de escritorio (sin librerías de Google). Necesitas un cliente OAuth propio de Google Cloud (es gratis):

1. Entra en https://console.cloud.google.com/ y crea un proyecto.
2. Activa **YouTube Data API v3** (APIs y servicios → Biblioteca).
3. En **Credenciales**, crea un **ID de cliente OAuth** de tipo **Aplicación de escritorio**.
4. En la pantalla de consentimiento OAuth, añade tu cuenta como usuario de prueba.
5. Copia las credenciales en `.env`:

```env
YOUTUBE_CLIENT_ID=...
YOUTUBE_CLIENT_SECRET=...
YOUTUBE_REDIRECT_URI=http://127.0.0.1:8000/api/youtube/callback
YOUTUBE_PRIVACY=private
```

6. Arranca la web, pulsa **Conectar YouTube** y autoriza en la pestaña de Google. El permiso se guarda en `data/youtube_token.json` (fuera de git) y se renueva solo.
7. Desde ese momento, cada tarjeta tiene **Subir a YouTube**; el interruptor **Subir a YouTube** o `--upload` sube los clips al terminar. Límite: la API permite ~6 videos al día por cuenta.

Nota: solo sube contenido propio o con derechos. YouTube puede rechazar o desmonetizar videos que sean copias de contenido ajeno.

## Variables de entorno

| Variable | Default | Descripción |
|---|---|---|
| `GEMINI_API_KEY` | — | Activa Gemini (gratis): transcripción, selección de momentos, traducción y voz |
| `GEMINI_MODEL` | auto | Fuerza un modelo Gemini concreto para elegir momentos |
| `GEMINI_TRANSCRIBE` | `1` | `0` desactiva la transcripción con Gemini (usa Whisper local) |
| `GEMINI_TRANSCRIBE_MODEL` | `gemini-transcribe-1` | Modelo de transcripción de Gemini |
| `GEMINI_TRANSCRIBE_CHUNK` | `480` | Segundos de audio por petición a Gemini |
| `SUBTITLE_LANG` | `original` | Idioma de los subtítulos: `original`, `es` (español) o `en` (inglés) |
| `LLM_BASE_URL` | — | URL compatible con OpenAI (Ollama, LM Studio…) |
| `LLM_MODEL` / `LLM_API_KEY` | auto / — | Modelo y clave del LLM local |
| `WHISPER_MODEL` | `tiny` | Modelo de Whisper (`tiny`, `base`, `small`, `medium`, `large-v3-turbo`) |
| `WHISPER_DEVICE` | `cpu` | `cpu` o `cuda` |
| `WHISPER_COMPUTE` | `int8` | `int8`, `float16`, `float32` |
| `CLIPS_PER_VIDEO` | `2` | Cuántos clips generar por video |
| `YT_MAX_HEIGHT` | `1080` | Altura máxima de descarga |
| `YT_COOKIES_FROM_BROWSER` | vacío | Navegador con sesión en YouTube (`chrome`, `edge`, `firefox`, `brave`) para cuando YouTube pide «inicia sesión para confirmar que no eres un bot» |
| `YT_COOKIES_FILE` | vacío | Ruta a un `cookies.txt` propio (alternativa a lo anterior) |
| `KEEP_SOURCE` | `0` | `1` conserva el video descargado |
| `SOURCE_BOTTOM_CROP` | `0.27` | Franja inferior del video fuente que se descarta (oculta subtítulos propios del video; `0` la conserva) |
| `VOICEOVER` | `0` | `1` activa la voz con IA por defecto |
| `VOICE_ES` / `VOICE_EN` | `es-ES-AlvaroNeural` / `en-US-GuyNeural` | Voces de edge-tts |
| `VOICE_RATE` | `+8` | Velocidad de la voz en % |
| `VOICE_DUCK` | `0.30` | Volumen del audio original cuando hay voz (`0`–`1`) |
| `YOUTUBE_CLIENT_ID` / `YOUTUBE_CLIENT_SECRET` | — | Credenciales del cliente OAuth de escritorio |
| `YOUTUBE_REDIRECT_URI` | `http://127.0.0.1:8000/api/youtube/callback` | Debe coincidir con la del cliente OAuth |
| `YOUTUBE_PRIVACY` | `private` | `private`, `unlisted` o `public` |
| `YOUTUBE_AUTO_UPLOAD` | `0` | `1` sube los clips al terminar por defecto |
| `MAX_CONCURRENT_JOBS` | `1` | Trabajos en paralelo |
| `VIRALCLIPS_DATA` | `data` | Carpeta de trabajos, clips y token de YouTube |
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
  voice.py       guion del comentario (Gemini) y voz con edge-tts
  upload.py      OAuth y subida a YouTube (API Data v3)
  render.py      FFmpeg: recorte 9:16 + subtítulos + gancho + voz en una pasada
  pipeline.py    orquestación, trabajos, re-render y subida
  web.py         API + servidor local (FastAPI)
  cli.py         comandos `serve` y `clip`
  static/index.html  interfaz web
```

Cada trabajo guarda en `data/jobs/<id>/`: `transcript.json`, `section_1.mp4` (tramo descargado, se usa para regenerar el gancho), `clip_1.ass`, `clip_1.mp4`, `voice_1.mp3` (si hay voz), `job.json` y `job.log`.

## Velocidad

- Un video de 90 min: se baja ~35 MB de audio (no 3 GB de video) y 2 tramos de ~20 MB. Con `GEMINI_API_KEY` la transcripción tarda ~1–2 min; con Whisper `tiny` en CPU, varios minutos (el modelo `small` es más lento en CPUs antiguas).
- El render del clip es una sola pasada de FFmpeg (~20–35 s por clip en un i5).
- Regenerar el gancho re-renderiza solo ese clip desde su tramo (~15–30 s).
- La voz añade unos segundos por clip (Gemini + edge-tts).

## Notas

- La herramienta trabaja con enlaces de YouTube (según lo pedido). Respetá los términos de YouTube y los derechos del contenido que procesas.
- El primer trabajo descarga el modelo de Whisper (~500 MB para `small`); después funciona sin internet (salvo la descarga del video).
- Los clips duran entre 18 y 55 s, alineados con frases completas para no cortar ideas.
- Para monetizar, el contenido debe ser original: recortar videos ajenos no cumple las políticas de YouTube, TikTok ni Instagram.


## Licencia y uso

El código fuente original y la documentación de Viral Clips están disponibles
bajo [PolyForm Noncommercial License 1.0.0](LICENSE). Se permite estudiar,
modificar y redistribuir el proyecto para fines no comerciales. El uso comercial
requiere una licencia escrita independiente de Charli Rodríguez.

Las dependencias de terceros, FFmpeg, los modelos de transcripción, YouTube y
cualquier vídeo, audio, música, imagen u otro material procesado conservan sus
propios términos. Esta licencia no concede derechos sobre el contenido de
terceros que el usuario descargue o procese.

El proyecto es source-available con restricciones no comerciales; no es Open
Source en el sentido formal de OSI.
