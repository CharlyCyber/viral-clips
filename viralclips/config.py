"""Configuración por variables de entorno (opcionales)."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv() -> None:
    """Carga variables de un archivo .env en la raíz del proyecto (sin pisar las del sistema)."""
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    try:
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
    except Exception:
        pass


_load_dotenv()

DATA_DIR = Path(os.environ.get("VIRALCLIPS_DATA", str(ROOT / "data")))
JOBS_DIR = DATA_DIR / "jobs"
MODELS_DIR = DATA_DIR / "models"

# Cuántos clips generar por video. El pedido es 2.
CLIPS_PER_VIDEO = max(1, int(os.environ.get("CLIPS_PER_VIDEO", "2")))

# Whisper local (faster-whisper). Modelos: tiny, base, small, medium, large-v3, large-v3-turbo
# 'tiny' es el más rápido en CPU; 'small' transcribe mejor pero tarda ~3 veces más.
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "tiny")
WHISPER_DEVICE = os.environ.get("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE = os.environ.get("WHISPER_COMPUTE", "int8")

# Mejora opcional con IA para elegir momentos:
# 1) Gemini (capa gratuita): GEMINI_API_KEY
# 2) Cualquier servidor compatible con OpenAI (Ollama, LM Studio, vLLM...):
#    LLM_BASE_URL=http://localhost:11434/v1  (y opcional LLM_MODEL, LLM_API_KEY)
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "").strip()
# Transcripción con Gemini (capa gratuita de gemini-transcribe-1). Con clave, se usa en vez de Whisper.
GEMINI_TRANSCRIBE = os.environ.get("GEMINI_TRANSCRIBE", "1") == "1"
GEMINI_TRANSCRIBE_MODEL = os.environ.get("GEMINI_TRANSCRIBE_MODEL", "gemini-transcribe-1").strip()
# Segundos de audio por petición a Gemini (trozos más pequeños evitan el límite de tokens por minuto)
GEMINI_TRANSCRIBE_CHUNK = int(os.environ.get("GEMINI_TRANSCRIBE_CHUNK", "480"))
# Trozos que se piden a Gemini a la vez (más rápido; la capa gratis permite 30 peticiones/min)
GEMINI_TRANSCRIBE_WORKERS = max(1, int(os.environ.get("GEMINI_TRANSCRIBE_WORKERS", "4")))
# Idioma de los subtítulos: 'original' (idioma hablado), 'es' (español) o 'en' (inglés).
# La traducción se hace con Gemini (capa gratuita) y mantiene los tiempos de cada subtítulo.
SUBTITLE_LANG = os.environ.get("SUBTITLE_LANG", "original").strip().lower() or "original"
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "").strip().rstrip("/")
LLM_MODEL = os.environ.get("LLM_MODEL", "").strip()
LLM_API_KEY = os.environ.get("LLM_API_KEY", "").strip()

# Voz con IA encima del clip (comentario con Gemini + narración con edge-tts, gratis)
VOICEOVER = os.environ.get("VOICEOVER", "0") == "1"
VOICE_ES = os.environ.get("VOICE_ES", "es-ES-AlvaroNeural").strip()
VOICE_EN = os.environ.get("VOICE_EN", "en-US-GuyNeural").strip()
# Velocidad de la voz en % (por ejemplo +8 o -5)
VOICE_RATE = os.environ.get("VOICE_RATE", "+8").strip()
# Volumen del audio original cuando hay voz encima (0..1)
VOICE_DUCK = max(0.0, min(1.0, float(os.environ.get("VOICE_DUCK", "0.30"))))

# Subida a YouTube (opcional). Cliente OAuth de escritorio de Google Cloud con YouTube Data API v3.
YOUTUBE_CLIENT_ID = os.environ.get("YOUTUBE_CLIENT_ID", "").strip()
YOUTUBE_CLIENT_SECRET = os.environ.get("YOUTUBE_CLIENT_SECRET", "").strip()
YOUTUBE_REDIRECT_URI = os.environ.get("YOUTUBE_REDIRECT_URI", "http://127.0.0.1:8000/api/youtube/callback").strip()
# private | unlisted | public
YOUTUBE_PRIVACY = os.environ.get("YOUTUBE_PRIVACY", "private").strip().lower()
YOUTUBE_CATEGORY_ID = os.environ.get("YOUTUBE_CATEGORY_ID", "22").strip()
YOUTUBE_AUTO_UPLOAD = os.environ.get("YOUTUBE_AUTO_UPLOAD", "0") == "1"
YOUTUBE_TOKEN_FILE = DATA_DIR / "youtube_token.json"

# YouTube: formato máximo de descarga
YT_MAX_HEIGHT = int(os.environ.get("YT_MAX_HEIGHT", "1080"))
# Cookies de YouTube (opcional): navegador con sesión abierta ('chrome', 'edge', 'firefox', 'brave')
# o archivo cookies.txt. Sirven cuando YouTube pide «inicia sesión para confirmar que no eres un bot».
YT_COOKIES_FROM_BROWSER = os.environ.get("YT_COOKIES_FROM_BROWSER", "").strip()
YT_COOKIES_FILE = os.environ.get("YT_COOKIES_FILE", "").strip()
# Franja inferior del video fuente que se descarta al encuadrar (0..0.45). Sirve para ocultar
# los subtítulos o avisos que el video original ya trae abajo (por ejemplo, los de un juego).
SOURCE_BOTTOM_CROP = max(0.0, min(0.45, float(os.environ.get("SOURCE_BOTTOM_CROP", "0.27"))))
# Borra el video fuente después de renderizar los clips (ahorra disco)
KEEP_SOURCE = os.environ.get("KEEP_SOURCE", "0") == "1"

# Render
TARGET_W = 1080
TARGET_H = 1920

# Frases de gancho (hook) editables
HOOK_FONT = os.environ.get("HOOK_FONT", "Arial Black")
CAPTION_FONT = os.environ.get("CAPTION_FONT", "Arial Black")


def ai_engine_available() -> str:
    """Devuelve qué motor de IA opcional está configurado, o 'local'."""
    if GEMINI_API_KEY:
        return "gemini"
    if LLM_BASE_URL:
        return "llm"
    return "local"


def transcribe_engine_available() -> str:
    """Motor de transcripción: 'gemini' si hay clave y está activado; si no, 'local'."""
    if GEMINI_API_KEY and GEMINI_TRANSCRIBE:
        return "gemini"
    return "local"
