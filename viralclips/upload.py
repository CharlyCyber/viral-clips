"""Subida de clips a YouTube (YouTube Data API v3 con OAuth de escritorio).

Requiere un cliente OAuth de Google Cloud (tipo «Aplicación de escritorio») con la API de
YouTube Data v3 activada. Las credenciales se leen de YOUTUBE_CLIENT_ID / YOUTUBE_CLIENT_SECRET.
El permiso se guarda en data/youtube_token.json (fuera de git) y se renueva solo.
"""

from __future__ import annotations

import json
import secrets
import threading
import time
from pathlib import Path
from urllib.parse import urlencode

from . import config

AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
UPLOAD_URL = "https://www.googleapis.com/upload/youtube/v3/videos"
SCOPE = "https://www.googleapis.com/auth/youtube.upload"
PRIVACY = ("private", "unlisted", "public")
_PENDING: dict[str, float] = {}
_LOCK = threading.Lock()


def configured() -> bool:
    return bool(config.YOUTUBE_CLIENT_ID and config.YOUTUBE_CLIENT_SECRET)


def _token_path() -> Path:
    return config.YOUTUBE_TOKEN_FILE


def load_token() -> dict | None:
    try:
        return json.loads(_token_path().read_text(encoding="utf-8"))
    except Exception:
        return None


def _save_token(token: dict) -> None:
    path = _token_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(token, indent=2), encoding="utf-8")
    tmp.replace(path)


def connected() -> bool:
    tok = load_token()
    return bool(tok and (tok.get("refresh_token") or tok.get("access_token")))


def new_state() -> str:
    state = secrets.token_urlsafe(18)
    with _LOCK:
        now = time.time()
        for k in [k for k, v in _PENDING.items() if now - v > 900]:
            _PENDING.pop(k, None)
        _PENDING[state] = now
    return state


def auth_url(state: str) -> str:
    if not configured():
        raise RuntimeError("Falta configurar YOUTUBE_CLIENT_ID y YOUTUBE_CLIENT_SECRET en el archivo .env.")
    params = {
        "client_id": config.YOUTUBE_CLIENT_ID,
        "redirect_uri": config.YOUTUBE_REDIRECT_URI,
        "response_type": "code",
        "scope": SCOPE,
        "access_type": "offline",
        "prompt": "consent",
        "state": state,
    }
    return AUTH_URL + "?" + urlencode(params)


def _token_request(data: dict) -> dict:
    import httpx

    with httpx.Client(timeout=60.0) as client:
        resp = client.post(TOKEN_URL, data=data)
        if resp.status_code >= 400:
            raise RuntimeError(f"Google rechazó la autorización ({resp.status_code}): {resp.text[:300]}")
        return resp.json()


def exchange_code(code: str, state: str | None = None) -> dict:
    if not configured():
        raise RuntimeError("Falta configurar YOUTUBE_CLIENT_ID y YOUTUBE_CLIENT_SECRET en el archivo .env.")
    if state is not None:
        with _LOCK:
            ok = _PENDING.pop(state, None)
        if ok is None:
            raise RuntimeError("El enlace de autorización ya no es válido; pulsa «Conectar YouTube» otra vez.")
    data = _token_request(
        {
            "code": code,
            "client_id": config.YOUTUBE_CLIENT_ID,
            "client_secret": config.YOUTUBE_CLIENT_SECRET,
            "redirect_uri": config.YOUTUBE_REDIRECT_URI,
            "grant_type": "authorization_code",
        }
    )
    token = {
        "access_token": data.get("access_token"),
        "refresh_token": data.get("refresh_token") or (load_token() or {}).get("refresh_token"),
        "expires_at": time.time() + float(data.get("expires_in") or 3600),
        "scope": data.get("scope"),
    }
    if not token["refresh_token"]:
        raise RuntimeError("Google no devolvió un permiso permanente; vuelve a intentarlo.")
    _save_token(token)
    return token


def _access_token(force: bool = False) -> str:
    tok = load_token()
    if not tok:
        raise RuntimeError("YouTube no está conectado. Pulsa «Conectar YouTube» en la web.")
    if not force and tok.get("access_token") and float(tok.get("expires_at") or 0) > time.time() + 60:
        return tok["access_token"]
    if not tok.get("refresh_token"):
        raise RuntimeError("La sesión de YouTube caducó. Vuelve a pulsar «Conectar YouTube».")
    data = _token_request(
        {
            "client_id": config.YOUTUBE_CLIENT_ID,
            "client_secret": config.YOUTUBE_CLIENT_SECRET,
            "refresh_token": tok["refresh_token"],
            "grant_type": "refresh_token",
        }
    )
    tok["access_token"] = data.get("access_token")
    tok["expires_at"] = time.time() + float(data.get("expires_in") or 3600)
    if data.get("refresh_token"):
        tok["refresh_token"] = data["refresh_token"]
    _save_token(tok)
    return tok["access_token"]


def upload_video(
    path,
    title: str,
    description: str = "",
    privacy: str | None = None,
    tags: list[str] | None = None,
    log=print,
) -> dict:
    """Sube un MP4 a YouTube. Devuelve {"id", "url", "privacy"}."""
    import httpx

    if not configured():
        raise RuntimeError("Falta configurar YOUTUBE_CLIENT_ID y YOUTUBE_CLIENT_SECRET en el archivo .env.")
    if not connected():
        raise RuntimeError("YouTube no está conectado. Pulsa «Conectar YouTube» en la web.")
    file = Path(path)
    if not file.exists():
        raise RuntimeError("No se encontró el archivo del clip.")
    privacy = (privacy or config.YOUTUBE_PRIVACY or "private").lower()
    if privacy not in PRIVACY:
        privacy = "private"
    body = {
        "snippet": {
            "title": (" ".join((title or "Clip").split())[:100]) or "Clip",
            "description": (description or "")[:4900],
            "tags": tags or ["shorts"],
            "categoryId": str(config.YOUTUBE_CATEGORY_ID),
        },
        "status": {"privacyStatus": privacy, "selfDeclaredMadeForKids": False},
    }
    size = file.stat().st_size
    token = _access_token()
    with httpx.Client(timeout=120.0) as client:
        init = client.post(
            UPLOAD_URL,
            params={"uploadType": "resumable", "part": "snippet,status"},
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json; charset=UTF-8",
                "X-Upload-Content-Length": str(size),
                "X-Upload-Content-Type": "video/mp4",
            },
            json=body,
        )
        if init.status_code >= 400:
            raise RuntimeError(f"YouTube rechazó la subida ({init.status_code}): {init.text[:300]}")
        location = init.headers.get("location") or init.headers.get("Location")
    if not location:
        raise RuntimeError("YouTube no devolvió la dirección de subida.")
    log(f"Subiendo «{body['snippet']['title']}» a YouTube ({size / 1e6:.1f} MB)...")
    with file.open("rb") as fh:
        with httpx.Client(timeout=1800.0) as client:
            resp = client.put(
                location,
                content=fh,
                headers={"Content-Type": "video/mp4", "Content-Length": str(size)},
            )
    if resp.status_code >= 400:
        raise RuntimeError(f"YouTube rechazó el archivo ({resp.status_code}): {resp.text[:300]}")
    data = resp.json()
    vid = data.get("id")
    if not vid:
        raise RuntimeError("YouTube no devolvió el identificador del video.")
    log(f"Video subido a YouTube: https://youtu.be/{vid} (privacidad: {privacy})")
    return {"id": vid, "url": f"https://youtu.be/{vid}", "privacy": privacy}
