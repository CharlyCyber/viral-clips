"""Encuadre 9:16: recorte centrado en la cara o fondo desenfocado si el video ya es estrecho."""

from __future__ import annotations

import statistics
from pathlib import Path

from . import config

CASCADE_FILES = (
    "haarcascade_frontalface_default.xml",
    "haarcascade_frontalface_alt2.xml",
    "haarcascade_profileface.xml",
)


def _even(n: float) -> int:
    v = int(round(n / 2.0) * 2)
    return max(2, v)


def _detect_face_centers(video: str | Path, t0: float, t1: float) -> list[tuple[float, float]]:
    """Devuelve (cx/ancho, ancho de cara/ancho) de las caras detectadas en el rango."""
    import cv2

    import time

    centers: list[tuple[float, float]] = []
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return centers
    budget_end = time.time() + 5.0  # la detección nunca debe alargar el trabajo más de ~5 s
    try:
        duration = max(0.1, t1 - t0)
        step = max(0.6, duration / 10.0)  # máximo ~10 muestras
        cascades = []
        classifier = getattr(cv2, "CascadeClassifier", None)
        if classifier is None:
            # OpenCV 5 eliminó los clasificadores Haar: se usa recorte centrado.
            return centers
        base = getattr(cv2, "data", None)
        base_dir = getattr(base, "haarcascades", "") if base else ""
        for name in CASCADE_FILES:
            path = str(Path(base_dir) / name)
            c = classifier(path)
            if not c.empty():
                cascades.append(c)
        if not cascades:
            return centers
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        if t0 > 5.0:
            cap.set(cv2.CAP_PROP_POS_MSEC, t0 * 1000.0)
        # Decodificar en orden con grab() (barato) y analizar solo algunos cuadros;
        # hacer seek (cap.set) por cada muestra era ~20 veces más lento en H.264.
        next_t = t0 + 0.4
        idx = 0
        while True:
            if not cap.grab():
                break
            t = t0 + idx / fps
            idx += 1
            if t >= t1 - 0.2:
                break
            if t < next_t:
                continue
            next_t = t + step
            ok, frame = cap.retrieve()
            if not ok:
                continue
            if time.time() > budget_end:
                break
            h, w = frame.shape[:2]
            scale = 480.0 / max(w, 1)
            small = cv2.resize(frame, (int(w * scale), int(h * scale))) if scale < 1 else frame
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)
            found = []
            for cascade in cascades:
                faces = cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(30, 30))
                for (x, y, fw, fh) in faces:
                    found.append((fw * fh, (x + fw / 2.0) / gray.shape[1], fw / gray.shape[1]))
                if found or time.time() > budget_end:
                    break
            if found:
                found.sort(reverse=True)
                centers.append((float(found[0][1]), float(found[0][2])))
    finally:
        cap.release()
    return centers


def plan_layout(video: str | Path, t0: float, t1: float, info: dict, log=print) -> dict:
    """Calcula el layout del clip: crop (con x), fit o blur."""
    sw, sh = int(info["width"]), int(info["height"])
    tw, th = config.TARGET_W, config.TARGET_H
    # Se descarta la franja inferior del video fuente (subtítulos/avisos propios del video)
    band = config.SOURCE_BOTTOM_CROP
    usable_h = _even(sh * (1.0 - band)) if band > 0 else _even(sh)
    usable_h = max(_even(sh * 0.5), min(_even(sh), usable_h))
    src_ar = sw / usable_h
    target_ar = tw / th
    plan = {
        "layout": "crop",
        "source_w": sw,
        "source_h": sh,
        "usable_h": usable_h,
        "crop_x": 0,
        "crop_y": 0,
        "crop_w": sw,
        "crop_h": sh,
        "face_found": False,
        "face_center": None,
    }
    if abs(src_ar - target_ar) / target_ar <= 0.06:
        # Ya es prácticamente 9:16
        plan["layout"] = "fit"
        return plan
    if src_ar < target_ar:
        # Más estrecho que 9:16 (vertical muy alto): fondo desenfocado con el cuadro completo
        plan["layout"] = "blur"
        plan.update({"crop_w": sw, "crop_h": sh, "crop_x": 0, "crop_y": 0})
        return plan

    # Más ancho que 9:16: se decide entre recorte sobre la cara o fondo desenfocado.
    # Un recorte 9:16 de un video horizontal es una franja muy estrecha (23-31% del ancho):
    # solo se usa si hay una cara grande y clara; si no, se muestra todo el cuadro.
    crop_h = usable_h
    crop_w = _even(crop_h * target_ar)
    crop_w = min(crop_w, _even(sw))
    faces = _detect_face_centers(video, t0, t1)
    centers = [c for c, _ in faces]
    widths = [w for _, w in faces]
    face_px = statistics.median(widths) * sw if widths else 0.0
    cx_frac = 0.5
    if centers:
        med = statistics.median(centers)
        mean = sum(centers) / len(centers)
        cx_frac = 0.65 * med + 0.35 * mean
    plan["face_found"] = len(faces) > 0
    plan["face_center"] = round(cx_frac, 3)
    spread = (max(centers) - min(centers)) if centers else 0.0
    # Cara fiable: detectada en varias muestras, grande, estable y que cabe con holgura en el recorte.
    # Las pantallas, juegos y planos abiertos suelen dar detecciones sueltas o pequeñas (falsos positivos).
    reliable_face = (
        len(faces) >= 5
        and face_px >= sw * 0.10
        and crop_w >= face_px * 1.5
        and spread <= 0.15
    )
    if crop_w >= sw * 0.94 or not reliable_face:
        # Sin cara fiable (pantalla, juego, plano abierto): cuadro completo sobre fondo difuminado
        plan["layout"] = "blur"
        plan.update({"crop_w": sw, "crop_h": usable_h, "crop_x": 0, "crop_y": 0})
        log(
            f"Encuadre: blur {sw}x{usable_h} "
            f"(cara: {'sí' if plan['face_found'] else 'no'}, centro={plan['face_center']})"
        )
        return plan

    plan.update({"crop_w": crop_w, "crop_h": crop_h, "crop_y": max(0, _even((usable_h - crop_h) / 2))})
    if abs(cx_frac - 0.5) < 0.035:
        # Cara centrada: recorte al centro
        x = (sw - crop_w) / 2.0
    else:
        x = cx_frac * sw - crop_w / 2.0
        # Limitar el desplazamiento lateral a ±25% para no perder contexto
        min_x = max(0.0, sw * 0.5 - crop_w / 2.0 - sw * 0.25)
        max_x = min(sw - crop_w, sw * 0.5 - crop_w / 2.0 + sw * 0.25)
        x = max(min_x, min(max_x, x))
    x = max(0.0, min(sw - crop_w, x))
    plan["crop_x"] = int(round(x / 2.0) * 2)
    log(
        f"Encuadre: {plan['layout']} {crop_w}x{crop_h} x={plan['crop_x']} "
        f"(cara: sí, centro={plan['face_center']})"
    )
    return plan
