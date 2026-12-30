"""Encuadre 9:16: recorte que llena el marco centrado en la cara, fondo desenfocado o mezcla por escenas."""

from __future__ import annotations

import statistics
import time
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


def _detect_face_centers(video: str | Path, t0: float, t1: float, budget: float = 5.0) -> list[tuple[float, float]]:
    """Devuelve (cx/ancho, ancho de cara/ancho) de las caras detectadas en el rango."""
    return [(c, w) for _, c, w in _detect_faces_timed(video, t0, t1, budget)]


def _detect_faces_timed(
    video: str | Path, t0: float, t1: float, budget: float = 6.0
) -> list[tuple[float, float, float]]:
    """Devuelve (tiempo absoluto, cx/ancho, ancho de cara/ancho) de las caras detectadas en el rango."""
    import cv2

    centers: list[tuple[float, float, float]] = []
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return centers
    budget_end = time.time() + budget  # la detección nunca debe alargar el trabajo demasiado
    try:
        duration = max(0.1, t1 - t0)
        step = max(0.35, duration / 20.0)  # máximo ~20 muestras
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
        next_t = t0
        idx = 0
        while True:
            if not cap.grab():
                break
            t = t0 + idx / fps
            idx += 1
            if t >= t1 - 0.1:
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
                centers.append((float(t), float(found[0][1]), float(found[0][2])))
    finally:
        cap.release()
    return centers


def _detect_scene_cuts(video: str | Path, t0: float, t1: float) -> list[float]:
    """Devuelve los tiempos absolutos donde cambia la escena (corte de plano)."""
    import cv2

    cuts: list[float] = []
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return cuts
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        base = 0.0
        if t0 > 1.0:
            cap.set(cv2.CAP_PROP_POS_MSEC, t0 * 1000.0)
            base = t0
        prev = None
        idx = 0
        next_t = base
        while True:
            if not cap.grab():
                break
            t = base + idx / fps
            idx += 1
            if t >= t1 - 0.05:
                break
            if t < next_t:
                continue
            next_t = t + 0.12
            ok, frame = cap.retrieve()
            if not ok:
                continue
            g = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 90))
            if prev is not None:
                diff = float(cv2.absdiff(prev, g).mean())
                if diff >= 40.0 and (not cuts or t - cuts[-1] >= 1.0):
                    cuts.append(round(t, 2))
            prev = g
    finally:
        cap.release()
    return cuts


def _reliable_face(faces: list[tuple[float, float]], sw: int, crop_w: int) -> tuple[bool, float, float]:
    """Elige el grupo de caras mas consistente y dice si es fiable y donde centrar."""
    if not faces:
        return False, 0.5, 0.0
    clusters = []
    for c, _ in faces:
        group = [(cc, ww) for cc, ww in faces if abs(cc - c) <= 0.12]
        clusters.append(group)
    best = max(clusters, key=len)
    centers = [c for c, _ in best]
    widths = [w for _, w in best]
    cx = 0.65 * statistics.median(centers) + 0.35 * (sum(centers) / len(centers))
    face_px = statistics.median(widths) * sw
    spread = max(centers) - min(centers)
    # Cara fiable: aparece en varias muestras seguidas, es grande, cabe en el recorte y no se mueve.
    reliable = (
        len(best) >= 3
        and face_px >= sw * 0.15
        and crop_w >= face_px * 0.95
        and spread <= 0.12
    )
    return reliable, cx, face_px


def _range_plan(
    faces: list[tuple[float, float]],
    sw: int,
    usable_h: int,
    crop_w: int,
    mode: str,
    log=None,
    label: str = "",
) -> dict:
    reliable, cx_frac, _ = _reliable_face(faces, sw, crop_w)
    plan = {
        "layout": "blur",
        "crop_w": sw,
        "crop_h": usable_h,
        "crop_x": 0,
        "crop_y": 0,
        "face_found": len(faces) > 0,
        "face_center": round(cx_frac, 3),
        "reliable_face": reliable,
    }
    if mode == "blur" or (mode == "auto" and not reliable):
        # Pantalla, juego, plano abierto: cuadro completo sobre fondo desenfocado
        if log:
            log(f"Encuadre{label}: fondo desenfocado con cuadro completo (cara fiable: {'sí' if reliable else 'no'})")
        return plan
    # Recorte que llena el marco 9:16, centrado en la cara si es fiable y si no en el centro
    if reliable and abs(cx_frac - 0.5) >= 0.035:
        x = cx_frac * sw - crop_w / 2.0
        # Limitar el desplazamiento lateral a ±25% para no perder contexto
        center = (sw - crop_w) / 2.0
        x = max(max(0.0, center - sw * 0.25), min(min(sw - crop_w, center + sw * 0.25), x))
    else:
        x = (sw - crop_w) / 2.0
    x = max(0.0, min(sw - crop_w, x))
    plan.update({"layout": "crop", "crop_w": crop_w, "crop_h": usable_h, "crop_x": int(round(x / 2.0) * 2), "crop_y": 0})
    if log:
        log(
            f"Encuadre{label}: recorte {crop_w}x{usable_h} x={plan['crop_x']} que llena el 9:16 "
            f"(cara fiable: {'sí' if reliable else 'no'})"
        )
    return plan


def plan_layout(
    video: str | Path, t0: float, t1: float, info: dict, log=print, layout_mode: str | None = None
) -> dict:
    """Calcula el encuadre del clip.

    `layout_mode`: "auto" (cara fiable -> recorte que llena; si no, fondo desenfocado; por escenas),
    "crop" (llenar 9:16 siempre) o "blur" (fondo desenfocado siempre).
    El resultado lleva `segments` con el encuadre de cada tramo (en segundos desde el inicio del clip).
    """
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
        "segments": [],
        "layout_mode": None,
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

    mode = layout_mode if layout_mode in ("crop", "blur") else "auto"
    crop_w = min(_even(usable_h * target_ar), _even(sw))
    dur = max(0.5, float(t1) - float(t0))
    if mode == "auto":
        cuts = [c for c in _detect_scene_cuts(video, t0, t1) if t0 + 1.0 < c < t1 - 1.0]
        bounds = [t0] + cuts + [t1]
    else:
        bounds = [t0, t1]
    bounds = [b for i, b in enumerate(bounds) if i == 0 or b - bounds[i - 1] >= 1.0]
    # Presupuesto proporcional a la duración para que el análisis termine siempre
    budget = min(20.0, 5.0 + 0.3 * dur)
    all_faces = _detect_faces_timed(video, t0, t1, budget=budget)
    segments = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        label = f" {a - t0:.1f}-{b - t0:.1f}s" if len(bounds) > 2 else ""
        faces = [(c, w) for (t, c, w) in all_faces if a - 0.2 <= t <= b + 0.2]
        sp = _range_plan(faces, sw, usable_h, crop_w, mode, log=log, label=label)
        sp["start"] = round(a - t0, 3)
        sp["end"] = round(b - t0, 3)
        segments.append(sp)
    if not segments:
        faces = [(c, w) for (_, c, w) in all_faces]
        segments = [dict(_range_plan(faces, sw, usable_h, crop_w, mode, log=log), start=0.0, end=round(dur, 3))]
    # Unir tramos seguidos con el mismo encuadre
    merged: list[dict] = []
    for sp in segments:
        prev = merged[-1] if merged else None
        if (
            prev
            and prev["layout"] == sp["layout"]
            and prev["crop_x"] == sp["crop_x"]
            and prev["crop_w"] == sp["crop_w"]
            and prev["crop_h"] == sp["crop_h"]
            and prev["crop_y"] == sp["crop_y"]
        ):
            prev["end"] = sp["end"]
        else:
            merged.append(sp)
    segments = merged
    layouts = {s["layout"] for s in segments}
    first = segments[0]
    plan.update(
        {
            "layout": first["layout"] if len(layouts) == 1 else "mixed",
            "crop_w": first["crop_w"],
            "crop_h": first["crop_h"],
            "crop_x": first["crop_x"],
            "crop_y": first["crop_y"],
            "face_found": any(s.get("face_found") for s in segments),
            "face_center": first.get("face_center"),
            "segments": segments,
            "layout_mode": mode,
        }
    )
    return plan
