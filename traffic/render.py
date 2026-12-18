"""Rysowanie wyników na klatce (podgląd / nagranie wynikowe / strumień MJPEG)."""
from __future__ import annotations

import weakref

import cv2
import numpy as np

from .contracts import FrameResult

ZONE_COLORS = {"lane": (255, 200, 0), "direction": (200, 200, 200), "intersection_box": (0, 165, 255), "ignore": (60, 60, 230)}
SEV_COLORS = {"low": (0, 200, 0), "medium": (0, 200, 255), "high": (0, 0, 255)}


# Warstwa stref jest stała dla danej kamery i rozdzielczości – liczymy ją raz, nie w każdej klatce.
_ZONE_LAYERS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _zone_layer(zones, shape) -> tuple[np.ndarray, np.ndarray]:
    """(kolory stref, maska poza strefami) dla danego ZoneIndex i rozmiaru klatki."""
    cached = _ZONE_LAYERS.get(zones)
    if cached is not None and cached[0].shape == shape:
        return cached
    color = np.zeros(shape, np.uint8)
    inside = np.zeros(shape[:2], np.uint8)
    for z in zones.camera.zones:
        pts = zones.polygon(z.id).astype(np.int32)
        cv2.fillPoly(color, [pts], ZONE_COLORS.get(z.type, (255, 255, 255)))
        cv2.fillPoly(inside, [pts], 255)
    cached = (color, cv2.bitwise_not(inside))
    _ZONE_LAYERS[zones] = cached
    return cached


def draw(frame: np.ndarray, fr: FrameResult, pipeline) -> np.ndarray:
    zones = pipeline.zones
    if zones is not None and frame.shape[:2] != (zones.height, zones.width):
        # strumień zmienił rozdzielczość – wyniki (fr) są w rozdzielczości stref, więc obraz też
        frame = cv2.resize(frame, (zones.width, zones.height), interpolation=cv2.INTER_AREA)
    if zones is not None and zones.camera.zones:
        # półprzezroczyste strefy: 0.8 obrazu + 0.2 koloru, poza strefami obraz bez zmian
        color, outside = _zone_layer(zones, frame.shape)
        img = cv2.addWeighted(frame, 0.8, color, 0.2, 0)
        cv2.copyTo(frame, outside, img)
        for z in zones.camera.zones:
            x, y = zones.polygon(z.id)[0]
            cv2.putText(img, z.id, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    else:
        img = frame.copy()

    pred = pipeline.modules.get("prediction")
    paths = {tid: (traj, end) for tid, traj, end in pred.paths()} if pred else {}

    anomalies = pipeline.modules.get("anomalies")
    flagged = {}
    if anomalies:
        for e in anomalies.active_events():
            flagged[e.track_id] = e

    gis = pipeline.modules.get("gis")
    for obj in fr.objects:
        x1, y1, x2, y2 = map(int, obj.bbox)
        # podpis: klasa ustalona głosowaniem (stabilna), a nie z pojedynczej klatki
        cls = (gis.track_class(obj.track_id) if gis else None) or obj.cls
        ev = flagged.get(obj.track_id)
        color = SEV_COLORS.get(ev.severity.value if ev.severity else None, (0, 0, 255)) if ev else (0, 255, 0)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"#{obj.track_id} {cls}" + (f" {ev.type}" if ev else "")
        cv2.putText(img, label, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        path = paths.get(obj.track_id)
        if path:
            traj, end = path
            if len(traj) > 1:
                cv2.polylines(img, [np.array(traj, np.int32)], False, (255, 255, 0), 2)
            if end is not None:
                start = tuple(map(int, traj[-1]))
                cv2.arrowedLine(img, start, tuple(map(int, end)), (255, 0, 255), 2, tipLength=0.3)
    cv2.putText(img, f"t={fr.ts:.1f}s  pojazdy={len(fr.objects)}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return img
