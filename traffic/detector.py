"""Wspólna detekcja i śledzenie pojazdów: YOLO26 + ByteTrack (Ultralytics).

YOLO26 jest end-to-end (bez NMS) i zoptymalizowany pod CPU, więc nadaje się
na laptopa bez karty NVIDIA (pomiary wydajności w README).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .contracts import VEHICLE_CLASSES, FrameResult, TrackedObject


@dataclass
class DetectorConfig:
    model: str = "yolo26n.pt"           # n/s/m/l/x – na CPU zacznij od n lub s
    # Własna konfiguracja ByteTrack (dłuższa pamięć zgubionych torów, wyższy próg nowego toru).
    tracker: str = str(Path(__file__).resolve().parents[1] / "config" / "bytetrack_traffic.yaml")
    # Niski próg celowo: ByteTrack w 2. etapie dopasowuje słabe detekcje (0.1–0.25) do istniejących
    # torów i dzięki temu nie gubi pojazdu przy zasłonięciu. Nowy tor powstaje dopiero od
    # new_track_thresh (0.35). Przy conf=0.3 słabe detekcje znikały przed trackerem → ~2x więcej ID.
    conf: float = 0.1
    iou: float = 0.5
    imgsz: int = 640
    device: str | None = None           # None = auto (cpu / cuda:0)
    classes: dict[int, str] = field(default_factory=lambda: dict(VEHICLE_CLASSES))
    # Wątki PyTorch na CPU. None = domyślne Ultralytics (liczba rdzeni logicznych - 1).
    threads: int | None = None


class VehicleTracker:
    """Zamienia klatki obrazu na `FrameResult` z pojazdami i tymczasowymi ID."""

    def __init__(self, cfg: DetectorConfig | None = None):
        from ultralytics import YOLO  # import tu, żeby testy modułów nie wymagały torcha

        self.cfg = cfg or DetectorConfig()
        self.model = YOLO(self.cfg.model)
        self._threads_set = False
        self._classes = list(self.cfg.classes)

    def reset(self) -> None:
        """Czyści stan trackera (np. przy zmianie źródła obrazu)."""
        predictor = getattr(self.model, "predictor", None)
        if predictor is not None and getattr(predictor, "trackers", None):
            for t in predictor.trackers:
                t.reset()

    def update(self, frame: np.ndarray, frame_idx: int, ts: float) -> FrameResult:
        h, w = frame.shape[:2]
        results = self.model.track(
            frame,
            persist=True,
            tracker=self.cfg.tracker,
            conf=self.cfg.conf,
            iou=self.cfg.iou,
            imgsz=self.cfg.imgsz,
            classes=self._classes,
            device=self.cfg.device,
            verbose=False,
        )
        if self.cfg.threads and not self._threads_set:
            # dopiero po 1. wywołaniu: Ultralytics ustawia liczbę wątków przy tworzeniu predyktora
            import torch

            torch.set_num_threads(self.cfg.threads)
            self._threads_set = True
        objects: list[TrackedObject] = []
        boxes = results[0].boxes
        if boxes is not None and boxes.id is not None:
            ids = boxes.id.int().tolist()
            xyxy = boxes.xyxy.tolist()
            cls = boxes.cls.int().tolist()
            conf = boxes.conf.tolist()
            names = self.cfg.classes
            for tid, bb, c, p in zip(ids, xyxy, cls, conf):
                objects.append(
                    TrackedObject(
                        track_id=tid,
                        cls=names.get(c, str(c)),
                        conf=round(p, 3),
                        bbox=(round(bb[0], 1), round(bb[1], 1), round(bb[2], 1), round(bb[3], 1)),
                    )
                )
        return FrameResult(frame_idx=frame_idx, ts=round(ts, 3), width=w, height=h, objects=objects)
