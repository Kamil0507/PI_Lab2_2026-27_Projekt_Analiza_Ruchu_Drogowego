"""Wspólna detekcja i śledzenie pojazdów: YOLO26 + ByteTrack (Ultralytics).

YOLO26 jest end-to-end (bez NMS) i zoptymalizowany pod CPU, więc nadaje się
na laptopa bez karty NVIDIA (pomiary wydajności w README).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .contracts import VEHICLE_CLASSES, FrameResult, TrackedObject

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


def onnx_weights(model: str) -> Path | None:
    """Wersja ONNX modelu (`tools/export_onnx.py`), jeśli istnieje, jest aktualna i jest ONNX Runtime.

    Na CPU ONNX Runtime liczy ~2x szybciej niż PyTorch, z identycznymi detekcjami
    (pomiar 18.12.2026: Shibuya 9,2 -> 17,7 kl/s, Fresno 14,2 -> 34,3 kl/s). Plik starszy
    od wag .pt (np. po ponownym uczeniu) jest pomijany – wtedy liczy PyTorch.
    """
    pt = Path(model)
    onnx = pt.with_suffix(".onnx")
    if pt.suffix != ".pt" or not onnx.exists():
        return None
    if pt.exists() and onnx.stat().st_mtime < pt.stat().st_mtime:
        return None
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return None
    return onnx


def tracker_for(model: str, default: str) -> str:
    """Konfiguracja ByteTrack dla modelu: config/bytetrack_<stem>.yaml, jeśli istnieje."""
    own = CONFIG_DIR / f"bytetrack_{Path(model).stem}.yaml"
    return str(own) if own.exists() else default


@dataclass
class DetectorConfig:
    model: str = "yolo26n.pt"           # n/s/m/l/x – na CPU zacznij od n lub s
    # Własna konfiguracja ByteTrack (dłuższa pamięć zgubionych torów, wyższy próg nowego toru).
    # Model może mieć własne progi: config/bytetrack_<nazwa modelu>.yaml (np. dotrenowany model
    # daje pewniejsze wyniki, więc nowy tor zakłada od wyższego progu) – patrz tracker_for().
    tracker: str = str(CONFIG_DIR / "bytetrack_traffic.yaml")
    # Niski próg celowo: ByteTrack w 2. etapie dopasowuje słabe detekcje (0.1–0.25) do istniejących
    # torów i dzięki temu nie gubi pojazdu przy zasłonięciu. Nowy tor powstaje dopiero od
    # new_track_thresh (0.35). Przy conf=0.3 słabe detekcje znikały przed trackerem → ~2x więcej ID.
    conf: float = 0.1
    iou: float = 0.5
    imgsz: int = 640
    device: str | None = None           # None = auto (cpu / cuda:0)
    classes: dict[int, str] = field(default_factory=lambda: dict(VEHICLE_CLASSES))
    # Wątki PyTorch na CPU. None = domyślne Ultralytics (liczba rdzeni logicznych - 1),
    # a przy ONNX Runtime – 1 (patrz VehicleTracker.torch_threads).
    threads: int | None = None
    # Szybszy ONNX Runtime zamiast PyTorch, gdy obok wag .pt leży aktualny plik .onnx.
    use_onnx: bool = True


# liczba wątków PyTorch przed pierwszą zmianą (do przywrócenia dla modeli liczonych przez PyTorch)
_DEFAULT_TORCH_THREADS: int | None = None

Roi = tuple[float, float, float, float]   # (x1, y1, x2, y2) znormalizowane 0..1


def roi_from_zones(camera, margin: float = 0.06, max_area: float = 0.85) -> Roi | None:
    """Prostokąt obejmujący wszystkie strefy kamery (bez "ignore") z marginesem.

    YOLO dostaje tylko ten wycinek kadru – niebo, dachy i dalekie ulice poza strefami
    nie zabierają czasu. None, gdy kamera nie ma stref, ma wyłączone `crop_to_zones`
    albo strefy zajmują prawie cały kadr (wtedy wycinanie nic nie daje).
    """
    if not getattr(camera, "crop_to_zones", True):
        return None
    pts = [pt for z in camera.zones if z.type != "ignore" for pt in z.polygon]
    if not pts:
        return None
    xs, ys = [x for x, _ in pts], [y for _, y in pts]
    x1, y1 = max(0.0, min(xs) - margin), max(0.0, min(ys) - margin)
    x2, y2 = min(1.0, max(xs) + margin), min(1.0, max(ys) + margin)
    if (x2 - x1) * (y2 - y1) > max_area:
        return None
    return (x1, y1, x2, y2)


class VehicleTracker:
    """Zamienia klatki obrazu na `FrameResult` z pojazdami i tymczasowymi ID.

    `roi` – analizowany wycinek kadru. Rozmiar wejścia YOLO jest zmniejszany proporcjonalnie
    do wycinka, więc pojazdy mają tyle samo pikseli co przy całym kadrze (ta sama skuteczność),
    a obliczeń jest mniej o tyle, o ile wycinek jest mniejszy od kadru.
    """

    def __init__(self, cfg: DetectorConfig | None = None, roi: Roi | None = None):
        from ultralytics import (
            YOLO,  # import tu, żeby testy modułów nie wymagały torcha
        )

        self.cfg = cfg or DetectorConfig()
        onnx = onnx_weights(self.cfg.model) if self.cfg.use_onnx else None
        self.engine = "onnx" if onnx else "pytorch"
        self.model = YOLO(str(onnx) if onnx else self.cfg.model, task="detect")
        self._threads_set = False
        # Klasy wybieramy po NAZWIE z modelu: model COCO ma pojazdy pod id 2,3,5,7, a nasz
        # dotrenowany model (tools/train_model.py) ma tylko 4 klasy pojazdów pod id 0–3.
        wanted = set(self.cfg.classes.values())
        self._names = {i: n for i, n in self.model.names.items() if n in wanted}
        if not self._names:
            raise ValueError(f"Model {self.cfg.model} nie zna żadnej z klas: {', '.join(sorted(wanted))}")
        self._classes = list(self._names)
        self.roi = roi
        self.tracker = tracker_for(self.cfg.model, self.cfg.tracker)
        # Z ONNX Runtime PyTorch robi już tylko przygotowanie obrazu (BGR→RGB, /255) i obróbkę wyniku –
        # małe operacje, na których pula wątków OpenMP nic nie zyskuje, a jej aktywne czekanie zabiera
        # rdzenie wątkom ONNX Runtime. Pomiar 18.12.2026 (Shibuya, yolo26n_traffic.onnx, obciążony CPU,
        # 2 serie): 483/571 -> 334/387 ms na klatkę, czas CPU 638/685 -> 423/394 ms.
        self.torch_threads = self.cfg.threads or (1 if self.engine == "onnx" else None)

    def _crop(self, frame: np.ndarray) -> tuple[np.ndarray, int, int, int]:
        """Wycinek do detekcji, jego przesunięcie (x, y) i rozmiar wejścia YOLO."""
        h, w = frame.shape[:2]
        if not self.roi:
            return frame, 0, 0, self.cfg.imgsz
        x1, y1 = int(self.roi[0] * w), int(self.roi[1] * h)
        x2, y2 = round(self.roi[2] * w), round(self.roi[3] * h)
        crop = frame[y1:y2, x1:x2]
        # ta sama skala co dla całego kadru: imgsz * (dłuższy bok wycinka / dłuższy bok kadru)
        size = self.cfg.imgsz * max(x2 - x1, y2 - y1) / max(w, h)
        return crop, x1, y1, max(160, int(-(-size // 32) * 32))

    def reset(self) -> None:
        """Czyści stan trackera (np. przy zmianie źródła obrazu)."""
        predictor = getattr(self.model, "predictor", None)
        if predictor is not None and getattr(predictor, "trackers", None):
            for t in predictor.trackers:
                t.reset()

    def update(self, frame: np.ndarray, frame_idx: int, ts: float) -> FrameResult:
        h, w = frame.shape[:2]
        crop, ox, oy, imgsz = self._crop(frame)
        results = self.model.track(
            crop,
            persist=True,
            tracker=self.tracker,
            conf=self.cfg.conf,
            iou=self.cfg.iou,
            imgsz=imgsz,
            classes=self._classes,
            device=self.cfg.device,
            verbose=False,
        )
        if not self._threads_set:
            # dopiero po 1. wywołaniu (predyktor już istnieje). Liczba wątków PyTorch jest wspólna
            # dla całego procesu – sesja PyTorch po sesji ONNX wraca do domyślnej liczby wątków.
            global _DEFAULT_TORCH_THREADS
            import torch

            if _DEFAULT_TORCH_THREADS is None:
                _DEFAULT_TORCH_THREADS = torch.get_num_threads()
            want = self.torch_threads or _DEFAULT_TORCH_THREADS
            if torch.get_num_threads() != want:
                torch.set_num_threads(want)
            self._threads_set = True
        objects: list[TrackedObject] = []
        boxes = results[0].boxes
        if boxes is not None and boxes.id is not None:
            ids = boxes.id.int().tolist()
            xyxy = boxes.xyxy.tolist()
            cls = boxes.cls.int().tolist()
            conf = boxes.conf.tolist()
            names = self._names
            for tid, bb, c, p in zip(ids, xyxy, cls, conf):
                objects.append(
                    TrackedObject(
                        track_id=tid,
                        cls=names.get(c, str(c)),
                        conf=round(p, 3),
                        bbox=(round(bb[0] + ox, 1), round(bb[1] + oy, 1), round(bb[2] + ox, 1), round(bb[3] + oy, 1)),
                    )
                )
        return FrameResult(frame_idx=frame_idx, ts=round(ts, 3), width=w, height=h, objects=objects)
