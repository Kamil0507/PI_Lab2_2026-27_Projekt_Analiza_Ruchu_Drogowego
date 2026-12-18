"""Testy zmian wydajnościowych: wątek odczytu obrazu, podgląd bez stref "ignore",
leniwy snapshot predykcji, rysowanie z buforowaną warstwą stref."""
from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
import pytest

from traffic import detector
from traffic.contracts import FrameResult, TrackedObject
from traffic.pipeline import Pipeline, iter_frames
from traffic.render import draw
from traffic.zones import CameraConfig, Zone

CLIP = Path(__file__).resolve().parents[1] / "data" / "videos" / "test_clip.mp4"
needs_clip = pytest.mark.skipif(not CLIP.exists(), reason="brak data/videos/test_clip.mp4")

CAM = CameraConfig(
    camera_id="t",
    name="t",
    zones=[
        Zone(id="L1", type="lane", polygon=[(0, 0), (1, 0), (1, 0.8), (0, 0.8)], direction=(0, 1)),
        Zone(id="LOGO", type="ignore", polygon=[(0, 0.9), (0.3, 0.9), (0.3, 1), (0, 1)]),
    ],
)


def _sync_frames(path: str, stride: int) -> list[tuple[int, float]]:
    """Dotychczasowy (synchroniczny) odczyt – wzorzec do porównania."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    out, idx, pts0, last = [], -1, None, -1.0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        idx += 1
        if idx % stride:
            continue
        pts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        pts0 = pts if pts0 is None else pts0
        ts = pts - pts0 if pts > pts0 else idx / fps
        if ts <= last:
            ts = last + 1.0 / fps
        last = ts
        out.append((idx, ts))
    cap.release()
    return out


@needs_clip
@pytest.mark.parametrize("stride", [1, 3])
def test_threaded_reader_same_frames_as_sync(stride):
    got = [(i, ts) for i, ts, _ in iter_frames(str(CLIP), stride)]
    assert got == _sync_frames(str(CLIP), stride)


@needs_clip
def test_threaded_reader_stops_early():
    gen = iter_frames(str(CLIP), 1)
    first = next(gen)
    gen.close()  # zatrzymuje wątek czytnika bez wyjątku
    assert first[0] == 0


class _FakeTracker:
    """Zamiast YOLO: w każdej klatce jeden pojazd w pasie i jeden w strefie ignore."""

    def __init__(self, _cfg=None, roi=None):
        pass

    def update(self, frame, idx, ts):
        h, w = frame.shape[:2]
        objs = [
            TrackedObject(track_id=1, cls="car", conf=0.9, bbox=(10, 0.96 * h - 30, 60, 0.96 * h)),  # ignore
            TrackedObject(track_id=2, cls="car", conf=0.9, bbox=(200, 100 + idx, 260, 160 + idx)),
        ]
        return FrameResult(frame_idx=idx, ts=ts, width=w, height=h, objects=objs)


@needs_clip
def test_run_video_preview_gets_filtered_frame(monkeypatch, tmp_path):
    monkeypatch.setattr(detector, "VehicleTracker", _FakeTracker)
    p = Pipeline(CAM)
    seen = []
    tracks = tmp_path / "t.jsonl"
    p.run_video(str(CLIP), stride=5, max_frames=5, tracks_out=tracks,
                on_frame=lambda fr, _new, frame: seen.append([o.track_id for o in fr.objects]))
    # podgląd (on_frame) dostaje dokładnie to, co moduły – bez obiektu ze strefy ignore
    assert seen and all(ids == [2] for ids in seen)
    # plik tracków zostaje surowy (strefy ignore działają ponownie przy odtwarzaniu)
    first = FrameResult.model_validate_json(tracks.read_text(encoding="utf-8").splitlines()[0])
    assert [o.track_id for o in first.objects] == [1, 2]


def test_prediction_snapshot_lazy_and_draw():
    p = Pipeline(CAM)
    W, H = 640, 360
    for i in range(30):
        p.process(FrameResult(frame_idx=i, ts=i / 10, width=W, height=H, objects=[
            TrackedObject(track_id=7, cls="car", conf=0.9, bbox=(100, 50 + 5 * i, 140, 80 + 5 * i))]))
    tracks = p.modules["prediction"].snapshot()["tracks"]
    assert len(tracks) == 1 and len(tracks[0]["trajectory"]) == 30
    assert tracks[0]["predicted"] and tracks[0]["velocity_px_s"] == (0.0, 50.0)
    # ponowne wywołanie zwraca to samo (wynik buforowany do następnej klatki)
    assert p.modules["prediction"].snapshot()["tracks"] == tracks
    frame = np.full((H, W, 3), 100, np.uint8)
    vis = draw(frame, p.last_frame, p)
    assert vis.shape == frame.shape and vis is not frame
    assert (frame == 100).all()  # klatka źródłowa nietknięta
    assert tuple(vis[H - 1, W - 1]) == (100, 100, 100)  # poza strefami obraz bez zmian


@needs_clip
def test_live_mode_drops_late_frames():
    """Na żywo wolna analiza dostaje zawsze najnowszą klatkę, zamiast zostawać w tyle."""
    import time

    info: dict = {}
    got = []
    for idx, ts, _ in iter_frames(str(CLIP), 1, realtime=True, info=info, drop_late=True):
        got.append(idx)
        time.sleep(0.2)  # analiza 5 kl/s, źródło 25 kl/s
    assert info["dropped"] > 30
    assert got == sorted(got) and got[-1] == 74  # kolejność zachowana, ostatnia klatka dotarła
    assert len(got) + info["dropped"] == 75


class _BurstCapture:
    """Strumień HLS: 50 klatek (2 s przy 25 kl/s) dostępnych od razu, jak segment z bufora."""

    def __init__(self, *a, **k):
        self.i = -1

    def isOpened(self):
        return True

    def get(self, prop):
        return 25.0 if prop == cv2.CAP_PROP_FPS else self.i * 40.0

    def grab(self):
        self.i += 1
        return self.i < 50

    def read(self):
        ok = self.grab()
        return ok, (np.zeros((4, 4, 3), np.uint8) if ok else None)

    def release(self):
        pass


def test_stream_burst_is_paced(monkeypatch):
    """Segment HLS w jednej paczce: klatki rozłożone w czasie, analiza ~10 kl/s dostaje większość."""
    import time

    import traffic.pipeline as pl

    monkeypatch.setattr(pl.cv2, "VideoCapture", _BurstCapture)
    monkeypatch.setattr(pl, "resolve_source", lambda s: s)
    info: dict = {}
    got = []
    t0 = time.monotonic()
    for idx, ts, _ in iter_frames("https://example.test/live", 1, info=info):
        got.append(idx)
        time.sleep(0.1)  # analiza 10 kl/s
    elapsed = time.monotonic() - t0
    assert elapsed > 1.5                          # 2 s strumienia nie przeleciało w ułamku sekundy
    # Bez wyrównania cały segment trafia do kolejki naraz i analiza dostaje 1–2 klatki.
    # Z wyrównaniem – mniej więcej co obrót pętli analizy (~10 kl/s, ~20 klatek). Próg z zapasem:
    # pod obciążeniem CPU sleep(0.1) trwa dłużej i obrotów pętli jest mniej (bywało 11–14).
    assert len(got) >= 6
    # klatki rozłożone po całym segmencie, nie tylko początek i koniec
    assert max(b - a for a, b in pairwise(got)) <= 25
