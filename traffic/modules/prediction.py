"""5.2 Śledzenie pojazdów i predykcja ruchu  –  właściciel: Oskar Krystek.

Wersja bazowa: trajektoria z historii + liniowa ekstrapolacja prędkości
z ostatniej sekundy. Do rozwinięcia: filtr Kalmana / wygładzanie, predykcja
po łuku (skręty), obcinanie predykcji do kadru.
"""
from __future__ import annotations

from typing import Any

from ..contracts import Event, FrameResult
from ..history import MIN_SPAN_S, TrackHistory
from .base import AnalysisModule


class PredictionModule(AnalysisModule):
    name = "prediction"

    def __init__(self, zones, horizon_s: float = 1.5, min_speed_px_s: float = 15.0):
        super().__init__(zones)
        self.horizon_s = horizon_s
        self.min_speed = min_speed_px_s
        self.history = TrackHistory()
        self._raw: list[tuple] = []
        self._latest: dict[int, dict[str, Any]] | None = {}

    def on_frame(self, frame: FrameResult) -> list[Event]:
        # Tylko surowy stan (tor + prędkość). Zaokrąglone listy punktów buduje dopiero
        # snapshot() – i to raz na klatkę – bo budowanie ich dla ~30 torów × 120 punktów
        # w każdej klatce zajmowało ~2/3 czasu wszystkich modułów, a API pyta o nie co 0,5 s.
        self._raw = []
        for tr in self.history.update(frame):
            vx, vy = tr.velocity(1.0)
            moving = tr.span >= MIN_SPAN_S and (vx * vx + vy * vy) ** 0.5 >= self.min_speed
            # kopia punktów: deque toru zmienia się w następnej klatce
            self._raw.append((tr.track_id, tr.cls, tuple(tr.points), vx, vy, moving))
        self._latest = None
        return []

    def _predicted(self, x: float, y: float, vx: float, vy: float) -> list[tuple[float, float]]:
        return [(x + vx * t, y + vy * t) for t in (self.horizon_s / 3, 2 * self.horizon_s / 3, self.horizon_s)]

    def paths(self) -> list[tuple[int, list[tuple[float, float]], tuple[float, float] | None]]:
        """Do rysowania: (track_id, trajektoria, koniec predykcji lub None) – bez zaokrąglania."""
        return [
            (tid, [(px, py) for _, px, py in pts], self._predicted(pts[-1][1], pts[-1][2], vx, vy)[-1] if moving else None)
            for tid, _, pts, vx, vy, moving in self._raw
        ]

    def _build(self) -> dict[int, dict[str, Any]]:
        out: dict[int, dict[str, Any]] = {}
        for tid, cls, pts, vx, vy, moving in self._raw:
            _, x, y = pts[-1]
            out[tid] = {
                "track_id": tid,
                "cls": cls,
                "trajectory": [(round(px, 1), round(py, 1)) for _, px, py in pts],
                "predicted": [(round(px, 1), round(py, 1)) for px, py in self._predicted(x, y, vx, vy)] if moving else [],
                "velocity_px_s": (round(vx, 1), round(vy, 1)),
            }
        return out

    def snapshot(self) -> dict[str, Any]:
        if self._latest is None:
            self._latest = self._build()
        return {"tracks": list(self._latest.values())}
