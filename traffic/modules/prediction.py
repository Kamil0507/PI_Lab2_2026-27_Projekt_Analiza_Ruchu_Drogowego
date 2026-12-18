"""5.2 Śledzenie pojazdów i predykcja ruchu  –  właściciel: Oskar Krystek.

Wersja bazowa: trajektoria z historii + liniowa ekstrapolacja prędkości
z ostatniej sekundy, obcięta do kadru (spec. 5.2c: predykcja w obrębie kadru –
pojazd wyjeżdżający z kadru ma strzałkę do krawędzi obrazu, nie poza nią).
Do rozwinięcia: filtr Kalmana / wygładzanie, predykcja po łuku (skręty).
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
        """Punkty predykcji po 1/3, 2/3 i całym horyzoncie – tylko w obrębie kadru.

        Gdy pojazd wyjedzie z kadru przed końcem horyzontu, predykcja kończy się na krawędzi
        obrazu (ostatni punkt = przecięcie z krawędzią). Pojazd już poza kadrem: brak predykcji.
        """
        W, H = self.zones.width, self.zones.height
        if not (0 <= x <= W and 0 <= y <= H):
            return []
        # najdłuższy czas, przez który punkt zostaje w kadrze [0, W] x [0, H]
        t_max = self.horizon_s
        for p, v, hi in ((x, vx, W), (y, vy, H)):
            if v > 0:
                t_max = min(t_max, (hi - p) / v)
            elif v < 0:
                t_max = min(t_max, -p / v)
        out = []
        for t in (self.horizon_s / 3, 2 * self.horizon_s / 3, self.horizon_s):
            tc = min(t, t_max)
            if tc <= 0:
                break
            out.append((x + vx * tc, y + vy * tc))
            if tc < t:
                break   # dalsze punkty byłyby poza kadrem
        return out

    def paths(self) -> list[tuple[int, list[tuple[float, float]], tuple[float, float] | None]]:
        """Do rysowania: (track_id, trajektoria, koniec predykcji lub None) – bez zaokrąglania."""
        return [
            (tid, [(px, py) for _, px, py in pts], self._end(pts[-1][1], pts[-1][2], vx, vy) if moving else None)
            for tid, _, pts, vx, vy, moving in self._raw
        ]

    def _end(self, x: float, y: float, vx: float, vy: float) -> tuple[float, float] | None:
        pred = self._predicted(x, y, vx, vy)
        return pred[-1] if pred else None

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
