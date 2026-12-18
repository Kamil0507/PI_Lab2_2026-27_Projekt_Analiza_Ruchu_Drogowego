"""Historia położeń pojazdów – pomocnik współdzielony przez moduły."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

from .contracts import FrameResult

# Minimalny czas obserwacji toru, od którego ufamy prędkości (patrz Track.span).
MIN_SPAN_S = 0.5
# Prędkość powyżej tej wartości to błąd pomiaru (przeskok ramki na inny pojazd, punkt przy
# horyzoncie), a nie jazda – nie wchodzi do średnich, które inaczej zawyżałby jeden taki odczyt.
MAX_PLAUSIBLE_KMH = 200.0


@dataclass
class Track:
    track_id: int
    cls: str
    points: deque = field(default_factory=lambda: deque(maxlen=120))  # (ts, x, y) – punkt kontaktu z jezdnią
    first_ts: float = 0.0
    last_ts: float = 0.0

    @property
    def span(self) -> float:
        """Jak długo [s] obserwujemy pojazd (w obrębie historii). Do ~0.5 s prędkość
        jest niewiarygodna – nowy tor ma prędkość 0, co wyglądałoby jak postój."""
        return self.points[-1][0] - self.points[0][0] if len(self.points) > 1 else 0.0

    def window_start(self, window_s: float) -> tuple[float, float, float]:
        """Punkt (ts, x, y) sprzed co najmniej `window_s` s (albo najstarszy w historii)."""
        t1 = self.points[-1][0]
        for p in reversed(self.points):
            if t1 - p[0] >= window_s:
                return p
        return self.points[0]

    def velocity(self, window_s: float = 1.0) -> tuple[float, float]:
        """Średnia prędkość [px/s] z ostatnich `window_s` sekund."""
        if len(self.points) < 2:
            return (0.0, 0.0)
        t1, x1, y1 = self.points[-1]
        t0, x0, y0 = self.window_start(window_s)
        dt = t1 - t0
        if dt <= 0:
            return (0.0, 0.0)
        return ((x1 - x0) / dt, (y1 - y0) / dt)

    def speed(self, window_s: float = 1.0) -> float:
        return math.hypot(*self.velocity(window_s))

    def speed_kmh(self, zones, window_s: float = 1.0) -> float | None:
        """Prędkość [km/h] po jezdni – wymaga homografii kamery (None bez niej)."""
        if len(self.points) < 2 or not zones.calibrated:
            return None
        t1, x1, y1 = self.points[-1]
        t0, x0, y0 = self.window_start(window_s)
        if t1 <= t0:
            return None
        d = zones.distance_m((x0, y0), (x1, y1))
        if d is None:
            return None
        kmh = d / (t1 - t0) * 3.6
        return kmh if kmh <= MAX_PLAUSIBLE_KMH else None

    def displacement_m(self, zones, window_s: float) -> float | None:
        """Przesunięcie po jezdni [m] w ostatnich `window_s` s – wymaga homografii (None bez niej)."""
        if len(self.points) < 2 or not zones.calibrated:
            return None
        _, x0, y0 = self.window_start(window_s)
        _, x1, y1 = self.points[-1]
        return zones.distance_m((x0, y0), (x1, y1))

    def displacement(self, window_s: float) -> tuple[float, float]:
        if len(self.points) < 2:
            return (0.0, 0.0)
        _, x1, y1 = self.points[-1]
        _, x0, y0 = self.window_start(window_s)
        return (x1 - x0, y1 - y0)


class TrackHistory:
    def __init__(self, max_age_s: float = 3.0, maxlen: int = 120):
        self.max_age_s = max_age_s
        self.maxlen = maxlen
        self.tracks: dict[int, Track] = {}

    def update(self, frame: FrameResult) -> list[Track]:
        active = []
        for obj in frame.objects:
            tr = self.tracks.get(obj.track_id)
            if tr is None:
                tr = Track(obj.track_id, obj.cls, deque(maxlen=self.maxlen), first_ts=frame.ts)
                self.tracks[obj.track_id] = tr
            x, y = obj.anchor
            tr.points.append((frame.ts, x, y))
            tr.last_ts = frame.ts
            active.append(tr)
        for tid in [t for t, tr in self.tracks.items() if frame.ts - tr.last_ts > self.max_age_s]:
            del self.tracks[tid]
        return active
