"""Zliczanie pojazdów odporne na błędy trackera – wspólne dla modułów GIS i pasów.

Problem (zmierzony w tools/audit_analysis.py na nagraniach 18.12.2026):
ID z ByteTrack ≠ pojazd. 30–45% ID to tory krótsze niż 0.5 s (migające detekcje,
odblaski), a kolejne 10–25% to ten sam pojazd zgubiony na chwilę (zasłonięty
przez pieszych, inny pojazd, słup) i podjęty pod nowym ID. Liczenie "unikalnych ID"
zawyżało więc liczby mniej więcej dwukrotnie.

Rozwiązanie:
  1. potwierdzenie – tor staje się pojazdem dopiero po `min_seen_s` obserwacji,
  2. sklejanie – nowy tor, który zaczyna się tam, dokąd dojechałby niedawno zgubiony
     pojazd (ekstrapolacja liniowa, do `relink_s` sekund), dostaje jego numer pojazdu.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .contracts import FrameResult


@dataclass
class _TrackState:
    first_ts: float
    last_ts: float
    x0: float               # punkt kontaktu z jezdnią przy pierwszej obserwacji
    y0: float
    x: float                # ... przy ostatniej obserwacji
    y: float
    w: float                # szerokość bboxa [px] – skala tolerancji przy sklejaniu
    hist: list              # krótka historia (ts, x, y) do prędkości
    vehicle: int | None = None


class VehicleCounter:
    def __init__(self, width: int, height: int, min_seen_s: float = 1.0, relink_s: float = 1.5,
                 relink_px: float = 40.0, edge_margin: float = 0.05, forget_s: float = 5.0):
        self.W, self.H = width, height
        self.min_seen_s = min_seen_s
        self.relink_s = relink_s
        self.relink_px = relink_px
        self.edge_margin = edge_margin
        self.forget_s = forget_s
        self._tracks: dict[int, _TrackState] = {}
        self._next_vehicle = 1
        self.vehicle_count = 0
        self.relinked = 0

    def _interior(self, x: float, y: float) -> bool:
        m = self.edge_margin
        return m * self.W < x < (1 - m) * self.W and m * self.H < y < (1 - m) * self.H

    @staticmethod
    def _velocity(st: _TrackState) -> tuple[float, float]:
        t1, x1, y1 = st.hist[-1]
        for t0, x0, y0 in reversed(st.hist):
            if t1 - t0 >= 0.5:
                return (x1 - x0) / (t1 - t0), (y1 - y0) / (t1 - t0)
        return 0.0, 0.0

    def _find_lost(self, st: _TrackState, ts: float, active: set[int]) -> int | None:
        """Szuka zgubionego pojazdu, którego kontynuacją może być tor `st`."""
        best, best_d = None, None
        for tid, o in self._tracks.items():
            if tid in active or o.vehicle is None or o.last_ts >= st.first_ts:
                continue
            gap = st.first_ts - o.last_ts
            if gap > self.relink_s or not self._interior(o.x, o.y):
                continue
            vx, vy = self._velocity(o)
            d = math.hypot(st.x0 - (o.x + vx * gap), st.y0 - (o.y + vy * gap))
            if d < max(self.relink_px, 0.8 * o.w) and (best_d is None or d < best_d):
                # pojazd nie może mieć dwóch aktywnych torów naraz
                if not any(self._tracks[a].vehicle == o.vehicle for a in active if a in self._tracks):
                    best, best_d = o.vehicle, d
        return best

    def update(self, frame: FrameResult) -> dict[int, int]:
        """Zwraca {track_id: numer_pojazdu} dla potwierdzonych torów w tej klatce."""
        ts = frame.ts
        active = {o.track_id for o in frame.objects}
        out: dict[int, int] = {}
        gaps: dict[int, float] = {}
        for o in frame.objects:
            x, y = o.anchor
            st = self._tracks.get(o.track_id)
            if st is None:
                st = _TrackState(ts, ts, x, y, x, y, o.bbox[2] - o.bbox[0], [])
                self._tracks[o.track_id] = st
            gaps[o.track_id] = ts - st.last_ts
            st.last_ts, st.x, st.y, st.w = ts, x, y, o.bbox[2] - o.bbox[0]
            st.hist.append((ts, x, y))
            if len(st.hist) > 60:
                del st.hist[0]
            if st.vehicle is None and ts - st.first_ts >= self.min_seen_s:
                v = self._find_lost(st, ts, active - {o.track_id})
                if v is None:
                    v = self._next_vehicle
                    self._next_vehicle += 1
                    self.vehicle_count += 1
                else:
                    self.relinked += 1
                st.vehicle = v
            if st.vehicle is not None:
                out[o.track_id] = st.vehicle
        # Konflikt: tor sklejony ze zgubionym pojazdem, a tracker odzyskał też stary tor –
        # widać dwa obiekty naraz, więc to dwa pojazdy. Nowy numer dostaje tor, który wrócił po przerwie.
        holder: dict[int, int] = {}
        for tid in sorted(out, key=lambda t: gaps[t]):
            v = out[tid]
            if v in holder:
                v = self._next_vehicle
                self._next_vehicle += 1
                self.vehicle_count += 1
                self._tracks[tid].vehicle = out[tid] = v
            holder[v] = tid
        for tid in [t for t, s in self._tracks.items() if ts - s.last_ts > self.forget_s]:
            del self._tracks[tid]
        return out
