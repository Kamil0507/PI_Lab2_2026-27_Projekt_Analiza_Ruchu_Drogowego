"""5.4 Analiza poszczególnych pasów ruchu  –  właściciel: Patryk Długosz.

Wersja bazowa: liczba pojazdów na pasie, długość kolejki (pojazdy stojące
lub wolne), średnia prędkość [px/s] i prosty wskaźnik płynności.
Porównanie pasów w oknach czasowych: `series` – dla każdego pasa przedziały
`bin_s` z liczbą pojazdów, średnią kolejką i płynnością (wykres w GUI, historia).
Do rozwinięcia: kolejka w metrach (homografia).
"""
from __future__ import annotations

from collections import deque
from typing import Any

from ..contracts import Event, FrameResult
from ..counting import VehicleCounter
from ..history import MIN_SPAN_S, TrackHistory
from .base import AnalysisModule


class LaneModule(AnalysisModule):
    name = "lanes"

    MAX_BINS = 240  # 4 h przy przedziałach 1-minutowych; starsze są w zapisanej historii (data/stats)

    def __init__(self, zones, slow_speed_px_s: float = 15.0, smooth_frames: int = 15, bin_s: float = 60.0):
        super().__init__(zones)
        self.slow_speed = slow_speed_px_s
        self.history = TrackHistory()
        self.lanes = zones.camera.zones_of("lane")
        self._buf = {z.id: deque(maxlen=smooth_frames) for z in self.lanes}
        # łączna liczba pojazdów na pasie – potwierdzone pojazdy, nie ID trackera
        self.counter = VehicleCounter(zones.width, zones.height)
        self._passed: dict[str, set[int]] = {z.id: set() for z in self.lanes}
        self.bin_s = bin_s
        # przedział -> pas -> [pojazdy (zbiór), suma kolejki, suma płynności, liczba klatek z ruchem]
        self._bins: dict[int, dict[str, list]] = {}

    def on_frame(self, frame: FrameResult) -> list[Event]:
        stats = {z.id: {"count": 0, "queue": 0, "speeds": []} for z in self.lanes}
        vehicles = self.counter.update(frame)
        b = int(frame.ts // self.bin_s)
        bins = self._bins.get(b)
        if bins is None:
            bins = self._bins[b] = {z.id: [set(), 0.0, 0.0, 0] for z in self.lanes}
            while len(self._bins) > self.MAX_BINS:
                del self._bins[min(self._bins)]
        for tr in self.history.update(frame):
            _, x, y = tr.points[-1]
            for z in self.lanes:
                if self.zones.contains(z.id, (x, y)):
                    s = stats[z.id]
                    s["count"] += 1
                    # prędkość świeżo wykrytego pojazdu jest nieznana (=0) – nie liczymy go do kolejki
                    if tr.span >= MIN_SPAN_S:
                        v = tr.speed(1.0)
                        s["speeds"].append(v)
                        if v < self.slow_speed:
                            s["queue"] += 1
                    if tr.track_id in vehicles:
                        self._passed[z.id].add(vehicles[tr.track_id])
                        bins[z.id][0].add(vehicles[tr.track_id])
        for zid, s in stats.items():
            self._buf[zid].append((s["count"], s["queue"], sum(s["speeds"]) / len(s["speeds"]) if s["speeds"] else None))
            if s["count"]:
                acc = bins[zid]
                acc[1] += s["queue"]
                acc[2] += 1 - s["queue"] / s["count"]
                acc[3] += 1
        return []

    def series(self) -> dict[str, list[dict[str, Any]]]:
        """Pas -> przedziały czasu: pojazdy, średnia kolejka i płynność (w klatkach z ruchem na pasie)."""
        out: dict[str, list[dict[str, Any]]] = {z.id: [] for z in self.lanes}
        for b in sorted(self._bins):
            for zid, (ids, q, fl, n) in self._bins[b].items():
                out[zid].append({
                    "t_start": b * self.bin_s,
                    "t_end": (b + 1) * self.bin_s,
                    "vehicles": len(ids),
                    "queue": round(q / n, 2) if n else 0.0,
                    "fluidity": round(fl / n, 3) if n else None,
                })
        return out

    def snapshot(self) -> dict[str, Any]:
        out = []
        for z in self.lanes:
            buf = list(self._buf[z.id])
            if not buf:
                continue
            count = sum(b[0] for b in buf) / len(buf)
            queue = sum(b[1] for b in buf) / len(buf)
            speeds = [b[2] for b in buf if b[2] is not None]
            out.append({
                "lane_id": z.id,
                "name": z.name,
                "vehicles": round(count, 1),
                "queue": round(queue, 1),
                "avg_speed_px_s": round(sum(speeds) / len(speeds), 1) if speeds else None,
                # 1 = płynnie, 0 = wszystko stoi
                "fluidity": round(1 - queue / count, 2) if count > 0 else 1.0,
                "total_vehicles": len(self._passed[z.id]),
            })
        return {"lanes": out, "bin_s": self.bin_s, "series": self.series()}
