"""5.4 Analiza poszczególnych pasów ruchu  –  właściciel: Patryk Długosz.

Wersja bazowa: liczba pojazdów na pasie, długość kolejki (pojazdy stojące
lub wolne), średnia prędkość [px/s] i prosty wskaźnik płynności.
Porównanie pasów w oknach czasowych: `series` – dla każdego pasa przedziały
`bin_s` z liczbą pojazdów, średnią kolejką i płynnością (wykres w GUI, historia).
Z homografią kamery (punkty obraz ↔ mapa): prędkość w km/h, próg kolejki w km/h
(niezależny od odległości od kamery) i długość kolejki w metrach.

Licznik pojazdów na pasie (`total_vehicles`, `series.vehicles`): pas z kierunkiem zalicza pojazd,
gdy ten przejechał w wielokącie pasa co najmniej `MIN_TRAVEL` szerokości kadru zgodnie z kierunkiem
pasa – pojazdy czekające na skraju pasa i skręcające przez jego róg nie są liczone. Obecność toru
na pasie liczy się także sprzed potwierdzenia pojazdu (szybki przejazd przez mały wielokąt).
Pomiar 19.12.2026 (tools/eval_measurement.py, odniesienie oznaczone wzrokowo): Kauai +12…+20% → +2…+5%,
Shibuya (model dotrenowany) −16% → ok. −10%.
"""
from __future__ import annotations

import math
from collections import deque
from typing import Any

from ..contracts import Event, FrameResult
from ..counting import VehicleCounter
from ..history import MIN_SPAN_S, TrackHistory
from .base import AnalysisModule


class LaneModule(AnalysisModule):
    name = "lanes"

    MAX_BINS = 240  # 4 h przy przedziałach 1-minutowych; starsze są w zapisanej historii (data/stats)

    VEHICLE_LENGTH_M = 5.0   # długość kolejki = rozpiętość stojących pojazdów + jeden pojazd
    MIN_TRAVEL = 40 / 1280   # minimalny przejazd po pasie zgodnie z kierunkiem [ułamek szerokości kadru]
    FORGET_S = 10.0          # po tylu sekundach bez obserwacji tor przestaje czekać na zaliczenie pasa

    def __init__(self, zones, slow_speed_px_s: float = 15.0, smooth_frames: int = 15, bin_s: float = 60.0,
                 slow_speed_kmh: float = 5.0):
        super().__init__(zones)
        self.slow_speed = slow_speed_px_s
        self.slow_kmh = slow_speed_kmh
        self.history = TrackHistory()
        self.lanes = zones.camera.zones_of("lane")
        self._buf = {z.id: deque(maxlen=smooth_frames) for z in self.lanes}
        # łączna liczba pojazdów na pasie – potwierdzone pojazdy, nie ID trackera
        self.counter = VehicleCounter(zones.width, zones.height)
        self._passed: dict[str, set[int]] = {z.id: set() for z in self.lanes}
        # tor -> pas -> [x0, y0, x, y, zaliczony]; ostatnia obserwacja toru (do zapominania)
        self._visits: dict[int, dict[str, list]] = {}
        self._seen: dict[int, float] = {}
        self._dir = {z.id: self._unit(z.direction) for z in self.lanes}
        self.bin_s = bin_s
        # przedział -> pas -> [pojazdy (zbiór), suma kolejki, suma płynności, liczba klatek z ruchem]
        self._bins: dict[int, dict[str, list]] = {}
        # gotowe wiersze szeregu dla przedziałów zakończonych (zmienia się tylko bieżący) –
        # snapshot co 0,5 s nie przelicza wtedy 240 przedziałów × liczba pasów od nowa
        self._rows: dict[int, dict[str, dict[str, Any]]] = {}

    def on_frame(self, frame: FrameResult) -> list[Event]:
        stats = {z.id: {"count": 0, "queue": 0, "speeds": [], "kmh": [], "queued_m": []} for z in self.lanes}
        vehicles = self.counter.update(frame)
        b = int(frame.ts // self.bin_s)
        bins = self._bins.get(b)
        if bins is None:
            bins = self._bins[b] = {z.id: [set(), 0.0, 0.0, 0] for z in self.lanes}
            while len(self._bins) > self.MAX_BINS:
                old = min(self._bins)
                del self._bins[old]
                self._rows.pop(old, None)
        else:
            self._rows.pop(b, None)   # czas cofnięty do starszego przedziału (np. sklejone tracki)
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
                        kmh = tr.speed_kmh(self.zones, 1.0)
                        # z homografią próg w km/h: w px/s daleki pojazd „stoi”, choć jedzie
                        slow = kmh < self.slow_kmh if kmh is not None else v < self.slow_speed
                        if kmh is not None:
                            s["kmh"].append(kmh)
                        if slow:
                            s["queue"] += 1
                            m = self.zones.to_meters((x, y)) if kmh is not None else None
                            if m is not None:
                                s["queued_m"].append(m)
                    v = self._visits.setdefault(tr.track_id, {}).get(z.id)
                    if v is None:
                        self._visits[tr.track_id][z.id] = [x, y, x, y, False]
                    else:
                        v[2], v[3] = x, y
            self._seen[tr.track_id] = frame.ts
        self._credit(vehicles, bins, frame)
        for zid, s in stats.items():
            self._buf[zid].append((s["count"], s["queue"], sum(s["speeds"]) / len(s["speeds"]) if s["speeds"] else None,
                                   sum(s["kmh"]) / len(s["kmh"]) if s["kmh"] else None, self._queue_m(s["queued_m"])))
            if s["count"]:
                acc = bins[zid]
                acc[1] += s["queue"]
                acc[2] += 1 - s["queue"] / s["count"]
                acc[3] += 1
        return []

    @staticmethod
    def _unit(d):
        if not d:
            return None
        n = math.hypot(d[0], d[1])
        return (d[0] / n, d[1] / n) if n else None

    def _credit(self, vehicles: dict[int, int], bins: dict[str, list], frame: FrameResult) -> None:
        """Zalicza pojazd na pasach, przez które przejechał jego tor (także przed potwierdzeniem)."""
        min_travel = self.MIN_TRAVEL * frame.width
        for tid, lanes in self._visits.items():
            vid = vehicles.get(tid)
            if vid is None:
                continue
            for zid, v in lanes.items():
                if v[4]:
                    continue
                d = self._dir[zid]
                if d is None or (v[2] - v[0]) * d[0] + (v[3] - v[1]) * d[1] >= min_travel:
                    v[4] = True
                    self._passed[zid].add(vid)
                    bins[zid][0].add(vid)
        old = [tid for tid, ts in self._seen.items() if frame.ts - ts > self.FORGET_S]
        for tid in old:
            self._seen.pop(tid, None)
            self._visits.pop(tid, None)

    def _queue_m(self, pts: list[tuple[float, float]]) -> float | None:
        """Długość kolejki [m]: największa odległość między stojącymi pojazdami + jeden pojazd."""
        if not self.zones.calibrated:
            return None
        if not pts:
            return 0.0
        span = max((math.hypot(a[0] - b[0], a[1] - b[1]) for a in pts for b in pts), default=0.0)
        return span + self.VEHICLE_LENGTH_M

    def series(self) -> dict[str, list[dict[str, Any]]]:
        """Pas -> przedziały czasu: pojazdy, średnia kolejka i płynność (w klatkach z ruchem na pasie)."""
        out: dict[str, list[dict[str, Any]]] = {z.id: [] for z in self.lanes}
        last = max(self._bins, default=None)
        for b in sorted(self._bins):
            rows = self._rows.get(b)
            if rows is None:
                rows = {zid: {
                    "t_start": b * self.bin_s,
                    "t_end": (b + 1) * self.bin_s,
                    "vehicles": len(ids),
                    "queue": round(q / n, 2) if n else 0.0,
                    "fluidity": round(fl / n, 3) if n else None,
                } for zid, (ids, q, fl, n) in self._bins[b].items()}
                if b != last:   # bieżący przedział jeszcze się zmienia
                    self._rows[b] = rows
            for zid, row in rows.items():
                out[zid].append(row)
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
            kmh = [b[3] for b in buf if b[3] is not None]
            qm = [b[4] for b in buf if b[4] is not None]
            out.append({
                "lane_id": z.id,
                "name": z.name,
                "vehicles": round(count, 1),
                "queue": round(queue, 1),
                "avg_speed_px_s": round(sum(speeds) / len(speeds), 1) if speeds else None,
                # z homografią kamery (inaczej None)
                "avg_speed_kmh": round(sum(kmh) / len(kmh), 1) if kmh else None,
                "queue_m": round(sum(qm) / len(qm), 1) if qm else None,
                # 1 = płynnie, 0 = wszystko stoi
                "fluidity": round(1 - queue / count, 2) if count > 0 else 1.0,
                "total_vehicles": len(self._passed[z.id]),
            })
        return {"lanes": out, "bin_s": self.bin_s, "series": self.series(), "calibrated": self.zones.calibrated}
