"""Macierz relacji wlot → wylot (origin–destination) – ile pojazdów jedzie z którego wlotu na który wylot.

Każdy pojazd (numer z `VehicleCounter`, odporny na krótkie zgubienie toru) zbiera kolejne pasy,
przez które przejechał (punkt kontaktu z jezdnią w strefie typu "lane"). Relacja to:
  * wlot – pierwszy pas o roli "in" albo "both",
  * wylot – ostatni pas o roli "out" albo "both" odwiedzony po wlocie, inny niż wlot.
Rola pasa: pole `role` strefy albo nazwa (W_IN → in, SE_OUT → out, N → both).

Sklejanie przez skrzyżowanie: w środku skrzyżowania tor często się urywa (piesi, inne pojazdy
zasłaniają auto na kilka sekund – dłużej, niż sklei VehicleCounter). Przejazd z samym wlotem
i przejazd z samym wylotem, który zaczął się krótko potem tam, dokąd mógł dojechać zgubiony
pojazd (kierunek ruchu ±100°, prędkość zgodna z dotychczasową), są łączone w jedną relację.
Takie relacje są liczone osobno (`stitched`), żeby było widać, ile wynika z dopasowania.
Pozostałe niepełne przejazdy (tylko wlot / tylko wylot) nie są zgadywane.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from ..contracts import Event, FrameResult
from ..counting import VehicleCounter
from ..zones import _ROLE_RE
from .base import AnalysisModule


@dataclass
class _Trip:
    t_first: float
    t_last: float
    first_xy: tuple[float, float]
    last_xy: tuple[float, float]
    hist: list = field(default_factory=list)          # ostatnie (ts, x, y) – kierunek i prędkość
    visits: list[str] = field(default_factory=list)   # kolejne pasy (bez powtórzeń z rzędu)
    classes: Counter = field(default_factory=Counter)

    def velocity(self) -> tuple[float, float]:
        t1, x1, y1 = self.hist[-1]
        for t0, x0, y0 in reversed(self.hist):
            if t1 - t0 >= 0.5:
                return (x1 - x0) / (t1 - t0), (y1 - y0) / (t1 - t0)
        return 0.0, 0.0


@dataclass
class _Done:
    t_first: float
    origin: str | None
    dest: str | None
    cls: str
    stitched: bool = False
    # tylko dla przejazdu z samym wlotem – do sklejenia z późniejszym przejazdem z samym wylotem
    t_lost: float = 0.0
    lost_xy: tuple[float, float] = (0.0, 0.0)
    v: tuple[float, float] = (0.0, 0.0)


class OdModule(AnalysisModule):
    name = "od"

    MAX_TRIPS = 100_000   # zakończone przejazdy w pamięci (wiele godzin ruchu)

    def __init__(self, zones, close_after_s: float = 5.0, bin_s: float = 60.0,
                 stitch_gap_s: float = 10.0, stitch_angle_deg: float = 100.0):
        super().__init__(zones)
        self.lanes = zones.camera.zones_of("lane")
        self.role = {z.id: z.lane_role for z in self.lanes}
        self.counter = VehicleCounter(zones.width, zones.height)
        self.close_after_s = close_after_s
        self.bin_s = bin_s
        self.stitch_gap_s = stitch_gap_s
        self.stitch_cos = math.cos(math.radians(stitch_angle_deg))
        # najmniejsza prędkość uznawana za ruch: 1% przekątnej kadru na sekundę
        self.min_speed = 0.01 * math.hypot(zones.width, zones.height)
        self._open: dict[int, _Trip] = {}
        self._done: list[_Done] = []
        self._orphans: list[_Done] = []   # przejazdy z samym wlotem czekające na dopasowanie
        # Sumy zakończonych przejazdów prowadzone na bieżąco (dodanie, sklejenie, usunięcie najstarszych).
        # Snapshot (co 0,5 s, pod blokadą wątku analizy) liczy od nowa tylko trwające przejazdy –
        # wcześniej przechodził po wszystkich zakończonych (do 100 tys.), co rosło z długością sesji.
        self._agg = _Totals(bin_s)

    def on_frame(self, frame: FrameResult) -> list[Event]:
        vehicles = self.counter.update(frame)
        for obj in frame.objects:
            v = vehicles.get(obj.track_id)
            if v is None:
                continue
            xy = obj.anchor
            trip = self._open.get(v)
            if trip is None:
                trip = self._open[v] = _Trip(frame.ts, frame.ts, xy, xy)
            trip.t_last, trip.last_xy = frame.ts, xy
            trip.hist.append((frame.ts, *xy))
            if len(trip.hist) > 30:
                del trip.hist[0]
            trip.classes[obj.cls] += 1
            for z in self.lanes:
                if self.zones.contains(z.id, xy):
                    if not trip.visits or trip.visits[-1] != z.id:
                        trip.visits.append(z.id)
                    break   # pasy mogą się stykać – jeden pas na klatkę
        for v in [v for v, t in self._open.items() if frame.ts - t.t_last > self.close_after_s]:
            self._close(self._open.pop(v))
        # sieroty starsze niż okno sklejania już nic nie dostaną
        self._orphans = [o for o in self._orphans if frame.ts - o.t_lost <= self.stitch_gap_s + self.close_after_s]
        return []

    def relation(self, visits: list[str]) -> tuple[str | None, str | None]:
        """(wlot, wylot) z listy odwiedzonych pasów; None, gdy nie da się ustalić."""
        i0 = next((i for i, z in enumerate(visits) if self.role[z] in ("in", "both")), None)
        origin = visits[i0] if i0 is not None else None
        rest = visits[i0 + 1:] if i0 is not None else visits
        dest = next((z for z in reversed(rest) if self.role[z] in ("out", "both") and z != origin), None)
        return origin, dest

    @staticmethod
    def arm(zone_id: str) -> str:
        """Ramię skrzyżowania z nazwy pasa: W_IN, W_OUT, W_IN_2 → W."""
        return _ROLE_RE.sub("", zone_id) or zone_id

    def _stitch_target(self, trip: _Trip, dest: str) -> _Done | None:
        """Zgubiony wcześniej pojazd z samym wlotem, którego dalszym ciągiem może być `trip`."""
        best, best_cost = None, None
        for o in self._orphans:
            if self.arm(o.origin) == self.arm(dest):
                continue   # zawracania nie dopasowujemy – zbyt łatwo pomylić z pojazdem z przeciwka
            gap = trip.t_first - o.t_lost
            if not (0 < gap <= self.stitch_gap_s):
                continue
            dx, dy = trip.first_xy[0] - o.lost_xy[0], trip.first_xy[1] - o.lost_xy[1]
            dist = math.hypot(dx, dy)
            speed = math.hypot(*o.v)
            if speed < self.min_speed or dist == 0:
                continue   # stojący pojazd nie „przeskakuje” przez skrzyżowanie
            if (dx * o.v[0] + dy * o.v[1]) / (dist * speed) < self.stitch_cos:
                continue   # nowy tor jest za plecami zgubionego pojazdu
            # droga ze stałą prędkością; skręt skraca drogę po prostej, hamowanie – też
            expected = speed * gap
            if not (0.25 * expected <= dist <= 1.5 * expected + self.min_speed):
                continue
            cost = abs(dist - expected) / expected + gap / self.stitch_gap_s
            if best_cost is None or cost < best_cost:
                best, best_cost = o, cost
        return best

    def _close(self, trip: _Trip) -> None:
        if not trip.visits:
            return   # pojazd poza pasami (parking, chodnik) – nie dotyczy relacji
        o, d = self.relation(trip.visits)
        cls = trip.classes.most_common(1)[0][0]
        if o is None and d is not None:
            target = self._stitch_target(trip, d)
            if target is not None:
                self._agg.add(target, -1)
                target.dest, target.stitched = d, True
                self._agg.add(target, +1)
                self._orphans.remove(target)
                return
        done = _Done(trip.t_first, o, d, cls)
        if o is not None and d is None:
            done.t_lost, done.lost_xy, done.v = trip.t_last, trip.last_xy, trip.velocity()
            self._orphans.append(done)
        self._done.append(done)
        self._agg.add(done, +1)
        if len(self._done) > self.MAX_TRIPS:
            n = len(self._done) - self.MAX_TRIPS
            for old in self._done[:n]:
                self._agg.add(old, -1)
            del self._done[:n]

    def _live(self) -> list[_Done]:
        """Trwające przejazdy z relacją ustaloną na podstawie dotychczasowej trasy."""
        live = []
        for t in self._open.values():
            if t.visits:
                o, d = self.relation(t.visits)
                live.append(_Done(t.t_first, o, d, t.classes.most_common(1)[0][0]))
        return live

    def trips(self) -> list[_Done]:
        """Zakończone przejazdy + trwające."""
        return self._done + self._live()

    def _totals(self) -> _Totals:
        """Sumy zakończonych przejazdów + trwające (kopia – sumy bieżące zostają nietknięte)."""
        tot = self._agg.copy()
        for t in self._live():
            tot.add(t, +1)
        return tot

    def series(self, trips: list[_Done] | None = None) -> list[dict[str, Any]]:
        """Przedziały `bin_s` (wg czasu wjazdu): pełne relacje z liczbą pojazdów."""
        if trips is None:
            bins = self._totals().bins
        else:
            tot = _Totals()
            for t in trips:
                tot.add(t, +1)
            bins = tot.bins
        return [{"t_start": b * self.bin_s, "t_end": (b + 1) * self.bin_s, "od": dict(c)}
                for b, c in sorted(bins.items()) if c]

    def snapshot(self) -> dict[str, Any]:
        tot = self._totals()
        matrix: dict[str, dict[str, int]] = defaultdict(dict)
        for (o, d), n in tot.matrix.items():
            if n:
                matrix[o][d] = n
        complete = tot.total(tot.matrix)
        seen = complete + tot.only_in + tot.only_out
        return {
            "origins": [z.id for z in self.lanes if self.role[z.id] in ("in", "both")],
            "destinations": [z.id for z in self.lanes if self.role[z.id] in ("out", "both")],
            "matrix": dict(matrix),
            "by_class": {k: {c: n for c, n in cnt.items() if n} for k, cnt in tot.by_class.items() if tot.total(cnt)},
            "complete": complete,
            "stitched": tot.stitched,
            "only_in": tot.only_in,
            "only_out": tot.only_out,
            # część pojazdów z pasów, dla których ustalono pełną relację
            "coverage": round(complete / seen, 3) if seen else None,
            "bin_s": self.bin_s,
            "series": [{"t_start": b * self.bin_s, "t_end": (b + 1) * self.bin_s, "od": {k: n for k, n in c.items() if n}}
                       for b, c in sorted(tot.bins.items()) if tot.total(c)],
        }


class _Totals:
    """Liczniki przejazdów: macierz, klasy, przedziały czasu, niepełne relacje."""

    def __init__(self, bin_s: float = 60.0):
        self.bin_s = bin_s
        self.matrix: Counter = Counter()                       # (wlot, wylot) -> liczba
        self.by_class: dict[str, Counter] = defaultdict(Counter)
        self.bins: dict[int, Counter] = defaultdict(Counter)   # przedział -> "wlot>wylot" -> liczba
        self.stitched = self.only_in = self.only_out = 0

    @staticmethod
    def total(c) -> int:
        return sum(c.values())

    def add(self, t: _Done, sign: int) -> None:
        if t.origin and t.dest:
            key = f"{t.origin}>{t.dest}"
            self.matrix[(t.origin, t.dest)] += sign
            self.by_class[key][t.cls] += sign
            self.bins[int(t.t_first // self.bin_s)][key] += sign
            self.stitched += sign * t.stitched
        elif t.origin:
            self.only_in += sign
        elif t.dest:
            self.only_out += sign

    def copy(self) -> _Totals:
        c = _Totals(self.bin_s)
        c.matrix = self.matrix.copy()
        c.by_class = defaultdict(Counter, {k: v.copy() for k, v in self.by_class.items()})
        c.bins = defaultdict(Counter, {k: v.copy() for k, v in self.bins.items()})
        c.stitched, c.only_in, c.only_out = self.stitched, self.only_in, self.only_out
        return c
