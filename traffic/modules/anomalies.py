"""5.1 Wykrywanie anomalii i ocena zagrożenia  –  właściciel: Bartosz Buczuliński.

Wersja bazowa:
  * jazda pod prąd: pojazd w strefie z kierunkiem (lane/direction) porusza się
    pod kątem > `wrong_way_angle` do dozwolonego kierunku, z minimalnym
    przesunięciem i przez minimalny czas (odporność na drgania bboxów),
  * blokowanie skrzyżowania: pojazd stoi w strefie intersection_box dłużej
    niż `block_min_s`,
  * ocena zagrożenia: logika rozmyta (scikit-fuzzy) z wejść: czas trwania
    zdarzenia, liczba pojazdów w otoczeniu.
Do rozwinięcia: dostrojenie funkcji przynależności i reguł, kolejne wejścia.
"""
from __future__ import annotations

from collections import deque
from typing import Any

from ..contracts import Event, FrameResult, Severity
from ..history import MIN_SPAN_S, TrackHistory
from ..zones import angle_between
from .base import AnalysisModule


class FuzzyRisk:
    """Wnioskowanie rozmyte: (czas trwania [s], liczba pojazdów) -> ryzyko 0..1."""

    def __init__(self):
        import numpy as np
        import skfuzzy as fuzz
        from skfuzzy import control as ctrl

        duration = ctrl.Antecedent(np.arange(0, 61, 1), "duration")
        traffic = ctrl.Antecedent(np.arange(0, 31, 1), "traffic")
        risk = ctrl.Consequent(np.arange(0, 1.01, 0.01), "risk")

        duration["short"] = fuzz.trapmf(duration.universe, [0, 0, 5, 15])
        duration["medium"] = fuzz.trimf(duration.universe, [5, 20, 40])
        duration["long"] = fuzz.trapmf(duration.universe, [25, 45, 60, 60])
        traffic["low"] = fuzz.trapmf(traffic.universe, [0, 0, 3, 8])
        traffic["medium"] = fuzz.trimf(traffic.universe, [4, 10, 18])
        traffic["high"] = fuzz.trapmf(traffic.universe, [12, 20, 30, 30])
        risk["low"] = fuzz.trimf(risk.universe, [0, 0, 0.4])
        risk["medium"] = fuzz.trimf(risk.universe, [0.25, 0.5, 0.75])
        risk["high"] = fuzz.trimf(risk.universe, [0.6, 1, 1])

        rules = [
            ctrl.Rule(duration["short"] & traffic["low"], risk["low"]),
            ctrl.Rule(duration["short"] & traffic["medium"], risk["low"]),
            ctrl.Rule(duration["short"] & traffic["high"], risk["medium"]),
            ctrl.Rule(duration["medium"] & traffic["low"], risk["low"]),
            ctrl.Rule(duration["medium"] & traffic["medium"], risk["medium"]),
            ctrl.Rule(duration["medium"] & traffic["high"], risk["high"]),
            ctrl.Rule(duration["long"] & traffic["low"], risk["medium"]),
            ctrl.Rule(duration["long"] & (traffic["medium"] | traffic["high"]), risk["high"]),
        ]
        self._sim = ctrl.ControlSystemSimulation(ctrl.ControlSystem(rules))

    def __call__(self, duration_s: float, n_vehicles: int) -> tuple[float, Severity]:
        self._sim.input["duration"] = min(max(duration_s, 0.0), 60.0)
        self._sim.input["traffic"] = min(max(n_vehicles, 0), 30)
        self._sim.compute()
        score = float(self._sim.output["risk"])
        sev = Severity.low if score < 0.4 else Severity.medium if score < 0.65 else Severity.high
        return round(score, 3), sev


class AnomalyModule(AnalysisModule):
    name = "anomalies"

    def __init__(
        self,
        zones,
        wrong_way_angle: float = 120.0,
        wrong_way_min_px: float = 40.0,
        wrong_way_window_s: float = 1.0,
        wrong_way_min_s: float = 1.0,
        block_min_s: float = 5.0,
        close_grace_s: float = 1.0,
        stopped_speed_px_s: float = 8.0,
        nearby_frac: float = 0.3,
        wrong_way_min_m: float = 2.0,
        stopped_speed_kmh: float = 3.0,
    ):
        super().__init__(zones)
        self.wrong_way_angle = wrong_way_angle
        self.wrong_way_min_px = wrong_way_min_px
        self.wrong_way_window_s = wrong_way_window_s
        self.wrong_way_min_s = wrong_way_min_s     # jak długo warunek musi trwać, zanim zgłosimy
        self.close_grace_s = close_grace_s         # jak długo bez potwierdzenia, zanim zamkniemy
        self.block_min_s = block_min_s
        self.stopped_speed = stopped_speed_px_s
        # Z homografią progi w jednostkach jezdni: w pikselach daleki pojazd przesuwa się mało
        # (fałszywy „postój”, przeoczona jazda pod prąd), a bliski dużo (fałszywe alarmy z drgań ramki).
        self.wrong_way_min_m = wrong_way_min_m
        self.stopped_kmh = stopped_speed_kmh
        # "otoczenie" zdarzenia (specyfikacja 5.1): pojazdy w promieniu tej części szerokości kadru
        self.nearby_px = nearby_frac * max(zones.width, zones.height)
        self.history = TrackHistory()
        self.risk = FuzzyRisk()
        self._open: dict[tuple[str, int, str], Event] = {}   # (typ, track_id, strefa) -> zdarzenie
        self._stop_since: dict[tuple[int, str], float] = {}
        self._ww_since: dict[tuple[str, int, str], float] = {}   # kandydaci na jazdę pod prąd
        self._last_seen: dict[tuple[str, int, str], float] = {}
        self.events: deque[Event] = deque(maxlen=500)  # historia zamkniętych zdarzeń

    def on_frame(self, frame: FrameResult) -> list[Event]:
        new: list[Event] = []
        seen: set[tuple[str, int, str]] = set()
        anchors = [o.anchor for o in frame.objects]
        present: set[int] = set()
        stop_seen: set[tuple[int, str]] = set()

        for tr in self.history.update(frame):
            present.add(tr.track_id)
            _, x, y = tr.points[-1]
            # --- jazda pod prąd ---
            dx, dy = tr.displacement(self.wrong_way_window_s)
            if self._moved_enough(tr, dx, dy):
                for z in self.zones.zones_at((x, y)):
                    if z.direction and angle_between((dx, dy), z.direction) > self.wrong_way_angle:
                        key = ("wrong_way", tr.track_id, z.id)
                        seen.add(key)
                        since = self._ww_since.setdefault(key, frame.ts)
                        if key not in self._open and frame.ts - since >= self.wrong_way_min_s:
                            ev = Event(type="wrong_way", track_id=tr.track_id, zone_id=z.id, ts_start=since)
                            self._open[key] = ev
                            new.append(ev)
            # --- blokowanie skrzyżowania ---
            # nowy tor ma prędkość 0 – bez tego warunku każdy wjeżdżający pojazd "stałby"
            if tr.span < MIN_SPAN_S:
                continue
            for z in self.zones.zones_at((x, y), "intersection_box"):
                k = (tr.track_id, z.id)
                stop_seen.add(k)
                if self._stopped(tr):
                    self._stop_since.setdefault(k, frame.ts)
                    if frame.ts - self._stop_since[k] >= self.block_min_s:
                        key = ("intersection_blocking", tr.track_id, z.id)
                        seen.add(key)
                        if key not in self._open:
                            ev = Event(
                                type="intersection_blocking", track_id=tr.track_id, zone_id=z.id,
                                ts_start=self._stop_since[k],
                            )
                            self._open[key] = ev
                            new.append(ev)
                else:
                    self._stop_since.pop(k, None)

        for key in seen:
            self._last_seen[key] = frame.ts
        # pojazdy, które zniknęły z historii – sprzątamy liczniki postoju (inaczej rosną bez końca)
        # ... oraz pojazdów, które wyjechały ze strefy (inaczej po powrocie od razu "stałyby" od dawna)
        for k in [k for k in self._stop_since
                  if k[0] not in self.history.tracks or (k[0] in present and k not in stop_seen)]:
            del self._stop_since[k]
        # kandydaci, którzy nie utrzymali warunku – odrzucamy
        for key in [k for k in self._ww_since if k not in seen and k not in self._open]:
            del self._ww_since[key]
            self._last_seen.pop(key, None)

        # aktualizacja oceny zagrożenia trwających zdarzeń, zamykanie zakończonych
        for key, ev in list(self._open.items()):
            last = self._last_seen.get(key, frame.ts)
            n_near = self._vehicles_nearby(ev.track_id, anchors)
            ev.score, ev.severity = self.risk(last - ev.ts_start, n_near)
            ev.details["vehicles_nearby"] = n_near
            if frame.ts - last > self.close_grace_s:
                ev.ts_end = last
                self.events.append(ev)
                del self._open[key]
                self._last_seen.pop(key, None)
                self._ww_since.pop(key, None)
        return new

    def _moved_enough(self, tr, dx: float, dy: float) -> bool:
        """Przesunięcie wystarczające do oceny kierunku: metry z homografią, inaczej piksele."""
        m = tr.displacement_m(self.zones, self.wrong_way_window_s)
        if m is not None:
            return m >= self.wrong_way_min_m
        return (dx * dx + dy * dy) ** 0.5 >= self.wrong_way_min_px

    def _stopped(self, tr) -> bool:
        """Postój: km/h z homografią, inaczej px/s."""
        kmh = tr.speed_kmh(self.zones, 1.0)
        if kmh is not None:
            return kmh < self.stopped_kmh
        return tr.speed(1.0) < self.stopped_speed

    def _vehicles_nearby(self, track_id: int, anchors: list[tuple[float, float]]) -> int:
        """Inne pojazdy w otoczeniu pojazdu, którego dotyczy zdarzenie (ostatnia znana pozycja)."""
        tr = self.history.tracks.get(track_id)
        if tr is None or not tr.points:
            return max(len(anchors) - 1, 0)
        _, x, y = tr.points[-1]
        r2 = self.nearby_px ** 2
        n = sum(1 for ax, ay in anchors if (ax - x) ** 2 + (ay - y) ** 2 <= r2)
        return max(n - 1, 0)  # bez samego pojazdu

    def active_events(self) -> list[Event]:
        """Trwające zdarzenia bez serializacji – do rysowania w każdej klatce (snapshot()
        zrzuca też 200 zdarzeń historii, co przy podglądzie na żywo było zbędnym kosztem)."""
        return list(self._open.values())

    def snapshot(self) -> dict[str, Any]:
        return {
            "active": [e.model_dump() for e in self._open.values()],
            "history": [e.model_dump() for e in list(self.events)[-200:]],
        }
