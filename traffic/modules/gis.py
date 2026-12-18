"""5.3 Analityka GIS  –  właściciel: Kamil Krawczyk.

Wersja bazowa:
  * lokalizacja kamery (z konfiguracji) do pokazania na mapie Leaflet,
  * agregacja liczby unikalnych pojazdów w przedziałach czasowych (bins),
  * poziom natężenia (low/medium/high) do kolorowania znacznika,
  * jeśli kamera ma homografię – bieżące pozycje pojazdów jako (lat, lon).
Do rozwinięcia: heatmapa pozycji, eksport GeoJSON, progi natężenia zależne
od typu drogi, zapis do bazy.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from typing import Any

from ..contracts import Event, FrameResult
from ..counting import VehicleCounter
from .base import AnalysisModule


class GisModule(AnalysisModule):
    name = "gis"

    DEFAULT_THRESHOLDS = (10, 25)

    def __init__(self, zones, bin_s: float = 60.0, thresholds: tuple[int, int] | None = None):
        super().__init__(zones)
        self.bin_s = bin_s
        # pojazdów / minutę: < low, < medium, reszta high; najpierw progi kamery z konfiguracji
        levels = thresholds or zones.camera.traffic_levels or self.DEFAULT_THRESHOLDS
        self.thresholds = tuple(v * bin_s / 60.0 for v in levels)
        self.calibrated = bool(thresholds or zones.camera.traffic_levels)
        # Liczymy POJAZDY, nie ID trackera: tor musi trwać ≥ 1 s, a zgubiony i podjęty
        # pod nowym ID pojazd jest sklejany (traffic/counting.py).
        self.counter = VehicleCounter(zones.width, zones.height)
        self._bins: dict[int, set[int]] = defaultdict(set)
        # Klasa pojazdu potrafi "migać" między klatkami (car/truck) – liczymy głosy
        # i każdy pojazd przypisujemy do klasy najczęstszej, żeby nie liczyć go dwa razy.
        self._class_votes: dict[int, Counter] = defaultdict(Counter)
        self._last_seen: dict[int, float] = {}     # tylko pojazdy z ostatnich bin_s (okno przesuwne)
        self._cls_cache: dict[int, str] = {}       # klasa pojazdów, które zniknęły – bez ponownego liczenia głosów
        self._cache_order: deque[tuple[float, int]] = deque()   # (ostatnia obserwacja, pojazd) – do zwalniania
        # Zakończone przedziały (starsze niż FREEZE_BINS): gotowy wiersz szeregu zamiast zbioru pojazdów.
        # Snapshot (co 0,5 s, pod blokadą wątku analizy) nie przelicza wtedy klas wszystkich pojazdów
        # z całej sesji – w 4-godzinnej sesji trwał ~40 ms i rósł z każdą minutą.
        self._frozen: dict[int, dict[str, Any]] = {}
        self._final_by_class: Counter = Counter()  # klasy pojazdów spoza okna (suma od startu)
        self._n_final = 0
        self._first_bin: int | None = None
        self._positions: list[dict[str, Any]] = []
        self._last_ts = 0.0
        self._track_vehicle: dict[int, int] = {}

    def on_frame(self, frame: FrameResult) -> list[Event]:
        b = int(frame.ts // self.bin_s)
        if self._first_bin is None:
            self._first_bin = b
        self._last_ts = frame.ts
        self._positions = []
        vehicles = self.counter.update(frame)
        self._track_vehicle = vehicles
        for obj in frame.objects:
            v = vehicles.get(obj.track_id)
            if v is not None:
                self._bins[b].add(v)
                self._class_votes[v][obj.cls] += self.vote_weight(obj)
                self._last_seen[v] = frame.ts
            geo = self.zones.to_geo(obj.anchor)
            if geo:
                self._positions.append({"track_id": obj.track_id, "cls": obj.cls, "lat": geo[0], "lon": geo[1]})
        # pojazdy spoza okna: klasa zostaje ustalona na stałe, głosy i czas ostatniej obserwacji
        # są zwalniane – w wielogodzinnej sesji słowniki nie rosną, a snapshot nie zwalnia
        for v in [v for v, t in self._last_seen.items() if frame.ts - t > self.bin_s]:
            cls = self._cls(v)
            self._cache_order.append((self._last_seen.pop(v), v))
            self._cls_cache[v] = cls
            self._final_by_class[cls] += 1
            self._n_final += 1
            del self._class_votes[v]
        self._freeze(b)
        return []

    # przedział jest zamykany na stałe po tylu kolejnych przedziałach: jego pojazdy zniknęły
    # już z okna (ostatnia obserwacja + bin_s), więc ich klasa jest ustalona
    FREEZE_BINS = 3

    def _freeze(self, current_bin: int) -> None:
        for k in [k for k in self._bins if k <= current_bin - self.FREEZE_BINS]:
            self._frozen[k] = self._row(k, self._bins.pop(k))
        # klasa zamrożonego pojazdu nie jest już potrzebna (jego przedziały mają gotowe wiersze)
        limit = self._last_ts - self.FREEZE_BINS * self.bin_s
        while self._cache_order and self._cache_order[0][0] < limit:
            _, v = self._cache_order.popleft()
            self._cls_cache.pop(v, None)

    def _row(self, b: int, ids) -> dict[str, Any]:
        return {
            "t_start": b * self.bin_s,
            "t_end": (b + 1) * self.bin_s,
            "vehicles": len(ids),
            "by_class": dict(Counter(self._cls(t) for t in ids)),
        }

    def level(self, count: int) -> str:
        lo, mid = self.thresholds
        return "low" if count < lo else "medium" if count < mid else "high"

    @staticmethod
    def vote_weight(obj) -> float:
        """Głos klasy ważony pewnością i wielkością ramki.

        Pojazd na skraju kadru, częściowo zasłonięty albo daleko ma małą ramkę i niepewną
        klasę (bus raz jest „bus”, raz „truck”). Pewne, duże ujęcie z bliska waży więcej,
        więc klasa pojazdu ustala się szybciej i rzadziej zmienia.
        """
        x1, y1, x2, y2 = obj.bbox
        return max(obj.conf, 0.05) * max((x2 - x1) * (y2 - y1), 1.0) ** 0.5

    def track_class(self, track_id: int) -> str | None:
        """Ustalona (zagłosowana) klasa pojazdu prowadzonego przez tor – do podpisu w podglądzie."""
        v = self._track_vehicle.get(track_id)
        return self._cls(v) if v is not None and (v in self._class_votes or v in self._cls_cache) else None

    def _cls(self, vehicle: int) -> str:
        votes = self._class_votes.get(vehicle)
        return votes.most_common(1)[0][0] if votes else self._cls_cache[vehicle]

    def current_count(self) -> int:
        """Pojazdy z ostatnich `bin_s` sekund (okno przesuwne). Bieżący przedział
        tuż po starcie jest prawie pusty, więc nie nadaje się do oceny natężenia."""
        return sum(1 for t in self._last_seen.values() if self._last_ts - t <= self.bin_s)

    def _bin_range(self) -> range:
        if self._first_bin is None:
            return range(0)
        return range(self._first_bin, int(self._last_ts // self.bin_s) + 1)

    def snapshot(self) -> dict[str, Any]:
        cam = self.zones.camera
        # także minuty bez pojazdów (0) – inaczej wykres zlepia przedziały sąsiadujące z luką
        series = [self._frozen.get(b) or self._row(b, self._bins.get(b, ())) for b in self._bin_range()]
        current = self.current_count()
        return {
            "camera": {
                "camera_id": cam.camera_id,
                "name": cam.name,
                "location": cam.location.model_dump() if cam.location else None,
            },
            "bin_s": self.bin_s,
            "thresholds": list(self.thresholds),
            "thresholds_calibrated": self.calibrated,
            "current_level": self.level(current),
            "current_vehicles": current,
            "total_vehicles": len(self._class_votes) + self._n_final,
            "total_by_class": dict(self._final_by_class + Counter(self._cls(t) for t in self._class_votes)),
            "series": series,
            "positions": self._positions,
        }
