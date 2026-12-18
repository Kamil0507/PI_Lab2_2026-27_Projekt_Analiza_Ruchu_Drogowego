"""Wspólny kontrakt danych między detekcją/śledzeniem a modułami analitycznymi.

To jest jedyny "interfejs" pomiędzy modułem śledzenia (Oskar) a resztą:
anomalie (Bartosz), GIS (Kamil), pasy ruchu (Patryk). Każdy moduł dostaje
kolejne `FrameResult` i może zwracać `Event`-y. Zmiany w tym pliku = ustalenie
całego zespołu.

Układ współrzędnych obrazu: piksele, (0,0) w lewym górnym rogu.
Strefy w konfiguracji kamer są zapisane w układzie znormalizowanym 0..1 i
przeliczane na piksele po poznaniu rozdzielczości obrazu.
"""
from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

# Klasy COCO, które traktujemy jako pojazdy (YOLO26 jest trenowany na COCO).
VEHICLE_CLASSES: dict[int, str] = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


class TrackedObject(BaseModel):
    track_id: int = Field(description="Tymczasowy identyfikator z trackera (ważny tylko w obrębie jednej kamery/sesji)")
    cls: str = Field(description="Klasa pojazdu: car / motorcycle / bus / truck")
    conf: float
    bbox: tuple[float, float, float, float] = Field(description="x1, y1, x2, y2 w pikselach")

    @property
    def anchor(self) -> tuple[float, float]:
        """Punkt kontaktu z jezdnią (środek dolnej krawędzi) – używany do stref i pasów."""
        x1, _, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, y2)

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


class FrameResult(BaseModel):
    frame_idx: int
    ts: float = Field(description="Czas w sekundach od początku nagrania/sesji")
    width: int
    height: int
    objects: list[TrackedObject] = []


class Severity(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"


class Event(BaseModel):
    type: str = Field(description="np. wrong_way, intersection_blocking")
    track_id: int | None = None
    zone_id: str | None = None
    ts_start: float
    ts_end: float | None = None
    severity: Severity | None = None
    score: float | None = Field(default=None, description="Wynik liczbowy, np. z logiki rozmytej 0..1")
    details: dict[str, Any] = {}
