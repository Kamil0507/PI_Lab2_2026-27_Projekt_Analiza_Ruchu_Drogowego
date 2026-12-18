"""Konfiguracja kamery: lokalizacja, strefy (pasy, kierunki, pole skrzyżowania).

Plik JSON w config/cameras/<camera_id>.json. Wielokąty w układzie 0..1
(x / szerokość, y / wysokość), żeby konfiguracja działała przy każdej
rozdzielczości strumienia.
"""
from __future__ import annotations

import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field, field_validator, model_validator

# Identyfikatory trafiają do nazw plików – tylko bezpieczne znaki (bez / \\ ..).
ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def is_valid_id(value: str) -> bool:
    return bool(ID_RE.match(value))

# ignore = obszar wykluczony z analizy: nakładki ekranowe (logo, zegar, reklama),
# miejsca z fałszywymi detekcjami, drogi poza obserwowanym skrzyżowaniem
ZoneType = Literal["lane", "direction", "intersection_box", "ignore"]
# rola pasa w macierzy relacji (moduł od): wlot, wylot albo jedno i drugie (ramię dwukierunkowe)
LaneRole = Literal["in", "out", "both"]
_ROLE_RE = re.compile(r"_(?:IN|OUT)(?:_?\d+)?$", re.IGNORECASE)


class Zone(BaseModel):
    id: str
    type: ZoneType
    name: str | None = None
    polygon: list[tuple[float, float]] = Field(description="Wierzchołki w układzie 0..1")
    direction: tuple[float, float] | None = Field(
        default=None,
        description="Dozwolony kierunek ruchu w układzie obrazu (dx, dy), np. (0, -1) = w górę kadru",
    )
    role: LaneRole | None = Field(
        default=None,
        description="Pas w macierzy wlot → wylot: in / out / both. Brak = z nazwy (…_IN, …_OUT), inaczej both",
    )

    @property
    def lane_role(self) -> LaneRole:
        """Rola pasa: jawna albo z nazwy strefy (W_IN → in, SE_OUT → out, N → both)."""
        if self.role:
            return self.role
        m = _ROLE_RE.search(self.id)
        return ("in" if "IN" in m.group(0).upper() else "out") if m else "both"

    @field_validator("id")
    @classmethod
    def _check_id(cls, v: str) -> str:
        if not is_valid_id(v):
            raise ValueError("id strefy: tylko litery, cyfry, _ i - (maks. 64 znaki)")
        return v

    @field_validator("polygon")
    @classmethod
    def _check_polygon(cls, v: list[tuple[float, float]]) -> list[tuple[float, float]]:
        if len(v) < 3:
            raise ValueError("wielokąt musi mieć co najmniej 3 wierzchołki")
        if any(not (0 <= x <= 1 and 0 <= y <= 1) for x, y in v):
            raise ValueError("współrzędne wielokąta muszą być w zakresie 0..1")
        return v

    @field_validator("direction")
    @classmethod
    def _check_direction(cls, v: tuple[float, float] | None) -> tuple[float, float] | None:
        if v is not None and math.hypot(*v) == 0:
            raise ValueError("kierunek nie może być wektorem zerowym")
        return v

    def to_pixels(self, width: int, height: int) -> np.ndarray:
        return np.array([[x * width, y * height] for x, y in self.polygon], dtype=np.float32)


class GeoLocation(BaseModel):
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    heading_deg: float | None = Field(default=None, description="Kierunek patrzenia kamery (0 = północ)")


class Homography(BaseModel):
    """Opcjonalne: min. 4 punkty obraz (0..1) <-> mapa (lat, lon) do rzutowania na mapę."""
    image_points: list[tuple[float, float]]
    geo_points: list[tuple[float, float]]

    @model_validator(mode="after")
    def _check_pairs(self) -> Homography:
        if len(self.image_points) != len(self.geo_points):
            raise ValueError("homography: tyle samo punktów obrazu i mapy")
        if len(self.image_points) < 4:
            raise ValueError("homography: potrzeba co najmniej 4 par punktów")
        homography_matrix(self, 1000, 1000)   # punkty współliniowe / bez rozwiązania → błąd zapisu
        return self


class CameraConfig(BaseModel):
    camera_id: str
    name: str
    source: str | None = Field(default=None, description="URL strumienia, link YouTube lub ścieżka do nagrania")
    notes: str | None = None
    location: GeoLocation | None = None
    zones: list[Zone] = []
    homography: Homography | None = None
    crop_to_zones: bool = Field(
        default=True,
        description="YOLO analizuje tylko prostokąt obejmujący strefy (szybciej); false = cały kadr",
    )
    hidden: bool = Field(default=False, description="Szablon/kamera robocza – niewidoczna w GUI i pomijana przez check_cameras")
    traffic_levels: tuple[int, int] | None = Field(
        default=None,
        description="Progi natężenia [pojazdów/min]: poniżej 1. = małe, poniżej 2. = średnie, wyżej = duże. "
                    "Zależą od drogi, więc ustawia się je dla każdej kamery (None = domyślne modułu GIS).",
    )

    @field_validator("camera_id")
    @classmethod
    def _check_camera_id(cls, v: str) -> str:
        if not is_valid_id(v):
            raise ValueError("camera_id: tylko litery, cyfry, _ i - (maks. 64 znaki)")
        return v

    @field_validator("traffic_levels")
    @classmethod
    def _check_levels(cls, v: tuple[int, int] | None) -> tuple[int, int] | None:
        if v is not None and not (0 < v[0] < v[1]):
            raise ValueError("traffic_levels: dwie liczby dodatnie, pierwsza mniejsza od drugiej")
        return v

    @field_validator("zones")
    @classmethod
    def _unique_zone_ids(cls, v: list[Zone]) -> list[Zone]:
        ids = [z.id for z in v]
        dup = {i for i in ids if ids.count(i) > 1}
        if dup:
            raise ValueError(f"powtórzone id stref: {', '.join(sorted(dup))}")
        return v

    def zones_of(self, type_: ZoneType) -> list[Zone]:
        return [z for z in self.zones if z.type == type_]

    @classmethod
    def load(cls, path: str | Path) -> CameraConfig:
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path: str | Path) -> None:
        """Zapis atomowy: równoległy odczyt nigdy nie zobaczy połowy pliku."""
        path = Path(path)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(self.model_dump_json(indent=2))
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise


class ZoneIndex:
    """Strefy przeliczone na piksele + szybkie zapytania geometryczne."""

    def __init__(self, camera: CameraConfig, width: int, height: int):
        self.camera = camera
        self.width, self.height = width, height
        self._poly = {z.id: z.to_pixels(width, height) for z in camera.zones}
        self._by_id = {z.id: z for z in camera.zones}
        self._H = None
        if camera.homography:
            self._H, self._origin = homography_matrix(camera.homography, width, height)
            # Współczynniki jako liczby Pythona: rzutowanie punktu bez tworzenia tablic numpy
            # (wołane dla każdego pojazdu w każdej klatce przez kilka modułów).
            self._h = tuple(float(v) for v in self._H.ravel())
            # Strona horyzontu, po której leży jezdnia: znak mianownika rzutowania w środku
            # punktów kalibracji. Punkt po drugiej stronie (niebo, za horyzontem) nie ma sensownego
            # położenia na jezdni – rzutowanie dawało tam ogromne albo „odbite” współrzędne.
            ix = sum(p[0] for p in camera.homography.image_points) / len(camera.homography.image_points)
            iy = sum(p[1] for p in camera.homography.image_points) / len(camera.homography.image_points)
            h = self._h
            self._w_sign = 1.0 if h[6] * ix * width + h[7] * iy * height + h[8] > 0 else -1.0

    def zone(self, zone_id: str) -> Zone:
        return self._by_id[zone_id]

    def polygon(self, zone_id: str) -> np.ndarray:
        return self._poly[zone_id]

    def contains(self, zone_id: str, point: tuple[float, float]) -> bool:
        return cv2.pointPolygonTest(self._poly[zone_id], (float(point[0]), float(point[1])), False) >= 0

    def ignored(self, point: tuple[float, float]) -> bool:
        """Czy punkt leży w strefie wykluczonej z analizy."""
        return any(self.contains(z.id, point) for z in self.camera.zones if z.type == "ignore")

    @property
    def has_ignore(self) -> bool:
        return any(z.type == "ignore" for z in self.camera.zones)

    def zones_at(self, point: tuple[float, float], type_: ZoneType | None = None) -> list[Zone]:
        return [z for z in self.camera.zones if (type_ is None or z.type == type_) and self.contains(z.id, point)]

    @property
    def calibrated(self) -> bool:
        """Czy kamera ma homografię (punkty obraz ↔ mapa) – wtedy są metry i km/h."""
        return self._H is not None

    def to_geo(self, point: tuple[float, float]) -> tuple[float, float] | None:
        """Piksel -> (lat, lon). None, jeśli kamera nie ma homografii."""
        m = self.to_meters(point)
        return None if m is None else from_local_m(m, self._origin)

    def to_meters(self, point: tuple[float, float]) -> tuple[float, float] | None:
        """Piksel -> (x na wschód, y na północ) w metrach od środka punktów kalibracji.

        None bez homografii oraz dla punktu na horyzoncie lub za nim (poza płaszczyzną jezdni)."""
        if self._H is None:
            return None
        h = self._h
        px, py = point
        w = (h[6] * px + h[7] * py + h[8]) * self._w_sign
        if w <= 1e-9:
            return None   # na horyzoncie albo za nim
        w *= self._w_sign
        x, y = (h[0] * px + h[1] * py + h[2]) / w, (h[3] * px + h[4] * py + h[5]) / w
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        return x, y

    def distance_m(self, p1: tuple[float, float], p2: tuple[float, float]) -> float | None:
        """Odległość na jezdni [m] między dwoma pikselami (None bez homografii albo za horyzontem)."""
        a, b = self.to_meters(p1), self.to_meters(p2)
        return None if a is None or b is None else math.hypot(a[0] - b[0], a[1] - b[1])


# --- homografia: obraz (piksele) -> lokalny układ metryczny (wschód, północ) -----------------
# Rzutowanie geo -> metry: lokalnie płaska Ziemia (równoodległościowe wokół środka punktów).
# Na obszarze skrzyżowania (< 300 m) błąd tego przybliżenia to milimetry.
_M_PER_DEG_LAT = 110_574.0
_M_PER_DEG_LON_EQ = 111_320.0


def to_local_m(lat: float, lon: float, origin: tuple[float, float]) -> tuple[float, float]:
    lat0, lon0 = origin
    return ((lon - lon0) * _M_PER_DEG_LON_EQ * math.cos(math.radians(lat0)), (lat - lat0) * _M_PER_DEG_LAT)


def from_local_m(m: tuple[float, float], origin: tuple[float, float]) -> tuple[float, float]:
    lat0, lon0 = origin
    return lat0 + m[1] / _M_PER_DEG_LAT, lon0 + m[0] / (_M_PER_DEG_LON_EQ * math.cos(math.radians(lat0)))


def homography_matrix(h: Homography, width: int, height: int) -> tuple[np.ndarray, tuple[float, float]]:
    """Macierz obraz [px] -> metry oraz środek układu (lat, lon)."""
    origin = (sum(p[0] for p in h.geo_points) / len(h.geo_points), sum(p[1] for p in h.geo_points) / len(h.geo_points))
    src = np.array([[x * width, y * height] for x, y in h.image_points], np.float64)
    dst = np.array([to_local_m(lat, lon, origin) for lat, lon in h.geo_points], np.float64)
    # punkty prawie na jednej prostej nie wyznaczają płaszczyzny jezdni
    for pts, unit in ((src / max(width, height), 1.0), (dst, 1.0)):
        area = cv2.contourArea(cv2.convexHull(pts.astype(np.float32)))
        span = float(np.ptp(pts, axis=0).max()) * unit
        if span == 0 or area < 0.01 * span * span:
            raise ValueError("homography: punkty leżą prawie na jednej prostej – rozłóż je po całej jezdni")
    H, _ = cv2.findHomography(src, dst)
    if H is None:
        raise ValueError("homography: punkty nie wyznaczają rzutowania (współliniowe lub powtórzone)")
    return H, origin


def homography_error(h: Homography, width: int = 1000, height: int = 1000) -> dict[str, float]:
    """Błąd kalibracji [m]: średni i największy rozjazd punktu obrazu po rzutowaniu od punktu mapy."""
    H, origin = homography_matrix(h, width, height)
    src = np.array([[[x * width, y * height]] for x, y in h.image_points], np.float64)
    proj = cv2.perspectiveTransform(src, H)[:, 0]
    errs = [math.hypot(px - gx, py - gy)
            for (px, py), (gx, gy) in zip(proj, (to_local_m(la, lo, origin) for la, lo in h.geo_points), strict=True)]
    return {"mean_m": round(sum(errs) / len(errs), 2), "max_m": round(max(errs), 2), "points": len(errs)}


def angle_between(v1: tuple[float, float], v2: tuple[float, float]) -> float:
    """Kąt w stopniach (0..180) między dwoma wektorami."""
    n1, n2 = math.hypot(*v1), math.hypot(*v2)
    if n1 == 0 or n2 == 0:
        return 0.0
    cos = (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))
