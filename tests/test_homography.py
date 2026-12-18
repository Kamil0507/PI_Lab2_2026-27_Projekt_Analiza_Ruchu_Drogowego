"""Homografia: piksele -> metry, prędkość w km/h i kolejka w metrach."""
from __future__ import annotations

import math

import pytest

from traffic.contracts import FrameResult, TrackedObject
from traffic.modules.lanes import LaneModule
from traffic.zones import (
    CameraConfig,
    Homography,
    Zone,
    ZoneIndex,
    from_local_m,
    homography_error,
)

W, H = 1000, 1000
ORIGIN = (50.0, 20.0)
# kadr widziany z góry: 1000 px = 100 m (0,1 m/px), x na wschód, y w dół = na południe
CORNERS_M = [(-50, 50), (50, 50), (50, -50), (-50, -50), (0, 0), (25, -10)]
IMG = [(0, 0), (1, 0), (1, 1), (0, 1), (0.5, 0.5), (0.75, 0.6)]
HOMO = Homography(image_points=IMG, geo_points=[from_local_m(m, ORIGIN) for m in CORNERS_M])


def cam(**kw):
    return CameraConfig(camera_id="h", name="h", homography=HOMO, zones=[
        Zone(id="L", type="lane", polygon=[(0, 0.4), (1, 0.4), (1, 0.6), (0, 0.6)]),
    ], **kw)


def test_pixels_to_meters_and_back():
    z = ZoneIndex(cam(), W, H)
    assert z.calibrated
    assert z.distance_m((0, 500), (1000, 500)) == pytest.approx(100, abs=0.1)
    lat, lon = z.to_geo((500, 500))
    assert (lat, lon) == pytest.approx(from_local_m((0, 0), ORIGIN), abs=1e-6)
    err = homography_error(HOMO)
    assert err["max_m"] < 0.05 and err["points"] == 6


def test_calibration_error_reports_bad_point():
    bad = Homography(image_points=IMG, geo_points=[*HOMO.geo_points[:-1], from_local_m((40, -30), ORIGIN)])
    assert homography_error(bad)["max_m"] > 5


def test_lane_speed_kmh_and_queue_m():
    z = ZoneIndex(cam(), W, H)
    lanes = LaneModule(z)
    # pojazd 1 jedzie 10 m/s (100 px/s = 36 km/h), pojazdy 2 i 3 stoją 20 m od siebie
    for i in range(30):
        t = i / 10
        objs = [
            TrackedObject(track_id=1, cls="car", conf=0.9, bbox=(100 + 10 * i - 20, 470, 100 + 10 * i + 20, 500)),
            TrackedObject(track_id=2, cls="car", conf=0.9, bbox=(580, 470, 620, 500)),
            TrackedObject(track_id=3, cls="car", conf=0.9, bbox=(780, 470, 820, 500)),
        ]
        lanes.on_frame(FrameResult(frame_idx=i, ts=t, width=W, height=H, objects=objs))
    lane = lanes.snapshot()["lanes"][0]
    # średnia z ostatnich klatek: 1 pojazd jadący (36 km/h) i 2 stojące
    assert lane["avg_speed_kmh"] == pytest.approx(36 / 3, abs=1.5)
    assert lane["queue_m"] == pytest.approx(20 + LaneModule.VEHICLE_LENGTH_M, abs=0.5)
    assert math.isclose(lane["queue"], 2, abs_tol=0.5)


def test_uncalibrated_camera_has_no_metric_values():
    z = ZoneIndex(cam().model_copy(update={"homography": None}), W, H)
    assert not z.calibrated and z.to_meters((1, 1)) is None and z.distance_m((0, 0), (1, 1)) is None


def _scaled_cam(m_per_px: float) -> CameraConfig:
    """Kamera z homografią o skali `m_per_px` (kadr 1000 px) – pas w dół kadru i pole skrzyżowania."""
    half = 500 * m_per_px
    corners = [(-half, half), (half, half), (half, -half), (-half, -half), (0, 0)]
    img = [(0, 0), (1, 0), (1, 1), (0, 1), (0.5, 0.5)]
    homo = Homography(image_points=img, geo_points=[from_local_m(m, ORIGIN) for m in corners])
    return CameraConfig(camera_id="s", name="s", homography=homo, zones=[
        Zone(id="L", type="lane", polygon=[(0, 0), (1, 0), (1, 1), (0, 1)], direction=(0, 1)),
        Zone(id="BOX", type="intersection_box", polygon=[(0, 0), (1, 0), (1, 1), (0, 1)]),
    ])


def _drive(module, dx_px_s: float, dy_px_s: float, seconds: float = 8.0):
    from traffic.modules.anomalies import AnomalyModule  # noqa: F401 – import modułu z skfuzzy

    events = []
    for i in range(int(seconds * 10)):
        t = i / 10
        x, y = 500 + dx_px_s * t, 500 + dy_px_s * t
        events += module.on_frame(FrameResult(frame_idx=i, ts=t, width=W, height=H, objects=[
            TrackedObject(track_id=1, cls="car", conf=0.9, bbox=(x - 20, y - 30, x + 20, y))]))
    return [e.type for e in events]


def test_anomaly_thresholds_in_kmh_and_meters_with_homography():
    from traffic.modules.anomalies import AnomalyModule

    # daleka kamera (1 m/px): 5 px/s = 18 km/h – jedzie, choć w px/s (< 8) wyglądałby na postój
    assert "intersection_blocking" not in _drive(AnomalyModule(ZoneIndex(_scaled_cam(1.0), W, H)), 5, 0)
    # bliska kamera (1 cm/px): 50 px/s pod prąd = 0,5 m/s – drgania ramki, nie jazda pod prąd
    assert "wrong_way" not in _drive(AnomalyModule(ZoneIndex(_scaled_cam(0.01), W, H)), 0, -50)
    # ... a ten sam ruch przy 0,1 m/px (5 m/s) to już jazda pod prąd
    assert "wrong_way" in _drive(AnomalyModule(ZoneIndex(_scaled_cam(0.1), W, H)), 0, -50)
    # stojący pojazd z homografią nadal blokuje skrzyżowanie
    assert "intersection_blocking" in _drive(AnomalyModule(ZoneIndex(_scaled_cam(0.1), W, H)), 0, 0)


def test_anomaly_thresholds_without_homography_unchanged():
    from traffic.modules.anomalies import AnomalyModule

    plain = _scaled_cam(1.0).model_copy(update={"homography": None})
    # bez kalibracji progi w pikselach jak dotąd: 5 px/s to postój
    assert "intersection_blocking" in _drive(AnomalyModule(ZoneIndex(plain, W, H)), 5, 0)
    assert "wrong_way" in _drive(AnomalyModule(ZoneIndex(plain, W, H)), 0, -50)


def _perspective_cam() -> CameraConfig:
    """Kamera patrząca wzdłuż drogi: 20 m szerokości, 100 m w głąb; horyzont nad y≈0,4 kadru."""
    m = [(-10, 0), (10, 0), (10, 100), (-10, 100)]
    img = [(0.1, 0.9), (0.9, 0.9), (0.55, 0.5), (0.45, 0.5)]
    homo = Homography(image_points=img, geo_points=[from_local_m(p, ORIGIN) for p in m])
    return CameraConfig(camera_id="p", name="p", homography=homo, zones=[
        Zone(id="ROAD", type="lane", polygon=[(0.1, 0.9), (0.9, 0.9), (0.55, 0.5), (0.45, 0.5)]),
        Zone(id="SKY", type="lane", polygon=[(0.3, 0.05), (0.7, 0.05), (0.5, 0.2)]),
    ])


def test_points_beyond_horizon_have_no_position():
    z = ZoneIndex(_perspective_cam(), W, H)
    assert z.to_meters((500, 900)) is not None
    near, far = z.to_meters((500, 900)), z.to_meters((500, 500))
    assert far[1] - near[1] == pytest.approx(100, abs=0.5)
    # niebo nad horyzontem: wcześniej „odbite” współrzędne na jezdni, teraz brak położenia
    assert z.to_meters((500, 100)) is None and z.to_geo((500, 100)) is None
    assert z.distance_m((500, 900), (500, 100)) is None


def test_speed_beyond_horizon_or_implausible_is_skipped():
    from traffic.history import Track

    z = ZoneIndex(_perspective_cam(), W, H)
    tr = Track(1, "car")
    tr.points.extend([(0.0, 500, 100), (1.0, 500, 900)])     # start za horyzontem
    assert tr.speed_kmh(z) is None
    tr = Track(2, "car")
    tr.points.extend([(0.0, 500, 900), (0.1, 500, 510)])     # ~90 m w 0,1 s = przeskok ramki
    assert tr.speed_kmh(z) is None
    tr = Track(3, "car")
    tr.points.extend([(0.0, 500, 900), (1.0, 500, 850)])     # zwykły ruch
    assert 0 < tr.speed_kmh(z) < 200


def test_check_homography_marks_zone_beyond_horizon(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from backend import main

    cam = _perspective_cam()
    (tmp_path / "p.json").write_text(cam.model_dump_json(), encoding="utf-8")
    monkeypatch.setattr(main, "CAMERAS_DIR", tmp_path)
    r = TestClient(main.app).post("/api/homography/check", params={"camera_id": "p"},
                                  json=cam.homography.model_dump())
    assert r.status_code == 200
    zones = {z["id"]: z for z in r.json()["zones"]}
    assert not zones["ROAD"]["beyond_horizon"] and len(zones["ROAD"]["polygon"]) == 4
    assert zones["SKY"]["beyond_horizon"] and all(p is not None for p in zones["SKY"]["polygon"])
