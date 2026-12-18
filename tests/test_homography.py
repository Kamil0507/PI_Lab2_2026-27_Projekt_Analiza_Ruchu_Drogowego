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
