"""Macierz relacji wlot → wylot na syntetycznych torach."""
from __future__ import annotations

from itertools import pairwise

from traffic.contracts import FrameResult, TrackedObject
from traffic.modules.od import OdModule
from traffic.zones import CameraConfig, Zone, ZoneIndex

W, H, FPS = 1000, 1000, 10
# skrzyżowanie: wlot zachodni po lewej, wylot wschodni po prawej, wylot północny u góry
CAM = CameraConfig(camera_id="od", name="od", zones=[
    Zone(id="W_IN", type="lane", polygon=[(0, 0.4), (0.3, 0.4), (0.3, 0.6), (0, 0.6)]),
    Zone(id="W_OUT", type="lane", polygon=[(0, 0.6), (0.3, 0.6), (0.3, 0.7), (0, 0.7)]),
    Zone(id="E_OUT", type="lane", polygon=[(0.7, 0.4), (1, 0.4), (1, 0.6), (0.7, 0.6)]),
    Zone(id="N_OUT", type="lane", polygon=[(0.4, 0), (0.6, 0), (0.6, 0.3), (0.4, 0.3)]),
])


def car(tid, x, y):
    return TrackedObject(track_id=tid, cls="car", conf=0.9, bbox=(x - 20, y - 30, x + 20, y))


def run(tracks: dict[int, list[tuple[float, float, float]]], seconds: float = 40) -> dict:
    """tracks: id toru -> [(t, x, y)], pozycje interpolowane co klatkę między punktami."""
    m = OdModule(ZoneIndex(CAM, W, H))
    for i in range(int(seconds * FPS)):
        t = i / FPS
        objs = []
        for tid, pts in tracks.items():
            for (t0, x0, y0), (t1, x1, y1) in pairwise(pts):
                if t0 <= t <= t1:
                    a = (t - t0) / (t1 - t0)
                    objs.append(car(tid, x0 + a * (x1 - x0), y0 + a * (y1 - y0)))
                    break
        m.on_frame(FrameResult(frame_idx=i, ts=t, width=W, height=H, objects=objs))
    return m.snapshot()


def test_lane_role_from_name():
    roles = {z.id: z.lane_role for z in CAM.zones}
    assert roles == {"W_IN": "in", "W_OUT": "out", "E_OUT": "out", "N_OUT": "out"}
    assert Zone(id="N", type="lane", polygon=[(0, 0), (1, 0), (0, 1)]).lane_role == "both"
    assert Zone(id="X", type="lane", role="out", polygon=[(0, 0), (1, 0), (0, 1)]).lane_role == "out"


def test_straight_through_counts_relation():
    s = run({1: [(0, 50, 500), (6, 950, 500)]})
    assert s["matrix"] == {"W_IN": {"E_OUT": 1}} and s["stitched"] == 0 and s["coverage"] == 1.0


def test_lost_in_intersection_is_stitched():
    # pojazd znika w środku (t=2,5 s, x=425) i pojawia się 3 s dalej na wylocie pod nowym id
    s = run({1: [(0, 50, 500), (2.5, 425, 500)], 2: [(5.5, 875, 500), (7, 950, 500)]})
    assert s["matrix"] == {"W_IN": {"E_OUT": 1}} and s["stitched"] == 1
    assert s["only_in"] == 0 and s["only_out"] == 0


def test_no_stitch_against_direction_or_for_u_turn():
    # nowy tor pojawia się za plecami zgubionego pojazdu (na wylocie zachodnim) – to nie on
    s = run({1: [(0, 50, 500), (2.5, 425, 500)], 2: [(4, 200, 650), (6, 20, 650)]})
    assert s["matrix"] == {} and s["only_in"] == 1 and s["only_out"] == 1


def test_turn_to_north():
    s = run({1: [(0, 50, 500), (2, 350, 500), (3, 500, 400), (5, 500, 20)]})
    assert s["matrix"] == {"W_IN": {"N_OUT": 1}}
    assert s["series"][0]["od"] == {"W_IN>N_OUT": 1}
