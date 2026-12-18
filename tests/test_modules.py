"""Testy modułów na syntetycznych trackach – bez YOLO i bez obrazu."""
from __future__ import annotations

from pathlib import Path

import pytest

from traffic.contracts import FrameResult, TrackedObject
from traffic.pipeline import Pipeline
from traffic.zones import CameraConfig, Zone

W, H, FPS = 1000, 1000, 10
CAM = CameraConfig.load(Path(__file__).resolve().parents[1] / "config" / "cameras" / "example.json")


def car(tid: int, x: float, y: float) -> TrackedObject:
    # anchor = (x, y): środek dolnej krawędzi
    return TrackedObject(track_id=tid, cls="car", conf=0.9, bbox=(x - 20, y - 30, x + 20, y))


def run(frames: list[list[TrackedObject]]) -> Pipeline:
    p = Pipeline(CAM)
    for i, objs in enumerate(frames):
        p.process(FrameResult(frame_idx=i, ts=i / FPS, width=W, height=H, objects=objs))
    return p


def test_wrong_way_detected():
    # pas L1 ma kierunek (0, 1) = w dół kadru; jedziemy w górę -> pod prąd
    frames = [[car(1, 300, 950 - 10 * i)] for i in range(30)]
    p = run(frames)
    types = [e.type for e in p.events]
    assert "wrong_way" in types


def test_correct_direction_no_event():
    frames = [[car(1, 300, 500 + 10 * i)] for i in range(30)]
    assert not run(frames).events


def test_intersection_blocking_and_fuzzy_severity():
    # pojazd stoi w BOX1 przez 8 s, w jego otoczeniu dużo innych pojazdów
    others = [car(100 + k, 330 + 20 * (k % 10), 500 + 60 * (k // 10)) for k in range(20)]
    frames = [[car(1, 500, 400)] + others for _ in range(8 * FPS)]
    p = run(frames)
    ev = [e for e in p.events if e.type == "intersection_blocking"]
    assert ev
    active = p.modules["anomalies"].snapshot()["active"]
    assert active[0]["severity"] in ("medium", "high")
    assert active[0]["details"]["vehicles_nearby"] == 20


def test_fuzzy_counts_only_vehicles_near_event():
    # te same 20 pojazdów, ale daleko od zdarzenia (inna część kadru) – nie podnoszą zagrożenia
    others = [car(100 + k, 850 + 10 * (k % 10), 850 + 60 * (k // 10)) for k in range(20)]
    frames = [[car(1, 500, 400)] + others for _ in range(8 * FPS)]
    active = run(frames).modules["anomalies"].snapshot()["active"]
    assert active and active[0]["details"]["vehicles_nearby"] == 0
    assert active[0]["severity"] == "low"


def test_lanes_count_and_queue():
    # 3 stojące auta na L1, 1 jadące na L2
    frames = [
        [car(1, 300, 700), car(2, 300, 800), car(3, 300, 900), car(4, 600, 950 - 15 * i)]
        for i in range(20)
    ]
    lanes = {l["lane_id"]: l for l in run(frames).modules["lanes"].snapshot()["lanes"]}
    assert lanes["L1"]["vehicles"] == pytest.approx(3)
    assert lanes["L1"]["queue"] == pytest.approx(3)
    assert lanes["L2"]["queue"] == pytest.approx(0)


def test_prediction_extrapolates_forward():
    frames = [[car(1, 300, 500 + 10 * i)] for i in range(20)]
    t = run(frames).modules["prediction"].snapshot()["tracks"][0]
    assert t["predicted"][-1][1] > t["trajectory"][-1][1]


def test_gis_bins_unique_vehicles():
    frames = [[car(i % 5, 300, 600)] for i in range(100)]
    snap = run(frames).modules["gis"].snapshot()
    assert snap["series"][0]["vehicles"] == 5
    assert snap["camera"]["location"]["lat"] == pytest.approx(53.0138)


def test_wrong_way_short_jitter_ignored():
    # 0.5 s ruchu pod prąd (np. skok bboxa), potem zgodnie z kierunkiem
    frames = [[car(1, 300, 900 - 20 * i)] for i in range(5)]
    frames += [[car(1, 300, 800 + 10 * i)] for i in range(20)]
    assert not [e for e in run(frames).events if e.type == "wrong_way"]


def test_wrong_way_single_event_despite_gap():
    # jazda pod prąd z jedną klatką bez detekcji -> jedno zdarzenie, nie kilka
    frames = [[car(1, 300, 950 - 10 * i)] if i != 15 else [] for i in range(30)]
    p = run(frames)
    a = p.modules["anomalies"]
    assert len([e for e in list(a.events) + list(a._open.values()) if e.type == "wrong_way"]) == 1


def test_newly_detected_vehicle_is_not_counted_as_queue():
    # pojazd jadący 100 px/s pojawia się na pasie – w pierwszych klatkach jego prędkość
    # jest nieznana i nie może trafić do kolejki
    frames = [[car(1, 300, 600 + 10 * i)] for i in range(3)]
    lanes = {l["lane_id"]: l for l in run(frames).modules["lanes"].snapshot()["lanes"]}
    assert lanes["L1"]["vehicles"] > 0
    assert lanes["L1"]["queue"] == 0


def test_vehicle_entering_box_is_not_blocking_immediately():
    # pojazd przejeżdża przez pole skrzyżowania – żadnego blokowania
    frames = [[car(1, 320 + 15 * i, 400)] for i in range(25)]
    assert not [e for e in run(frames).events if e.type == "intersection_blocking"]


def test_gis_counts_vehicle_once_when_class_flickers():
    # ten sam pojazd raz jako car, raz jako truck – jeden pojazd, jedna klasa
    frames = []
    for i in range(15):  # 1.4 s – pojazd liczy się dopiero po 1 s obserwacji
        o = car(1, 300, 600)
        frames.append([o.model_copy(update={"cls": "truck" if i % 3 == 0 else "car"})])
    snap = run(frames).modules["gis"].snapshot()
    assert snap["total_vehicles"] == 1
    assert snap["total_by_class"] == {"car": 1}
    assert sum(snap["series"][0]["by_class"].values()) == 1


def test_gis_level_uses_sliding_window():
    # 15 pojazdów w ostatniej minucie (każdy widoczny 1.2 s), ale nowy przedział dopiero się zaczął
    p = Pipeline(CAM)
    for k in range(80):
        t = 50 + k * 0.2
        objs = [car(i, 60 + 55 * i, 600) for i in range(15) if 50 + i <= t <= 51.2 + i]
        p.process(FrameResult(frame_idx=k, ts=round(t, 2), width=W, height=H, objects=objs))
    snap = p.modules["gis"].snapshot()
    assert snap["current_vehicles"] == 15
    assert snap["current_level"] == "medium"


def test_blocking_state_cleaned_after_vehicle_leaves():
    frames = [[car(1, 500, 400)] for _ in range(10)] + [[] for _ in range(60)]
    p = run(frames)
    assert p.modules["anomalies"]._stop_since == {}


def test_camera_config_validation():
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        CameraConfig.model_validate({"camera_id": "../x", "name": "x"})
    with pytest.raises(ValidationError):
        CameraConfig.model_validate({"camera_id": "ok", "name": "x", "location": {"lat": 0, "lon": 500}})


# --- zliczanie pojazdów (traffic/counting.py) ---

def test_short_flicker_track_not_counted():
    # detekcja migająca przez 0.3 s (odblask, cień) nie jest pojazdem
    frames = [[car(7, 300, 600)] for _ in range(3)] + [[] for _ in range(20)]
    p = run(frames)
    assert p.modules["gis"].snapshot()["total_vehicles"] == 0
    assert all(l["total_vehicles"] == 0 for l in p.modules["lanes"].snapshot()["lanes"])


def test_lost_and_reacquired_vehicle_counted_once():
    # pojazd jedzie w dół, znika na 0.5 s (zasłonięty) i wraca pod nowym ID tam, dokąd dojechałby
    frames = [[car(1, 300, 300 + 20 * i)] for i in range(15)]           # 300 -> 580
    frames += [[] for _ in range(5)]                                    # zasłonięty
    frames += [[car(2, 300, 680 + 20 * i)] for i in range(15)]          # podjęty jako ID 2
    p = run(frames)
    gis = p.modules["gis"]
    assert gis.snapshot()["total_vehicles"] == 1
    assert gis.counter.relinked == 1
    lanes = {l["lane_id"]: l["total_vehicles"] for l in p.modules["lanes"].snapshot()["lanes"]}
    assert lanes["L1"] == 1


def test_two_different_vehicles_not_merged():
    # drugi pojazd pojawia się daleko od miejsca, gdzie zniknął pierwszy
    frames = [[car(1, 300, 300 + 20 * i)] for i in range(15)] + [[] for _ in range(3)]
    frames += [[car(2, 800, 900 - 20 * i)] for i in range(15)]
    assert run(frames).modules["gis"].snapshot()["total_vehicles"] == 2


def test_ignore_zone_removes_detections():
    cam = CAM.model_copy(deep=True)
    cam.zones.append(Zone(id="LOGO", type="ignore", polygon=[(0, 0.9), (0.2, 0.9), (0.2, 1), (0, 1)]))
    p = Pipeline(cam)
    for i in range(20):
        p.process(FrameResult(frame_idx=i, ts=i / FPS, width=W, height=H,
                              objects=[car(1, 100, 980), car(2, 300, 600)]))
    assert [o.track_id for o in p.last_frame.objects] == [2]
    assert p.modules["gis"].snapshot()["total_vehicles"] == 1


def test_per_camera_traffic_levels():
    cam = CAM.model_copy(update={"traffic_levels": (2, 4)})
    p = Pipeline(cam)
    for k in range(15):
        p.process(FrameResult(frame_idx=k, ts=k / FPS, width=W, height=H,
                              objects=[car(i, 100 + 200 * i, 600) for i in range(3)]))
    snap = p.modules["gis"].snapshot()
    assert snap["current_vehicles"] == 3 and snap["current_level"] == "medium"
    assert snap["thresholds_calibrated"] is True
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        CameraConfig.model_validate({"camera_id": "x", "name": "x", "traffic_levels": [10, 5]})


# --- regresje z audytu agentów (18.12.2026) ---

def test_gis_series_includes_empty_minutes():
    from traffic.modules.gis import GisModule
    # pojazd w 1. przedziale (0–10 s), potem 20 s pustki, pojazd w 4. przedziale
    gis = Pipeline(CAM, [GisModule])
    gis._ensure_modules(W, H)
    m = gis.modules["gis"]
    m.bin_s = 10.0
    for i in range(400):
        t = i / FPS
        objs = [car(1, 300, 500)] if t < 2 else [car(2, 300, 500)] if t >= 30 else []
        m.on_frame(FrameResult(frame_idx=i, ts=t, width=W, height=H, objects=objs))
    series = m.snapshot()["series"]
    assert [s["t_start"] for s in series] == [0, 10, 20, 30]
    assert [s["vehicles"] for s in series] == [1, 0, 0, 1]
    assert m.snapshot()["total_vehicles"] == 2


def test_gis_forgets_old_vehicles_but_keeps_totals():
    gis = Pipeline(CAM)
    gis._ensure_modules(W, H)
    m = gis.modules["gis"]
    # 50 różnych pojazdów po kolei w różnych miejscach kadru, każdy widoczny 1.5 s
    for i in range(50 * 15):
        tid = i // 15 + 1
        m.on_frame(FrameResult(frame_idx=i, ts=i / FPS, width=W, height=H, objects=[car(tid, 100 + (tid * 137) % 800, 150 + (tid * 263) % 700)]))
    assert m.snapshot()["total_vehicles"] == 50
    assert len(m._last_seen) < 50 and len(m._class_votes) < 50  # stare pojazdy zwolnione


def test_counter_reacquired_old_track_next_to_relinked_one_is_second_vehicle():
    from traffic.counting import VehicleCounter
    c = VehicleCounter(W, H)

    def fr(i, objs):
        return FrameResult(frame_idx=i, ts=i / FPS, width=W, height=H, objects=objs)
    i = 0
    for _ in range(15):          # tor 1: potwierdzony pojazd
        c.update(fr(i, [car(1, 500, 500)])); i += 1
    i += 3                       # zgubiony na 0.3 s
    for _ in range(12):          # tor 2 w tym samym miejscu – sklejony z pojazdem 1
        out = c.update(fr(i, [car(2, 500, 500)])); i += 1
    assert out == {2: 1}
    for _ in range(3):           # tracker odzyskuje tor 1 obok aktywnego toru 2
        out = c.update(fr(i, [car(2, 500, 500), car(1, 560, 500)])); i += 1
    assert out[2] != out[1]
    assert c.vehicle_count == 2


def test_wrong_way_candidates_do_not_leak():
    p = Pipeline(CAM)
    i = 0
    # 100 krótkich ruchów pod prąd (0.5 s) – kandydaci, którzy nigdy nie stają się zdarzeniem
    for k in range(100):
        for j in range(5):
            p.process(FrameResult(frame_idx=i, ts=i / FPS, width=W, height=H,
                                  objects=[car(1000 + k, 300, 950 - 30 * j)]))
            i += 1
        i += 30
    a = p.modules["anomalies"]
    assert len(a._last_seen) <= 1 and len(a._ww_since) <= 1


def test_replay_skips_truncated_last_line(tmp_path):
    frames = [FrameResult(frame_idx=i, ts=i / FPS, width=W, height=H, objects=[car(1, 300, 500)]) for i in range(20)]
    path = tmp_path / "t.tracks.jsonl"
    text = "\n".join(f.model_dump_json() for f in frames)
    path.write_text(text + "\n" + frames[0].model_dump_json()[:25], encoding="utf-8")
    p = Pipeline(CAM)
    p.replay(path)
    assert p.frames_processed == 20


def test_roi_from_zones_covers_zones_and_skips_ignore():
    from traffic.detector import roi_from_zones
    cam = CameraConfig(camera_id="c", name="c", zones=[
        Zone(id="A", type="lane", polygon=[(0.2, 0.5), (0.4, 0.5), (0.4, 0.7)]),
        Zone(id="B", type="lane", polygon=[(0.5, 0.6), (0.6, 0.6), (0.6, 0.8)]),
        Zone(id="X", type="ignore", polygon=[(0.0, 0.0), (0.1, 0.0), (0.1, 0.1)]),
    ])
    x1, y1, x2, y2 = roi_from_zones(cam, margin=0.05)
    assert (round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)) == (0.15, 0.45, 0.65, 0.85)
    assert roi_from_zones(cam.model_copy(update={"crop_to_zones": False})) is None
    assert roi_from_zones(CameraConfig(camera_id="c", name="c")) is None


def test_prediction_clipped_to_frame():
    """Spec. 5.2c: predykcja w obrębie kadru – pojazd wyjeżdżający ma strzałkę do krawędzi obrazu."""
    p = Pipeline(CameraConfig(camera_id="c", name="c"))
    W, H = 640, 360
    # 100 px/s w prawo; po 1 s pojazd jest 40 px od prawej krawędzi, horyzont 1,5 s = 150 px
    for i in range(11):
        x = 500 + 10 * i
        p.process(FrameResult(frame_idx=i, ts=i / 10, width=W, height=H, objects=[
            TrackedObject(track_id=1, cls="car", conf=0.9, bbox=(x - 20, 200, x + 20, 240))]))
    pred = p.modules["prediction"]
    tr = pred.snapshot()["tracks"][0]
    assert tr["predicted"], "pojazd w kadrze ma predykcję"
    assert all(0 <= x <= W and 0 <= y <= H for x, y in tr["predicted"])
    assert tr["predicted"][-1][0] == pytest.approx(W, abs=0.2)   # kończy się na krawędzi
    (_, _, end), = pred.paths()
    assert end[0] == pytest.approx(W, abs=0.2)
    # pojazd w środku kadru: pełny horyzont jak dotąd (3 punkty)
    p2 = Pipeline(CameraConfig(camera_id="c", name="c"))
    for i in range(11):
        x = 100 + 10 * i
        p2.process(FrameResult(frame_idx=i, ts=i / 10, width=W, height=H, objects=[
            TrackedObject(track_id=1, cls="car", conf=0.9, bbox=(x - 20, 200, x + 20, 240))]))
    assert len(p2.modules["prediction"].snapshot()["tracks"][0]["predicted"]) == 3


def test_gis_long_session_memory_and_snapshot_bounded():
    """Wielogodzinna sesja: zamknięte przedziały mają gotowe wiersze, a klasy dawnych pojazdów są zwalniane."""
    from traffic.modules.gis import GisModule
    from traffic.zones import ZoneIndex

    cam = CameraConfig(camera_id="c", name="c")
    g = GisModule(ZoneIndex(cam, 1000, 1000))
    # co 10 s nowy pojazd widoczny 2 s, przez 2 godziny (720 pojazdów)
    for i in range(7200 * 5):
        t = i / 5
        objs = [TrackedObject(track_id=int(t // 10) + 1, cls="car" if int(t // 10) % 3 else "bus",
                              conf=0.9, bbox=(480, 480, 520, 520))] if t % 10 < 2 else []
        g.on_frame(FrameResult(frame_idx=i, ts=t, width=1000, height=1000, objects=objs))
    snap = g.snapshot()
    assert snap["total_vehicles"] == 720
    assert snap["total_by_class"] == {"car": 480, "bus": 240}
    assert len(snap["series"]) == 120 and all(s["vehicles"] == 6 for s in snap["series"])
    assert sum(s["by_class"].get("bus", 0) for s in snap["series"]) == 240
    # w pamięci tylko ostatnie minuty, nie cała sesja
    assert len(g._bins) <= g.FREEZE_BINS + 1 and len(g._cls_cache) < 30


def test_resolution_change_after_reconnect_keeps_zone_scale():
    """Po ponownym połączeniu strumień przychodzi w 640x360 zamiast 1280x720: pojazd trafia w ten sam pas."""
    import numpy as np

    from traffic.render import draw

    cam = CameraConfig(camera_id="c", name="c", zones=[
        Zone(id="LEFT", type="lane", polygon=[(0, 0), (0.5, 0), (0.5, 1), (0, 1)]),
        Zone(id="RIGHT", type="lane", polygon=[(0.5, 0), (1, 0), (1, 1), (0.5, 1)]),
    ])
    p = Pipeline(cam)
    for i in range(20):   # 1280x720, pojazd w lewej połowie (x = 400)
        p.process(FrameResult(frame_idx=i, ts=i / 10, width=1280, height=720, objects=[
            TrackedObject(track_id=1, cls="car", conf=0.9, bbox=(380, 300, 420, 340))]))
    for i in range(20, 40):   # 640x360, ten sam punkt obrazu (x = 200)
        p.process(FrameResult(frame_idx=i, ts=i / 10, width=640, height=360, objects=[
            TrackedObject(track_id=1, cls="car", conf=0.9, bbox=(190, 150, 210, 170))]))
    assert p.last_frame.width == 1280 and p.last_frame.objects[0].bbox == (380.0, 300.0, 420.0, 340.0)
    lanes = {ln["lane_id"]: ln for ln in p.modules["lanes"].snapshot()["lanes"]}
    assert lanes["LEFT"]["vehicles"] == 1 and lanes["RIGHT"]["vehicles"] == 0
    # podgląd: mniejsza klatka jest skalowana do rozdzielczości wyników
    vis = draw(np.zeros((360, 640, 3), np.uint8), p.last_frame, p)
    assert vis.shape == (720, 1280, 3)


def test_lane_counts_only_vehicles_travelling_along_lane():
    """Pojazd stojący na skraju pasa nie jest liczony; szybki przejazd przed potwierdzeniem toru – jest."""
    from traffic.contracts import FrameResult, TrackedObject
    from traffic.modules.lanes import LaneModule
    from traffic.zones import CameraConfig, Zone, ZoneIndex

    cam = CameraConfig(camera_id="c", name="c", zones=[
        Zone(id="L", type="lane", polygon=[(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)], direction=(0, 1))])
    lanes = LaneModule(ZoneIndex(cam, 1000, 1000))
    for i in range(40):
        t = i / 10
        objs = [TrackedObject(track_id=1, cls="car", conf=0.9, bbox=(80, 280, 120, 300))]   # stoi
        if i < 4:   # 2: przejeżdża przez pas w 0,4 s, potem jedzie dalej poza pasem
            y = 200 + 100 * i
            objs.append(TrackedObject(track_id=2, cls="car", conf=0.9, bbox=(230, y - 20, 270, y)))
        else:
            objs.append(TrackedObject(track_id=2, cls="car", conf=0.9, bbox=(630 + 10 * i, 580, 670 + 10 * i, 600)))
        lanes.on_frame(FrameResult(frame_idx=i, ts=t, width=1000, height=1000, objects=objs))
    assert lanes.snapshot()["lanes"][0]["total_vehicles"] == 1
