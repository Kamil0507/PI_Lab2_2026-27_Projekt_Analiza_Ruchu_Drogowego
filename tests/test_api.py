"""Testy API – bezpieczeństwo i odporność (bez YOLO: tylko tryb odtwarzania tracków)."""
from __future__ import annotations

import json
import time

import pytest
from fastapi.testclient import TestClient

from backend import main
from traffic.contracts import FrameResult, TrackedObject


@pytest.fixture()
def env(tmp_path, monkeypatch):
    """Izolowane katalogi kamer i danych – testy nie dotykają prawdziwej konfiguracji."""
    cams = tmp_path / "config" / "cameras"
    out = tmp_path / "data" / "out"
    videos = tmp_path / "data" / "videos"
    for d in (cams, out, videos):
        d.mkdir(parents=True)
    (cams / "cam1.json").write_text(json.dumps({
        "camera_id": "cam1", "name": "Kamera testowa",
        "zones": [{"id": "L1", "type": "lane", "polygon": [[0, 0], [1, 0], [1, 1]], "direction": [0, 1]}],
    }), encoding="utf-8")
    frames = [FrameResult(frame_idx=i, ts=i / 10, width=100, height=100,
                          objects=[TrackedObject(track_id=1, cls="car", conf=0.9, bbox=(40, 40, 60, 60))])
              for i in range(15)]  # 1.4 s – pojazd liczy się po 1 s obserwacji
    (out / "t.tracks.jsonl").write_text("\n".join(f.model_dump_json() for f in frames) + "\n\n", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("TAJNE-HASLO", encoding="utf-8")

    monkeypatch.setattr(main, "ROOT", tmp_path)
    monkeypatch.setattr(main, "CAMERAS_DIR", cams)
    monkeypatch.setattr(main, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(main, "TRACKS_DIR", out)
    monkeypatch.setattr(main, "VIDEOS_DIR", videos)
    monkeypatch.setattr(main, "SESSIONS", {})
    monkeypatch.setattr(main, "STATS_DIR", tmp_path / "data" / "stats")
    yield TestClient(main.app), tmp_path
    # sesje z tego testu nie mogą dalej działać i zapisywać statystyk do katalogu następnego testu
    for s in list(main.SESSIONS.values()):
        s.stop()
    for s in list(main.SESSIONS.values()):
        if s.thread.is_alive():
            s.thread.join(timeout=10)


def test_put_camera_rejects_path_traversal(env):
    client, root = env
    r = client.put("/api/cameras/..%5C..%5Cpwned", json={"camera_id": "..\\..\\pwned", "name": "x"})
    assert r.status_code in (400, 422)
    assert not list(root.rglob("pwned*"))


def test_camera_id_with_traversal_rejected_on_read(env):
    client, _ = env
    assert client.get("/api/cameras/..%5Csecret").status_code == 400
    assert client.get("/api/cameras/..%5Csecret/snapshot").status_code == 400


def test_replay_outside_data_dir_rejected_and_not_leaked(env):
    client, _ = env
    r = client.post("/api/sessions", json={"camera_id": "cam1", "replay": "secret.txt"})
    assert r.status_code == 400
    assert "TAJNE" not in r.text


def test_source_outside_videos_dir_rejected(env):
    client, _ = env
    for src in ("secret.txt", "../secret.txt", "https://example.com/x.m3u8"):
        assert client.post("/api/sessions", json={"camera_id": "cam1", "source": src}).status_code == 400


def test_unknown_model_rejected(env):
    client, _ = env
    r = client.post("/api/sessions", json={"camera_id": "cam1", "replay": "data/out/t.tracks.jsonl", "model": "C:/x/evil.pt"})
    assert r.status_code == 400


def test_cors_only_for_dev_server(env):
    client, _ = env
    pre = {"Access-Control-Request-Method": "PUT", "Access-Control-Request-Headers": "content-type"}
    evil = client.options("/api/cameras/cam1", headers={"Origin": "https://evil.example", **pre})
    assert evil.headers.get("access-control-allow-origin") is None
    dev = client.options("/api/cameras/cam1", headers={"Origin": "http://localhost:5173", **pre})
    assert dev.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_invalid_zones_rejected(env):
    client, _ = env
    base = {"camera_id": "cam1", "name": "x"}
    bad = [
        [{"id": "A", "type": "lane", "polygon": [[0, 0], [1, 1]]}],                              # 2 punkty
        [{"id": "A", "type": "lane", "polygon": [[0, 0], [2, 0], [1, 1]]}],                      # poza 0..1
        [{"id": "A", "type": "lane", "polygon": [[0, 0], [1, 0], [1, 1]]}] * 2,                  # duplikat id
        [{"id": "A", "type": "lane", "polygon": [[0, 0], [1, 0], [1, 1]], "direction": [0, 0]}],  # zerowy kierunek
    ]
    for zones in bad:
        assert client.put("/api/cameras/cam1", json={**base, "zones": zones}).status_code == 422


def test_broken_camera_file_does_not_break_list(env):
    client, root = env
    (root / "config" / "cameras" / "broken.json").write_text("{ to nie jest json", encoding="utf-8")
    r = client.get("/api/cameras")
    assert r.status_code == 200
    assert [c["camera_id"] for c in r.json()] == ["cam1"]


def test_replay_session_runs_and_skips_blank_lines(env):
    client, _ = env
    s = client.post("/api/sessions", json={"camera_id": "cam1", "replay": "data/out/t.tracks.jsonl"}).json()
    for _ in range(50):
        info = client.get(f"/api/sessions/{s['id']}").json()
        if info["status"] not in ("starting", "running"):
            break
        time.sleep(0.1)
    assert info["status"] == "finished", info
    assert info["frames_processed"] == 15
    assert client.get(f"/api/sessions/{s['id']}/gis").json()["total_vehicles"] == 1


def test_only_one_video_session_at_a_time(env):
    client, root = env
    (root / "data" / "videos" / "a.mp4").write_bytes(b"")

    # prawdziwa sesja (bez startu wątku) – żeby test widział te same atrybuty co produkcja
    busy = main.Session("busy", main._camera("cam1"), "data/videos/a.mp4", None)
    busy.status = "running"
    main.SESSIONS[busy.id] = busy
    r = client.post("/api/sessions", json={"camera_id": "cam1", "source": "data/videos/a.mp4"})
    assert r.status_code == 409
    assert "cam1" in r.json()["detail"]


def test_hidden_flag_survives_save_and_is_listed(env):
    # API zwraca kamerę z "hidden" (filtruje dopiero GUI), a zapis z edytora go nie gubi
    client, _ = env
    cam = client.get("/api/cameras/cam1").json()
    assert cam["hidden"] is False
    assert client.put("/api/cameras/cam1", json={**cam, "hidden": True}).status_code == 200
    assert client.get("/api/cameras/cam1").json()["hidden"] is True


def test_stop_frees_slot_even_if_stream_hangs(env):
    client, root = env
    (root / "data" / "videos" / "a.mp4").write_bytes(b"")
    # sesja, której wątek wisi na zawieszonym strumieniu (nie startujemy go wcale)
    busy = main.Session("hang", main._camera("cam1"), "data/videos/a.mp4", None)
    busy.status = "running"
    main.SESSIONS[busy.id] = busy
    assert client.delete("/api/sessions/hang").json()["status"] == "stopping"
    r = client.post("/api/sessions", json={"camera_id": "cam1", "replay": "data/out/t.tracks.jsonl"})
    assert r.status_code == 200
    assert not busy.active


def test_replay_realtime_stops_quickly_despite_huge_time_gap(env):
    client, root = env
    frames = [FrameResult(frame_idx=i, ts=t, width=100, height=100, objects=[])
              for i, t in enumerate([5000.0, 5000.1, 100000.0])]
    (root / "data" / "out" / "gap.tracks.jsonl").write_text(
        "\n".join(f.model_dump_json() for f in frames), encoding="utf-8")
    s = client.post("/api/sessions", json={"camera_id": "cam1", "replay": "data/out/gap.tracks.jsonl"}).json()
    time.sleep(0.5)
    assert client.get(f"/api/sessions/{s['id']}").json()["frames_processed"] >= 2  # start od razu, nie po 83 min
    client.delete(f"/api/sessions/{s['id']}")
    for _ in range(30):
        if client.get(f"/api/sessions/{s['id']}").json()["status"] == "stopped":
            break
        time.sleep(0.1)
    assert client.get(f"/api/sessions/{s['id']}").json()["status"] == "stopped"


def test_camera_source_must_be_stream_url_or_data_file(env):
    client, _root = env
    cfg = client.get("/api/cameras/cam1").json()
    cfg["source"] = "file:///C:/Windows/win.ini"
    client.put("/api/cameras/cam1", json=cfg)
    assert client.post("/api/sessions", json={"camera_id": "cam1"}).status_code == 400
    cfg["source"] = "../secret.txt"
    client.put("/api/cameras/cam1", json=cfg)
    assert client.post("/api/cameras/cam1/snapshot").status_code == 400


def test_history_accumulates_sessions_and_survives_restart(env):
    client, root = env
    # 3 min nagrania tracków: co minutę inny pojazd widoczny 2 s
    frames = []
    for i in range(1800):
        t = i / 10
        # punkt kontaktu (65, 30→50) przejeżdża przez trójkątny pas L1 zgodnie z jego kierunkiem
        y = 30 + 10 * (t % 60)
        objs = [TrackedObject(track_id=int(t // 60) + 1, cls="car", conf=0.9, bbox=(55, y - 20, 75, y))] if t % 60 < 2 else []
        frames.append(FrameResult(frame_idx=i, ts=t, width=100, height=100, objects=objs))
    (root / "data" / "out" / "h.tracks.jsonl").write_text("\n".join(f.model_dump_json() for f in frames), encoding="utf-8")
    s = main.Session("abc", main._camera("cam1"), None, str(root / "data" / "out" / "h.tracks.jsonl"))
    s.started = time.time() - 600  # sesja sprzed 10 min – wszystkie przedziały są już w przeszłości
    s.pipeline.replay(s.replay)
    s.save_stats()
    assert (root / "data" / "stats" / "cam1" / "abc.json").is_file()

    main.SESSIONS.clear()  # "restart" serwera – historia jest w plikach
    # domyślnie tylko transmisje na żywo; tracki trzeba zaznaczyć
    assert client.get("/api/cameras/cam1/history").json()["summary"]["vehicles"] == 0
    h = client.get("/api/cameras/cam1/history", params={"kinds": "replay", "bin_s": 60}).json()
    assert [b["vehicles"] for b in h["series"]] == [1, 1, 1]
    assert h["summary"]["vehicles"] == 3 and h["summary"]["sessions"] == 1
    assert h["lanes"][0]["lane_id"] == "L1" and h["lanes"][0]["vehicles"] == 3
    h = client.get("/api/cameras/cam1/history", params={"kinds": "replay", "bin_s": 3600}).json()
    assert sum(b["vehicles"] for b in h["series"]) == 3
    assert client.get("/api/cameras/cam1/history", params={"bin_s": 7}).status_code == 400
    assert client.get("/api/cameras/..%5Cx/history").status_code in (400, 404)


def test_live_session_reconnects_and_keeps_time_continuous(env, monkeypatch):
    monkeypatch.setattr(main, "RECONNECT_DELAYS_S", (0,))
    calls, offsets = [], []

    def fake_run_video(self, source, cfg, stride=1, realtime=False, on_frame=None, ts_offset=0.0, **kw):
        calls.append(source)
        offsets.append(ts_offset)
        if len(calls) == 2:
            raise RuntimeError("Nie można otworzyć źródła obrazu")  # chwilowa awaria
        for i in range(10):  # 1 s obrazu, potem strumień się urywa
            self.process(FrameResult(frame_idx=i, ts=ts_offset + i / 10, width=100, height=100, objects=[]))
        if len(calls) >= 3:
            self.stop_flag.set()

    monkeypatch.setattr(main.Pipeline, "run_video", fake_run_video)
    s = main.Session("live1", main._camera("cam1"), "https://example.com/stream.m3u8", None)
    s._run()
    assert s.status == "stopped" and s.reconnects == 2
    assert offsets[0] == 0 and offsets[2] >= 1.0  # czas po wznowieniu biegnie dalej, nie od zera
    assert s.pipeline.frames_processed == 20


def test_live_session_gives_up_after_repeated_failures(env, monkeypatch):
    monkeypatch.setattr(main, "RECONNECT_DELAYS_S", (0,))
    monkeypatch.setattr(main, "RECONNECT_MAX_FAILS", 3)

    def broken(self, *a, **kw):
        raise RuntimeError("Nie można otworzyć źródła obrazu: https://example.com/x")

    monkeypatch.setattr(main.Pipeline, "run_video", broken)
    s = main.Session("live2", main._camera("cam1"), "https://example.com/x", None)
    s._run()
    assert s.status == "error" and "3 próbach" in s.error


def test_models_list_and_only_known_models_accepted(env, monkeypatch, tmp_path):
    client, root = env
    models = root / "models"
    models.mkdir()
    (models / "yolo26n_traffic.pt").write_bytes(b"")
    monkeypatch.setattr(main, "MODELS_DIR", models)
    ids = [m["id"] for m in client.get("/api/models").json()]
    assert ids == ["yolo26n.pt", "yolo26s.pt", "models/yolo26n_traffic.pt"]
    r = client.post("/api/sessions", json={"camera_id": "cam1", "replay": "data/out/t.tracks.jsonl",
                                           "model": "../secret.pt"})
    assert r.status_code == 400


def test_tracker_config_per_model():
    from traffic.detector import tracker_for
    assert tracker_for("models/yolo26n_traffic.pt", "x").endswith("bytetrack_yolo26n_traffic.yaml")
    assert tracker_for("yolo26n.pt", "domyslny") == "domyslny"


def test_history_skips_sessions_with_low_frame_coverage():
    from traffic import stats_store

    s = {"t_start": 0, "t_end": 60, "vehicles": 10, "by_class": {"car": 10}}
    good = stats_store.session_record("a", "c", "live", 1000.0, {"series": [s]}, {},
                                      frames_processed=900, frames_dropped=100)
    bad = stats_store.session_record("b", "c", "live", 1000.0, {"series": [s]}, {},
                                     frames_processed=100, frames_dropped=900)
    old = {**good, "session_id": "o", "coverage": None, "excluded": "przed poprawką"}
    h = stats_store.history([good, bad, old], 0, 5000, 60)
    assert h["summary"]["vehicles"] == 10 and h["summary"]["sessions"] == 1
    assert {e["session_id"] for e in h["summary"]["excluded"]} == {"b", "o"}


def test_class_vote_prefers_confident_large_detection():
    from types import SimpleNamespace

    from traffic.modules.gis import GisModule

    big = SimpleNamespace(bbox=(0, 0, 200, 100), conf=0.9)
    small = SimpleNamespace(bbox=(0, 0, 40, 20), conf=0.4)
    # jedna pewna, duża ramka „bus” przeważa trzy małe, niepewne „truck”
    assert GisModule.vote_weight(big) > 3 * GisModule.vote_weight(small)


def test_onnx_weights_used_only_when_fresh(tmp_path):
    import os

    from traffic.detector import onnx_weights

    pt, onnx = tmp_path / "m.pt", tmp_path / "m.onnx"
    pt.write_bytes(b"pt")
    assert onnx_weights(str(pt)) is None                   # brak eksportu → PyTorch
    onnx.write_bytes(b"onnx")
    os.utime(pt, (1000, 1000)); os.utime(onnx, (2000, 2000))
    assert onnx_weights(str(pt)) == onnx                   # aktualny eksport → ONNX
    os.utime(pt, (3000, 3000))
    assert onnx_weights(str(pt)) is None                   # wagi nowsze od eksportu → PyTorch


def test_history_sums_od_relations():
    from traffic import stats_store

    s = {"t_start": 0, "t_end": 60, "vehicles": 3, "by_class": {"car": 3}}
    od = {"series": [{"t_start": 0, "t_end": 60, "od": {"W_IN>N_OUT": 2, "N_IN>W_OUT": 1}},
                     {"t_start": 60, "t_end": 120, "od": {"W_IN>N_OUT": 1}}]}
    rec = stats_store.session_record("a", "c", "live", 1000.0, {"series": [s]}, {}, od=od)
    assert stats_store.history([rec], 0, 5000, 60)["od"] == {"W_IN>N_OUT": 3, "N_IN>W_OUT": 1}
    assert stats_store.history([rec], 0, 1030, 60)["od"] == {"W_IN>N_OUT": 2, "N_IN>W_OUT": 1}


def test_homography_check_endpoint(env):
    client, _root = env
    ok = {"image_points": [[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]],
          "geo_points": [[50.0005, 19.9993], [50.0005, 20.0007], [49.9995, 20.0007], [49.9995, 19.9993], [50.0, 20.0]]}
    r = client.post("/api/homography/check", json=ok)
    assert r.status_code == 200 and r.json()["points"] == 5 and r.json()["max_m"] < 1
    line = {"image_points": [[0, 0], [0.1, 0.1], [0.2, 0.2], [0.3, 0.3]], "geo_points": ok["geo_points"][:4]}
    assert client.post("/api/homography/check", json=line).status_code == 422   # walidacja modelu


def test_homography_check_projects_camera_zones(env):
    client, _root = env
    h = {"image_points": [[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]],
         "geo_points": [[50.0005, 19.9993], [50.0005, 20.0007], [49.9995, 20.0007], [49.9995, 19.9993], [50.0, 20.0]]}
    r = client.post("/api/homography/check?camera_id=cam1", json=h).json()
    assert r["zones"] and all(len(z["polygon"]) >= 3 for z in r["zones"])
    lat, lon = r["zones"][0]["polygon"][0]
    assert 49.999 < lat < 50.001 and 19.999 < lon < 20.001


def test_history_rejects_nan_range(env):
    client, _ = env
    for params in ({"from": "nan"}, {"to": "nan"}, {"from": "0", "to": "inf"}):
        assert client.get("/api/cameras/cam1/history", params=params).status_code == 400


def test_null_byte_in_path_is_client_error(env):
    client, _ = env
    r = client.post("/api/sessions", json={"camera_id": "cam1", "replay": "data/out/\x00t.tracks.jsonl"})
    assert r.status_code in (400, 404)   # błąd klienta, nie 500


def test_concurrent_stats_saves_keep_latest(env):
    """Zapis okresowy, żądanie historii i zapis końcowy naraz: bez błędów, bez plików .tmp, ostatni stan wygrywa."""
    import threading

    _, root = env
    s = main.Session("conc", main._camera("cam1"), None, str(root / "data" / "out" / "t.tracks.jsonl"))
    s.pipeline.replay(s.replay)
    errors = []

    def worker():
        try:
            for _ in range(20):
                s.save_stats()
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    d = root / "data" / "stats" / "cam1"
    assert not errors
    assert [p.name for p in d.iterdir()] == ["conc.json"]
    assert json.loads((d / "conc.json").read_text(encoding="utf-8"))["series"][0]["vehicles"] == 1


def test_refresh_snapshot_from_video_is_atomic(env):
    import cv2
    import numpy as np

    client, root = env
    video = root / "data" / "videos" / "v.mp4"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for _ in range(5):
        w.write(np.full((48, 64, 3), 120, np.uint8))
    w.release()
    cfg = json.loads((root / "config" / "cameras" / "cam1.json").read_text(encoding="utf-8"))
    cfg["source"] = "data/videos/v.mp4"
    (root / "config" / "cameras" / "cam1.json").write_text(json.dumps(cfg), encoding="utf-8")
    r = client.post("/api/cameras/cam1/snapshot")
    assert r.status_code == 200 and r.json() == {"width": 64, "height": 48}
    files = sorted(p.name for p in (root / "config" / "cameras").iterdir())
    assert files == ["cam1.jpg", "cam1.json"]
    assert client.get("/api/cameras/cam1/snapshot").content[:2] == b"\xff\xd8"


def test_model_path_is_relative_to_project_not_cwd(env, monkeypatch, tmp_path_factory):
    _, root = env
    (root / "models").mkdir()
    (root / "models" / "own.pt").write_bytes(b"x")
    monkeypatch.chdir(tmp_path_factory.mktemp("elsewhere"))
    assert main._model_path("models/own.pt") == str(root / "models" / "own.pt")
    assert main._model_path("yolo26n.pt") == "yolo26n.pt"   # brak pliku: Ultralytics pobierze wagi
