"""Porównanie modeli na końcówkach nagrań: szybkość detekcji, krótkie tory, liczba pojazdów.

Detekcje liczone są raz na model i nagranie (jak w traffic/detector.py: wycinek obszaru stref,
conf 0.1, ONNX, jeśli jest) i zapisywane w runs/eval_tracking/; ByteTrack uruchamiany jest potem
offline – dzięki temu progi trackera można stroić w sekundy, bez ponownego YOLO.

Miary (jak w README): ID trackera, odsetek torów < 0,5 s, pojazdy wg licznika modułu GIS
(Pipeline.process, strefy ignore odfiltrowane jak na żywo) oraz kl/s samej detekcji.

    python tools/eval_tracking.py --model models/yolo26n_traffic.pt --model models/yolo26n_traffic_v2.pt
    python tools/eval_tracking.py --model models/yolo26n_traffic_v2.pt --grid      # strojenie progów
"""
from __future__ import annotations

import argparse
import collections
import itertools
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from traffic.contracts import FrameResult, TrackedObject
from traffic.detector import CONFIG_DIR, onnx_weights, roi_from_zones, tracker_for
from traffic.pipeline import Pipeline
from traffic.zones import CameraConfig

ROOT = Path(__file__).resolve().parents[1]
VIDEOS = {   # kamera -> nagranie (końcówki = część walidacyjna zbioru, niewidziana przy uczeniu)
    "shibuya_crossing": "shibuya_crossing_20261218.mp4",
    "lihue_kaumualii": "lihue_kaumualii_20261218.mp4",
    "jackson_town_square": "jackson_town_square_20261218.mp4",
    "fresno_intersection": "fresno_intersection_20261218.mp4",
}
VEHICLES = {"car", "motorcycle", "bus", "truck"}

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def detect(model_path: str, cam: CameraConfig, video: Path, seconds: float, cache: Path) -> dict:
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        return {k: d[k] for k in d.files}
    from ultralytics import YOLO

    onnx = onnx_weights(model_path)
    model = YOLO(str(onnx or model_path), task="detect")
    names = {i: n for i, n in model.names.items() if n in VEHICLES}
    roi = roi_from_zones(cam)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start = max(0, total - int(seconds * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    dets, ts, t_inf = [], [], 0.0
    w = h = 0
    for i in range(start, total):
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        if roi:
            x1, y1 = int(roi[0] * w), int(roi[1] * h)
            x2, y2 = round(roi[2] * w), round(roi[3] * h)
            crop = frame[y1:y2, x1:x2]
            size = 640 * max(x2 - x1, y2 - y1) / max(w, h)
            imgsz = max(160, int(-(-size // 32) * 32))
        else:
            crop, x1, y1, imgsz = frame, 0, 0, 640
        t = time.perf_counter()
        r = model.predict(crop, conf=0.1, iou=0.5, imgsz=imgsz, classes=list(names), verbose=False)[0]
        t_inf += time.perf_counter() - t
        b = r.boxes.data.cpu().numpy().copy() if len(r.boxes) else np.zeros((0, 6), np.float32)
        b[:, [0, 2]] += x1
        b[:, [1, 3]] += y1
        dets.append(b)
        ts.append((i - start) / fps)
    cap.release()
    n = len(dets)
    out = {"dets": np.array(dets, dtype=object), "ts": np.array(ts), "names": np.array([names], dtype=object),
           "shape": np.array([h, w]), "fps_det": np.array(n / max(t_inf, 1e-9)), "engine": np.array("onnx" if onnx else "pt")}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **out)
    return out


def track(d: dict, tracker_yaml: str, overrides: dict | None = None) -> list[FrameResult]:
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import YAML, IterableSimpleNamespace

    cfg = YAML.load(tracker_yaml)
    cfg.update(overrides or {})
    tr = BYTETracker(IterableSimpleNamespace(**cfg))
    h, w = (int(v) for v in d["shape"])
    names = d["names"][0]
    frames = []
    for k, (b, ts) in enumerate(zip(d["dets"], d["ts"], strict=True)):
        out = tr.update(Boxes(np.asarray(b, np.float32).reshape(-1, 6), (h, w)))
        objs = [TrackedObject(track_id=int(r[4]), cls=names.get(int(r[6]), str(int(r[6]))), conf=round(float(r[5]), 3),
                              bbox=(round(float(r[0]), 1), round(float(r[1]), 1), round(float(r[2]), 1), round(float(r[3]), 1)))
                for r in out]
        frames.append(FrameResult(frame_idx=k, ts=round(float(ts), 3), width=w, height=h, objects=objs))
    return frames


def metrics(frames: list[FrameResult], cam: CameraConfig) -> dict:
    pipe = Pipeline(cam)
    spans: dict[int, list[float]] = {}
    for f in frames:
        f2 = pipe.filter_ignored(f)
        for o in f2.objects:
            s = spans.setdefault(o.track_id, [f.ts, f.ts])
            s[1] = f.ts
        pipe.process(f)
    ids = len(spans)
    short = sum(1 for a, b in spans.values() if b - a < 0.5)
    g = pipe.modules["gis"].snapshot()
    return {"ids": ids, "short": short, "short_pct": 100 * short / ids if ids else 0.0,
            "vehicles": g["total_vehicles"], "by_class": dict(g.get("total_by_class", {}))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--camera", action="append", help="tylko te kamery")
    ap.add_argument("--tracker", help="plik ByteTrack (domyślnie: wg nazwy modelu, jak detektor)")
    ap.add_argument("--grid", action="store_true", help="siatka progów track_high / new_track")
    args = ap.parse_args()
    cams = {c: CameraConfig.load(ROOT / "config" / "cameras" / f"{c}.json") for c in VIDEOS
            if not args.camera or c in args.camera}
    for model in args.model:
        stem = Path(model).stem
        tracker = args.tracker or tracker_for(model, str(CONFIG_DIR / "bytetrack_traffic.yaml"))
        print(f"\n== {model}  (tracker: {Path(tracker).name})", flush=True)
        data = {}
        for cid, cam in cams.items():
            cache = ROOT / "runs" / "eval_tracking" / stem / f"{cid}_{int(args.seconds)}s.npz"
            data[cid] = detect(str(ROOT / model), cam, ROOT / "data" / "videos" / VIDEOS[cid], args.seconds, cache)
        print(f"{'kamera':<22} {'kl/s det':>8} {'ID':>5} {'krótkie':>8} {'pojazdy':>8}  klasy")
        tot = collections.Counter()
        for cid, d in data.items():
            m = metrics(track(d, tracker), cams[cid])
            tot.update({"ids": m["ids"], "short": m["short"], "veh": m["vehicles"]})
            print(f"{cid:<22} {float(d['fps_det']):8.1f} {m['ids']:5d} {m['short_pct']:7.0f}% {m['vehicles']:8d}  {m['by_class']}",
                  flush=True)
        print(f"{'RAZEM':<22} {'':>8} {tot['ids']:5d} {100 * tot['short'] / max(tot['ids'], 1):7.0f}% {tot['veh']:8d}")
        if args.grid:
            print("\nsiatka: track_high new_track | krótkie% | pojazdy per kamera")
            for hi, new in itertools.product((0.25, 0.3, 0.35, 0.4, 0.5), (0.45, 0.55, 0.65, 0.75)):
                if new < hi:
                    continue
                res = {cid: metrics(track(d, tracker, {"track_high_thresh": hi, "new_track_thresh": new}), cams[cid])
                       for cid, d in data.items()}
                ids = sum(r["ids"] for r in res.values())
                sh = sum(r["short"] for r in res.values())
                print(f"  {hi:.2f} {new:.2f} | {100 * sh / max(ids, 1):5.1f}% | "
                      + "  ".join(f"{c[:8]}:{r['vehicles']}({r['short_pct']:.0f}%)" for c, r in res.items()), flush=True)


if __name__ == "__main__":
    main()
