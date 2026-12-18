"""Rozszerzenie zbioru uczącego (traffic_v1 → traffic_v2) bez przecieku do walidacji v1.

Zbiór v2 = kopia v1 (train z poprawionymi klasami + TEN SAM val, 135 klatek z końcówek nagrań)
+ nowe klatki uczące, wybrane celowo tam, gdzie są rzadkie klasy (motocykl, ciężarówka, autobus):

  * z nagrań data/videos – tylko z części PRZED pierwszą klatką walidacyjną v1 (minus --gap s)
    i nie bliżej niż 1,5 s od klatek uczących v1 (prawie identyczne kadry nic nie wnoszą),
  * z klatek z transmisji na żywo (tools/grab_frames.py, data/dataset/live/<kamera>/) – inna pora dnia;
    ostatnie ~25% czasu każdej kamery (po przerwie) idzie do osobnego zbioru images/val_live
    (raportowany osobno, nie zastępuje val v1).

Kandydatów ocenia szybki „górnik”: model v1 (ciężarówki/autobusy w naszym znaczeniu klas)
i YOLO26n COCO (motocykle – v1 ich prawie nie zna). Etykiety daje nauczyciel YOLO26x 1280 px,
jak w build_dataset.py; wycinki rzadkich klas trafiają do review/ (tools/review_classes.py),
z podpowiedzią klasy od modelu v1 (pole "v1").

Praca jest wznawialna – już oznaczone klatki są pomijane.

    python tools/extend_dataset.py --base data/dataset/traffic_v1 --out data/dataset/traffic_v2
"""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_dataset import CLASSES, REVIEW, label_frame

from traffic.zones import CameraConfig

ROOT = Path(__file__).resolve().parents[1]
NAME_RE = re.compile(r"^(?P<stem>.+)_(?P<t>\d{6})$")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def cameras() -> dict[str, CameraConfig]:
    out = {}
    for p in sorted((ROOT / "config" / "cameras").glob("*.json")):
        cam = CameraConfig.load(p)
        if not cam.hidden:
            out[cam.camera_id] = cam
    return out


def camera_of(stem: str, cams: dict[str, CameraConfig]) -> CameraConfig | None:
    best = [c for cid, c in cams.items() if stem.startswith(cid + "_") or stem == cid]
    return max(best, key=lambda c: len(c.camera_id)) if best else None


def masked(frame: np.ndarray, cam: CameraConfig) -> tuple[np.ndarray, list]:
    h, w = frame.shape[:2]
    ignore = [z.to_pixels(w, h) for z in cam.zones_of("ignore")]
    for poly in ignore:
        cv2.fillPoly(frame, [poly.astype(np.int32)], (114, 114, 114))
    return frame, ignore


class Miner:
    """Szybka ocena kadru: ile w nim rzadkich klas."""

    def __init__(self, v1: str, coco: str):
        from ultralytics import YOLO
        self.v1 = YOLO(v1, task="detect")
        self.coco = YOLO(coco, task="detect")

    def score(self, frame: np.ndarray) -> dict:
        r1 = self.v1.predict(frame, imgsz=640, conf=0.35, verbose=False)[0]
        r2 = self.coco.predict(frame, imgsz=640, conf=0.3, classes=[2, 3, 5, 7], verbose=False)[0]
        c1 = [self.v1.names[c] for c in r1.boxes.cls.int().tolist()]
        c2 = [self.coco.names[c] for c in r2.boxes.cls.int().tolist()]
        s = {"truck": c1.count("truck"), "bus": c1.count("bus"), "car": c1.count("car"),
             "moto": c2.count("motorcycle"), "coco_truck": c2.count("truck")}
        s["score"] = 4 * s["moto"] + 2 * s["truck"] + 1 * s["bus"] + 0.3 * s["coco_truck"] + 0.05 * s["car"]
        return s


def pick(cands: list[dict], k: int, spacing: float) -> list[dict]:
    """Najwyżej ocenione kadry, co najmniej `spacing` s od siebie; reszta kwoty – równomiernie w czasie."""
    chosen: list[dict] = []
    for c in sorted(cands, key=lambda c: -c["score"]):
        if len(chosen) >= (k * 2) // 3 or c["score"] < 1:
            break
        if all(abs(c["t"] - o["t"]) >= spacing for o in chosen):
            chosen.append(c)
    rest = [c for c in sorted(cands, key=lambda c: c["t"]) if all(abs(c["t"] - o["t"]) >= spacing for o in chosen)]
    need = k - len(chosen)
    if need > 0 and rest:
        step = len(rest) / need
        chosen += [rest[int(i * step)] for i in range(need) if int(i * step) < len(rest)]
    return sorted(chosen, key=lambda c: c["t"])


def video_candidates(base: Path, miner: Miner, cams, step: float, gap: float) -> list[dict]:
    times: dict[str, dict[str, list[float]]] = defaultdict(lambda: {"train": [], "val": []})
    for split in ("train", "val"):
        for img in (base / "images" / split).glob("*.jpg"):
            m = NAME_RE.match(img.stem)
            if m:
                times[m["stem"]][split].append(int(m["t"]) / 10)
    out = []
    for video in sorted((ROOT / "data" / "videos").glob("*.mp4")):
        if video.stem not in times or not times[video.stem]["val"]:
            continue   # nagranie spoza v1 – nie wiemy, gdzie jest walidacja; pomijamy
        cam = camera_of(video.stem, cams)
        if cam is None:
            continue
        limit = min(times[video.stem]["val"]) - gap
        train_t = times[video.stem]["train"]
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        t, n = step / 2, 0
        while t < limit:
            if all(abs(t - u) >= 1.5 for u in train_t):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
                ok, frame = cap.read()
                if ok:
                    frame, _ = masked(frame, cam)
                    out.append({"kind": "video", "src": str(video), "stem": video.stem, "cam": cam.camera_id,
                                "t": round(t, 1), "split": "train", **miner.score(frame)})
                    n += 1
            t += step
        cap.release()
        print(f"  {video.name}: {n} kandydatów (do {limit:.0f} s)", flush=True)
    return out


def live_candidates(live: Path, miner: Miner, cams, val_frac: float, gap: float) -> list[dict]:
    out = []
    for cdir in sorted(p for p in live.glob("*") if p.is_dir()):
        cam = cams.get(cdir.name)
        files = sorted(cdir.glob("*.jpg"))
        if cam is None or not files:
            continue
        ts = []
        for f in files:
            m = re.search(r"live(\d{8})_(\d{6})", f.stem)
            tt = time.mktime(time.strptime(m[1] + m[2], "%Y%m%d%H%M%S"))
            ts.append(tt)
        t0 = ts[0]
        cut = ts[0] + (ts[-1] - ts[0]) * (1 - val_frac)
        for f, tt in zip(files, ts, strict=True):
            if abs(tt - cut) < gap / 2:
                continue   # przerwa między train a val_live
            frame = cv2.imread(str(f))
            if frame is None:
                continue
            frame, _ = masked(frame, cam)
            out.append({"kind": "live", "src": str(f), "stem": f.stem, "cam": cam.camera_id, "t": round(tt - t0, 1),
                        "split": "val_live" if tt > cut else "train", **miner.score(frame)})
        print(f"  live {cdir.name}: {len(files)} klatek", flush=True)
    return out


def copy_base(base: Path, out: Path) -> None:
    for split in ("train", "val"):
        for sub in ("images", "labels"):
            dst = out / sub / split
            dst.mkdir(parents=True, exist_ok=True)
            for f in (base / sub / split).iterdir():
                if not (dst / f.name).exists():
                    shutil.copy2(f, dst / f.name)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="data/dataset/traffic_v1")
    ap.add_argument("--out", default="data/dataset/traffic_v2")
    ap.add_argument("--live", default="data/dataset/live")
    ap.add_argument("--miner-v1", default="models/yolo26n_traffic.onnx")
    ap.add_argument("--miner-coco", default="yolo26n.onnx")
    ap.add_argument("--teacher", default="yolo26x.pt")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--tta", action="store_true", help="nauczyciel z TTA (ok. 2,5x wolniej)")
    ap.add_argument("--step", type=float, default=2.0, help="co ile s kandydat z nagrania")
    ap.add_argument("--gap", type=float, default=10.0, help="odstęp [s] od pierwszej klatki walidacyjnej v1")
    ap.add_argument("--per-video", type=int, default=14)
    ap.add_argument("--per-video-night", type=int, default=24, help="nagrania nocne (w nazwie 'noc')")
    ap.add_argument("--per-live", type=int, default=16)
    ap.add_argument("--per-live-val", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed)

    base, out = ROOT / args.base, ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    cams = cameras()
    copy_base(base, out)

    plan_path = out / "plan.json"
    if plan_path.exists():
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
    else:
        miner = Miner(str(ROOT / args.miner_v1), str(ROOT / args.miner_coco))
        print("Ocena kandydatów...", flush=True)
        cands = video_candidates(base, miner, cams, args.step, args.gap)
        cands += live_candidates(ROOT / args.live, miner, cams, 0.25, 60) if (ROOT / args.live).exists() else []
        (out / "candidates.json").write_text(json.dumps(cands, indent=0), encoding="utf-8")
        plan = []
        groups: dict[tuple, list] = defaultdict(list)
        for c in cands:
            groups[(c["kind"], c["stem"] if c["kind"] == "video" else c["cam"], c["split"])].append(c)
        for (kind, key, split), cs in sorted(groups.items()):
            if kind == "video":
                k, spacing = (args.per_video_night if "noc" in key else args.per_video), 4.0
            elif split == "train":
                k, spacing = args.per_live, 25.0
            else:   # val_live: równomiernie w czasie (reprezentatywnie, bez celowania w rzadkie klasy)
                cs = sorted(cs, key=lambda c: c["t"])
                step = max(1, len(cs) // args.per_live_val)
                plan += cs[::step][:args.per_live_val]
                continue
            plan += pick(cs, k, spacing)
        plan_path.write_text(json.dumps(plan, indent=0), encoding="utf-8")
    print(f"Plan: {len(plan)} klatek "
          f"({sum(p['split'] == 'train' for p in plan)} train, {sum(p['split'] == 'val_live' for p in plan)} val_live)",
          flush=True)

    from ultralytics import YOLO
    teacher = YOLO(args.teacher)
    coco = {v: k for k, v in teacher.names.items()}
    keep = {coco[c]: i for i, c in enumerate(CLASSES)}
    v1 = YOLO(str(ROOT / args.miner_v1), task="detect")

    for split in ("train", "val_live"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    (out / "review").mkdir(exist_ok=True)
    idx_path = out / "review" / "index.json"
    review = json.loads(idx_path.read_text(encoding="utf-8")) if idx_path.exists() else []
    stats = {c: 0 for c in CLASSES}
    t_start = time.monotonic()
    done = 0
    for i, p in enumerate(plan):
        name = f"{p['stem']}_{int(p['t'] * 10):06d}" if p["kind"] == "video" else p["stem"]
        lbl = out / "labels" / p["split"] / f"{name}.txt"
        if lbl.exists():
            continue
        cam = cams[p["cam"]]
        if p["kind"] == "video":
            cap = cv2.VideoCapture(p["src"])
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(p["t"] * (cap.get(cv2.CAP_PROP_FPS) or 30.0)))
            ok, frame = cap.read()
            cap.release()
            if not ok:
                continue
        else:
            frame = cv2.imread(p["src"])
        frame, ignore = masked(frame, cam)
        labels = label_frame(teacher, keep, frame, ignore, args.imgsz, args.conf, augment=args.tta)
        # podpowiedź klasy od v1 (zna nasze znaczenie klas: pickup = car) – do przeglądu
        r1 = v1.predict(frame, imgsz=640, conf=0.25, verbose=False)[0]
        v1_boxes = list(zip(r1.boxes.xyxy.tolist(), [v1.names[c] for c in r1.boxes.cls.int().tolist()], strict=True))
        lines = []
        for cls, (x1, y1, x2, y2), conf, line in labels:
            stats[CLASSES[cls]] += 1
            lines.append(line)
            if CLASSES[cls] in REVIEW:
                hint, best = "-", 0.0
                for (a1, b1, a2, b2), n in v1_boxes:
                    inter = max(0, min(x2, a2) - max(x1, a1)) * max(0, min(y2, b2) - max(y1, b1))
                    iou = inter / ((x2 - x1) * (y2 - y1) + (a2 - a1) * (b2 - b1) - inter + 1e-9)
                    if iou > max(best, 0.4):
                        hint, best = n, iou
                pad = 0.25 * max(x2 - x1, y2 - y1)
                crop = frame[max(0, int(y1 - pad)):int(y2 + pad), max(0, int(x1 - pad)):int(x2 + pad)]
                rid = f"n{len(review):04d}"
                cv2.imwrite(str(out / "review" / f"{rid}.jpg"), crop)
                review.append({"id": rid, "image": name, "split": p["split"], "line": len(lines) - 1,
                               "cls": CLASSES[cls], "conf": round(conf, 2), "v1": hint})
        cv2.imwrite(str(out / "images" / p["split"] / f"{name}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        idx_path.write_text(json.dumps(review, indent=1), encoding="utf-8")
        done += 1
        el = time.monotonic() - t_start
        print(f"[{i + 1}/{len(plan)}] {name}: {len(lines)} etykiet | {el / done:.1f} s/kl.", flush=True)

    for yname, val in (("data.yaml", "images/val"), ("data_live.yaml", "images/val_live")):
        (out / yname).write_text(
            f"path: {out.as_posix()}\ntrain: images/train\nval: {val}\n"
            f"names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)), encoding="utf-8")
    print(f"Gotowe: {out} | nowe etykiety: {stats} | wycinków do przeglądu: {len(review)}")


if __name__ == "__main__":
    main()
