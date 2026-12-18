"""Zbiór uczący z nagrań naszych kamer – etykiety z dużego modelu (nauczyciela).

Dla każdej kamery z nagraniem `data/videos/<camera_id>_*.mp4`:
  1. wybiera klatki równomiernie w czasie; pierwsze (1 - val_frac) nagrania → train,
     końcówka → val (bez prawie identycznych klatek po obu stronach podziału),
  2. etykietuje je modelem-nauczycielem (domyślnie YOLO26x, imgsz 1280 – za wolny na żywo,
     ale dokładniejszy, szczególnie dla małych i dalekich pojazdów),
  3. strefy "ignore" zamalowuje na szaro i usuwa z nich etykiety (logo, zegary, drogi poza analizą),
  4. zapisuje zbiór w formacie YOLO (4 klasy: car, motorcycle, bus, truck) + `data.yaml`,
  5. wycina pojazdy rzadkich klas (motocykl, autobus, ciężarówka) do przeglądu
     – tools/review_classes.py pozwala poprawić klasy przed uczeniem.

Zbiór zostaje lokalnie (data/ jest w .gitignore) – to kadry z cudzych transmisji.

Przykład:
  python tools/build_dataset.py --out data/dataset/traffic_v1 --per-video 50
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from traffic.zones import CameraConfig

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["car", "motorcycle", "bus", "truck"]
REVIEW = {"motorcycle", "bus", "truck"}   # klasy, które model COCO najczęściej myli


def sample_frames(video: Path, n: int) -> list[tuple[float, np.ndarray]]:
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    out = []
    for k in range(n):
        idx = int((k + 0.5) * total / n)
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok:
            out.append((idx / fps, frame))
    cap.release()
    return out


def label_frame(teacher, keep: dict[int, int], frame: np.ndarray, ignore: list, imgsz: int, conf: float,
                augment: bool = False) -> list[tuple[int, tuple[float, float, float, float], float, str]]:
    """Etykiety nauczyciela dla klatki (z zamalowanymi strefami ignore): (klasa, xyxy, pewność, linia YOLO).

    Pomija pojazdy, których punkt odniesienia (środek dolnej krawędzi) leży w strefie ignore."""
    h, w = frame.shape[:2]
    res = teacher.predict(frame, imgsz=imgsz, conf=conf, classes=list(keep), augment=augment, verbose=False)[0]
    out = []
    for (x1, y1, x2, y2), c, p in zip(res.boxes.xyxy.tolist(), res.boxes.cls.int().tolist(),
                                      res.boxes.conf.tolist(), strict=True):
        anchor = ((x1 + x2) / 2, y2)
        if any(cv2.pointPolygonTest(poly, anchor, False) >= 0 for poly in ignore):
            continue
        cls = keep[c]
        out.append((cls, (x1, y1, x2, y2), p,
                    f"{cls} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/dataset/traffic_v1")
    ap.add_argument("--per-video", type=int, default=50, help="klatek z jednego nagrania")
    ap.add_argument("--teacher", default="yolo26x.pt")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.35, help="próg pewności etykiet nauczyciela")
    ap.add_argument("--val-frac", type=float, default=0.3)
    ap.add_argument("--camera", action="append", help="tylko te kamery (domyślnie wszystkie)")
    args = ap.parse_args()

    from ultralytics import YOLO

    teacher = YOLO(args.teacher)
    coco = {v: k for k, v in teacher.names.items()}
    keep = {coco[c]: i for i, c in enumerate(CLASSES)}   # id nauczyciela -> id w zbiorze

    out = ROOT / args.out
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    (out / "review").mkdir(exist_ok=True)
    review_index: list[dict] = []
    stats = {c: 0 for c in CLASSES}

    for cfg_path in sorted((ROOT / "config" / "cameras").glob("*.json")):
        cam = CameraConfig.load(cfg_path)
        if cam.hidden or (args.camera and cam.camera_id not in args.camera):
            continue
        videos = sorted((ROOT / "data" / "videos").glob(f"{cam.camera_id}_*.mp4"))
        for video in videos:
            frames = sample_frames(video, args.per_video)
            n_val = round(len(frames) * args.val_frac)
            for k, (t, frame) in enumerate(frames):
                split = "val" if k >= len(frames) - n_val else "train"
                h, w = frame.shape[:2]
                ignore = [z.to_pixels(w, h) for z in cam.zones_of("ignore")]
                for poly in ignore:
                    cv2.fillPoly(frame, [poly.astype(np.int32)], (114, 114, 114))   # szary jak wypełnienie letterbox YOLO
                name = f"{video.stem}_{int(t * 10):06d}"
                lines = []
                for cls, (x1, y1, x2, y2), p, line in label_frame(teacher, keep, frame, ignore, args.imgsz, args.conf):
                    stats[CLASSES[cls]] += 1
                    lines.append(line)
                    if CLASSES[cls] in REVIEW:
                        pad = 0.25 * max(x2 - x1, y2 - y1)
                        crop = frame[max(0, int(y1 - pad)):int(y2 + pad), max(0, int(x1 - pad)):int(x2 + pad)]
                        rid = f"r{len(review_index):04d}"
                        cv2.imwrite(str(out / "review" / f"{rid}.jpg"), crop)
                        review_index.append({"id": rid, "image": name, "split": split, "line": len(lines) - 1,
                                             "cls": CLASSES[cls], "conf": round(p, 2)})
                cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                (out / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            print(f"{video.name}: {len(frames)} klatek", flush=True)

    (out / "review" / "index.json").write_text(json.dumps(review_index, indent=1), encoding="utf-8")
    (out / "data.yaml").write_text(
        f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\n"
        f"names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)),
        encoding="utf-8")
    print(f"Gotowe: {out} | etykiety: {stats} | do przeglądu klas: {len(review_index)} wycinków")


if __name__ == "__main__":
    main()
