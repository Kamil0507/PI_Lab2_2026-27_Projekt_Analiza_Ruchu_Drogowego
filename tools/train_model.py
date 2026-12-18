"""Dotrenowanie YOLO26 na klatkach z naszych kamer i porównanie z modelem bazowym.

  train    – uczenie (domyślnie YOLO26n, CPU), najlepsze wagi → models/yolo26n_traffic.pt
  compare  – mAP modelu bazowego (COCO) i dotrenowanego na zbiorze walidacyjnym
             (klatki z końcówek nagrań, niewidziane przy uczeniu)

Etykiety walidacyjne pochodzą od modelu-nauczyciela (YOLO26x, 1280) z poprawionymi klasami,
więc mAP mierzy zgodność z nauczycielem, a nie z ręcznie oznaczoną prawdą – do porównania
modeli wystarcza, wartości bezwzględnych nie należy porównywać z publikacjami.

Przykład:
  python tools/train_model.py train --data data/dataset/traffic_v1/data.yaml --epochs 40
  python tools/train_model.py compare --data data/dataset/traffic_v1/data.yaml
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["car", "motorcycle", "bus", "truck"]

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def train(args) -> None:
    from ultralytics import YOLO

    model = YOLO(args.base)
    model.train(
        data=str(Path(args.data).resolve()), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        device="cpu", workers=args.workers, freeze=args.freeze, patience=args.patience,
        project=str(ROOT / "runs" / "train"), name=args.name, exist_ok=True, plots=True,
        # małe ruchy kamery i różne pory dnia; bez odbić pionowych (jezdnia zawsze na dole)
        fliplr=0.5, flipud=0.0, hsv_v=0.5, degrees=0.0, mosaic=1.0, close_mosaic=5,
    )
    best = ROOT / "runs" / "train" / args.name / "weights" / "best.pt"
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, out)
    print(f"Najlepsze wagi: {out}")


def coco_view(data_yaml: Path) -> Path:
    """Kopia etykiet walidacyjnych z numerami klas COCO – żeby ocenić model bazowy (80 klas)."""
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    base = Path(cfg["path"])
    coco_ids = {0: 2, 1: 3, 2: 5, 3: 7}
    view = base / "val_coco"
    (view / "labels").mkdir(parents=True, exist_ok=True)
    if not (view / "images").exists():
        shutil.copytree(base / "images" / "val", view / "images")
    for lbl in (base / "labels" / "val").glob("*.txt"):
        lines = [f"{coco_ids[int(ln.split()[0])]} {ln.split(' ', 1)[1]}"
                 for ln in lbl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        (view / "labels" / lbl.name).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    from ultralytics import YOLO
    names = YOLO("yolo26n.pt").names
    y = view / "data_coco.yaml"
    y.write_text(yaml.safe_dump({"path": view.as_posix(), "train": "images", "val": "images",
                                 "names": dict(names)}, allow_unicode=True), encoding="utf-8")
    return y


def compare(args) -> None:
    from ultralytics import YOLO

    data = Path(args.data).resolve()
    rows = []
    for label, weights, data_yaml, classes in (
        ("bazowy " + args.base, args.base, coco_view(data), [2, 3, 5, 7]),
        ("dotrenowany " + Path(args.model).name, str(ROOT / args.model), data, None),
    ):
        m = YOLO(weights)
        r = m.val(data=str(data_yaml), imgsz=args.imgsz, batch=8, device="cpu", classes=classes,
                  conf=0.001, plots=False, verbose=False, project=str(ROOT / "runs" / "val"), name="cmp", exist_ok=True)
        per = {}
        for i, c in enumerate(r.box.ap_class_index.tolist()):
            per[m.names[c]] = r.box.maps[c]
        rows.append((label, r.box.map50, r.box.map, r.box.mp, r.box.mr, per))
    print(f"\n{'model':<34} {'mAP50':>7} {'mAP50-95':>9} {'precyzja':>9} {'czułość':>8}   mAP50-95 klas")
    for label, m50, m, p, rcl, per in rows:
        cls = "  ".join(f"{c}:{per[c]:.2f}" for c in CLASSES if c in per)
        print(f"{label:<34} {m50:7.3f} {m:9.3f} {p:9.3f} {rcl:8.3f}   {cls}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["train", "compare"])
    ap.add_argument("--data", default="data/dataset/traffic_v1/data.yaml")
    ap.add_argument("--base", default="yolo26n.pt")
    ap.add_argument("--model", default="models/yolo26n_traffic.pt", help="wagi dotrenowanego modelu (compare)")
    ap.add_argument("--out", default="models/yolo26n_traffic.pt")
    ap.add_argument("--name", default="yolo26n_traffic")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--freeze", type=int, default=10, help="zamrożone warstwy szkieletu (mniej obliczeń, mniej przeuczenia)")
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    (train if args.cmd == "train" else compare)(args)


if __name__ == "__main__":
    main()
