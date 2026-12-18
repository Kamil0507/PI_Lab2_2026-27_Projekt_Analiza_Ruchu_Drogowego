"""Dotrenowanie YOLO26 na klatkach z naszych kamer i porównanie z modelem bazowym.

  train    – uczenie (domyślnie YOLO26n, CPU), najlepsze wagi → models/yolo26n_traffic.pt
  compare  – mAP modelu bazowego (COCO) i dotrenowanego na zbiorze walidacyjnym
             (klatki z końcówek nagrań, niewidziane przy uczeniu)
  counts   – błąd liczby pojazdów na klatkę względem etykiet walidacyjnych

Etykiety walidacyjne pochodzą od modelu-nauczyciela (YOLO26x, 1280) z poprawionymi klasami,
więc mAP mierzy zgodność z nauczycielem, a nie z ręcznie oznaczoną prawdą – do porównania
modeli wystarcza, wartości bezwzględnych nie należy porównywać z publikacjami.

Przykład:
  python tools/train_model.py train --data data/dataset/traffic_v1/data.yaml --epochs 40
  python tools/train_model.py compare --data data/dataset/traffic_v1/data.yaml

v2 (więcej danych, start z wag v1, osobny plik wynikowy – v1 zostaje nietknięty):
  python tools/train_model.py train --data data/dataset/traffic_v2/data.yaml --base models/yolo26n_traffic.pt \
      --out models/yolo26n_traffic_v2.pt --name yolo26n_traffic_v2 --epochs 40 --hsv-v 0.6 --cos-lr
  python tools/train_model.py compare --data data/dataset/traffic_v1/data.yaml \
      --model models/yolo26n_traffic.pt --model models/yolo26n_traffic_v2.pt
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["car", "motorcycle", "bus", "truck"]
DEFAULT_MODEL = "models/yolo26n_traffic.pt"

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
        fliplr=0.5, flipud=0.0, hsv_v=args.hsv_v, degrees=0.0, mosaic=1.0, close_mosaic=args.close_mosaic,
        scale=args.scale, cos_lr=args.cos_lr, lr0=args.lr0, optimizer=args.optimizer, warmup_epochs=args.warmup,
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
    runs = [] if args.no_base else [("bazowy " + args.base, args.base, coco_view(data), [2, 3, 5, 7])]
    runs += [("dotrenowany " + Path(m).name, str(ROOT / m), data, None) for m in (args.model or [DEFAULT_MODEL])]
    for label, weights, data_yaml, classes in runs:
        m = YOLO(weights)
        r = m.val(data=str(data_yaml), imgsz=args.imgsz, batch=8, device="cpu", classes=classes,
                  conf=0.001, plots=False, verbose=False, project=str(ROOT / "runs" / "val"), name="cmp", exist_ok=True)
        per = {}
        for i, c in enumerate(r.box.ap_class_index.tolist()):
            # mAP50-95, mAP50, precyzja, czułość klasy
            per[m.names[c]] = (r.box.maps[c], r.box.ap50[i], r.box.p[i], r.box.r[i])
        rows.append((label, r.box.map50, r.box.map, r.box.mp, r.box.mr, per))
    print(f"\n{'model':<40} {'mAP50':>7} {'mAP50-95':>9} {'precyzja':>9} {'czułość':>8}   klasa: mAP50-95/mAP50/P/R")
    for label, m50, m, p, rcl, per in rows:
        cls = "  ".join(f"{c}:{per[c][0]:.2f}/{per[c][1]:.2f}/{per[c][2]:.2f}/{per[c][3]:.2f}" for c in CLASSES if c in per)
        print(f"{label:<40} {m50:7.3f} {m:9.3f} {p:9.3f} {rcl:8.3f}   {cls}")


def counts(args) -> None:
    """Błąd liczby pojazdów na klatkę względem etykiet walidacyjnych (to, co widzi licznik, a nie mAP).

    Dla każdej klatki: liczba wykryć z pewnością ≥ --conf vs liczba etykiet; raport: błąd sumy,
    średni bezwzględny błąd na klatkę (% etykiet) i to samo dla każdej klasy."""
    from ultralytics import YOLO

    cfg = yaml.safe_load(Path(args.data).read_text(encoding="utf-8"))
    base = Path(cfg["path"])
    imgs = sorted((base / cfg["val"]).glob("*.jpg"))
    for mpath in args.model or [DEFAULT_MODEL]:
        m = YOLO(str(ROOT / mpath))
        idx = {n: i for i, n in m.names.items()}
        tot_t = tot_p = abs_err = 0
        per = {c: [0, 0, 0] for c in CLASSES}   # etykiety, wykrycia, suma |błędów| na klatkę
        for img in imgs:
            lbl = base / str(cfg["val"]).replace("images", "labels") / f"{img.stem}.txt"
            truth = [CLASSES[int(ln.split()[0])] for ln in lbl.read_text(encoding="utf-8").splitlines() if ln.strip()]
            r = m.predict(str(img), imgsz=args.imgsz, conf=args.conf, classes=[idx[c] for c in CLASSES if c in idx],
                          verbose=False)[0]
            pred = [m.names[c] for c in r.boxes.cls.int().tolist()]
            tot_t += len(truth)
            tot_p += len(pred)
            abs_err += abs(len(pred) - len(truth))
            for c in CLASSES:
                per[c][0] += truth.count(c)
                per[c][1] += pred.count(c)
                per[c][2] += abs(pred.count(c) - truth.count(c))
        print(f"{Path(mpath).name} (conf ≥ {args.conf}, {len(imgs)} klatek): etykiet {tot_t}, wykryć {tot_p}, "
              f"błąd sumy {100 * (tot_p - tot_t) / tot_t:+.1f}%, średni |błąd| na klatkę {100 * abs_err / tot_t:.1f}% | "
              + "  ".join(f"{c}: {p}/{t} (|błąd| {100 * e / max(t, 1):.0f}%)" for c, (t, p, e) in per.items()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["train", "compare", "counts"])
    ap.add_argument("--data", default="data/dataset/traffic_v1/data.yaml")
    ap.add_argument("--base", default="yolo26n.pt")
    ap.add_argument("--model", action="append", help="wagi dotrenowanego modelu (compare; można wiele razy)")
    ap.add_argument("--no-base", action="store_true", help="compare bez modelu bazowego COCO")
    ap.add_argument("--out", default="models/yolo26n_traffic.pt")
    ap.add_argument("--name", default="yolo26n_traffic")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--freeze", type=int, default=10, help="zamrożone warstwy szkieletu (mniej obliczeń, mniej przeuczenia)")
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--conf", type=float, default=0.4, help="próg pewności dla counts (≈ próg toru trackera)")
    ap.add_argument("--hsv-v", type=float, default=0.5, help="augmentacja jasności (noc / dzień)")
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--close-mosaic", type=int, default=5)
    ap.add_argument("--cos-lr", action="store_true")
    ap.add_argument("--lr0", type=float, default=0.01)
    ap.add_argument("--optimizer", default="auto", help="auto / SGD / AdamW (auto ignoruje lr0)")
    ap.add_argument("--warmup", type=float, default=3.0, help="epoki rozgrzewki")
    args = ap.parse_args()
    {"train": train, "compare": compare, "counts": counts}[args.cmd](args)


if __name__ == "__main__":
    main()
