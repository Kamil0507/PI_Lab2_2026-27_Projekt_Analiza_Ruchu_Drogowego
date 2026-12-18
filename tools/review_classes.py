"""Przegląd i poprawa klas w zbiorze uczącym (motocykl / autobus / ciężarówka).

Model COCO (także duży nauczyciel) myli m.in. ciężarówki reklamowe z autobusami.
Przed uczeniem warto przejrzeć wycinki rzadkich klas i poprawić błędy:

  1. montaże – siatki wycinków z numerami, osobno dla każdej klasy:
       python tools/review_classes.py montage --dataset data/dataset/traffic_v1
  2. poprawki w pliku CSV (id,klasa) – klasa: car, motorcycle, bus, truck albo x (usuń etykietę):
       r0012,truck
       r0040,x
  3. zastosowanie poprawek do etykiet (jednorazowo; kopia oryginałów w labels_orig/):
       python tools/review_classes.py apply --dataset data/dataset/traffic_v1 --fixes poprawki.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

CLASSES = ["car", "motorcycle", "bus", "truck"]
TILE, COLS, ROWS = 160, 8, 5


def montage(ds: Path) -> None:
    index = json.loads((ds / "review" / "index.json").read_text(encoding="utf-8"))
    for cls in ("motorcycle", "bus", "truck"):
        items = [r for r in index if r["cls"] == cls]
        per = COLS * ROWS
        for page in range(0, len(items), per):
            sheet = np.full((ROWS * (TILE + 22), COLS * TILE, 3), 30, np.uint8)
            for k, r in enumerate(items[page:page + per]):
                img = cv2.imread(str(ds / "review" / f"{r['id']}.jpg"))
                if img is None or img.size == 0:
                    continue
                s = TILE / max(img.shape[:2])
                img = cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))))
                y, x = (k // COLS) * (TILE + 22), (k % COLS) * TILE
                sheet[y:y + img.shape[0], x:x + img.shape[1]] = img
                # podpowiedź modelu v1 (extend_dataset.py), gdy inna niż klasa nauczyciela – na żółto
                hint = r.get("v1")
                text = f"{r['id']} {r['conf']:.2f}" + (f" v1:{hint}" if hint and hint != cls else "")
                color = (0, 255, 255) if hint and hint != cls else (255, 255, 255)
                cv2.putText(sheet, text, (x + 3, y + TILE + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            out = ds / "review" / f"montage_{cls}_{page // per + 1}.jpg"
            cv2.imwrite(str(out), sheet)
            print(out)


def apply(ds: Path, fixes_path: Path) -> None:
    index = {r["id"]: r for r in json.loads((ds / "review" / "index.json").read_text(encoding="utf-8"))}
    backup = ds / "labels_orig"
    if backup.exists():
        raise SystemExit(f"Poprawki już zastosowano (jest {backup}) – przywróć oryginały, jeśli chcesz zacząć od nowa")
    changes: dict[tuple[str, str], dict[int, str]] = {}
    # najpierw cały plik poprawek (błąd w nim nie może zostawić zbioru w połowie zmienionego)
    with open(fixes_path, encoding="utf-8", errors="replace") as f:
        for row in csv.reader(f):
            if not row or row[0].startswith("#"):
                continue
            rid, new = row[0].strip(), row[1].strip()
            if new not in CLASSES and new != "x":
                raise SystemExit(f"Nieznana klasa w poprawkach: {new}")
            r = index[rid]
            changes.setdefault((r["split"], r["image"]), {})[r["line"]] = new
    shutil.copytree(ds / "labels", backup)
    n_fix = n_del = 0
    for (split, image), fix in changes.items():
        path = ds / "labels" / split / f"{image}.txt"
        lines = path.read_text(encoding="utf-8").splitlines()
        out = []
        for i, line in enumerate(lines):
            new = fix.get(i)
            if new == "x":
                n_del += 1
                continue
            if new is not None:
                line = f"{CLASSES.index(new)} " + line.split(" ", 1)[1]
                n_fix += 1
            out.append(line)
        path.write_text("\n".join(out) + ("\n" if out else ""), encoding="utf-8")
    print(f"Zmieniono klasę: {n_fix}, usunięto etykiet: {n_del}, plików: {len(changes)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["montage", "apply"])
    ap.add_argument("--dataset", default="data/dataset/traffic_v1")
    ap.add_argument("--fixes", help="CSV z poprawkami (dla apply)")
    args = ap.parse_args()
    ds = Path(args.dataset)
    if args.cmd == "montage":
        montage(ds)
    else:
        if not args.fixes:
            raise SystemExit("Podaj --fixes")
        apply(ds, Path(args.fixes))


if __name__ == "__main__":
    main()
