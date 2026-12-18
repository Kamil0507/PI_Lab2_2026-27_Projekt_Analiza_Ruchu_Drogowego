"""Eksport modeli YOLO do ONNX – na CPU analiza jest ok. 2x szybsza (ONNX Runtime).

Plik .onnx trafia obok wag .pt; detektor (traffic/detector.py) używa go automatycznie,
o ile jest nowszy od .pt. Eksport dynamiczny: rozmiar wejścia może się zmieniać,
co jest potrzebne przy analizie samego obszaru stref (różne imgsz dla kamer).

    .venv\\Scripts\\python tools\\export_onnx.py                  # yolo26n, yolo26s i models/*.pt
    .venv\\Scripts\\python tools\\export_onnx.py models\\yolo26n_traffic.pt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def export(weights: Path) -> Path:
    from ultralytics import YOLO

    out = YOLO(str(weights)).export(format="onnx", dynamic=True, imgsz=640, simplify=True, verbose=False)
    return Path(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights", nargs="*", help="pliki .pt (domyślnie: yolo26n, yolo26s i models/*.pt)")
    args = ap.parse_args()
    files = [Path(w) for w in args.weights] or [
        ROOT / "yolo26n.pt", ROOT / "yolo26s.pt", *sorted((ROOT / "models").glob("*.pt"))]
    files = [f for f in files if f.exists()]
    if not files:
        sys.exit("Brak wag .pt do eksportu")
    for f in files:
        print(f"{f.name} -> {export(f).name}")


if __name__ == "__main__":
    main()
