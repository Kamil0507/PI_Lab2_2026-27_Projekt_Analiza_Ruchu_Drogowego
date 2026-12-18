"""Ręczne liczenie pojazdów na nagraniu – dane odniesienia do weryfikacji (specyfikacja, rozdz. 6).

Odtwarza nagranie ze strefami kamery. Osoba licząca naciska klawisz, gdy pojazd
przejeżdża przez pas (albo pojawia się w kadrze, jeśli liczymy tylko ogółem).
Każde naciśnięcie to wiersz CSV: czas od początku nagrania [s] (jak `ts` w trackach) i pas.

Klawisze:
  1–9     pojazd na pasie o tym numerze (numery widać na podglądzie)
  0       pojazd poza pasami (liczy się tylko do sumy)
  u       cofnij ostatnie liczenie
  spacja  pauza / wznowienie
  , .     wolniej / szybciej (0.25×–2×)
  q, Esc  koniec i zapis

Przykład:
  python tools/manual_count.py --camera config/cameras/lihue_kaumualii.json \
      --video data/videos/lihue_kaumualii_20261218.mp4 --start 0 --duration 300 \
      --out data/ground_truth/lihue_kaumualii_20261218.csv

Wynik porównuje tools/verify_counts.py.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from traffic.zones import CameraConfig  # noqa: E402

SPEEDS = (0.25, 0.5, 1.0, 1.5, 2.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True, help="plik CSV z liczeniem (t_s,lane)")
    ap.add_argument("--start", type=float, default=0.0, help="początek fragmentu [s]")
    ap.add_argument("--duration", type=float, default=300.0, help="długość fragmentu [s]")
    args = ap.parse_args()

    cam = CameraConfig.load(args.camera)
    lanes = cam.zones_of("lane")[:9]
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"Nie można otworzyć nagrania: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000)

    rows: list[tuple[float, str]] = []
    paused, speed_i, frame, t = False, 2, None, args.start
    win = "Liczenie reczne – 1-9 pas, 0 poza pasem, u cofnij, spacja pauza, q koniec"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    while True:
        t0 = time.monotonic()
        if not paused or frame is None:
            ok, frame = cap.read()
            if not ok:
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if t > args.start + args.duration:
                break
        vis = frame.copy()
        h, w = vis.shape[:2]
        for i, z in enumerate(lanes, 1):
            pts = z.to_pixels(w, h).astype("int32")
            cv2.polylines(vis, [pts], True, (255, 200, 60), 2)
            cx, cy = pts.mean(axis=0).astype(int)
            n = sum(1 for _, lane in rows if lane == z.id)
            cv2.putText(vis, f"{i}: {z.id} ({n})", (cx - 40, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(vis, f"{i}: {z.id} ({n})", (cx - 40, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        status = f"t={t - args.start:6.1f}s  razem={len(rows)}  x{SPEEDS[speed_i]}{'  PAUZA' if paused else ''}"
        cv2.rectangle(vis, (0, 0), (w, 34), (0, 0, 0), -1)
        cv2.putText(vis, status, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2)
        cv2.imshow(win, vis)

        wait = max(1, int((1000 / fps) / SPEEDS[speed_i] - (time.monotonic() - t0) * 1000))
        key = cv2.waitKey(wait if not paused else 50) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord(" "):
            paused = not paused
        elif key == ord(","):
            speed_i = max(0, speed_i - 1)
        elif key == ord("."):
            speed_i = min(len(SPEEDS) - 1, speed_i + 1)
        elif key == ord("u") and rows:
            rows.pop()
        elif key == ord("0"):
            rows.append((t, "*"))
        elif ord("1") <= key <= ord("9") and key - ord("1") < len(lanes):
            rows.append((t, lanes[key - ord("1")].id))
    cap.release()
    cv2.destroyAllWindows()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["t_s", "lane"])
        wr.writerows((round(ts, 2), lane) for ts, lane in rows)
    print(f"Zapisano {len(rows)} pojazdów do {out} (fragment {args.start:.0f}–{t:.0f} s nagrania)")


if __name__ == "__main__":
    main()
