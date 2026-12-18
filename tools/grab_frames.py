"""Pojedyncze klatki z kamer na żywo do zbioru uczącego (bez zapisu całego wideo).

Nowe kadry z transmisji (inna pora dnia, inny ruch niż w nagraniach z data/videos) dają
dane bez przecieku do zbioru walidacyjnego v1, który pochodzi z końcówek nagrań.
Klatki trafiają do data/dataset/live/<kamera>/<znacznik czasu>.jpg (lokalnie, data/ jest w .gitignore
– to kadry z cudzych transmisji, nie publikujemy ich).

    python tools/grab_frames.py --every 8 --seconds 900               # wszystkie kamery równolegle
    python tools/grab_frames.py --camera shibuya_crossing --every 5 --seconds 300
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from traffic.sources import resolve_source
from traffic.zones import CameraConfig

ROOT = Path(__file__).resolve().parents[1]


def grab(cam: CameraConfig, out: Path, every: float, seconds: float) -> None:
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    saved, last = 0, -1e9
    while time.monotonic() - t0 < seconds:
        try:
            cap = cv2.VideoCapture(resolve_source(cam.source))
        except Exception as e:  # noqa: BLE001 – transmisja chwilowo niedostępna
            print(f"{cam.camera_id}: {e}", flush=True)
            time.sleep(10)
            continue
        while time.monotonic() - t0 < seconds:
            if not cap.grab():   # bez dekodowania kolorów każdej klatki – mniej CPU
                break
            now = time.monotonic()
            if now - last >= every:
                ok, frame = cap.retrieve()
                if ok and frame is not None:
                    name = datetime.now().strftime("%Y%m%d_%H%M%S")
                    cv2.imwrite(str(out / f"{cam.camera_id}_live{name}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    saved += 1
                    last = now
        cap.release()
    print(f"{cam.camera_id}: zapisano {saved} klatek -> {out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", action="append", help="tylko te kamery (domyślnie wszystkie widoczne)")
    ap.add_argument("--every", type=float, default=8.0, help="co ile sekund klatka")
    ap.add_argument("--seconds", type=float, default=600)
    ap.add_argument("--out", default="data/dataset/live")
    args = ap.parse_args()
    threads = []
    for cfg_path in sorted((ROOT / "config" / "cameras").glob("*.json")):
        cam = CameraConfig.load(cfg_path)
        if cam.hidden or (args.camera and cam.camera_id not in args.camera) or not cam.source.startswith("http"):
            continue
        t = threading.Thread(target=grab, args=(cam, ROOT / args.out / cam.camera_id, args.every, args.seconds))
        t.start()
        threads.append(t)
    for t in threads:
        t.join()


if __name__ == "__main__":
    main()
