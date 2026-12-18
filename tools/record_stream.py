"""Nagrywanie klipu z kamery (YouTube / HLS / RTSP) do pliku MP4.

Przykład (5 minut z Jackson Hole):
  python tools/record_stream.py --camera config/cameras/jackson_town_square.json --seconds 300

Kamera na żywo zmienia się w czasie (pora dnia, ruch), więc do porównań i
weryfikacji (rozdz. 6 specyfikacji) potrzebne są stałe nagrania.
Nagrania służą wyłącznie do analizy w projekcie – nie publikujemy ich dalej.
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from traffic.sources import resolve_source  # noqa: E402
from traffic.zones import CameraConfig  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--camera", help="Konfiguracja kamery (bierze z niej 'source')")
    p.add_argument("--source", help="Albo bezpośrednio: URL / link YouTube")
    p.add_argument("--seconds", type=float, default=120)
    p.add_argument("--out", help="Plik wyjściowy (domyślnie data/videos/<kamera>_<data>.mp4)")
    p.add_argument("--snapshot", action="store_true", help="Zapisz tylko jedną klatkę (JPG) – do rysowania stref")
    a = p.parse_args()

    cam = CameraConfig.load(a.camera) if a.camera else None
    source = a.source or (cam.source if cam else None)
    if not source:
        p.error("Podaj --camera albo --source")
    name = cam.camera_id if cam else "stream"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    def open_stream():
        """Strumienie HLS bywają kapryśne przy starcie – kilka prób."""
        for attempt in range(1, 6):
            cap = cv2.VideoCapture(resolve_source(source))
            ok, frame = cap.read() if cap.isOpened() else (False, None)
            if ok:
                return cap, frame
            cap.release()
            print(f"Brak obrazu (próba {attempt}/5), ponawiam...", flush=True)
            time.sleep(3)
        sys.exit(f"Nie udało się pobrać obrazu: {source}")

    cap, frame = open_stream()
    ok = True

    if a.snapshot:
        out = Path(a.out or f"config/cameras/{name}.jpg")
        cv2.imwrite(str(out), frame)
        print(f"Zapisano klatkę {frame.shape[1]}x{frame.shape[0]} -> {out}")
        return

    out = Path(a.out or f"data/videos/{name}_{stamp}.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    if fps > 60 or fps < 1:
        fps = 25
    h, w = frame.shape[:2]
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    t0, n = time.monotonic(), 0
    while time.monotonic() - t0 < a.seconds:
        if not ok:  # zerwany strumień – łączymy ponownie
            cap.release()
            cap, frame = open_stream()
        if frame.shape[:2] == (h, w):  # strumień zmienił rozdzielczość – takich klatek nie zapiszemy
            writer.write(frame)
            n += 1
            if n % int(fps * 10) == 0:
                print(f"{time.monotonic() - t0:5.0f}s / {a.seconds:.0f}s", flush=True)
        ok, frame = cap.read()
    writer.release()
    cap.release()
    print(f"Zapisano {n} klatek ({n / fps:.0f}s, {w}x{h} @ {fps:.0f} kl/s) -> {out}")


if __name__ == "__main__":
    main()
