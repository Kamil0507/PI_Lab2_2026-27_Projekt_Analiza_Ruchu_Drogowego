"""Podgląd stref kamery na klatce referencyjnej (+ opcjonalnie tory pojazdów i siatka).

Przykłady:
  python tools/zones_preview.py --camera config/cameras/springboro_741_73.json
  python tools/zones_preview.py --camera config/cameras/springboro_741_73.json \
      --tracks data/out/springboro.tracks.jsonl --grid --out data/out/springboro_zones.jpg

Tory: kolor = kierunek ruchu (koło barw), kropka = początek toru, strzałka = koniec.
Siatka: co 0.05 w układzie 0..1 – te same liczby wpisujemy w "polygon".
"""
from __future__ import annotations

import argparse
import colorsys
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from traffic.zones import CameraConfig, ZoneIndex  # noqa: E402
from traffic.render import ZONE_COLORS  # noqa: E402


def direction_color(dx: float, dy: float) -> tuple[int, int, int]:
    hue = (math.atan2(dy, dx) / (2 * math.pi)) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.9, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--camera", required=True)
    p.add_argument("--image", help="Klatka (domyślnie <camera>.jpg obok konfiguracji)")
    p.add_argument("--tracks", help="tracks.jsonl do nałożenia torów")
    p.add_argument("--min-len", type=float, default=60, help="Min. długość toru [px]")
    p.add_argument("--grid", action="store_true")
    p.add_argument("--out")
    a = p.parse_args()

    cam = CameraConfig.load(a.camera)
    img_path = Path(a.image or Path(a.camera).with_suffix(".jpg"))
    img = cv2.imread(str(img_path))
    if img is None:
        sys.exit(f"Brak klatki: {img_path} (zrób: tools/record_stream.py --snapshot)")
    h, w = img.shape[:2]

    if a.grid:
        for i in range(1, 20):
            c = (255, 255, 255) if i % 2 == 0 else (120, 120, 120)
            x, y = int(i * w / 20), int(i * h / 20)
            cv2.line(img, (x, 0), (x, h), c, 1)
            cv2.line(img, (0, y), (w, y), c, 1)
            if i % 2 == 0:
                cv2.putText(img, f"{i / 20:.1f}", (x + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
                cv2.putText(img, f"{i / 20:.1f}", (2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

    zi = ZoneIndex(cam, w, h)
    overlay = img.copy()
    for z in cam.zones:
        cv2.fillPoly(overlay, [zi.polygon(z.id).astype(np.int32)], ZONE_COLORS.get(z.type, (255, 255, 255)))
    img = cv2.addWeighted(overlay, 0.25, img, 0.75, 0)
    for z in cam.zones:
        pts = zi.polygon(z.id).astype(np.int32)
        cv2.polylines(img, [pts], True, ZONE_COLORS.get(z.type, (255, 255, 255)), 2)
        cx, cy = pts.mean(axis=0).astype(int)
        cv2.putText(img, z.id, (cx - 20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        if z.direction:
            dx, dy = z.direction
            n = math.hypot(dx, dy) or 1
            cv2.arrowedLine(img, (cx, cy + 10), (int(cx + 50 * dx / n), int(cy + 10 + 50 * dy / n)),
                            (255, 255, 255), 3, tipLength=0.35)

    if a.tracks:
        tracks: dict[int, list[tuple[float, float]]] = defaultdict(list)
        for line in Path(a.tracks).read_text(encoding="utf-8").splitlines():
            fr = json.loads(line)
            sx, sy = w / fr["width"], h / fr["height"]
            for o in fr["objects"]:
                x1, _, x2, y2 = o["bbox"]
                tracks[o["track_id"]].append(((x1 + x2) / 2 * sx, y2 * sy))
        shown = 0
        for pts in tracks.values():
            if len(pts) < 3:
                continue
            (x0, y0), (x1, y1) = pts[0], pts[-1]
            if math.hypot(x1 - x0, y1 - y0) < a.min_len:
                continue
            c = direction_color(x1 - x0, y1 - y0)
            cv2.polylines(img, [np.array(pts, np.int32)], False, c, 2)
            cv2.circle(img, (int(x0), int(y0)), 4, c, -1)
            cv2.arrowedLine(img, tuple(map(int, pts[max(0, len(pts) - 4)])), (int(x1), int(y1)), c, 2, tipLength=0.8)
            shown += 1
        print(f"Torów na obrazie: {shown} (z {len(tracks)})")

    out = a.out or str(Path("data/out") / f"{cam.camera_id}_zones.jpg")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(out, img)
    print(f"Zapisano: {out}")


if __name__ == "__main__":
    main()
