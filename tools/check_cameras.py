"""Sprawdzenie działania kamer: transmisja → obraz → YOLO26 → strefy.

Dla każdej konfiguracji z config/cameras/ (albo podanych):
  1. rozwiązuje źródło (YouTube przez yt-dlp) i sprawdza, czy transmisja trwa,
  2. czyta kilka sekund obrazu: rozdzielczość, FPS, czy obraz nie jest czarny/zamrożony,
  3. przepuszcza kilka klatek przez YOLO26 i liczy wykryte pojazdy,
  4. sprawdza strefy: ile ich jest i ile pojazdów stoi na nich teraz,
  5. porównuje kadr z klatką referencyjną – jeśli kamera się obróciła, strefy przestaną pasować.

Nic nie zapisuje (klatki referencyjne zostają bez zmian).
  python tools/check_cameras.py
  python tools/check_cameras.py --camera config/cameras/shibuya_crossing.json --seconds 5
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from traffic.contracts import VEHICLE_CLASSES  # noqa: E402
from traffic.sources import is_youtube, resolve_source  # noqa: E402
from traffic.zones import CameraConfig, ZoneIndex  # noqa: E402


def grab(cam: CameraConfig, seconds: float) -> dict:
    """Etapy 1–2 (sieć, bez YOLO) – można je robić równolegle dla wszystkich kamer."""
    r: dict = {"cam": cam, "frames": []}
    t0 = time.time()
    try:
        url = resolve_source(cam.source)
    except Exception as e:  # noqa: BLE001
        r["error"] = f"transmisja: {str(e).splitlines()[0][:160]}"
        return r
    r["resolve_s"] = time.time() - t0
    if not is_youtube(cam.source) and not Path(url).exists() and "://" not in url:
        r["error"] = f"brak pliku {url}"
        return r
    cap = cv2.VideoCapture(url)
    if not cap.isOpened():
        r["error"] = "OpenCV nie otworzył strumienia"
        return r
    fps = cap.get(cv2.CAP_PROP_FPS)
    r["fps"] = fps if 1 <= fps <= 120 else 25.0
    # liczymy sekundy NAGRANIA (klatki / fps), nie zegara – HLS na starcie oddaje bufor szybciej niż w czasie rzeczywistym
    need, every = int(seconds * r["fps"]), max(1, int(2 * r["fps"]))   # próbka co 2 s nagrania
    t1, n, fails = time.time(), 0, 0
    while n < need and fails < 50 and time.time() - t1 < seconds * 3 + 30:
        ok, f = cap.read()
        if not ok:
            fails += 1
            continue
        n += 1
        if n % every == 1:
            r["frames"].append(f)
    cap.release()
    r["read"] = n
    r["content_s"] = n / r["fps"]
    if not r["frames"]:
        r["error"] = "brak obrazu"
    return r


def analyse(r: dict, model) -> dict:
    cam: CameraConfig = r["cam"]
    frames = r["frames"]
    f0 = frames[0]
    h, w = f0.shape[:2]
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    r["size"] = f"{w}x{h}"
    r["brightness"] = float(np.mean(gray[-1]))
    r["frozen"] = len(gray) > 1 and float(np.mean(cv2.absdiff(gray[0], gray[-1]))) < 0.5

    # porównanie z klatką referencyjną (krawędzie są mniej czułe na porę dnia niż jasność)
    ref_path = ROOT / "config" / "cameras" / f"{cam.camera_id}.jpg"
    r["ref_match"] = None
    if ref_path.exists():
        ref = cv2.imread(str(ref_path), cv2.IMREAD_GRAYSCALE)
        if ref is not None:
            ref = cv2.resize(ref, (w, h))
            e1 = cv2.Canny(cv2.GaussianBlur(ref, (5, 5), 0), 50, 150)
            e2 = cv2.Canny(cv2.GaussianBlur(gray[-1], (5, 5), 0), 50, 150)
            r["ref_match"] = float(cv2.matchTemplate(
                cv2.dilate(e1, np.ones((5, 5))).astype(np.float32),
                cv2.dilate(e2, np.ones((5, 5))).astype(np.float32), cv2.TM_CCOEFF_NORMED)[0, 0])

    zi = ZoneIndex(cam, w, h)
    counts, in_zones = [], 0
    for f in frames:
        res = model.predict(f, imgsz=640, conf=0.3, classes=list(VEHICLE_CLASSES), verbose=False)[0]
        counts.append(len(res.boxes))
        for b in res.boxes.xyxy.tolist():
            if zi.zones_at(((b[0] + b[2]) / 2, b[3])):
                in_zones += 1
    r["vehicles"] = max(counts) if counts else 0          # najwięcej naraz w jednej próbce
    r["seen_in"] = sum(c > 0 for c in counts)              # w ilu próbkach był choć jeden pojazd
    r["samples"] = len(counts)
    r["in_zones"] = in_zones
    return r


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--camera", action="append", help="plik konfiguracji (domyślnie wszystkie)")
    p.add_argument("--seconds", type=float, default=30.0, help="ile sekund nagrania przejrzeć z każdej kamery")
    p.add_argument("--model", default="yolo26n.pt")
    a = p.parse_args()

    paths = [Path(c) for c in a.camera] if a.camera else sorted((ROOT / "config" / "cameras").glob("*.json"))
    cams = []
    for pth in paths:
        try:
            cam = CameraConfig.load(pth)
            if cam.hidden and not a.camera:   # szablony pomijamy, chyba że wskazane wprost
                continue
            cams.append(cam)
        except Exception as e:  # noqa: BLE001
            print(f"✗ {pth.name}: zła konfiguracja – {str(e).splitlines()[0]}")

    print(f"Sprawdzam {len(cams)} kamer (transmisje równolegle, potem YOLO)…\n")
    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(lambda c: grab(c, a.seconds), cams))

    from ultralytics import YOLO
    model = YOLO(str(ROOT / a.model) if (ROOT / a.model).exists() else a.model)

    ok_count = 0
    for r in results:
        cam = r["cam"]
        if "error" in r:
            print(f"✗ {cam.camera_id:22s} {r['error']}")
            continue
        analyse(r, model)
        warn = []
        if r["frozen"]:
            warn.append("obraz zamrożony")
        if r["brightness"] < 15:
            warn.append("obraz prawie czarny")
        if r["ref_match"] is not None and r["ref_match"] < 0.15:
            warn.append(f"kadr inny niż klatka referencyjna ({r['ref_match']:.2f}) – kamera obrócona? sprawdź strefy")
        if r["vehicles"] == 0:
            warn.append(f"0 pojazdów w {r['content_s']:.0f} s – pusta droga (noc?) albo problem z detekcją")
        if not cam.zones:
            warn.append("brak stref")
        ok_count += not warn
        status = "✓" if not warn else "!"
        ref = f"{r['ref_match']:.2f}" if r["ref_match"] is not None else "–"
        print(f"{status} {cam.camera_id:22s} {r['size']} @{r['fps']:.0f} kl/s, obraz {r['content_s']:.0f} s, "
              f"pojazdy: max {r['vehicles']:2d} naraz, w {r['seen_in']}/{r['samples']} próbkach, "
              f"w strefach {r['in_zones']}; stref: {len(cam.zones)}, "
              f"zgodność kadru: {ref}" + (f"  ← {'; '.join(warn)}" if warn else ""))
    print(f"\nW pełni sprawne: {ok_count}/{len(cams)}")


if __name__ == "__main__":
    main()
