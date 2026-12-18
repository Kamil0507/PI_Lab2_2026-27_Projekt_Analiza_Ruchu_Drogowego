"""Pomoc przy wzrokowym oznaczaniu danych odniesienia (ground truth) bez trackera.

Narzędzie NIE korzysta z detektora ani z torów systemu – generuje tylko obrazy z nagrania,
na których człowiek (albo model wizyjny) liczy pojazdy, żeby odniesienie było niezależne.

Podkomendy:
  slit    – obraz „szczelinowy” (slit-scan): dla odcinka w poprzek pasa piksele z każdej klatki
            układane są obok siebie w czasie (oś X = czas, znaczniki co 1 s). Każdy pojazd
            przejeżdżający przez odcinek zostawia plamę; kilka odcinków jeden pod drugim.
  frames  – kadry (całe lub wycinek) w zadanych chwilach, z narysowanymi odcinkami i strefami,
            ułożone w siatkę – do sprawdzania wątpliwych przypadków i klasy pojazdu.
  crops   – wycinki wokół punktów (t, x, y) z pliku CSV – montaż do oceny klas.

Odcinki podaje się w układzie znormalizowanym: --line NAZWA:x1,y1,x2,y2 (0..1).

Przykłady:
  python tools/eval_groundtruth.py slit --video data/videos/lihue_kaumualii_20261218.mp4 \
      --t0 108 --t1 288 --chunk 20 --line L:0.5,0.15,0.5,0.5 --out tmp/slit_kauai
  python tools/eval_groundtruth.py frames --video data/videos/lihue_kaumualii_20261218.mp4 \
      --times 120,120.5,121 --roi 0,0.1,1,0.5 --camera config/cameras/lihue_kaumualii.json --out tmp/f.jpg
  python tools/eval_groundtruth.py crops --video ... --points gt_points.csv --out tmp/crops.jpg
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np


def parse_line(s: str) -> tuple[str, tuple[float, float, float, float]]:
    name, coords = s.split(":")
    x1, y1, x2, y2 = (float(v) for v in coords.split(","))
    return name, (x1, y1, x2, y2)


def sample_line(frame: np.ndarray, seg, n: int) -> np.ndarray:
    h, w = frame.shape[:2]
    xs = np.linspace(seg[0] * w, seg[2] * w, n).astype(np.float32)
    ys = np.linspace(seg[1] * h, seg[3] * h, n).astype(np.float32)
    return cv2.remap(frame, xs[:, None], ys[:, None], cv2.INTER_LINEAR)[:, 0, :]   # (n, 3)


def cmd_slit(a) -> None:
    lines = [parse_line(s) for s in a.line]
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    lens = [max(40, int(np.hypot((s[2] - s[0]) * w, (s[3] - s[1]) * h))) for _, s in lines]
    step = max(1, round(fps / a.rate))
    f0, f1 = int(a.t0 * fps), int(a.t1 * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    cols: list[list[np.ndarray]] = [[] for _ in lines]
    times = []
    for idx in range(f0, f1):
        ok, frame = cap.read()
        if not ok:
            break
        if (idx - f0) % step:
            continue
        times.append(idx / fps)
        for k, (_, seg) in enumerate(lines):
            cols[k].append(sample_line(frame, seg, lens[k]))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    per = int(a.chunk * a.rate)
    for c0 in range(0, len(times), per):
        c1 = min(len(times), c0 + per)
        blocks = []
        for k, (name, _) in enumerate(lines):
            img = np.stack(cols[k][c0:c1], axis=1)                    # (len, T, 3)
            img = cv2.resize(img, (img.shape[1] * a.xscale, int(img.shape[0] * a.yscale)), interpolation=cv2.INTER_NEAREST)
            bar = np.zeros((16, img.shape[1], 3), np.uint8)
            cv2.putText(bar, name, (3, 12), 0, 0.4, (0, 255, 255), 1)
            blocks += [bar, img]
        img = np.concatenate(blocks, axis=0)
        # oś czasu: znaczniki co 1 s (dłuższe i z opisem co 5 s)
        axis = np.zeros((22, img.shape[1], 3), np.uint8)
        for i in range(c0, c1):
            t = times[i]
            if i == c0 or int(t * 1e3) // 1000 != int(times[i - 1] * 1e3) // 1000:
                x = (i - c0) * a.xscale
                sec = int(t)
                big = sec % 5 == 0
                cv2.line(img, (x, 0), (x, img.shape[0]), (80, 80, 80) if not big else (0, 0, 255), 1)
                cv2.line(axis, (x, 0), (x, 8 if big else 4), (255, 255, 255), 1)
                if big:
                    cv2.putText(axis, str(sec), (x + 1, 19), 0, 0.4, (255, 255, 255), 1)
        img = np.concatenate([img, axis], axis=0)
        cv2.imwrite(str(out / f"slit_{times[c0]:07.1f}.png"), img)
    print(f"{len(times)} próbek, {(len(times) + per - 1) // per} obrazów w {out}")


def read_at(cap, fps: float, t: float) -> np.ndarray | None:
    cap.set(cv2.CAP_PROP_POS_FRAMES, round(t * fps))
    ok, frame = cap.read()
    return frame if ok else None


def draw_overlay(frame, camera: str | None, lines) -> None:
    h, w = frame.shape[:2]
    if camera:
        cfg = json.loads(Path(camera).read_text(encoding="utf-8"))
        for z in cfg["zones"]:
            p = (np.array(z["polygon"]) * [w, h]).astype(np.int32)
            col = (0, 220, 255) if z["type"] == "lane" else (0, 0, 255) if z["type"] == "ignore" else (255, 160, 0)
            cv2.polylines(frame, [p], True, col, 1)
            cv2.putText(frame, z["id"], tuple(int(v) for v in p.mean(0)), 0, 0.45, col, 1)
    for name, s in lines:
        cv2.line(frame, (int(s[0] * w), int(s[1] * h)), (int(s[2] * w), int(s[3] * h)), (255, 0, 255), 1)
        cv2.putText(frame, name, (int(s[0] * w), int(s[1] * h) - 3), 0, 0.4, (255, 0, 255), 1)


def cmd_frames(a) -> None:
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    lines = [parse_line(s) for s in (a.line or [])]
    tiles = []
    for t in [float(v) for v in a.times.split(",")]:
        frame = read_at(cap, fps, t)
        if frame is None:
            continue
        draw_overlay(frame, a.camera, lines)
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = (float(v) for v in a.roi.split(","))
        tile = frame[int(y1 * h):int(y2 * h), int(x1 * w):int(x2 * w)].copy()
        if a.scale != 1:
            tile = cv2.resize(tile, None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (0, 0), (70, 16), (0, 0, 0), -1)
        cv2.putText(tile, f"{t:.2f}s", (2, 12), 0, 0.45, (255, 255, 255), 1)
        tiles.append(tile)
    cols = a.cols
    th, tw = tiles[0].shape[:2]
    rows = (len(tiles) + cols - 1) // cols
    grid = np.zeros((rows * th, cols * tw, 3), np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        grid[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = t
    cv2.imwrite(a.out, grid)
    print(a.out, grid.shape)


def cmd_crops(a) -> None:
    """CSV: id,t_s,x,y[,size] (x, y znormalizowane – środek pojazdu)."""
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    tiles = []
    with open(a.points, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    S = a.size
    for r in rows:
        frame = read_at(cap, fps, float(r["t_s"]))
        if frame is None:
            continue
        h, w = frame.shape[:2]
        half = int(float(r.get("size") or a.box) * w / 2)
        cx, cy = int(float(r["x"]) * w), int(float(r["y"]) * h)
        pad = cv2.copyMakeBorder(frame, half, half, half, half, cv2.BORDER_CONSTANT)
        tile = cv2.resize(pad[cy:cy + 2 * half, cx:cx + 2 * half], (S, S))
        cv2.putText(tile, str(r["id"]), (2, 14), 0, 0.5, (0, 255, 255), 1)
        tiles.append(tile)
    cols = a.cols
    rows_n = (len(tiles) + cols - 1) // cols
    grid = np.zeros((rows_n * S, cols * S, 3), np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        grid[r * S:(r + 1) * S, c * S:(c + 1) * S] = t
    cv2.imwrite(a.out, grid)
    print(a.out, grid.shape)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("slit")
    s.add_argument("--video", required=True)
    s.add_argument("--t0", type=float, required=True)
    s.add_argument("--t1", type=float, required=True)
    s.add_argument("--line", action="append", required=True, help="NAZWA:x1,y1,x2,y2 (0..1)")
    s.add_argument("--rate", type=float, default=15.0, help="próbek na sekundę")
    s.add_argument("--chunk", type=float, default=20.0, help="sekund na obraz")
    s.add_argument("--xscale", type=int, default=3)
    s.add_argument("--yscale", type=float, default=1.0)
    s.add_argument("--out", required=True)
    f = sub.add_parser("frames")
    f.add_argument("--video", required=True)
    f.add_argument("--times", required=True, help="t1,t2,... [s]")
    f.add_argument("--roi", default="0,0,1,1")
    f.add_argument("--scale", type=float, default=1.0)
    f.add_argument("--cols", type=int, default=2)
    f.add_argument("--camera")
    f.add_argument("--line", action="append")
    f.add_argument("--out", required=True)
    c = sub.add_parser("crops")
    c.add_argument("--video", required=True)
    c.add_argument("--points", required=True)
    c.add_argument("--box", type=float, default=0.12, help="rozmiar wycinka (ułamek szerokości)")
    c.add_argument("--size", type=int, default=160)
    c.add_argument("--cols", type=int, default=8)
    c.add_argument("--out", required=True)
    a = ap.parse_args()
    {"slit": cmd_slit, "frames": cmd_frames, "crops": cmd_crops}[a.cmd](a)


if __name__ == "__main__":
    main()
