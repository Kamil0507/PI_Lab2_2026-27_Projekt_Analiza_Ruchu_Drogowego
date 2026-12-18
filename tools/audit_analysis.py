"""Audyt jakości analizy na zapisanych trackach (bez ponownego uruchamiania YOLO).

Mierzy to, czego nie widać w GUI:
  * śledzenie: ile torów to krótkie śmieci, ile pojazdów "rozpada się" na kilka ID
    (fragmentacja → zawyżone liczniki), ile torów to obiekty stojące cały czas
    (zaparkowane auta, fałszywe detekcje), jak często miga klasa,
  * predykcję: błąd położenia przewidzianego za 0.5 / 1.0 / 1.5 s względem
    faktycznego, w porównaniu z naiwną prognozą "pojazd zostaje w miejscu",
  * zliczanie: liczba ID vs szacunek po sklejeniu fragmentów,
  * moduły: zdarzenia, pasy, rozkład poziomów natężenia GIS.

  python tools/audit_analysis.py --camera config/cameras/shibuya_crossing.json \
      --tracks data/out/shibuya_crossing_20261218b.tracks.jsonl
"""
from __future__ import annotations

import argparse
import bisect
import collections
import math
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from traffic.contracts import FrameResult  # noqa: E402
from traffic.pipeline import Pipeline  # noqa: E402
from traffic.zones import CameraConfig  # noqa: E402



# konsola Windows (cp1250) nie zna znaków typu ≥
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

def load(path: str) -> list[FrameResult]:
    return [FrameResult.model_validate_json(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def pct(a: float, b: float) -> str:
    return f"{100 * a / b:.0f}%" if b else "–"


def track_stats(frames: list[FrameResult]) -> dict:
    W, H = frames[0].width, frames[0].height
    T0, T1 = frames[0].ts, frames[-1].ts
    tr: dict[int, list] = collections.defaultdict(list)   # id -> [(ts, x, y, cls, w)]
    for f in frames:
        for o in f.objects:
            x, y = o.anchor
            tr[o.track_id].append((f.ts, x, y, o.cls, o.bbox[2] - o.bbox[0]))

    short = [t for t, p in tr.items() if p[-1][0] - p[0][0] < 0.5]
    durs = [p[-1][0] - p[0][0] for p in tr.values()]

    # obiekty stojące: rozrzut < 25 px przez co najmniej 30 s (zaparkowane / znaki / fałszywe)
    static = []
    for t, p in tr.items():
        if p[-1][0] - p[0][0] >= 30:
            xs, ys = [q[1] for q in p], [q[2] for q in p]
            if max(xs) - min(xs) < 25 and max(ys) - min(ys) < 25:
                static.append(t)

    # miganie klasy: mniejszościowa klasa >= 20% obserwacji
    flicker = [t for t, p in tr.items() if len(p) >= 5 and
               collections.Counter(q[3] for q in p).most_common(1)[0][1] / len(p) <= 0.8]

    # fragmentacja: tor kończy się w środku kadru, a w ciągu 1.5 s blisko niego zaczyna się nowy
    margin = 0.06
    def interior(x, y):
        return margin * W < x < (1 - margin) * W and margin * H < y < (1 - margin) * H
    starts = sorted((p[0][0], t) for t, p in tr.items())
    start_ts = [s[0] for s in starts]
    links = 0
    used = set()
    for t, p in tr.items():
        te, xe, ye, _, we = p[-1]
        if te > T1 - 1 or not interior(xe, ye):
            continue
        # prędkość końcowa – nowy tor powinien pojawić się tam, gdzie pojazd dojechał
        vx = vy = 0.0
        for q in reversed(p):
            if te - q[0] >= 0.5:
                dt = te - q[0]
                vx, vy = (xe - q[1]) / dt, (ye - q[2]) / dt
                break
        i = bisect.bisect_right(start_ts, te)
        while i < len(starts) and starts[i][0] <= te + 1.5:
            ts2, t2 = starts[i]
            i += 1
            if t2 in used or t2 == t:
                continue
            x2, y2 = tr[t2][0][1], tr[t2][0][2]
            gap = ts2 - te
            px, py = xe + vx * gap, ye + vy * gap
            if math.hypot(x2 - px, y2 - py) < max(40.0, 0.8 * we):
                links += 1
                used.add(t2)
                break
    births_interior = sum(1 for p in tr.values() if p[0][0] > T0 + 1 and interior(p[0][1], p[0][2]))
    return {
        "W": W, "H": H, "dur": T1 - T0, "fps": len(frames) / max(T1 - T0, 1e-9),
        "ids": len(tr), "short": len(short), "static": static, "flicker": len(flicker),
        "median_dur": st.median(durs) if durs else 0, "links": links, "births_interior": births_interior,
        "tracks": tr,
    }


def prediction_error(frames: list[FrameResult], cam: CameraConfig, horizons=(0.5, 1.0, 1.5)) -> dict:
    """Odtwarza tracki przez moduł predykcji i porównuje prognozy z rzeczywistością."""
    pipe = Pipeline(cam)
    pipe.process(frames[0])          # moduły powstają przy pierwszej klatce (znają wtedy rozdzielczość)
    mod = pipe.modules["prediction"]
    pos: dict[int, list] = collections.defaultdict(list)
    for f in frames:
        for o in f.objects:
            pos[o.track_id].append((f.ts, *o.anchor))
    preds = []   # (track, ts0, [(h, px, py)], (x0, y0))
    for f in frames:
        pipe.process(f)
        for t in mod.snapshot()["tracks"]:
            if t["predicted"]:
                hs = [mod.horizon_s / 3, 2 * mod.horizon_s / 3, mod.horizon_s]
                preds.append((t["track_id"], f.ts, list(zip(hs, t["predicted"])), t["trajectory"][-1]))
    err = {h: [] for h in horizons}
    base = {h: [] for h in horizons}
    for tid, ts0, pp, (x0, y0) in preds[::3]:
        p = pos[tid]
        times = [q[0] for q in p]
        for h, (px, py) in pp:
            hk = min(horizons, key=lambda z: abs(z - h))
            i = bisect.bisect_left(times, ts0 + h)
            if i >= len(p) or abs(p[i][0] - (ts0 + h)) > 0.2:
                continue
            ax, ay = p[i][1], p[i][2]
            err[hk].append(math.hypot(px - ax, py - ay))
            base[hk].append(math.hypot(x0 - ax, y0 - ay))
    return {h: (st.median(err[h]) if err[h] else None, st.median(base[h]) if base[h] else None, len(err[h]))
            for h in horizons}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", required=True)
    ap.add_argument("--tracks", required=True)
    a = ap.parse_args()
    cam = CameraConfig.load(a.camera)
    frames = load(a.tracks)
    if not frames:
        print("brak klatek"); return
    s = track_stats(frames)
    ids = s["ids"]
    print(f"== {cam.camera_id}  ({Path(a.tracks).name}: {s['dur']:.0f} s, {s['fps']:.1f} kl/s analizy, {s['W']}x{s['H']})")
    if not ids:
        print("   brak wykrytych pojazdów"); return
    est = ids - s["links"] - s["short"] - len(s["static"])
    print(f"   śledzenie: {ids} ID; krótkie <0.5 s: {s['short']} ({pct(s['short'], ids)}); "
          f"stojące ≥30 s: {len(s['static'])}; miganie klasy: {s['flicker']} ({pct(s['flicker'], ids)}); "
          f"mediana długości toru {s['median_dur']:.1f} s")
    print(f"   fragmentacja: {s['links']} torów to kontynuacje zgubionych ({pct(s['links'], ids)}); "
          f"nowe tory w środku kadru: {s['births_interior']} ({pct(s['births_interior'], ids)})")
    print(f"   zliczanie: ID trackera = {ids}, szacunek realnych pojazdów ≈ {max(est, 0)} "
          f"(zawyżenie ~{pct(ids - max(est, 0), max(est, 1))})")

    pe = prediction_error(frames, cam)
    print("   predykcja (mediana błędu px | prognoza 'stoi w miejscu' | próbek): " +
          ", ".join(f"{h:.1f}s: {e:.0f} | {b:.0f} | {n}" if e is not None else f"{h:.1f}s: –" for h, (e, b, n) in pe.items()))

    pipe = Pipeline(cam)
    levels = collections.Counter()
    for f in frames:
        pipe.process(f)
        if f.frame_idx % 10 == 0 and f.ts > 60:
            levels[pipe.modules["gis"].snapshot()["current_level"]] += 1
    an = pipe.modules["anomalies"]
    ev = list(an.events) + list(an._open.values())
    g = pipe.modules["gis"].snapshot()
    per_min = [b["vehicles"] for b in g["series"]]
    print(f"   GIS: pojazdy (licznik) {g['total_vehicles']}, sklejone fragmenty {pipe.modules['gis'].counter.relinked}; pojazdy/min {min(per_min)}–{max(per_min)} (mediana {st.median(per_min):.0f}); "
          f"poziomy po 1. min: {dict(levels)}; klasy {g['total_by_class']}")
    print(f"   zdarzenia: {dict(collections.Counter((e.type, e.zone_id) for e in ev)) or 'brak'}")
    lanes = pipe.modules["lanes"]
    print("   pasy (pojazdów łącznie): " + ", ".join(f"{z}: {len(v)}" for z, v in lanes._passed.items()))


if __name__ == "__main__":
    main()
