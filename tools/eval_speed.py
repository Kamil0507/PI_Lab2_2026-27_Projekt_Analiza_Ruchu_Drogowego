"""Błąd skali homografii i prędkości [km/h] – sprawdzenie niezależne od punktów kalibracji (OSM).

Podkomendy:
  zebra   – okres pasów zebry (w Japonii 45 cm biały + 45 cm przerwy = 0,90 m) zmierzony przez
            homografię kamery na kilku przejściach. Wzdłuż odcinka L1 (w poprzek pasów) i równoległego
            L2 (przesuniętego wzdłuż pasów) wykrywane są środki białych pasów; z przesunięcia L1→L2
            wyznaczany jest kierunek pasów na jezdni, a okres liczony prostopadle do pasów.
            Błąd skali [%] = okres zmierzony / 0,90 − 1.
  speed   – prędkość pojazdów: odniesienie = czas przejazdu znanej liczby okresów zebry
            (n × 0,90 m) przez punkt kontaktu toru; system = km/h jak w module pasów
            (Track.speed_kmh, okno 1 s), uśrednione na tym samym odcinku.

Przykład:
  .venv\\Scripts\\python tools\\eval_speed.py zebra --camera config\\cameras\\shibuya_crossing.json ^
      --video data\\videos\\shibuya_crossing_20261218b.mp4 --t 447
  .venv\\Scripts\\python tools\\eval_speed.py speed --camera config\\cameras\\shibuya_crossing.json ^
      --video data\\videos\\shibuya_crossing_20261218b.mp4 --tracks data\\out\\shibuya_crossing_20261218b.v2.tracks.jsonl
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from traffic.zones import CameraConfig, ZoneIndex

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PERIOD_M = 0.90

# Przejścia w kadrze Shibuyi (piksele 1280x720): L1 w poprzek pasów, przesunięcie L2 wzdłuż pasów.
SHIBUYA_ZEBRAS = {
    "N (wlot północny)": ((365, 227), (530, 207), (10, 6)),
    "E (wschodnie)": ((730, 250), (810, 310), (14, -4)),
    "centralne (ukośne)": ((605, 385), (830, 385), (-5, 14)),
    "S (południowe)": ((440, 565), (840, 457), (-10, 17)),
}


def profile(gray: np.ndarray, p, q, step: float = 0.25):
    n = int(math.hypot(q[0] - p[0], q[1] - p[1]) / step)
    xs = np.linspace(p[0], q[0], n).astype(np.float32)
    ys = np.linspace(p[1], q[1], n).astype(np.float32)
    # średnia z 3 równoległych próbek (±1 px w poprzek) – mniej szumu
    d = np.array([q[1] - p[1], p[0] - q[0]], np.float32)
    d /= np.linalg.norm(d)
    vals = []
    for k in (-1, 0, 1):
        vals.append(cv2.remap(gray, (xs + k * d[0])[:, None], (ys + k * d[1])[:, None], cv2.INTER_LINEAR)[:, 0])
    v = np.mean(vals, axis=0).astype(np.float32)
    return xs, ys, cv2.GaussianBlur(v[:, None], (1, 9), 0)[:, 0]


def bar_centers(xs, ys, v):
    """Środki białych pasów: odcinki powyżej progu (połowa między tłem a bielą)."""
    thr = (np.percentile(v, 15) + np.percentile(v, 85)) / 2
    on = v > thr
    out, i = [], 0
    while i < len(on):
        if on[i]:
            j = i
            while j < len(on) and on[j]:
                j += 1
            if i > 0 and j < len(on) and j - i >= 3:     # pomijamy pasy ucięte na końcach odcinka
                m = (i + j - 1) / 2
                out.append((float(np.interp(m, np.arange(len(xs)), xs)), float(np.interp(m, np.arange(len(ys)), ys))))
            i = j
        else:
            i += 1
    return out


def bar_direction_m(gray, zi, p, q) -> np.ndarray:
    """Kierunek pasów zebry na jezdni [m]: orientacja krawędzi wzdłuż odcinka p-q, przeliczona homografią."""
    gx = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    n = int(math.hypot(q[0] - p[0], q[1] - p[1]))
    xs = np.linspace(p[0], q[0], n)
    ys = np.linspace(p[1], q[1], n)
    jxx = jyy = jxy = 0.0
    for dx in range(-3, 4):
        for dy in range(-3, 4):
            X = np.clip((xs + dx).astype(int), 0, gray.shape[1] - 1)
            Y = np.clip((ys + dy).astype(int), 0, gray.shape[0] - 1)
            a, b = gx[Y, X], gy[Y, X]
            jxx += float((a * a).sum())
            jyy += float((b * b).sum())
            jxy += float((a * b).sum())
    theta = 0.5 * math.atan2(2 * jxy, jxx - jyy)      # kierunek gradientu (normalna krawędzi)
    bimg = np.array([-math.sin(theta), math.cos(theta)])   # wzdłuż pasa
    c = ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)
    g0 = np.array(zi.to_meters(c))
    g1 = np.array(zi.to_meters((c[0] + 10 * bimg[0], c[1] + 10 * bimg[1])))
    d = g1 - g0
    return d / np.linalg.norm(d)


def scaled_camera(cam: CameraConfig, k: float) -> CameraConfig:
    """Kopia kamery z punktami mapy przeskalowanymi o k wokół ich środka (korekta skali homografii)."""
    if k == 1.0 or not cam.homography:
        return cam
    cam = cam.model_copy(deep=True)
    g = cam.homography.geo_points
    la = sum(p[0] for p in g) / len(g)
    lo = sum(p[1] for p in g) / len(g)
    cam.homography.geo_points = [(la + (p[0] - la) * k, lo + (p[1] - lo) * k) for p in g]
    return cam


def cmd_zebra(a) -> None:
    cam = scaled_camera(CameraConfig.load(a.camera), a.scale_fix)
    cap = cv2.VideoCapture(a.video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, round(a.t * cap.get(cv2.CAP_PROP_FPS)))
    ok, frame = cap.read()
    if not ok:
        sys.exit("brak klatki")
    h, w = frame.shape[:2]
    zi = ZoneIndex(cam, w, h)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    dbg = frame.copy()
    rows = []
    for name, (p, q, off) in SHIBUYA_ZEBRAS.items():
        c1 = bar_centers(*profile(gray, p, q))
        p2, q2 = (p[0] + off[0], p[1] + off[1]), (q[0] + off[0], q[1] + off[1])
        c2 = bar_centers(*profile(gray, p2, q2))
        g1 = np.array([zi.to_meters(c) for c in c1])
        g2 = np.array([zi.to_meters(c) for c in c2])
        if len(g1) < 4 or len(g2) < 4:
            print(f"{name}: za mało pasów ({len(g1)}, {len(g2)})")
            continue
        # kierunek odcinka na jezdni; kierunek pasów z orientacji krawędzi w obrazie (tensor struktury)
        u = g1[-1] - g1[0]
        u /= np.linalg.norm(u)
        b = bar_direction_m(gray, zi, p, q)
        sin_ub = abs(u[0] * b[1] - u[1] * b[0])
        proj = (g1 - g1[0]) @ u
        sp = np.diff(proj)
        period = float(np.median(sp) * sin_ub)
        # okres z dopasowania prostej do wszystkich pasów (odporne na pojedynczy brakujący pas)
        k = np.round(proj / np.median(sp))
        slope = float(np.polyfit(k, proj, 1)[0]) * sin_ub
        dist_cam = float(np.linalg.norm(np.mean(g1, axis=0)))
        rows.append((name, len(c1), period, slope, math.degrees(math.asin(min(1, sin_ub))), dist_cam))
        for c in c1:
            cv2.circle(dbg, (int(c[0]), int(c[1])), 2, (0, 0, 255), -1)
        for c in c2:
            cv2.circle(dbg, (int(c[0]), int(c[1])), 2, (255, 0, 0), -1)
        cv2.line(dbg, p, q, (0, 255, 255), 1)
        cv2.line(dbg, p2, q2, (255, 255, 0), 1)
    print(f"Okres pasów zebry (norma {PERIOD_M:.2f} m), klatka t={a.t} s:")
    errs = []
    for name, n, per, slope, ang, dist in rows:
        err = slope / PERIOD_M - 1
        errs.append(err)
        print(f"  {name:<20} pasów {n:>2}  okres {slope:.3f} m (mediana odstępów {per:.3f})"
              f"  błąd skali {err * 100:+.1f}%  kąt odcinek/pasy {ang:.0f}°  ~{dist:.0f} m od środka kalibracji")
    if errs:
        e = np.array(errs)
        print(f"  ŚREDNIO błąd skali {e.mean() * 100:+.1f}%  (|błąd| średnio {np.abs(e).mean() * 100:.1f}%,"
              f" maks {np.abs(e).max() * 100:.1f}%)")
    if a.debug:
        cv2.imwrite(a.debug, dbg)


def cmd_speed(a) -> None:
    """Odniesienie: przejazd pojazdu przez zebrę centralną lub S – n okresów 0,9 m."""
    from eval_measurement import load_frames

    from traffic.history import Track

    cam = CameraConfig.load(a.camera)
    frames = load_frames(a.tracks)
    w, h = frames[0].width, frames[0].height
    zi = ZoneIndex(cam, w, h)
    cap = cv2.VideoCapture(a.video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, round(a.t_ref * cap.get(cv2.CAP_PROP_FPS)))
    _, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    tracks: dict[int, list] = {}
    for fr in frames:
        if a.t0 <= fr.ts <= a.t1:
            for o in fr.objects:
                tracks.setdefault(o.track_id, []).append((fr.ts, *o.anchor))
    results = []
    for name, (p, q, off) in SHIBUYA_ZEBRAS.items():
        if name not in a.zebras.split(","):
            continue
        cen = bar_centers(*profile(gray, p, q))
        if len(cen) < 5:
            continue
        g = np.array([zi.to_meters(c) for c in cen])
        u = g[-1] - g[0]
        u /= np.linalg.norm(u)
        proj_bars = (g - g[0]) @ u
        n_per = np.round(proj_bars / PERIOD_M)
        # odcinek pomiarowy: od 2. do przedostatniego pasa (w obrazie)
        a_px, b_px = np.array(cen[1]), np.array(cen[-2])
        n_periods = int(n_per[-2] - n_per[1])
        seg_dir = (b_px - a_px) / np.linalg.norm(b_px - a_px)
        seg_len = float(np.linalg.norm(b_px - a_px))
        for tid, pts in tracks.items():
            if len(pts) < 8:
                continue
            # rzut punktów toru na odcinek w obrazie; tor musi jechać wzdłuż odcinka blisko niego
            arr = np.array(pts)
            rel = arr[:, 1:3] - a_px
            s = rel @ seg_dir
            dperp = np.abs(rel @ np.array([-seg_dir[1], seg_dir[0]]))
            ok = dperp < a.max_off
            if ok.sum() < 6:
                continue
            ss, tt = s[ok], arr[ok, 0]
            if not (ss.min() < 0 < seg_len < ss.max()):
                continue
            mono = np.all(np.diff(ss) > -3) or np.all(np.diff(ss) < 3)
            if not mono:
                continue
            ta, tb = np.interp(0, ss, tt) if ss[-1] > ss[0] else np.interp(0, ss[::-1], tt[::-1]), \
                np.interp(seg_len, ss, tt) if ss[-1] > ss[0] else np.interp(seg_len, ss[::-1], tt[::-1])
            dt = abs(tb - ta)
            if dt < 0.3:
                continue
            # odniesienie: n okresów zebry wzdłuż pasów-prostopadłych (tor nie musi być prostopadły –
            # używamy odległości wzdłuż odcinka, który jest w poprzek pasów; tor jest blisko odcinka)
            ref_kmh = n_periods * PERIOD_M / dt * 3.6
            # system: Track.speed_kmh (okno 1 s) w każdej klatce między ta i tb, średnia
            tr = Track(tid, "car")
            sys_v = []
            for ts, x, y in pts:
                tr.points.append((ts, x, y))
                if min(ta, tb) <= ts <= max(ta, tb) and len(tr.points) > 1 and tr.span >= 0.5:
                    v = tr.speed_kmh(zi, 1.0)
                    if v is not None:
                        sys_v.append(v)
            # system „idealny”: ta sama homografia, odległość między punktami wejścia i wyjścia
            hom_kmh = zi.distance_m(tuple(a_px), tuple(b_px)) / dt * 3.6
            if sys_v:
                results.append((name, tid, round(min(ta, tb), 1), dt, ref_kmh, float(np.mean(sys_v)), hom_kmh))
    if not results:
        print("brak torów przejeżdżających wzdłuż odcinków pomiarowych")
        return
    print(f"{'przejście':<20} {'tor':>5} {'t[s]':>6} {'dt':>5} {'odn.km/h':>8} {'sys.km/h':>8} {'błąd':>7} {'homogr.':>7}")
    errs, errs_h, abs_kmh = [], [], []
    for name, tid, t, dt, ref, sysv, hom in sorted(results, key=lambda r: r[2]):
        e = sysv / ref - 1
        errs.append(e)
        errs_h.append(hom / ref - 1)
        abs_kmh.append(sysv - ref)
        print(f"{name:<20} {tid:>5} {t:>6} {dt:>5.2f} {ref:>8.1f} {sysv:>8.1f} {e * 100:>+6.1f}% {hom:>7.1f}")
    e, eh, ak = np.array(errs), np.array(errs_h), np.array(abs_kmh)
    print(f"n={len(e)}  błąd km/h systemu: średni {e.mean() * 100:+.1f}%, |średni| {np.abs(e).mean() * 100:.1f}%,"
          f" mediana |błędu| {np.median(np.abs(e)) * 100:.1f}%, MAE {np.abs(ak).mean():.1f} km/h")
    print(f"       sama skala homografii na tych odcinkach: {eh.mean() * 100:+.1f}%")


def cmd_noise(a) -> None:
    """Szum prędkości chwilowej: km/h z okna 1 s (jak moduł pasów) vs cięciwa 3 s tego samego toru
    (pojazdy na pasach, jadące > 5 km/h, bez gwałtownej zmiany kierunku)."""
    from eval_measurement import load_frames

    from traffic.pipeline import Pipeline

    cam = CameraConfig.load(a.camera)
    frames = load_frames(a.tracks)
    w, h = frames[0].width, frames[0].height
    zi = ZoneIndex(cam, w, h)
    pipe = Pipeline(cam, [])
    tracks: dict[int, list] = {}
    for fr in frames:
        fr = pipe.filter_ignored(fr)
        for o in fr.objects:
            tracks.setdefault(o.track_id, []).append((fr.ts, *o.anchor))
    lanes = cam.zones_of("lane")
    rel, absd, per_lane = [], [], {}
    for pts in tracks.values():
        if len(pts) < 20:
            continue
        ts = np.array([p[0] for p in pts])
        for i in range(len(pts)):
            t = ts[i]
            j0 = np.searchsorted(ts, t - 1.0)
            if t - ts[j0] < 0.95 or j0 == i:
                continue
            k0, k1 = np.searchsorted(ts, t - 1.5), np.searchsorted(ts, t + 1.5) - 1
            if k1 <= k0 or ts[k1] - ts[k0] < 2.8:
                continue
            lane = next((z.id for z in lanes if zi.contains(z.id, pts[i][1:3])), None)
            if lane is None:
                continue
            v1 = zi.distance_m(pts[j0][1:3], pts[i][1:3]) / (t - ts[j0]) * 3.6
            v3 = zi.distance_m(pts[k0][1:3], pts[k1][1:3]) / (ts[k1] - ts[k0]) * 3.6
            if v3 < 5:
                continue
            rel.append(v1 / v3 - 1)
            absd.append(v1 - v3)
            per_lane.setdefault(lane, []).append(v3)
    rel, absd = np.array(rel), np.array(absd)
    print(f"próbek {len(rel)}: km/h z okna 1 s względem cięciwy 3 s – mediana |różnicy| {np.median(np.abs(rel)) * 100:.1f}%"
          f" ({np.median(np.abs(absd)):.1f} km/h), 90. centyl {np.percentile(np.abs(rel), 90) * 100:.1f}%,"
          f" średnia {rel.mean() * 100:+.1f}%")
    for lane, v in sorted(per_lane.items()):
        print(f"  {lane:<8} mediana prędkości (cięciwa 3 s) {np.median(v):.1f} km/h, n={len(v)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    z = sub.add_parser("zebra")
    z.add_argument("--camera", required=True)
    z.add_argument("--video", required=True)
    z.add_argument("--t", type=float, default=447.0, help="klatka z pustymi przejściami [s]")
    z.add_argument("--debug", help="zapisz obraz z wykrytymi pasami")
    z.add_argument("--scale-fix", type=float, default=1.0,
                   help="symulacja korekty: punkty mapy przeskalowane o k wokół środka (np. 1/(1+błąd))")
    s = sub.add_parser("speed")
    s.add_argument("--camera", required=True)
    s.add_argument("--video", required=True)
    s.add_argument("--tracks", required=True)
    s.add_argument("--t-ref", type=float, default=447.0, help="klatka z pustymi przejściami [s]")
    s.add_argument("--t0", type=float, default=0.0)
    s.add_argument("--t1", type=float, default=1e9)
    s.add_argument("--zebras", default="centralne (ukośne),S (południowe)")
    s.add_argument("--max-off", type=float, default=25.0, help="maks. odległość toru od odcinka [px]")
    nz = sub.add_parser("noise")
    nz.add_argument("--camera", required=True)
    nz.add_argument("--tracks", required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    {"zebra": cmd_zebra, "speed": cmd_speed, "noise": cmd_noise}[a.cmd](a)


if __name__ == "__main__":
    main()
