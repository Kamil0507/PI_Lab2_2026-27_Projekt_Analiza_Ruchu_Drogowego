"""Błąd pomiarów systemu względem danych odniesienia (ground truth) oznaczonych wzrokowo.

Dane odniesienia (data/ground_truth/, lokalnie – nie trafiają do repozytorium):
  <frag>.csv          t_s,lane          – chwila przejazdu pojazdu przez linię odniesienia i pas
                                           (ten sam format co tools/manual_count.py)
  <frag>.classes.csv  id,t_s,lane,kind,cls,alt_cls – klasa każdego pojazdu odniesienia
  <frag>.lines.json   {"t0":..,"t1":..,"lines":[{"name":..,"seg":[x1,y1,x2,y2],"pos":"PAS","neg":"PAS"}]}
                      linie odniesienia (znormalizowane) i pas przypisany kierunkowi przejazdu
                      (pos = iloczyn wektorowy > 0, neg = < 0; null = ruch w tę stronę nie jest liczony)

Co liczy (dla każdego pliku torów):
  * liczba pojazdów: odniesienie vs system – (a) przejazdy przez linie odniesienia (pojazdy
    potwierdzone przez traffic/counting.py, tor sklejony), (b) licznik modułu pasów jak w GUI
    (pojazd liczony na pasie, gdy jego punkt kontaktu był w wielokącie pasa; chwila = mediana obecności),
  * błąd sumy [%], błąd na pasach [%], MAE na minutę, wykrywalność (recall), fałszywe pojazdy,
  * trafność klas na sparowanych pojazdach (klasa = głosowanie jak w module GIS),
  * przyczyny pominięć: brak detekcji / tor krótszy niż próg potwierdzenia / sklejenie / przerwany tor,
  * macierz relacji (jeśli istnieje <frag>.od.csv: origin_lane,origin_t,dest_lane,note) – moduł
    traffic/modules/od.py na tych samych torach: trafność relacji, odsetek przejazdów bez relacji.
Warianty (symulacja poprawek bez edycji traffic/): --min-seen, --relink-s, --relink-px,
  --dir-check (sklejanie torów tylko przy zgodnym kierunku), --lane-min-travel N (pojazd na pasie
  dopiero po N px ruchu zgodnie z kierunkiem pasa), --lane-preconfirm (obecność na pasie liczona
  także sprzed potwierdzenia toru); --sweep drukuje tabelę zbiorczą wariantów.

Uruchomienie:
  .venv\\Scripts\\python tools\\eval_measurement.py --camera config\\cameras\\lihue_kaumualii.json ^
      --truth data\\ground_truth\\lihue_kaumualii_108-288 ^
      --tracks coco=data\\out\\eval\\lihue_yolo26n_s2.tracks.jsonl ^
      --tracks traffic=data\\out\\eval\\lihue_yolo26n_traffic_s2.tracks.jsonl
  .venv\\Scripts\\python tools\\eval_measurement.py --camera config\\cameras\\shibuya_crossing.json --tol 2 ^
      --truth data\\ground_truth\\shibuya_crossing_20261218b_421-536 ^
      --tracks coco=data\\out\\shibuya_crossing_20261218b.v2.tracks.jsonl ^
      --tracks traffic=data\\out\\eval\\shibuya_b_yolo26n_traffic_s2.tracks.jsonl [--sweep]
  Tory: .venv\\Scripts\\python tools\\run_video.py --camera <json> --source <wideo> --model <pt> --stride 2 --tracks-out <plik>
  (--truth to prefiks: dopisywane są .csv, .classes.csv, .lines.json, .od.csv; --json zapisuje wyniki)
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import itertools

from traffic.contracts import FrameResult
from traffic.counting import VehicleCounter
from traffic.modules.gis import GisModule
from traffic.pipeline import Pipeline
from traffic.zones import CameraConfig

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def load_frames(path: str) -> list[FrameResult]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    out.append(FrameResult.model_validate_json(line))
                except ValueError:
                    pass
    return out


class DirCheckCounter(VehicleCounter):
    """Wariant (propozycja poprawki traffic/counting.py): nowy tor nie jest sklejany ze zgubionym
    pojazdem, jeśli jedzie w inną stronę (kąt prędkości > 90°) – na Kauai licznik sklejał auta
    mijające się na przeciwnych jezdniach."""

    def _find_lost(self, st, ts, active):
        best = super()._find_lost(st, ts, active)
        if best is None:
            return None
        vx, vy = self._velocity(st)
        if math.hypot(vx, vy) < 20:          # nowy tor prawie stoi – brak informacji o kierunku
            return best
        for tid, o in self._tracks.items():
            if o.vehicle == best and tid not in active and o.last_ts < st.first_ts:
                ox, oy = self._velocity(o)
                if math.hypot(ox, oy) >= 20 and (vx * ox + vy * oy) < 0:
                    return None
        return best


@dataclass
class Vehicle:
    vid: int
    pts: list = field(default_factory=list)          # (ts, x, y, track_id)
    votes: collections.Counter = field(default_factory=collections.Counter)
    lanes: dict = field(default_factory=lambda: collections.defaultdict(list))   # pas -> [ts]

    @property
    def cls(self) -> str:
        return self.votes.most_common(1)[0][0] if self.votes else "?"


def build_vehicles(cam: CameraConfig, frames: list[FrameResult], counter_kw: dict,
                   t_lo: float, t_hi: float):
    """Pojazdy systemu (jak w modułach GIS/pasy) + surowe tory (do analizy pominięć)."""
    pipe = Pipeline(cam, [])
    counter = None
    vehicles: dict[int, Vehicle] = {}
    raw: dict[int, list] = collections.defaultdict(list)   # track_id -> [(ts, x, y)]
    lane_zones = cam.zones_of("lane")
    track_vehicle: dict[int, int] = {}
    for fr in frames:
        # licznik widzi całe nagranie (ciągłość), zapisujemy tylko okno z zapasem
        fr = pipe.filter_ignored(fr)
        if counter is None:
            kw = dict(counter_kw)
            kw.pop("lane_preconfirm", None)
            cls_ = DirCheckCounter if kw.pop("dir_check", False) else VehicleCounter
            counter = cls_(fr.width, fr.height, **kw)
        ids = counter.update(fr)
        if fr.ts < t_lo or fr.ts > t_hi:
            continue
        for o in fr.objects:
            x, y = o.anchor
            raw[o.track_id].append((fr.ts, x, y))
            v = ids.get(o.track_id)
            if v is None:
                continue
            track_vehicle[o.track_id] = v
            veh = vehicles.setdefault(v, Vehicle(v))
            veh.votes[o.cls] += GisModule.vote_weight(o)
            # moduł pasów liczy pojazd na pasie dopiero od potwierdzenia toru – tak samo tutaj
            for z in lane_zones:
                if pipe.zones.contains(z.id, (x, y)):
                    veh.lanes[z.id].append((fr.ts, x, y))
    # trajektoria pojazdu do przejazdów przez linie: wszystkie punkty jego torów (także sprzed potwierdzenia)
    for tid, v in track_vehicle.items():
        vehicles[v].pts.extend((ts, x, y, tid) for ts, x, y in raw[tid])
    if counter_kw.get("lane_preconfirm"):
        # wariant (propozycja dla traffic/modules/lanes.py:80): pas zaliczany także za obecność
        # toru przed potwierdzeniem (pojazd szybko przecinający mały wielokąt / wyłaniający się zza drzewa)
        for v in vehicles.values():
            have = {(ln, ts) for ln, pl in v.lanes.items() for ts, *_ in pl}
            for ts, x, y, _ in v.pts:
                for z in lane_zones:
                    if (z.id, ts) not in have and pipe.zones.contains(z.id, (x, y)):
                        v.lanes[z.id].append((ts, x, y))
            for pl in v.lanes.values():
                pl.sort()
    return vehicles, raw, pipe


def seg_dist(p, a, b) -> float:
    ab = b - a
    t = max(0.0, min(1.0, float((p - a) @ ab / (ab @ ab))))
    return float(np.linalg.norm(p - (a + t * ab)))


def seg_cross(p, q, a, b):
    """Przecięcie odcinka toru p->q z linią a->b: (ułamek na p->q, znak kierunku) albo None."""
    r = (q[0] - p[0], q[1] - p[1])
    s = (b[0] - a[0], b[1] - a[1])
    den = r[0] * s[1] - r[1] * s[0]
    if abs(den) < 1e-9:
        return None
    t = ((a[0] - p[0]) * s[1] - (a[1] - p[1]) * s[0]) / den
    u = ((a[0] - p[0]) * r[1] - (a[1] - p[1]) * r[0]) / den
    if 0 <= t <= 1 and -0.05 <= u <= 1.05:
        return t, (1 if (s[0] * r[1] - s[1] * r[0]) > 0 else -1)
    return None


def crossings(pts: list, lines: list, W: int, H: int, max_gap: float = 3.0) -> list[tuple[float, str, str]]:
    """Przejazdy toru (lista (ts,x,y,...)) przez linie odniesienia -> [(ts, pas, linia)].
    Po przejeździe linii w jedną stronę kolejne przecięcia tej linii (drgania punktu) są pomijane."""
    out = []
    for ln in lines:
        a = (ln["seg"][0] * W, ln["seg"][1] * H)
        b = (ln["seg"][2] * W, ln["seg"][3] * H)
        last = None
        for p, q in itertools.pairwise(pts):
            if q[0] - p[0] > max_gap:
                continue
            c = seg_cross(p[1:3], q[1:3], a, b)
            if not c:
                continue
            frac, sgn = c
            lane = ln["pos"] if sgn > 0 else ln["neg"]
            ts = p[0] + frac * (q[0] - p[0])
            if last is not None and last[0] == sgn:
                continue
            if last is not None and last[0] != sgn:
                # powrót przez linię (drgania bboxa) – kasuje poprzedni przejazd
                out = [o for o in out if not (o[2] == ln["name"] and abs(o[0] - last[1]) < 1e-9)]
                last = None
                continue
            last = (sgn, ts)
            if lane:
                out.append((ts, lane, ln["name"]))
    return out


def match(truth: list[float], sys_: list[float], tol: float) -> list[tuple[int, int]]:
    pairs = sorted(((abs(a - b), i, j) for i, a in enumerate(truth) for j, b in enumerate(sys_) if abs(a - b) <= tol))
    ui, uj, out = set(), set(), []
    for _, i, j in pairs:
        if i not in ui and j not in uj:
            ui.add(i)
            uj.add(j)
            out.append((i, j))
    return out


def pct(a: float, b: float) -> str:
    return f"{a / b * 100:+.1f}%" if b else "–"


def mae_per_min(truth: list[float], sys_: list[float], t0: float, t1: float) -> float:
    nb = max(1, round((t1 - t0) / 60))
    tb, sb = [0] * nb, [0] * nb
    for t in truth:
        tb[min(nb - 1, int((t - t0) // 60))] += 1
    for t in sys_:
        sb[min(nb - 1, int((t - t0) // 60))] += 1
    return sum(abs(a - b) for a, b in zip(tb, sb)) / nb


def lane_ok(cam: CameraConfig, lane: str, pts: list, min_travel: float) -> bool:
    """Wariant licznika pasów (propozycja): pojazd liczy się na pasie, gdy przejechał w nim
    co najmniej `min_travel` px zgodnie z kierunkiem pasa (odrzuca pojazdy stojące na skraju pasa,
    skręcające przez róg wielokąta i nachodzące na sąsiedni pas)."""
    if min_travel <= 0:
        return True
    z = next(z for z in cam.zones if z.id == lane)
    if not z.direction or len(pts) < 2:
        return min_travel <= 0
    dx, dy = pts[-1][1] - pts[0][1], pts[-1][2] - pts[0][2]
    n = math.hypot(*z.direction)
    return (dx * z.direction[0] + dy * z.direction[1]) / n >= min_travel


def evaluate(cam: CameraConfig, frames, truth_rows, cls_rows, spec, counter_kw, tol, verbose=True,
             lane_min_travel: float = 0.0) -> dict:
    t0, t1 = spec["t0"], spec["t1"]
    W, H = frames[0].width, frames[0].height
    vehicles, raw, _pipe = build_vehicles(cam, frames, counter_kw, t0 - 30, t1 + 30)
    lanes = sorted({r["lane"] for r in truth_rows} | {ln["pos"] for ln in spec["lines"] if ln["pos"]}
                   | {ln["neg"] for ln in spec["lines"] if ln["neg"]})
    # przejazdy systemu
    sys_cross = []   # (ts, lane, vid)
    for v in vehicles.values():
        seen_lane = set()
        by_track = collections.defaultdict(list)
        for p_ in v.pts:
            by_track[p_[3]].append(p_)
        cr_v = []
        for pts in by_track.values():
            cr_v += crossings(sorted(pts), spec["lines"], W, H)
        # pojazd (po sklejeniu torów) przejeżdża daną linię w danym kierunku raz
        for ts, lane, name in sorted(cr_v):
            if (lane, name) in seen_lane:
                continue
            seen_lane.add((lane, name))
            if t0 - tol <= ts < t1 + tol:
                sys_cross.append((ts, lane, v.vid))
    res = {"lanes": {}, "total": {}}
    tot_t = tot_s = tot_m = 0
    all_pairs = []
    truth_by_lane = collections.defaultdict(list)
    for i, r in enumerate(truth_rows):
        truth_by_lane[r["lane"]].append((float(r["t_s"]), i))
    lane_module = {}
    for lane in lanes:
        tr = sorted(truth_by_lane[lane])
        tt = [t for t, _ in tr]
        sc = sorted((ts, vid) for ts, ln, vid in sys_cross if ln == lane)
        # przejazdy przy krawędziach okna: liczymy tylko te w [t0, t1), dopasowanie z tolerancją
        pairs = match(tt, [s for s, _ in sc], tol)
        matched_s = {j for _, j in pairs}
        fp = [sc[j] for j in range(len(sc)) if j not in matched_s and t0 <= sc[j][0] < t1]
        n_sys = sum(1 for s, _ in sc if t0 <= s < t1)
        for i, j in pairs:
            all_pairs.append((tr[i][1], sc[j][1], tt[i], sc[j][0]))
        # moduł pasów: pojazd na pasie, chwila = mediana obecności
        lm = []
        for v in vehicles.values():
            pl = v.lanes.get(lane)
            if pl and lane_ok(cam, lane, pl, lane_min_travel):
                med = pl[len(pl) // 2][0]
                if t0 <= med < t1:
                    lm.append(med)
        lane_module[lane] = lm
        res["lanes"][lane] = {
            "truth": len(tt), "sys_cross": n_sys, "matched": len(pairs), "fp": len(fp), "lane_module": len(lm),
            "err_cross_pct": (n_sys - len(tt)) / len(tt) * 100 if tt else None,
            "err_lane_module_pct": (len(lm) - len(tt)) / len(tt) * 100 if tt else None,
            "recall_pct": len(pairs) / len(tt) * 100 if tt else None,
            "mae_min_cross": mae_per_min(tt, [s for s, _ in sc if t0 <= s < t1], t0, t1),
            "mae_min_lane_module": mae_per_min(tt, lm, t0, t1),
            "fp_times": [round(s, 1) for s, _ in fp],
            "missed_times": [round(tt[i], 1) for i in range(len(tt)) if i not in {a for a, _ in pairs}],
        }
        tot_t += len(tt)
        tot_s += n_sys
        tot_m += len(pairs)
    all_truth = sorted(float(r["t_s"]) for r in truth_rows)
    all_sys = sorted(ts for ts, _, _ in sys_cross if t0 <= ts < t1)
    lm_union = set()
    for v in vehicles.values():
        ts_all = [p[0] for ln, pl in v.lanes.items() if ln in lanes and lane_ok(cam, ln, pl, lane_min_travel) for p in pl]
        if ts_all:
            med = sorted(ts_all)[len(ts_all) // 2]
            if t0 <= med < t1:
                lm_union.add(v.vid)
    res["total"] = {
        "truth": tot_t, "sys_cross": tot_s, "matched": tot_m,
        "err_cross_pct": (tot_s - tot_t) / tot_t * 100,
        "recall_pct": tot_m / tot_t * 100,
        "fp": sum(x["fp"] for x in res["lanes"].values()),
        "lane_module_sum": sum(len(v) for v in lane_module.values()),
        "err_lane_module_sum_pct": (sum(len(v) for v in lane_module.values()) - tot_t) / tot_t * 100,
        "vehicles_on_any_lane": len(lm_union),
        "err_vehicles_any_lane_pct": (len(lm_union) - tot_t) / tot_t * 100,
        "mae_min_cross": mae_per_min(all_truth, all_sys, t0, t1),
        "abs_lane_err_pct": sum(abs(x["sys_cross"] - x["truth"]) for x in res["lanes"].values()) / tot_t * 100,
        "abs_lane_module_err_pct": sum(abs(x["lane_module"] - x["truth"]) for x in res["lanes"].values()) / tot_t * 100,
    }
    # klasy
    if cls_rows:
        by_i = {i: r for i, r in enumerate(cls_rows)}
        ok = n = 0
        conf = collections.Counter()
        for gi, vid, _, _ in all_pairs:
            r = by_i.get(gi)
            if r is None:
                continue
            sc = vehicles[vid].cls
            n += 1
            conf[(r["kind"], sc)] += 1
            if sc == r["cls"] or (r.get("alt_cls") and sc == r["alt_cls"]):
                ok += 1
        res["classes"] = {"n": n, "acc_pct": ok / n * 100 if n else None,
                          "confusion": {f"{k[0]}->{k[1]}": c for k, c in sorted(conf.items())}}
    tid_vehicle = {p[3]: v.vid for v in vehicles.values() for p in v.pts}
    # przyczyny pominięć (tylko linie danego pasa)
    missed_causes = collections.Counter()
    matched_gi = {gi for gi, *_ in all_pairs}
    for i, r in enumerate(truth_rows):
        if i in matched_gi:
            continue
        t = float(r["t_s"])
        lns = [ln for ln in spec["lines"] if r["lane"] in (ln["pos"], ln["neg"])]
        cause = "brak detekcji przy linii"
        for ln in lns:
            a_ = np.array([ln["seg"][0] * W, ln["seg"][1] * H])
            b_ = np.array([ln["seg"][2] * W, ln["seg"][3] * H])
            for tid, pts in raw.items():
                near = [p for p in pts if abs(p[0] - t) <= tol]
                if not near:
                    continue
                dmin = min(seg_dist(np.array(p[1:3]), a_, b_) for p in near)
                if dmin > 60:
                    continue
                cr = [c for c in crossings(pts, [dict(ln, pos=ln["pos"] or "-", neg=ln["neg"] or "-")], W, H)
                      if abs(c[0] - t) <= tol]
                if any(c[1] == r["lane"] for c in cr):
                    cause = ("tor scalony z innym pojazdem (błędne sklejenie w counting.py)" if tid in tid_vehicle
                             else "tor krótszy niż 1 s (niepotwierdzony)")
                    break
                if cr:
                    cause = "przejazd w przeciwną stronę (błąd kierunku/drgania)"
                elif cause == "brak detekcji przy linii":
                    cause = "wykryty przy linii, ale tor jej nie przeciął (urwany/przerwa > 3 s)"
            if cause.startswith("tor "):
                break
        missed_causes[cause] += 1
    res["missed_causes"] = dict(missed_causes)
    # fałszywe: duplikaty (ten sam pas, < 3 s od dopasowanego przejazdu) vs inne
    fp_dup = 0
    for lane, x in res["lanes"].items():
        mt = [s for s, ln, _ in sys_cross if ln == lane]
        for f in x["fp_times"]:
            if sum(1 for s in mt if abs(s - f) < 3.0) > 1:
                fp_dup += 1
    res["fp_duplicates_near"] = fp_dup
    res["pairs"] = [(gi, vid) for gi, vid, _, _ in all_pairs]
    if verbose:
        print_result(res)
    return res


SWEEP = [
    # (min_seen_s, relink_s, relink_px, lane_min_travel[, dir_check])
    (1.0, 1.5, 40.0, 0.0),     # obecne ustawienia systemu
    (1.0, 1.5, 40.0, 0.0, True),
    (1.0, 1.5, 40.0, 40.0, True),
    (1.0, 1.5, 40.0, 0.0, False, True),
    (1.0, 1.5, 40.0, 40.0, False, True),
    (1.0, 1.5, 40.0, 40.0),
    (1.0, 1.5, 40.0, 80.0),
    (1.0, 3.0, 80.0, 0.0),
    (1.0, 3.0, 80.0, 40.0),
    (0.6, 1.5, 40.0, 0.0),
    (0.6, 3.0, 80.0, 40.0),
    (1.5, 3.0, 80.0, 40.0),
]


def sweep(cam, frames, truth_rows, cls_rows, spec, tol) -> list[dict]:
    rows = []
    print(f"  {'min_seen':>8} {'relink_s':>8} {'relink_px':>9} {'pas≥px':>6} | {'przejazdy':>9} {'wykr.':>6} {'fałsz.':>6}"
          f" | {'moduł pasów Σ':>13} {'Σ|pasy|':>8} {'pojazdy':>8}")
    for ms, rs, rp, lt, *rest in SWEEP:
        dc = bool(rest and rest[0])
        pc = bool(len(rest) > 1 and rest[1])
        r = evaluate(cam, frames, truth_rows, cls_rows, spec,
                     {"min_seen_s": ms, "relink_s": rs, "relink_px": rp, "dir_check": dc, "lane_preconfirm": pc}, tol, verbose=False,
                     lane_min_travel=lt)
        t = r["total"]
        print(f"  {ms:>8} {rs:>8} {rp:>9} {lt:>6.0f}{'+K' if dc else '+P' if pc else '  '}| {t['err_cross_pct']:>+8.1f}% {t['recall_pct']:>5.1f}% {t['fp']:>6}"
              f" | {t['err_lane_module_sum_pct']:>+12.1f}% {t['abs_lane_module_err_pct']:>7.1f}% {t['err_vehicles_any_lane_pct']:>+7.1f}%")
        rows.append({"params": [ms, rs, rp, lt, dc, pc], "total": t})
    return rows


def od_eval(cam: CameraConfig, frames, truth_rows, od_rows, pairs, t0, t1) -> dict:
    """Macierz relacji: moduł traffic/modules/od.py na tych samych torach, porównanie z relacjami
    odniesienia (pojazd odniesienia ↔ pojazd systemu z dopasowania przejazdu przez wlot)."""
    from traffic.modules.od import OdModule

    class RecOd(OdModule):
        def on_frame(self, frame):
            self._vid_of = {id(t): v for v, t in self._open.items()}
            return super().on_frame(frame)

        def _close(self, trip):
            n = len(self._done)
            orphans = list(self._orphans)
            super()._close(trip)
            v = self._vid_of.get(id(trip))
            if len(self._done) > n:
                self._done[-1].vid = v
            elif trip.visits:
                # sklejenie: relację dostał wcześniejszy przejazd z samym wlotem
                for o in orphans:
                    if o not in self._orphans:
                        o.stitched_vid = v

    pipe = Pipeline(cam, [RecOd])
    for fr in frames:
        pipe.process(fr)
    od = pipe.modules["od"]
    for v, t in list(od._open.items()):
        od._vid_of = {id(t): v}
        od._close(od._open.pop(v))
    by_vid = {getattr(d, "vid", None): d for d in od._done}
    # stan przejazdów w oknie
    win = [d for d in od._done if t0 <= d.t_first < t1]
    full = sum(1 for d in win if d.origin and d.dest)
    st = sum(1 for d in win if d.origin and d.dest and d.stitched)
    only_in = sum(1 for d in win if d.origin and not d.dest)
    only_out = sum(1 for d in win if d.dest and not d.origin)
    none_ = sum(1 for d in win if not d.origin and not d.dest)
    pair_of = dict(pairs)
    out = {"trips_in_window": len(win), "full": full, "stitched": st, "only_in": only_in, "only_out": only_out,
           "no_lane_role": none_, "checked": []}
    for r in od_rows:
        gi = next((i for i, t in enumerate(truth_rows)
                   if t["lane"] == r["origin_lane"] and abs(float(t["t_s"]) - float(r["origin_t"])) < 0.05), None)
        vid = pair_of.get(gi)
        d = by_vid.get(vid) if vid is not None else None
        if vid is None:
            verdict = "wlot niewykryty"
        elif d is None:
            verdict = "brak przejazdu w module od"
        elif d.origin != r["origin_lane"]:
            verdict = f"inny wlot ({d.origin})"
        elif d.dest is None:
            verdict = "brak wylotu (tor urwany)"
        elif d.dest == r["dest_lane"]:
            verdict = "OK" + (" (sklejona)" if d.stitched else "")
        else:
            verdict = f"zły wylot ({d.dest})"
        out["checked"].append((r["origin_lane"], r["origin_t"], r["dest_lane"], verdict))
    n = len(out["checked"])
    ok = sum(1 for c in out["checked"] if c[3].startswith("OK"))
    det = sum(1 for c in out["checked"] if c[3] != "wlot niewykryty")
    determined = sum(1 for c in out["checked"] if c[3].startswith("OK") or c[3].startswith("zły"))
    out.update({"n": n, "ok": ok, "acc_all_pct": ok / n * 100 if n else None,
                "acc_determined_pct": ok / determined * 100 if determined else None,
                "undetermined_pct": (det - determined) / det * 100 if det else None})
    print(f"  OD: przejazdów w oknie {len(win)}: pełne {full} (sklejone {st}), tylko wlot {only_in},"
          f" tylko wylot {only_out}; bez ustalonej relacji {(len(win) - full) / max(1, len(win)) * 100:.0f}%")
    for c in out["checked"]:
        print(f"    {c[0]:<7} {c[1]:>6} -> {c[2]:<7} : {c[3]}")
    print(f"  OD trafność: {ok}/{n} wszystkich relacji odniesienia ({out['acc_all_pct']:.0f}%),"
          f" wśród ustalonych relacji {out['acc_determined_pct'] if out['acc_determined_pct'] is not None else float('nan'):.0f}%,"
          f" wykryte na wlocie, ale bez relacji: {out['undetermined_pct'] if out['undetermined_pct'] is not None else float('nan'):.0f}%")
    return out


def print_result(res: dict) -> None:
    t = res["total"]
    print(f"  OGÓŁEM przejazdy: odniesienie {t['truth']}, system {t['sys_cross']} ({pct(t['sys_cross'] - t['truth'], t['truth'])}),"
          f" wykryte {t['matched']} ({t['recall_pct']:.1f}%), fałszywe {t['fp']}, MAE/min {t['mae_min_cross']:.2f},"
          f" suma |błędów pasów| {t['abs_lane_err_pct']:.1f}%")
    print(f"  moduł pasów (GUI): suma pasów {t['lane_module_sum']} ({t['err_lane_module_sum_pct']:+.1f}%),"
          f" pojazdy na dowolnym pasie {t['vehicles_on_any_lane']} ({t['err_vehicles_any_lane_pct']:+.1f}%),"
          f" suma |błędów pasów| {t['abs_lane_module_err_pct']:.1f}%")
    for lane, x in res["lanes"].items():
        ec = f"{x['err_cross_pct']:+.1f}%" if x["err_cross_pct"] is not None else "–"
        el = f"{x['err_lane_module_pct']:+.1f}%" if x["err_lane_module_pct"] is not None else "–"
        rc = f"{x['recall_pct']:.0f}%" if x["recall_pct"] is not None else "–"
        print(f"   {lane:<10} odn. {x['truth']:>3} | przejazdy {x['sys_cross']:>3} ({ec}) wykr. {rc} fałsz. {x['fp']}"
              f" MAE/min {x['mae_min_cross']:.1f} | moduł pasów {x['lane_module']:>3} ({el}) MAE/min {x['mae_min_lane_module']:.1f}")
    if "classes" in res:
        c = res["classes"]
        print(f"  klasy: trafność {c['acc_pct']:.1f}% (n={c['n']})  {c['confusion']}")
    print(f"  pominięcia: {res['missed_causes']}; fałszywe-duplikaty w pobliżu: {res['fp_duplicates_near']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", required=True)
    ap.add_argument("--truth", required=True, help="prefiks plików odniesienia (bez .csv)")
    ap.add_argument("--tracks", action="append", required=True, help="etykieta=plik.tracks.jsonl")
    ap.add_argument("--tol", type=float, default=1.5, help="tolerancja dopasowania w czasie [s]")
    ap.add_argument("--min-seen", type=float, default=1.0)
    ap.add_argument("--relink-s", type=float, default=1.5)
    ap.add_argument("--relink-px", type=float, default=40.0)
    ap.add_argument("--lane-min-travel", type=float, default=0.0,
                    help="wariant: pojazd na pasie dopiero po przejechaniu N px zgodnie z kierunkiem pasa")
    ap.add_argument("--lane-preconfirm", action="store_true",
                    help="wariant modułu pasów: obecność toru na pasie liczona także sprzed potwierdzenia")
    ap.add_argument("--dir-check", action="store_true", help="wariant licznika: sklejanie tylko torów jadących w tę samą stronę")
    ap.add_argument("--sweep", action="store_true",
                    help="przegląd wariantów parametrów licznika i reguły pasów (tabela zbiorcza)")
    ap.add_argument("--json", help="zapisz wyniki do pliku JSON")
    a = ap.parse_args()
    cam = CameraConfig.load(a.camera)
    pre = a.truth
    truth_rows = list(csv.DictReader(Path(pre + ".csv").read_text(encoding="utf-8").splitlines()))
    cls_path = Path(pre + ".classes.csv")
    cls_rows = list(csv.DictReader(cls_path.read_text(encoding="utf-8").splitlines())) if cls_path.exists() else None
    if cls_rows:
        # klasy w tej samej kolejności co wiersze odniesienia
        assert len(cls_rows) == len(truth_rows), "liczba wierszy .classes.csv ≠ .csv"
    spec = json.loads(Path(pre + ".lines.json").read_text(encoding="utf-8"))
    kw = {"min_seen_s": a.min_seen, "relink_s": a.relink_s, "relink_px": a.relink_px, "dir_check": a.dir_check,
          "lane_preconfirm": a.lane_preconfirm}
    out = {}
    for item in a.tracks:
        label, path = item.split("=", 1)
        frames = load_frames(path)
        print(f"== {label}: {Path(path).name}  fragment {spec['t0']}–{spec['t1']} s, licznik {kw}")
        if a.sweep:
            out[label] = sweep(cam, frames, truth_rows, cls_rows, spec, a.tol)
            continue
        out[label] = evaluate(cam, frames, truth_rows, cls_rows, spec, kw, a.tol, lane_min_travel=a.lane_min_travel)
        od_path = Path(pre + ".od.csv")
        if od_path.exists():
            od_rows = list(csv.DictReader(od_path.read_text(encoding="utf-8").splitlines()))
            out[label]["od"] = od_eval(cam, frames, truth_rows, od_rows, out[label]["pairs"], spec["t0"], spec["t1"])
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
