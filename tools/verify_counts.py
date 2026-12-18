"""Weryfikacja wyników z obserwacją (specyfikacja, rozdz. 6).

1. Liczenie pojazdów: porównuje system z ręcznym liczeniem (tools/manual_count.py)
   – ogółem i na pasach, w przedziałach czasu i za cały fragment. Pojazd systemu
   przypisany jest do chwili potwierdzenia (≥ 1 s obserwacji), człowieka – do chwili
   naciśnięcia klawisza, więc różnice w pojedynczych minutach na granicach są
   naturalne; miarodajny jest błąd sumy za fragment.
2. `--wrong-way`: odtwarza nagranie wstecz (każdy pojazd jedzie pod prąd) i sprawdza,
   w których strefach z kierunkiem system wykrywa jazdę pod prąd, a na zwykłym
   nagraniu – czy nie ma fałszywych alarmów.

Przykład:
  python tools/verify_counts.py --camera config/cameras/lihue_kaumualii.json \
      --tracks data/out/lihue_kaumualii_20261218.v2.tracks.jsonl \
      --truth data/ground_truth/lihue_kaumualii_20261218.csv --wrong-way
"""
from __future__ import annotations

import argparse
import collections
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from traffic.contracts import FrameResult  # noqa: E402
from traffic.counting import VehicleCounter  # noqa: E402
from traffic.modules.anomalies import AnomalyModule  # noqa: E402
from traffic.pipeline import Pipeline  # noqa: E402
from traffic.zones import CameraConfig  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def load_frames(path: str) -> list[FrameResult]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(FrameResult.model_validate_json(line))
            except ValueError:
                pass  # ucięta linia
    return out


def system_counts(cam: CameraConfig, frames: list[FrameResult]) -> tuple[list[float], dict[str, list[float]]]:
    """Chwile potwierdzenia pojazdów: ogółem i pierwszego pojawienia się pojazdu na każdym pasie."""
    pipe = Pipeline(cam, [])
    counter, total, lanes = None, {}, collections.defaultdict(dict)
    for fr in frames:
        fr = pipe.filter_ignored(fr)
        if counter is None:
            counter = VehicleCounter(fr.width, fr.height)
        ids = counter.update(fr)
        for o in fr.objects:
            v = ids.get(o.track_id)
            if v is None:
                continue
            total.setdefault(v, fr.ts)
            for z in pipe.zones.zones_at(o.anchor, "lane"):
                lanes[z.id].setdefault(v, fr.ts)
    return sorted(total.values()), {k: sorted(v.values()) for k, v in lanes.items()}


def load_truth(path: str) -> tuple[list[float], dict[str, list[float]]]:
    total, lanes = [], collections.defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            t = float(row["t_s"])
            total.append(t)
            if row["lane"] != "*":
                lanes[row["lane"]].append(t)
    return sorted(total), lanes


def compare(name: str, truth: list[float], system: list[float], t0: float, t1: float, bin_s: float) -> tuple[int, int]:
    truth = [t for t in truth if t0 <= t < t1]
    system = [t for t in system if t0 <= t < t1]
    nb = max(1, int((t1 - t0 + bin_s - 1e-9) // bin_s))
    tb, sb = [0] * nb, [0] * nb
    for t in truth:
        tb[min(nb - 1, int((t - t0) // bin_s))] += 1
    for t in system:
        sb[min(nb - 1, int((t - t0) // bin_s))] += 1
    err = len(system) - len(truth)
    rel = f"{err / len(truth) * 100:+.0f}%" if truth else "–"
    mae = sum(abs(a - b) for a, b in zip(tb, sb, strict=True)) / nb
    print(f"  {name:<14} człowiek {len(truth):>4}  system {len(system):>4}  różnica {err:+4d} ({rel})"
          f"  | MAE na {bin_s:.0f} s: {mae:.1f}  [{' '.join(f'{a}/{b}' for a, b in zip(tb, sb, strict=True))}]")
    return len(truth), len(system)


def wrong_way_check(cam: CameraConfig, frames: list[FrameResult]) -> None:
    directional = [z.id for z in cam.zones if z.direction]
    if not directional:
        print("  brak stref z kierunkiem – nie ma czego sprawdzać")
        return
    T = frames[-1].ts
    for label, seq in (("zwykłe nagranie", frames),
                       ("odtworzone wstecz", [f.model_copy(update={"ts": round(T - f.ts, 3), "frame_idx": i})
                                              for i, f in enumerate(reversed(frames))])):
        pipe = Pipeline(cam, [AnomalyModule])
        for fr in seq:
            pipe.process(fr)
        an = pipe.modules["anomalies"]
        evs = list(an.events) + list(an._open.values())
        ww = collections.Counter(e.zone_id for e in evs if e.type == "wrong_way")
        cells = ", ".join(f"{z}: {ww.get(z, 0)}" for z in directional)
        print(f"  {label:<18} jazda pod prąd – {cells}")
    print("  oczekiwane: zwykłe = 0 wszędzie; wstecz > 0 w strefach, przez które jeździły pojazdy")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", required=True)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--truth", help="CSV z tools/manual_count.py (t_s,lane)")
    ap.add_argument("--bin", type=float, default=60.0, help="przedział porównania [s]")
    ap.add_argument("--wrong-way", action="store_true", help="test wykrywania jazdy pod prąd (odtwarzanie wstecz)")
    args = ap.parse_args()

    cam = CameraConfig.load(args.camera)
    frames = load_frames(args.tracks)
    if not frames:
        sys.exit("Brak klatek w pliku tracków")
    print(f"== {cam.camera_id}: {Path(args.tracks).name}, {frames[-1].ts:.0f} s")

    if args.truth:
        truth_total, truth_lanes = load_truth(args.truth)
        if not truth_total:
            sys.exit("Plik liczenia jest pusty")
        # porównujemy tylko liczony fragment nagrania (od pierwszej do ostatniej pełnej minuty liczenia)
        t0 = truth_total[0] // args.bin * args.bin
        t1 = min(frames[-1].ts, (truth_total[-1] // args.bin + 1) * args.bin)
        sys_total, sys_lanes = system_counts(cam, frames)
        print(f"Liczenie pojazdów, fragment {t0:.0f}–{t1:.0f} s (w nawiasie człowiek/system na przedział):")
        compare("ogółem", truth_total, sys_total, t0, t1, args.bin)
        for lane in sorted(set(truth_lanes) | {z.id for z in cam.zones_of("lane")}):
            compare(lane, truth_lanes.get(lane, []), sys_lanes.get(lane, []), t0, t1, args.bin)
    if args.wrong_way:
        print("Wykrywanie jazdy pod prąd:")
        wrong_way_check(cam, frames)
    if not args.truth and not args.wrong_way:
        print("Podaj --truth (plik z ręcznego liczenia) i/lub --wrong-way")


if __name__ == "__main__":
    main()
