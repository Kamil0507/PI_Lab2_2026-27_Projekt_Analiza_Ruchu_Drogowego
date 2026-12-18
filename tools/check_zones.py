"""Sprawdzenie stref kamery na zapisanych trackach.

Odtwarza tracks.jsonl przez wszystkie moduły i wypisuje:
  * zdarzenia (jazda pod prąd, blokowanie) – na zwykłym nagraniu jazda pod prąd
    to prawie na pewno fałszywy alarm, czyli źle ustawiona strefa lub kierunek,
  * liczbę pojazdów w każdej strefie (strefa z 0 pojazdów = pewnie źle narysowana),
  * zgodność kierunku: jaki odsetek pojazdów w strefie jedzie zgodnie z jej kierunkiem.

Przykład:
  python tools/check_zones.py --camera config/cameras/shibuya_crossing.json \
      --tracks data/out/shibuya_crossing_20261218.tracks.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from traffic.pipeline import Pipeline  # noqa: E402
from traffic.zones import CameraConfig, ZoneIndex, angle_between  # noqa: E402


def direction_agreement(cam: CameraConfig, tracks_path: str, min_disp: float = 40.0) -> dict[str, tuple[int, int]]:
    """Dla stref z kierunkiem: (zgodne, przeciwne) – liczone po przesunięciu pojazdu wewnątrz strefy."""
    pts: dict[int, list[tuple[float, float]]] = collections.defaultdict(list)
    size = None
    for line in Path(tracks_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        fr = json.loads(line)
        size = (fr["width"], fr["height"])
        for o in fr["objects"]:
            x1, _, x2, y2 = o["bbox"]
            pts[o["track_id"]].append(((x1 + x2) / 2, y2))
    if size is None:
        return {}
    zi = ZoneIndex(cam, *size)
    out = {}
    for z in cam.zones:
        if not z.direction:
            continue
        ok = bad = 0
        for p in pts.values():
            inside = [q for q in p if zi.contains(z.id, q)]
            if len(inside) < 3:
                continue
            d = (inside[-1][0] - inside[0][0], inside[-1][1] - inside[0][1])
            if (d[0] ** 2 + d[1] ** 2) ** 0.5 < min_disp:
                continue
            if angle_between(d, z.direction) > 90:
                bad += 1
            else:
                ok += 1
        out[z.id] = (ok, bad)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--camera", required=True)
    p.add_argument("--tracks", required=True)
    a = p.parse_args()

    cam = CameraConfig.load(a.camera)
    pipe = Pipeline(cam)
    pipe.replay(a.tracks)
    an = pipe.modules["anomalies"]
    evs = list(an.events) + list(an._open.values())
    dur = pipe.last_frame.ts if pipe.last_frame else 0
    print(f"{cam.camera_id}: {pipe.frames_processed} klatek, {dur:.0f} s, "
          f"pojazdów: {pipe.modules['gis'].snapshot()['total_vehicles']}")
    cnt = collections.Counter((e.type, e.zone_id) for e in evs)
    print("  zdarzenia:", dict(cnt) if cnt else "brak")
    for e in evs:
        print(f"    {e.type:22s} {e.zone_id:8s} pojazd #{e.track_id:<5d} {e.ts_start:6.1f}-{(e.ts_end or dur):6.1f}s")
    lanes = {l["lane_id"]: l["total_vehicles"] for l in pipe.modules["lanes"].snapshot()["lanes"]}
    print("  pojazdy w pasach:", lanes)
    agree = direction_agreement(cam, a.tracks)
    if agree:
        print("  zgodność kierunku (zgodne/przeciwne):", {k: f"{ok}/{bad}" for k, (ok, bad) in agree.items()})


if __name__ == "__main__":
    main()
