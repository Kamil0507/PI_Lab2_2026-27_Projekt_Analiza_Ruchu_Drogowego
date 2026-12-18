"""Zgromadzone wyniki analiz (specyfikacja 5.3) – trwała historia statystyk kamer.

Każda sesja analizy zapisuje swoje przedziały czasu do pliku
`data/stats/<camera_id>/<session_id>.json` (co kilkadziesiąt sekund i na końcu),
więc wyniki przetrwają restart serwera. `history()` łączy pliki wszystkich sesji
kamery w jeden szereg czasowy w czasie zegarowym, z wybranym zakresem i krokiem.

Czas zegarowy przedziału = start sesji + czas od startu analizy. Dla transmisji
na żywo to rzeczywista pora obserwacji; dla nagrań i tracków – pora analizy,
dlatego domyślnie historia obejmuje tylko transmisje na żywo (`kinds`).
"""
from __future__ import annotations

import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

KINDS = ("live", "video", "replay")
ALLOWED_BINS = (60, 300, 900, 3600, 86400)   # 1 min, 5 min, 15 min, 1 h, 1 doba


def session_record(session_id: str, camera_id: str, kind: str, started: float,
                   gis: dict[str, Any], lanes: dict[str, Any]) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "camera_id": camera_id,
        "kind": kind,
        "started": started,
        "bin_s": gis.get("bin_s", 60.0),
        "series": gis.get("series", []),
        "lanes": lanes.get("series", {}),
    }


def save(stats_dir: Path, record: dict[str, Any]) -> Path:
    """Zapis atomowy (plik tymczasowy + zamiana) – przerwany zapis nie psuje historii."""
    d = stats_dir / record["camera_id"]
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{record['session_id']}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
    return path


def load(stats_dir: Path, camera_id: str, kinds: tuple[str, ...] = ("live",)) -> list[dict[str, Any]]:
    out = []
    for p in sorted((stats_dir / camera_id).glob("*.json")):
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue  # uszkodzony plik nie blokuje historii
        if rec.get("kind") in kinds:
            out.append(rec)
    return out


def history(records: list[dict[str, Any]], t_from: float, t_to: float, bin_s: int) -> dict[str, Any]:
    """Szereg czasowy [t_from, t_to) w przedziałach `bin_s` (czas uniksowy, UTC) + podsumowanie.

    Przedziały źródłowe (1 min) są sumowane do przedziału docelowego. Uwaga: pojazd
    widoczny na granicy minut liczy się w obu – jak w wykresie na żywo.
    """
    buckets: dict[int, dict[str, Any]] = {}
    observed: dict[int, float] = defaultdict(float)  # ile sekund obserwacji przypadło na przedział
    lanes: dict[str, dict[str, float]] = defaultdict(lambda: {"vehicles": 0, "q": 0.0, "fl": 0.0, "n": 0})
    sessions = set()
    for rec in records:
        t0 = rec["started"]
        src_bin = rec.get("bin_s", 60.0)
        for s in rec.get("series", []):
            t = t0 + s["t_start"]
            if not (t_from <= t < t_to):
                continue
            k = int(math.floor(t / bin_s) * bin_s)
            b = buckets.setdefault(k, {"vehicles": 0, "by_class": Counter()})
            b["vehicles"] += s["vehicles"]
            b["by_class"].update(s.get("by_class", {}))
            observed[k] += src_bin
            sessions.add(rec["session_id"])
        for lane_id, ser in rec.get("lanes", {}).items():
            for s in ser:
                if not (t_from <= t0 + s["t_start"] < t_to):
                    continue
                acc = lanes[lane_id]
                acc["vehicles"] += s["vehicles"]
                if s.get("fluidity") is not None:
                    acc["q"] += s["queue"]
                    acc["fl"] += s["fluidity"]
                    acc["n"] += 1

    series = [
        {
            "t": k,
            "vehicles": b["vehicles"],
            "by_class": dict(b["by_class"]),
            "observed_s": observed[k],
        }
        for k, b in sorted(buckets.items())
    ]
    total = sum(b["vehicles"] for b in series)
    observed_s = sum(observed.values())
    peak = max(series, key=lambda b: b["vehicles"], default=None)
    by_class = Counter()
    for b in series:
        by_class.update(b["by_class"])
    return {
        "from": t_from,
        "to": t_to,
        "bin_s": bin_s,
        "series": series,
        "summary": {
            "sessions": len(sessions),
            "vehicles": total,
            "observed_min": round(observed_s / 60, 1),
            # średnia na godzinę obserwacji (nie zegara) – przerwy w obserwacji nie zaniżają wyniku
            "per_hour": round(total / observed_s * 3600, 1) if observed_s else None,
            "peak": {"t": peak["t"], "vehicles": peak["vehicles"]} if peak else None,
            "by_class": dict(by_class),
        },
        "lanes": [
            {
                "lane_id": lane_id,
                "vehicles": int(a["vehicles"]),
                "queue": round(a["q"] / a["n"], 2) if a["n"] else None,
                "fluidity": round(a["fl"] / a["n"], 3) if a["n"] else None,
            }
            for lane_id, a in sorted(lanes.items())
        ],
    }
