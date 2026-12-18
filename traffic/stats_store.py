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
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

KINDS = ("live", "video", "replay")
ALLOWED_BINS = (60, 300, 900, 3600, 86400)   # 1 min, 5 min, 15 min, 1 h, 1 doba
# Sesja na żywo, która przeanalizowała mniej niż tę część klatek (reszta odrzucona, bo analiza
# nie nadążała), zaniża liczby – nie trafia do historii. Dotyczy m.in. sesji sprzed poprawki
# tempa HLS (commit abe0593), które brały ~1 klatkę z 10.
MIN_COVERAGE = 0.3


def coverage(frames_processed: int, frames_dropped: int) -> float | None:
    """Jaka część klatek (po stride) trafiła do analizy; None bez danych."""
    total = frames_processed + frames_dropped
    return round(frames_processed / total, 3) if total else None


def excluded_reason(rec: dict[str, Any]) -> str | None:
    """Powód pominięcia sesji w historii (None = sesja liczy się)."""
    if rec.get("excluded"):
        return str(rec["excluded"])
    cov = rec.get("coverage")
    if cov is not None and cov < MIN_COVERAGE:
        return f"przeanalizowano tylko {cov:.0%} klatek"
    return None


def session_record(session_id: str, camera_id: str, kind: str, started: float,
                   gis: dict[str, Any], lanes: dict[str, Any], *, model: str | None = None,
                   frames_processed: int = 0, frames_dropped: int = 0,
                   od: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "model": model,
        "frames_processed": frames_processed,
        "frames_dropped": frames_dropped,
        "coverage": coverage(frames_processed, frames_dropped),
        "session_id": session_id,
        "camera_id": camera_id,
        "kind": kind,
        "started": started,
        "bin_s": gis.get("bin_s", 60.0),
        "series": gis.get("series", []),
        "lanes": lanes.get("series", {}),
        # relacje wlot → wylot w przedziałach (moduł od)
        "od": (od or {}).get("series", []),
    }


def save(stats_dir: Path, record: dict[str, Any]) -> Path:
    """Zapis atomowy (plik tymczasowy + zamiana) – przerwany zapis nie psuje historii.

    Plik tymczasowy ma unikalną nazwę: dwa równoległe zapisy tej samej sesji (zapis okresowy,
    zapis na żądanie historii, zapis końcowy) nie nadpisują sobie nawzajem pliku tymczasowego.
    """
    d = stats_dir / record["camera_id"]
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{record['session_id']}.json"
    fd, tmp = tempfile.mkstemp(dir=d, prefix=f".{record['session_id']}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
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
    excluded = []
    od: dict[str, int] = Counter()
    for rec in records:
        reason = excluded_reason(rec)
        if reason:
            if any(t_from <= rec["started"] + s["t_start"] < t_to for s in rec.get("series", [])):
                excluded.append({"session_id": rec["session_id"], "started": rec["started"], "reason": reason})
            continue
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
        for s in rec.get("od", []):
            if t_from <= t0 + s["t_start"] < t_to:
                od.update(s["od"])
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
            "excluded": excluded,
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
        # macierz wlot → wylot w zakresie: {"W_IN>N_OUT": liczba}
        "od": dict(od),
    }
