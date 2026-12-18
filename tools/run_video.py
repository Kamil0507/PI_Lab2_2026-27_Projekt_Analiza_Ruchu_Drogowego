"""CLI: przetworzenie nagrania / strumienia albo odtworzenie zapisanych tracków.

Przykłady:
  python tools/run_video.py --camera config/cameras/example.json --source data/videos/x.mp4 \
      --tracks-out data/out/x.tracks.jsonl --video-out data/out/x.annotated.mp4
  python tools/run_video.py --camera config/cameras/example.json --replay data/out/x.tracks.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from traffic.detector import DetectorConfig  # noqa: E402
from traffic.pipeline import Pipeline  # noqa: E402
from traffic.zones import CameraConfig  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--camera", required=True, help="Plik konfiguracji kamery (JSON)")
    p.add_argument("--source", help="Nagranie lub URL strumienia (domyślnie z konfiguracji)")
    p.add_argument("--replay", help="Zamiast obrazu: plik tracks.jsonl")
    p.add_argument("--model", default="yolo26n.pt")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=DetectorConfig.conf,
                   help="próg detekcji; niski celowo – ByteTrack podtrzymuje tory słabymi detekcjami")
    p.add_argument("--stride", type=int, default=1, help="Przetwarzaj co n-tą klatkę (szybciej na CPU)")
    p.add_argument("--threads", type=int, help="wątki PyTorch (domyślnie jak Ultralytics: rdzenie logiczne - 1)")
    p.add_argument("--max-frames", type=int)
    p.add_argument("--tracks-out")
    p.add_argument("--video-out")
    p.add_argument("--summary-out", help="Zapisz końcowy stan modułów (JSON)")
    a = p.parse_args()

    cam = CameraConfig.load(a.camera)
    pipe = Pipeline(cam)
    t0 = time.perf_counter()
    if a.replay:
        pipe.replay(a.replay)
    else:
        source = a.source or cam.source
        if not source:
            p.error("Brak --source i brak 'source' w konfiguracji kamery")
        for out in (a.tracks_out, a.video_out):
            if out:
                Path(out).parent.mkdir(parents=True, exist_ok=True)

        def progress(fr, new, _frame):
            for e in new:
                print(f"[{fr.ts:7.2f}s] ZDARZENIE {e.type} track={e.track_id} strefa={e.zone_id}")
            if pipe.frames_processed % 50 == 0:
                fps = pipe.frames_processed / (time.perf_counter() - t0)
                print(f"klatka {fr.frame_idx}  pojazdy={len(fr.objects)}  {fps:.1f} kl/s", flush=True)

        pipe.run_video(
            source,
            DetectorConfig(model=a.model, imgsz=a.imgsz, conf=a.conf, threads=a.threads),
            stride=a.stride,
            tracks_out=a.tracks_out,
            video_out=a.video_out,
            max_frames=a.max_frames,
            on_frame=progress,
        )
    dt = time.perf_counter() - t0
    print(f"Gotowe: {pipe.frames_processed} klatek w {dt:.1f}s ({pipe.frames_processed / max(dt, 1e-9):.1f} kl/s)")
    if pipe.source_info.get("dropped"):
        print(f"Pominięte klatki (analiza nie nadążała za transmisją): {pipe.source_info['dropped']}")
    snap = pipe.snapshot()
    if a.summary_out:
        Path(a.summary_out).write_text(json.dumps(snap, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in snap["modules"].items() if k != "prediction"}, indent=2, ensure_ascii=False)[:3000])


if __name__ == "__main__":
    main()
