"""Przepływ: kamera/nagranie -> detekcja i śledzenie -> moduły -> wyniki.

Dwa tryby:
  * `Pipeline.run_video(...)`  – pełne przetwarzanie obrazu (YOLO26),
  * `Pipeline.replay(...)`     – odtwarzanie zapisanych tracków (JSONL) bez
                                 YOLO; pozwala rozwijać moduły bez GPU/kamery.
"""
from __future__ import annotations

import collections
import logging
import queue
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import cv2

from .contracts import Event, FrameResult
from .modules import ALL_MODULES, AnalysisModule
from .sources import resolve_source
from .zones import CameraConfig, ZoneIndex

log = logging.getLogger(__name__)
# ile ostatnich zdarzeń trzyma Pipeline.events (sesje na żywo trwają godzinami)
MAX_EVENTS = 1000
# bez nowej klatki przez tyle sekund strumień uznajemy za zerwany
STREAM_PACE_MAX_S = 8.0   # większe odchylenie od zegara = nowe odniesienie (nieciągłość, zator)
STREAM_TIMEOUT_S = 20


def iter_frames(source: str, stride: int = 1, realtime: bool = False,
                info: dict | None = None, drop_late: bool | None = None,
                stop_event: threading.Event | None = None) -> Iterator[tuple[int, float, Any]]:
    """Zwraca (frame_idx, ts, frame).

    ts pochodzi ze znaczników czasu strumienia (PTS), więc odpowiada obrazowi,
    a nie chwili przetworzenia – także gdy analiza nie nadąża za strumieniem
    na żywo. Gdy PTS niedostępny – z numeru klatki i FPS. Czas nigdy się nie
    cofa (nieciągłości HLS potrafią zresetować PTS).
    `info` (opcjonalny słownik) dostaje "fps" źródła i "dropped" (pominięte klatki).

    Dekodowanie działa w osobnym wątku, więc YOLO nie czeka na sieć/HLS ani na
    dekoder (OpenCV zwalnia GIL). `drop_late` (domyślnie: tylko strumienie na żywo):
    gdy analiza nie nadąża, starsze nieprzetworzone klatki są odrzucane i analiza
    zawsze bierze najnowszą – zostaje w czasie rzeczywistym zamiast narastającego
    opóźnienia. Dla nagrań nic nie jest gubione (wynik jak dotąd, klatka w klatkę).
    `stop_event`: przerywa czekanie na klatkę – zatrzymanie działa także przy zawieszonym strumieniu.
    """
    name = source
    source = resolve_source(source)
    is_stream = "://" in source
    if is_stream:
        # limit czasu otwarcia/odczytu – zawieszony strumień kończy się błędem zamiast wisieć w nieskończoność
        ms = STREAM_TIMEOUT_S * 1000
        cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG,
                               [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, ms, cv2.CAP_PROP_READ_TIMEOUT_MSEC, ms])
    else:
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        # bez rozwiązanego adresu (podpisany link googlevideo) – komunikat trafia do GUI
        raise RuntimeError(f"Nie można otworzyć źródła obrazu: {name}")
    if drop_late is None:
        drop_late = is_stream
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps < 1 or fps > 120:
        fps = 25.0
    if info is not None:
        info["fps"] = fps
        info["dropped"] = 0
    # na żywo: 1 miejsce (zawsze najnowsza klatka), nagranie: mały bufor z wyprzedzeniem
    q: queue.Queue = queue.Queue(maxsize=1 if drop_late else 4)
    stop = threading.Event()
    end = object()

    def reader() -> None:
        t0 = time.monotonic()
        idx = -1
        pts0 = None
        last_ts = -1.0
        try:
            while not stop.is_set():
                idx += 1
                if idx % stride:
                    # pomijana klatka: tylko dekodowanie (grab), bez konwersji do BGR
                    if not cap.grab():
                        break
                    continue
                ok, frame = cap.read()
                if not ok:
                    break
                pts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                if pts0 is None:
                    pts0 = pts
                ts = pts - pts0 if pts > pts0 else idx / fps
                if ts <= last_ts:
                    # nieciągłość (PTS cofnął się): krok o tyle klatek źródła, ile minęło (stride),
                    # i nowe odniesienie, żeby dalsze PTS liczyły się od tego miejsca
                    ts = last_ts + stride / fps
                    if pts > 0:
                        pts0 = pts - ts
                last_ts = ts
                if realtime and not is_stream:
                    lag = ts - (time.monotonic() - t0)
                    if lag > 0:
                        time.sleep(lag)
                elif is_stream:
                    # HLS przychodzi paczkami (segment = kilka sekund naraz). Bez wyrównania czytnik
                    # wrzucał cały segment w ułamku sekundy, a analiza brała z niego jedną klatkę
                    # (pomiar Shibuya: ~1 kl/s przetworzone, 9 kl/s odrzucone). Rozkładamy klatki
                    # w czasie wg PTS – kosztem opóźnienia o jeden segment. Gdy źródło się spóźnia
                    # (zator sieci), odniesienie przesuwa się, żeby nie gonić zaległości.
                    now = time.monotonic()
                    lag = ts - (now - t0)
                    if lag > STREAM_PACE_MAX_S or lag < -STREAM_PACE_MAX_S:
                        t0 = now - ts
                    elif lag > 0 and stop.wait(lag):
                        break
                item = (idx, ts, frame)
                if drop_late:
                    try:
                        q.get_nowait()          # analiza nie odebrała poprzedniej – zastępujemy ją
                        if info is not None:
                            info["dropped"] += 1
                    except queue.Empty:
                        pass
                    q.put(item)
                else:
                    while not stop.is_set():
                        try:
                            q.put(item, timeout=0.2)
                            break
                        except queue.Full:
                            continue
        except Exception as e:  # noqa: BLE001 – błąd przekazujemy do wątku analizy
            item = e
        else:
            item = end
        finally:
            cap.release()
        # znacznik końca (lub wyjątek) – nie może zostać wyrzucony przy odrzucaniu klatek
        while not stop.is_set():
            try:
                q.put(item, timeout=0.2)
                return
            except queue.Full:
                if drop_late:
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        pass

    th = threading.Thread(target=reader, name="czytnik-obrazu", daemon=True)
    th.start()
    try:
        while True:
            try:
                item = q.get(timeout=0.5)
            except queue.Empty:
                if stop_event is not None and stop_event.is_set():
                    break
                continue
            if item is end:
                break
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        stop.set()
        th.join(timeout=2)  # wątek-demon; przy zawieszonym odczycie skończy się po limicie czasu FFmpeg


class Pipeline:
    def __init__(self, camera: CameraConfig, module_types: list[type[AnalysisModule]] | None = None):
        self.camera = camera
        self.module_types = module_types or ALL_MODULES
        self.modules: dict[str, AnalysisModule] = {}
        self.zones: ZoneIndex | None = None
        self.events: collections.deque[Event] = collections.deque(maxlen=MAX_EVENTS)
        self.last_frame: FrameResult | None = None
        self.frames_processed = 0
        # z iter_frames: "fps" źródła i "dropped" – klatki odrzucone, bo analiza nie nadążała (na żywo)
        self.source_info: dict[str, Any] = {}
        self.stop_flag = threading.Event()
        self._lock = threading.Lock()
        self._tracker = None  # zostaje między ponownymi połączeniami ze strumieniem (ID torów rosną dalej)

    # --- wspólne ---
    def _ensure_modules(self, width: int, height: int) -> None:
        if self.zones is None:
            self.zones = ZoneIndex(self.camera, width, height)
            self.modules = {m.name: m(self.zones) for m in self.module_types}

    def _to_zone_scale(self, fr: FrameResult) -> FrameResult:
        """Klatka w rozdzielczości, w której policzono strefy (pierwsza klatka sesji).

        Strumień po ponownym połączeniu potrafi przyjść w innej rozdzielczości (inna jakość
        z YouTube/HLS). Strefy, homografia (metry, km/h) i stan modułów są w pikselach pierwszej
        rozdzielczości – bez przeskalowania pojazdy trafiałyby w złe pasy, a prędkości byłyby błędne.
        """
        zw, zh = self.zones.width, self.zones.height
        if fr.width == zw and fr.height == zh:
            return fr
        sx, sy = zw / fr.width, zh / fr.height
        objs = [o.model_copy(update={"bbox": (round(o.bbox[0] * sx, 1), round(o.bbox[1] * sy, 1),
                                               round(o.bbox[2] * sx, 1), round(o.bbox[3] * sy, 1))})
                for o in fr.objects]
        return fr.model_copy(update={"width": zw, "height": zh, "objects": objs})

    def filter_ignored(self, fr: FrameResult) -> FrameResult:
        """Usuwa obiekty ze stref "ignore" (logo, zegar, reklama...) – nie trafiają do modułów ani do GUI."""
        self._ensure_modules(fr.width, fr.height)
        fr = self._to_zone_scale(fr)
        if not self.zones.has_ignore:
            return fr
        return fr.model_copy(update={"objects": [o for o in fr.objects if not self.zones.ignored(o.anchor)]})

    def process(self, fr: FrameResult) -> list[Event]:
        """Przetwarza klatkę przez moduły. Przefiltrowana klatka (to, co widziały moduły)
        jest potem w `self.last_frame` – podgląd ma rysować właśnie ją."""
        fr = self.filter_ignored(fr)
        new: list[Event] = []
        with self._lock:
            for m in self.modules.values():
                new.extend(m.on_frame(fr))
            self.events.extend(new)
            self.last_frame = fr
            self.frames_processed += 1
        return new

    def module_snapshot(self, name: str) -> dict[str, Any]:
        """Stan jednego modułu – pod blokadą, bo moduły zmieniają się w wątku analizy."""
        with self._lock:
            m = self.modules.get(name)
            return m.snapshot() if m else {}

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "camera_id": self.camera.camera_id,
                "frames_processed": self.frames_processed,
                "last_frame": self.last_frame.model_dump() if self.last_frame else None,
                "modules": {name: m.snapshot() for name, m in self.modules.items()},
            }

    # --- tryb wideo ---
    def run_video(
        self,
        source: str,
        detector_cfg=None,
        stride: int = 1,
        tracks_out: str | Path | None = None,
        video_out: str | Path | None = None,
        realtime: bool = False,
        max_frames: int | None = None,
        on_frame: Callable[[FrameResult, list[Event], Any], None] | None = None,
        ts_offset: float = 0.0,
    ) -> None:
        """`ts_offset` – przesunięcie czasu po ponownym połączeniu ze strumieniem: moduły dostają
        czas ciągły od startu sesji, a nie od nowa od zera (inaczej historia i statystyki by się rozjechały)."""
        from .detector import VehicleTracker, roi_from_zones
        from .render import draw

        if self._tracker is None:
            self._tracker = VehicleTracker(detector_cfg, roi=roi_from_zones(self.camera))
        tracker = self._tracker
        jf = open(tracks_out, "w", encoding="utf-8") if tracks_out else None  # noqa: SIM115 – zamykany w finally
        writer = None
        info = self.source_info
        frames = iter_frames(source, stride, realtime, info, stop_event=self.stop_flag)
        try:
            for n, (idx, ts, frame) in enumerate(frames):
                if self.stop_flag.is_set() or (max_frames and n >= max_frames):
                    break
                raw = tracker.update(frame, idx, ts + ts_offset)
                new = self.process(raw)
                fr = self.last_frame  # bez obiektów ze stref "ignore" – dokładnie to, co widziały moduły
                if jf:
                    # surowy wynik trackera: przy odtworzeniu strefy "ignore" (być może zmienione) zadziałają znowu
                    jf.write(raw.model_dump_json() + "\n")
                if video_out:
                    vis = draw(frame, fr, self)
                    if writer is None:
                        h, w = vis.shape[:2]
                        out_fps = max(1.0, info.get("fps", 25.0) / stride)
                        writer = cv2.VideoWriter(str(video_out), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w, h))
                    writer.write(vis)
                if on_frame:
                    on_frame(fr, new, frame)
        finally:
            frames.close()  # zatrzymuje wątek odczytu obrazu
            if jf:
                jf.close()
            if writer is not None:
                writer.release()

    # --- tryb odtwarzania tracków ---
    def replay(self, tracks_path: str | Path, realtime: bool = False) -> None:
        t0 = time.monotonic()
        ts0 = None
        with open(tracks_path, encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                if self.stop_flag.is_set():
                    break
                if not line.strip():
                    continue
                try:
                    fr = FrameResult.model_validate_json(line)
                except ValueError:
                    # ucięta linia (nagrywanie przerwane w trakcie zapisu) – pomijamy, reszta jest dobra
                    log.warning("Pominięto uszkodzoną linię %d w %s", n, tracks_path)
                    continue
                if realtime:
                    if ts0 is None:
                        ts0 = fr.ts
                    # czas względem pierwszej klatki; wait() zamiast sleep() – zatrzymanie działa od razu,
                    # a przerwa w nagraniu nie wstrzymuje odtwarzania na dłużej niż 2 s
                    lag = min((fr.ts - ts0) - (time.monotonic() - t0), 2.0)
                    if lag > 0 and self.stop_flag.wait(lag):
                        break
                    if lag == 2.0:
                        t0 = time.monotonic() - (fr.ts - ts0)
                self.process(fr)
