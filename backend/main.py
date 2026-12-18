"""Backend FastAPI.

Uruchomienie:  uvicorn backend.main:app --reload
Dokumentacja:  http://localhost:8000/docs

Endpointy:
  GET  /api/cameras                      lista konfiguracji kamer
  GET  /api/cameras/{id}                 konfiguracja (strefy, lokalizacja)
  PUT  /api/cameras/{id}                 zapis konfiguracji (edytor stref)
  GET  /api/cameras/{id}/snapshot        klatka referencyjna (JPG)
  POST /api/cameras/{id}/snapshot        pobranie nowej klatki ze źródła
  GET  /api/videos                       nagrania i zapisane tracki do wyboru
  POST /api/sessions                     start analizy {camera_id, source?, replay?}
  GET  /api/sessions                     lista sesji
  GET  /api/sessions/{sid}               stan sesji
  DELETE /api/sessions/{sid}             zatrzymanie
  GET  /api/sessions/{sid}/events        zdarzenia (anomalie)
  GET  /api/sessions/{sid}/tracks        trajektorie + predykcja
  GET  /api/sessions/{sid}/lanes         statystyki pasów
  GET  /api/sessions/{sid}/gis           dane mapowe i szeregi czasowe
  GET  /api/sessions/{sid}/stream.mjpg   podgląd obrazu z nałożonymi wynikami
  WS   /ws/sessions/{sid}                bieżący stan co ~0.5 s
"""
from __future__ import annotations

import asyncio
import logging
import math
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from traffic import stats_store
from traffic.detector import DetectorConfig
from traffic.pipeline import STREAM_TIMEOUT_S, Pipeline
from traffic.render import draw
from traffic.sources import resolve_source
from traffic.zones import (
    CameraConfig,
    Homography,
    ZoneIndex,
    homography_error,
    is_valid_id,
)

ROOT = Path(__file__).resolve().parents[1]
CAMERAS_DIR = ROOT / "config" / "cameras"
DATA_DIR = ROOT / "data"
FRONTEND_DIST = ROOT / "frontend" / "dist"
VIDEOS_DIR = DATA_DIR / "videos"
TRACKS_DIR = DATA_DIR / "out"
STATS_DIR = DATA_DIR / "stats"      # zgromadzone wyniki sesji (historia statystyk)
STATS_SAVE_EVERY_S = 30
# Transmisja na żywo: po zerwaniu (wygasły adres YouTube, przerwa w sieci) łączymy się ponownie.
# Sesja kończy się błędem dopiero po tylu nieudanych próbach z rzędu (bez ani jednej klatki).
RECONNECT_MAX_FAILS = 10
RECONNECT_DELAYS_S = (2, 5, 10, 30, 60)

# Tylko znane wagi: plik .pt to pickle – wczytanie dowolnego pliku może wykonać kod.
ALLOWED_MODELS = {"yolo26n.pt", "yolo26s.pt", "yolo26m.pt"}
# Modele dotrenowane na naszych kamerach (tools/train_model.py) – tylko pliki .pt z tego katalogu.
MODELS_DIR = ROOT / "models"
MODEL_LABELS = {
    "yolo26n.pt": "YOLO26n (szybki)",
    "yolo26s.pt": "YOLO26s (dokładniejszy)",
    "models/yolo26n_traffic.pt": "YOLO26n dotrenowany na naszych kamerach",
    "models/yolo26n_traffic_v1.pt": "YOLO26n dotrenowany – poprzednia wersja (v1)",
}


def _engine(model: str) -> str:
    """Czym liczy model: ONNX Runtime (aktualny plik .onnx obok wag) albo PyTorch."""
    from traffic.detector import onnx_weights

    return "onnx" if onnx_weights(str(ROOT / model)) else "pytorch"


def _model_path(model: str) -> str:
    """Wagi względem katalogu projektu, nie bieżącego katalogu procesu: serwer uruchomiony
    z innego miejsca nie zgubi models/*.pt (a Ultralytics nie próbowałby ich pobierać)."""
    path = ROOT / model
    return str(path) if path.is_file() else model


def _available_models() -> list[str]:
    own = [f"models/{p.name}" for p in sorted(MODELS_DIR.glob("*.pt"))] if MODELS_DIR.is_dir() else []
    return ["yolo26n.pt", "yolo26s.pt", *own]
# Analiza obrazu mocno obciąża CPU – na raz działa tylko jedna (odtwarzanie tracków bez limitu).
MAX_VIDEO_SESSIONS = 1
# Zakończone sesje trzymamy w pamięci (wyniki do wglądu), ale nie bez końca.
MAX_FINISHED_SESSIONS = 10

log = logging.getLogger("traffic.api")

app = FastAPI(title="Analiza ruchu drogowego", version="0.1.0")
# Frontend jest serwowany z tego samego adresu (albo przez proxy Vite), więc CORS
# potrzebny jest tylko serwerowi deweloperskiemu. Nie używamy "*": wtedy każda
# strona otwarta w przeglądarce mogłaby zmieniać konfigurację na localhost.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["Content-Type"],
)


class Session:
    def __init__(self, sid: str, camera: CameraConfig, source: str | None, replay: str | None,
                 stride: int = 1, model: str = "yolo26n.pt"):
        self.id = sid
        self.stride = stride
        self.model = model
        self.engine = _engine(model)
        self.camera = camera
        self.source = source
        self.replay = replay
        self.pipeline = Pipeline(camera)
        self.status = "starting"
        self.error: str | None = None
        self.started = time.time()
        self.jpeg: bytes | None = None
        # Liczba otwartych podglądów MJPEG. Bez widzów nie rysujemy ani nie kodujemy JPEG
        # (~15 ms na klatkę 720p, czyli ~10–15% czasu klatki zabrane analizie).
        self.viewers = 0
        self.reconnects = 0
        self._viewers_lock = threading.Lock()
        # zapis statystyk wołają: wątek okresowy, żądanie historii i koniec sesji – po kolei, żeby
        # starszy stan zapisany później nie nadpisał nowszego (np. końcowego po zatrzymaniu)
        self._save_lock = threading.Lock()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self._done = threading.Event()

    @property
    def kind(self) -> str:
        if self.replay:
            return "replay"
        return "live" if self.source and "://" in self.source else "video"

    def save_stats(self) -> None:
        """Zapis przedziałów GIS i pasów do historii (data/stats) – przetrwa restart serwera."""
        with self._save_lock:
            gis = self.pipeline.module_snapshot("gis")
            if not gis.get("series"):
                return
            rec = stats_store.session_record(
                self.id, self.camera.camera_id, self.kind, self.started, gis, self.pipeline.module_snapshot("lanes"),
                model=self.model, frames_processed=self.pipeline.frames_processed,
                od=self.pipeline.module_snapshot("od"),
                # nagrania nie gubią klatek; liczy się tylko odrzucanie na żywo
                frames_dropped=self.pipeline.source_info.get("dropped", 0))
            try:
                stats_store.save(STATS_DIR, rec)
            except OSError:
                log.warning("Sesja %s: nie udało się zapisać statystyk", self.id, exc_info=True)

    def _saver(self) -> None:
        while not self._done.wait(STATS_SAVE_EVERY_S):
            self.save_stats()

    def add_viewer(self, delta: int) -> None:
        with self._viewers_lock:
            self.viewers += delta
            if self.viewers == 0:
                self.jpeg = None  # nowy widz nie dostanie starej klatki sprzed wielu sekund

    def _on_frame(self, fr, _new, frame):
        # fr = klatka po odfiltrowaniu stref "ignore" (to samo, co widziały moduły)
        if self.viewers <= 0:
            return
        vis = draw(frame, fr, self.pipeline)
        ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok:
            with self._viewers_lock:
                # widz mógł się rozłączyć w trakcie kodowania – wtedy nie zostawiamy starej klatki
                if self.viewers > 0:
                    self.jpeg = buf.tobytes()

    def _run(self):
        if self.status == "starting":  # mogło już przyjść zatrzymanie
            self.status = "running"
        threading.Thread(target=self._saver, daemon=True).start()
        try:
            if self.replay:
                self.pipeline.replay(self.replay, realtime=True)
            elif self.kind == "live":
                self._run_live()
            else:
                self.pipeline.run_video(self.source, DetectorConfig(model=_model_path(self.model)), stride=self.stride,
                                        realtime=True, on_frame=self._on_frame)
            self.status = "stopped" if self.pipeline.stop_flag.is_set() else "finished"
        except ValidationError:
            log.exception("Sesja %s: niepoprawny plik tracków", self.id)
            self.status, self.error = "error", "Plik tracków ma niepoprawny format (oczekiwany JSONL z FrameResult)"
        except Exception as e:
            log.exception("Sesja %s zakończona błędem", self.id)
            self.status, self.error = "error", str(e)[:300]
        finally:
            self._done.set()
            self.save_stats()

    def _run_live(self) -> None:
        """Transmisja na żywo z automatycznym wznawianiem. Moduły i tracker zostają, a czas
        biegnie dalej od startu sesji – statystyki i historia są ciągłe mimo przerw."""
        t0 = time.monotonic()
        fails = 0
        cfg = DetectorConfig(model=_model_path(self.model))
        while not self.pipeline.stop_flag.is_set():
            before = self.pipeline.frames_processed
            last = self.pipeline.last_frame
            offset = max(time.monotonic() - t0, last.ts + 0.1 if last else 0.0) if self.reconnects or before else 0.0
            try:
                self.pipeline.run_video(self.source, cfg, stride=self.stride, realtime=True,
                                        on_frame=self._on_frame, ts_offset=offset)
                err = None
            except Exception as e:  # noqa: BLE001 – każdy błąd strumienia próbujemy przeczekać
                err = e
            if self.pipeline.stop_flag.is_set():
                return
            fails = 0 if self.pipeline.frames_processed > before else fails + 1
            if fails >= RECONNECT_MAX_FAILS:
                raise RuntimeError(f"Transmisja niedostępna po {fails} próbach ponownego połączenia"
                                   + (f": {err}" if err else ""))
            delay = RECONNECT_DELAYS_S[min(fails, len(RECONNECT_DELAYS_S) - 1)]
            log.warning("Sesja %s: strumień przerwany (%s), ponowne połączenie za %d s",
                        self.id, err or "koniec strumienia", delay)
            self.reconnects += 1
            self.pipeline.stop_flag.wait(delay)

    @property
    def active(self) -> bool:
        # "stopping" nie jest aktywna: nie blokuje nowej analizy, nawet gdy wątek
        # jeszcze czeka na zawieszony strumień (zakończy się po limicie czasu odczytu)
        return self.status in ("starting", "running")

    def stop(self) -> None:
        self.pipeline.stop_flag.set()
        if self.active:
            self.status = "stopping"

    def info(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "camera_id": self.camera.camera_id,
            "source": self.source,
            "replay": self.replay,
            "stride": self.stride,
            "model": self.model,
            "status": self.status,
            "error": self.error,
            "started": self.started,
            "engine": self.engine,
            "frames_processed": self.pipeline.frames_processed,
            # na żywo: klatki pominięte, bo analiza nie nadążała (zostaje w czasie rzeczywistym)
            "frames_dropped": self.pipeline.source_info.get("dropped", 0),
            # ile razy transmisja na żywo została wznowiona po zerwaniu
            "reconnects": self.reconnects,
        }


SESSIONS: dict[str, Session] = {}
# endpointy `def` działają równolegle w puli wątków – sprawdzenie limitu i dodanie sesji muszą być atomowe
SESSIONS_LOCK = threading.Lock()
STREAM_SCHEMES = ("http://", "https://", "rtsp://", "rtmp://")
VIDEO_SUFFIXES = (".mp4", ".avi", ".mkv", ".mov")


def _camera_source(cam: CameraConfig) -> str:
    """Źródło z konfiguracji kamery: adres strumienia (http/https/rtsp/rtmp) albo nagranie z data/."""
    if "://" in cam.source:
        if not cam.source.lower().startswith(STREAM_SCHEMES):
            raise HTTPException(400, "Dozwolone źródła: http(s)://, rtsp://, rtmp:// albo nagranie z data/")
        return cam.source
    return _data_file(cam.source, DATA_DIR, VIDEO_SUFFIXES)


def _camera_path(camera_id: str, suffix: str) -> Path:
    if not is_valid_id(camera_id):
        raise HTTPException(400, "Niepoprawny identyfikator kamery")
    return CAMERAS_DIR / f"{camera_id}{suffix}"


def _camera(camera_id: str) -> CameraConfig:
    path = _camera_path(camera_id, ".json")
    if not path.exists():
        raise HTTPException(404, f"Brak kamery {camera_id}")
    try:
        return CameraConfig.load(path)
    except (ValueError, OSError) as e:
        raise HTTPException(500, f"Uszkodzona konfiguracja kamery {camera_id}: {e}") from e


def _data_file(rel: str, base: Path, suffixes: tuple[str, ...]) -> str:
    """Ścieżka pliku z danymi – tylko wewnątrz `base` i o dozwolonym rozszerzeniu."""
    try:
        path = (ROOT / rel).resolve()
    except (OSError, ValueError) as e:   # znak NUL, niepoprawna nazwa w Windows
        raise HTTPException(400, "Niepoprawna ścieżka pliku") from e
    if not path.is_relative_to(base.resolve()) or path.suffix.lower() not in suffixes:
        raise HTTPException(400, f"Dozwolone są tylko pliki {', '.join(suffixes)} z {base.relative_to(ROOT).as_posix()}/")
    if not path.is_file():
        raise HTTPException(404, f"Brak pliku: {rel}")
    return str(path)


def _prune_sessions() -> None:
    finished = [s for s in SESSIONS.values() if not s.active]
    for s in sorted(finished, key=lambda s: s.started)[:-MAX_FINISHED_SESSIONS or None]:
        SESSIONS.pop(s.id, None)


def _session(sid: str) -> Session:
    if sid not in SESSIONS:
        raise HTTPException(404, "Brak sesji")
    return SESSIONS[sid]


def _module(sid: str, name: str) -> dict[str, Any]:
    return _session(sid).pipeline.module_snapshot(name)


# --- kamery ---
@app.get("/api/cameras")
def list_cameras():
    out = []
    for p in sorted(CAMERAS_DIR.glob("*.json")):
        try:
            out.append(CameraConfig.load(p).model_dump())
        except (ValueError, OSError):
            # jeden uszkodzony plik nie może zablokować całej listy
            log.warning("Pominięto uszkodzoną konfigurację kamery: %s", p.name, exc_info=True)
    return out


@app.get("/api/cameras/{camera_id}")
def get_camera(camera_id: str):
    return _camera(camera_id).model_dump()


@app.put("/api/cameras/{camera_id}")
def put_camera(camera_id: str, cfg: CameraConfig):
    path = _camera_path(camera_id, ".json")
    if cfg.camera_id != camera_id:
        raise HTTPException(400, "camera_id w treści nie zgadza się z adresem")
    cfg.save(path)
    return cfg.model_dump()


@app.post("/api/homography/check")
def check_homography(h: Homography, camera_id: str | None = None):
    """Błąd kalibracji [m] dla par punktów obraz ↔ mapa (przy 4 punktach zawsze 0 – dodaj więcej).

    Z `camera_id`: dodatkowo strefy kamery (bez "ignore") przeliczone na mapę – podgląd,
    czy pasy trafiają na jezdnie.
    """
    try:
        out: dict[str, Any] = homography_error(h)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    if camera_id:
        cam = _camera(camera_id).model_copy(update={"homography": h})
        zi = ZoneIndex(cam, 1000, 1000)
        out["zones"] = []
        for z in cam.zones:
            if z.type == "ignore":
                continue
            geo = [zi.to_geo((x * 1000, y * 1000)) for x, y in z.polygon]
            # wierzchołki za horyzontem nie mają położenia na mapie – pomijamy je i zaznaczamy to
            out["zones"].append({"id": z.id, "type": z.type, "polygon": [g for g in geo if g is not None],
                                 "beyond_horizon": any(g is None for g in geo)})
    return out


def _open_capture(source: str) -> cv2.VideoCapture:
    """Strumień z limitem czasu otwarcia/odczytu – zawieszone źródło nie blokuje wątku serwera na zawsze."""
    if "://" in source:
        ms = STREAM_TIMEOUT_S * 1000
        return cv2.VideoCapture(source, cv2.CAP_FFMPEG,
                                [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, ms, cv2.CAP_PROP_READ_TIMEOUT_MSEC, ms])
    return cv2.VideoCapture(source)


@app.get("/api/cameras/{camera_id}/snapshot")
def get_snapshot(camera_id: str):
    path = _camera_path(camera_id, ".jpg")
    if not path.exists():
        raise HTTPException(404, "Brak klatki referencyjnej – użyj POST, aby ją pobrać")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "no-cache"})


@app.post("/api/cameras/{camera_id}/snapshot")
def refresh_snapshot(camera_id: str):
    cam = _camera(camera_id)
    if not cam.source:
        raise HTTPException(400, "Kamera nie ma źródła obrazu")
    src = _camera_source(cam)
    last_err = "brak obrazu"
    for _ in range(3):
        try:
            cap = _open_capture(resolve_source(src))
        except Exception as e:  # noqa: BLE001 – yt-dlp zgłasza różne wyjątki (transmisja offline itp.)
            last_err = str(e)[:200]
            time.sleep(2)
            continue
        try:
            ok, frame = cap.read()
        finally:
            cap.release()
        if ok and frame is not None and frame.size:
            # imencode + zamiana pliku: zapis atomowy (GET nie dostanie połowy JPG)
            # i działa też ze ścieżką z polskimi znakami (cv2.imwrite w Windows jej nie zapisze)
            enc_ok, buf = cv2.imencode(".jpg", frame)
            if not enc_ok:
                raise HTTPException(500, "Nie udało się zakodować klatki")
            path = _camera_path(camera_id, ".jpg")
            tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:6]}.tmp")
            tmp.write_bytes(buf.tobytes())
            os.replace(tmp, path)
            return {"width": frame.shape[1], "height": frame.shape[0]}
        time.sleep(2)
    raise HTTPException(502, f"Nie udało się pobrać klatki ze źródła: {last_err}")


@app.get("/api/cameras/{camera_id}/history")
def camera_history(camera_id: str, hours: float = Query(24, gt=0, le=24 * 366), bin_s: int = 300,
                   t_from: float | None = Query(None, alias="from"), t_to: float | None = Query(None, alias="to"),
                   kinds: str = "live"):
    """Historia natężenia kamery ze wszystkich sesji: zakres [from, to) albo ostatnie `hours` godzin."""
    _camera_path(camera_id, ".json")  # walidacja identyfikatora
    if bin_s not in stats_store.ALLOWED_BINS:
        raise HTTPException(400, f"Dozwolone przedziały [s]: {', '.join(map(str, stats_store.ALLOWED_BINS))}")
    if not all(v is None or math.isfinite(v) for v in (t_from, t_to)):
        raise HTTPException(400, "Zakres czasu musi być liczbą skończoną")
    kind_list = tuple(k for k in kinds.split(",") if k in stats_store.KINDS) or ("live",)
    t_to = t_to if t_to is not None else time.time()
    t_from = t_from if t_from is not None else t_to - hours * 3600
    if t_from >= t_to:
        raise HTTPException(400, "Początek zakresu musi być przed końcem")
    if (t_to - t_from) / bin_s > 5000:
        raise HTTPException(400, "Za dużo przedziałów – wybierz dłuższy przedział albo krótszy zakres")
    # aktywne sesje: dopisujemy świeży stan, żeby historia obejmowała też ostatnie sekundy
    for s in list(SESSIONS.values()):
        if s.active and s.camera.camera_id == camera_id:
            s.save_stats()
    recs = stats_store.load(STATS_DIR, camera_id, kind_list)
    return stats_store.history(recs, t_from, t_to, bin_s)


@app.get("/api/models")
def list_models():
    return [{"id": m, "label": MODEL_LABELS.get(m, m), "engine": _engine(m)} for m in _available_models()]


@app.get("/api/videos")
def list_videos():
    def entries(pattern: str):
        return [
            {"path": str(p.relative_to(ROOT)).replace("\\", "/"), "name": p.name, "size_mb": round(p.stat().st_size / 1e6, 1)}
            for p in sorted(DATA_DIR.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
        ]
    return {"videos": entries("videos/*.mp4"), "tracks": entries("out/*.tracks.jsonl")}


# --- sesje analizy ---
class StartSession(BaseModel):
    camera_id: str
    source: str | None = None
    replay: str | None = None
    stride: int = Field(default=2, ge=1, le=30)
    model: str = "yolo26n.pt"


@app.post("/api/sessions")
def start_session(req: StartSession):
    cam = _camera(req.camera_id)
    if req.model not in ALLOWED_MODELS and req.model not in _available_models():
        raise HTTPException(400, f"Dozwolone modele: {', '.join(_available_models())}")
    replay = source = None
    if req.replay:
        replay = _data_file(req.replay, TRACKS_DIR, (".jsonl",))
    elif req.source:
        # z zewnątrz tylko nagrania z data/videos; transmisje wyłącznie z konfiguracji kamery
        source = _data_file(req.source, VIDEOS_DIR, VIDEO_SUFFIXES)
    elif cam.source:
        source = _camera_source(cam)
    else:
        raise HTTPException(400, "Kamera nie ma źródła – wybierz nagranie albo tracki")
    with SESSIONS_LOCK:
        busy = [x for x in SESSIONS.values() if x.active and not x.replay]
        if source and len(busy) >= MAX_VIDEO_SESSIONS:
            raise HTTPException(409, f"Trwa już analiza obrazu (kamera {busy[0].camera.camera_id}) – zatrzymaj ją najpierw")
        _prune_sessions()
        s = Session(uuid.uuid4().hex[:8], cam, source, replay, req.stride, req.model)
        SESSIONS[s.id] = s
    s.thread.start()
    return s.info()


@app.get("/api/sessions")
def list_sessions():
    return [s.info() for s in list(SESSIONS.values())]


@app.get("/api/sessions/{sid}")
def get_session(sid: str):
    return _session(sid).info()


@app.delete("/api/sessions/{sid}")
def stop_session(sid: str):
    s = _session(sid)
    s.stop()
    return s.info()


@app.get("/api/sessions/{sid}/events")
def events(sid: str):
    return _module(sid, "anomalies")


@app.get("/api/sessions/{sid}/tracks")
def tracks(sid: str):
    return _module(sid, "prediction")


@app.get("/api/sessions/{sid}/lanes")
def lanes(sid: str):
    return _module(sid, "lanes")


@app.get("/api/sessions/{sid}/gis")
def gis(sid: str):
    return _module(sid, "gis")


@app.get("/api/sessions/{sid}/stream.mjpg")
def stream(sid: str):
    s = _session(sid)

    # Generator asynchroniczny: nie zajmuje wątku z puli na każdego widza, a rozłączenie
    # klienta przerywa go od razu (CancelledError) – licznik widzów zawsze wraca w `finally`.
    async def gen():
        last = None
        s.add_viewer(1)
        try:
            while s.active:
                jpeg = s.jpeg
                if jpeg is not None and jpeg is not last:
                    last = jpeg
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + last + b"\r\n"
                await asyncio.sleep(0.04)
        finally:
            s.add_viewer(-1)

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.websocket("/ws/sessions/{sid}")
async def ws_session(ws: WebSocket, sid: str):
    await ws.accept()
    if sid not in SESSIONS:
        await ws.close(code=4404)
        return
    s = SESSIONS[sid]
    try:
        while True:
            # snapshot czeka na blokadę wątku analizy – poza pętlą zdarzeń, żeby nie wstrzymywać innych żądań
            snap = await asyncio.to_thread(s.pipeline.snapshot)
            await ws.send_json({"session": s.info(), **snap})
            if not s.active:
                break
            await asyncio.sleep(0.5)
    except WebSocketDisconnect:
        pass


# --- frontend (po `npm run build` w katalogu frontend/) ---
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
