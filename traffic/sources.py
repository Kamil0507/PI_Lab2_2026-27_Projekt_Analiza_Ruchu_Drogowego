"""Rozwiązywanie źródeł obrazu: plik, RTSP/HLS/MJPEG albo link do transmisji YouTube.

Link YouTube (youtube.com/watch?v=..., youtu.be/...) jest zamieniany przez yt-dlp
na bezpośredni adres strumienia HLS, który czyta OpenCV. Adres HLS wygasa
po kilku godzinach, więc rozwiązujemy go przy każdym starcie sesji.
"""
from __future__ import annotations

import re

YOUTUBE_RE = re.compile(r"(youtube\.com/(watch|live)|youtu\.be/)")


def is_youtube(source: str) -> bool:
    return bool(YOUTUBE_RE.search(source))


def resolve_source(source: str, max_height: int = 720) -> str:
    if not is_youtube(source):
        return source
    import yt_dlp

    opts = {"quiet": True, "no_warnings": True, "format": f"best[height<={max_height}]/best"}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(source, download=False)
    if info.get("live_status") not in (None, "is_live", "was_live", "not_live"):
        raise RuntimeError(f"Transmisja niedostępna: {info.get('live_status')}")
    return info["url"]
