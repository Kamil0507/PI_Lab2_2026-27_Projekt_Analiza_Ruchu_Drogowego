"""Interfejs modułu analitycznego.

Każdy moduł:
  * dostaje kolejne klatki (`on_frame`) i może zwrócić nowe zdarzenia,
  * na żądanie zwraca bieżący stan/statystyki (`snapshot`) – to idzie do API.
Moduły nie znają się nawzajem i nie dotykają obrazu – tylko `FrameResult`.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from ..contracts import Event, FrameResult
from ..zones import ZoneIndex


class AnalysisModule(ABC):
    name: str = "module"

    def __init__(self, zones: ZoneIndex):
        self.zones = zones

    @abstractmethod
    def on_frame(self, frame: FrameResult) -> list[Event]:
        ...

    @abstractmethod
    def snapshot(self) -> dict[str, Any]:
        ...
