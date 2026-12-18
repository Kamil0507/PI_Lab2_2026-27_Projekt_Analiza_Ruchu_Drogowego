from .anomalies import AnomalyModule
from .base import AnalysisModule
from .gis import GisModule
from .lanes import LaneModule
from .prediction import PredictionModule

ALL_MODULES: list[type[AnalysisModule]] = [PredictionModule, AnomalyModule, LaneModule, GisModule]

__all__ = ["ALL_MODULES", "AnalysisModule", "AnomalyModule", "GisModule", "LaneModule", "PredictionModule"]
