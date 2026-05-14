from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime
from typing import Optional
import numpy as np


class DensityLevel(Enum):
    LOW = "low"           # < 1 person/m²
    MEDIUM = "medium"     # 1–2 persons/m²
    HIGH = "high"         # 2–4 persons/m²
    CRITICAL = "critical" # > 4 persons/m²


class PanicStatus(Enum):
    NORMAL = "normal"
    SUSPICIOUS = "suspicious"
    PANIC = "panic"


class RiskLevel(Enum):
    SAFE = "safe"         # 0–25%
    WARNING = "warning"   # 26–50%
    DANGER = "danger"     # 51–75%
    CRITICAL = "critical" # 76–100%


class DataQuality(Enum):
    HIGH = "high"
    LOW = "low"


@dataclass
class Frame:
    camera_id: str
    timestamp: datetime
    data: np.ndarray          # HxWx3 BGR


@dataclass
class ProcessedFrame(Frame):
    resized: np.ndarray = field(default=None)  # model input size


@dataclass
class DensityResult:
    person_count: int
    density_per_m2: float
    level: DensityLevel
    heatmap: np.ndarray       # HxW float32


@dataclass
class PanicResult:
    status: PanicStatus
    motion_magnitude_mean: float
    motion_direction_variance: float
    fall_detected: bool


@dataclass
class EventMetadata:
    location: str
    expected_capacity: int
    area_m2: float
    entry_exit_points: list
    start_time: datetime


@dataclass
class RiskReport:
    timestamp: datetime
    camera_id: str
    risk_score: float         # 0.0–1.0
    risk_level: RiskLevel
    density: DensityResult
    panic: PanicResult
    alert_message: str
    data_quality: DataQuality = DataQuality.HIGH


@dataclass
class AlertRecord:
    channel: str              # "sms" | "email" | "alarm" | "dashboard"
    sent_at: datetime
    success: bool
    error: Optional[str] = None


@dataclass
class SystemConfig:
    fps: int
    yolo_weights: str
    behaviour_model: str
    risk_model: str
    blur_faces: bool
    alert_channels: list
    alert_threshold: str
    confidence_threshold: float = 0.5
