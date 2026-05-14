# Design Document: AI Multimodal Crowd Safety Monitoring System

## Overview

An AI-powered multimodal system that monitors crowd behaviour in real time using CCTV footage, crowd density data, and event metadata. The system detects dangerous situations (overcrowding, panic movement, stampede risk) through a pipeline of specialized agents and automatically alerts authorities via multiple channels.

The system is composed of four cooperative agents — Crowd Density, Panic Detection, Risk Prediction, and Emergency Alert — orchestrated by a central pipeline that ingests video streams and sensor data, processes them in parallel where possible, and surfaces results on a live dashboard.

The architecture is designed for both local deployment (single-camera, on-premise) and cloud-scale deployment (multi-camera, distributed), with optional advanced features such as face blurring, drone camera support, and safe exit route suggestion.

## Architecture

```mermaid
graph TD
    subgraph Inputs
        CAM[CCTV Camera / Video Feed]
        SENSOR[Optional Sensors\nTemp / Sound]
        EVENT[Event Metadata\nLocation / Capacity / Gates]
    end

    subgraph Pipeline
        INGEST[Video Ingestion Service]
        FRAME[Frame Preprocessor\nOpenCV]
        CDA[Crowd Density Agent\nYOLOv8]
        PDA[Panic Detection Agent\nOptical Flow + Pose]
        RPA[Risk Prediction Agent\nML Classifier]
        EAA[Emergency Alert Agent]
    end

    subgraph Outputs
        DASH[Streamlit Dashboard]
        SMS[SMS Alert - Twilio]
        EMAIL[Email Notification]
        ALARM[Alarm Trigger]
    end

    CAM --> INGEST
    SENSOR --> RPA
    EVENT --> RPA
    INGEST --> FRAME
    FRAME --> CDA
    FRAME --> PDA
    CDA --> RPA
    PDA --> RPA
    RPA --> EAA
    RPA --> DASH
    CDA --> DASH
    PDA --> DASH
    EAA --> SMS
    EAA --> EMAIL
    EAA --> ALARM
```

## Sequence Diagrams

### Main Processing Flow (per frame batch)

```mermaid
sequenceDiagram
    participant VS as VideoStream
    participant FP as FramePreprocessor
    participant CDA as CrowdDensityAgent
    participant PDA as PanicDetectionAgent
    participant RPA as RiskPredictionAgent
    participant EAA as EmergencyAlertAgent
    participant DASH as Dashboard

    VS->>FP: raw_frame(frame_id, timestamp)
    FP->>CDA: preprocessed_frame
    FP->>PDA: preprocessed_frame
    CDA-->>RPA: DensityResult(level, heatmap, count)
    PDA-->>RPA: PanicResult(status, motion_vectors)
    RPA->>RPA: compute_risk_score(density, panic, event_meta)
    RPA-->>DASH: RiskReport(score, level, heatmap)
    alt risk_level >= DANGER
        RPA->>EAA: trigger_alert(RiskReport)
        EAA-->>SMS: send_sms(alert_message)
        EAA-->>DASH: push_alert_notification
    end
```

## Components and Interfaces

### VideoIngestionService

**Purpose**: Capture and buffer frames from CCTV streams (RTSP, file, or webcam).

**Interface**:
```python
class VideoIngestionService:
    def __init__(self, source: str, fps_target: int = 5) -> None: ...
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def get_frame(self) -> Optional[Frame]: ...
```

**Responsibilities**:
- Connect to RTSP/file/webcam sources
- Decode and buffer frames at configurable FPS
- Emit `Frame` objects with timestamp and camera ID

### FramePreprocessor

**Purpose**: Resize, normalise, and optionally blur faces before passing frames to agents.

**Interface**:
```python
class FramePreprocessor:
    def preprocess(self, frame: Frame, blur_faces: bool = False) -> ProcessedFrame: ...
```

### CrowdDensityAgent

**Purpose**: Detect persons in a frame, count them, compute density, and generate a heatmap.

**Interface**:
```python
class CrowdDensityAgent:
    def analyze(self, frame: ProcessedFrame, area_m2: float) -> DensityResult: ...
```

**Responsibilities**:
- Run YOLOv8 person detection
- Count bounding boxes
- Compute people/m² given known area
- Generate density heatmap via Gaussian kernel

### PanicDetectionAgent

**Purpose**: Identify abnormal crowd movement patterns indicating panic or aggression.

**Interface**:
```python
class PanicDetectionAgent:
    def analyze(self, current_frame: ProcessedFrame, prev_frame: ProcessedFrame) -> PanicResult: ...
```

**Responsibilities**:
- Compute dense optical flow (Farneback)
- Extract motion magnitude and direction variance
- Run pose estimation to detect falls
- Classify behaviour via trained model

### RiskPredictionAgent

**Purpose**: Fuse density and panic signals with event metadata to produce a risk score.

**Interface**:
```python
class RiskPredictionAgent:
    def predict(self, density: DensityResult, panic: PanicResult, event: EventMetadata) -> RiskReport: ...
```

### EmergencyAlertAgent

**Purpose**: Dispatch alerts through configured channels when risk exceeds threshold.

**Interface**:
```python
class EmergencyAlertAgent:
    def evaluate_and_alert(self, report: RiskReport) -> list[AlertRecord]: ...
```

## Data Models

```python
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

@dataclass
class Frame:
    camera_id: str
    timestamp: datetime
    data: np.ndarray          # HxWx3 BGR

@dataclass
class ProcessedFrame(Frame):
    resized: np.ndarray       # model input size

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
    entry_exit_points: list[str]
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

@dataclass
class AlertRecord:
    channel: str              # "sms" | "email" | "alarm" | "dashboard"
    sent_at: datetime
    success: bool
    error: Optional[str] = None
```

## Algorithmic Pseudocode

### Main Orchestration Loop

```pascal
ALGORITHM run_monitoring_pipeline(source, event_meta, config)
INPUT: source (RTSP URL or file path), event_meta: EventMetadata, config: SystemConfig
OUTPUT: continuous RiskReport stream

BEGIN
  ingestor ← VideoIngestionService(source, fps_target=config.fps)
  density_agent ← CrowdDensityAgent(model_path=config.yolo_weights)
  panic_agent ← PanicDetectionAgent(model_path=config.behaviour_model)
  risk_agent ← RiskPredictionAgent(model_path=config.risk_model)
  alert_agent ← EmergencyAlertAgent(config.alert_channels)
  preprocessor ← FramePreprocessor()

  ingestor.start()
  prev_frame ← None

  WHILE ingestor.is_running() DO
    ASSERT ingestor.is_connected()

    frame ← ingestor.get_frame()
    IF frame IS None THEN CONTINUE END IF

    processed ← preprocessor.preprocess(frame, blur_faces=config.blur_faces)

    // Parallel agent execution
    density_result ← density_agent.analyze(processed, event_meta.area_m2)
    IF prev_frame IS NOT None THEN
      panic_result ← panic_agent.analyze(processed, prev_frame)
    ELSE
      panic_result ← PanicResult(status=NORMAL, ...)
    END IF

    report ← risk_agent.predict(density_result, panic_result, event_meta)

    dashboard.update(report)

    IF report.risk_level IN [DANGER, CRITICAL] THEN
      alert_agent.evaluate_and_alert(report)
    END IF

    prev_frame ← processed
  END WHILE

  ingestor.stop()
END
```

### Crowd Density Analysis

```pascal
ALGORITHM analyze_density(frame, area_m2, yolo_model)
INPUT: frame: ProcessedFrame, area_m2: float (> 0), yolo_model
OUTPUT: DensityResult

PRECONDITIONS:
  - frame.data is non-null, shape (H, W, 3)
  - area_m2 > 0
  - yolo_model is loaded

POSTCONDITIONS:
  - result.person_count >= 0
  - result.density_per_m2 = result.person_count / area_m2
  - result.level correctly reflects density thresholds
  - result.heatmap.shape = (H, W)

BEGIN
  detections ← yolo_model.predict(frame.data, classes=[0])  // class 0 = person
  bboxes ← [d.bbox for d IN detections IF d.confidence >= CONF_THRESHOLD]

  person_count ← len(bboxes)
  density ← person_count / area_m2

  level ← classify_density(density)
  heatmap ← generate_gaussian_heatmap(bboxes, frame.data.shape)

  RETURN DensityResult(person_count, density, level, heatmap)
END

ALGORITHM classify_density(density_per_m2)
BEGIN
  IF density_per_m2 < 1.0 THEN RETURN LOW
  ELSE IF density_per_m2 < 2.0 THEN RETURN MEDIUM
  ELSE IF density_per_m2 < 4.0 THEN RETURN HIGH
  ELSE RETURN CRITICAL
  END IF
END
```

### Panic Detection Analysis

```pascal
ALGORITHM analyze_panic(current_frame, prev_frame, behaviour_model)
INPUT: current_frame, prev_frame: ProcessedFrame
OUTPUT: PanicResult

PRECONDITIONS:
  - current_frame and prev_frame have identical spatial dimensions
  - behaviour_model is loaded

POSTCONDITIONS:
  - result.status ∈ {NORMAL, SUSPICIOUS, PANIC}
  - result.motion_magnitude_mean >= 0
  - result.fall_detected is boolean

LOOP INVARIANT (optical flow grid):
  - All processed grid cells have valid flow vectors

BEGIN
  flow ← compute_farneback_optical_flow(prev_frame.data, current_frame.data)
  magnitude, angle ← cartesian_to_polar(flow[..., 0], flow[..., 1])

  mag_mean ← mean(magnitude)
  dir_variance ← variance(angle)

  fall_detected ← detect_falls_via_pose(current_frame.data)

  features ← [mag_mean, dir_variance, fall_detected]
  raw_class ← behaviour_model.predict(features)

  status ← map_class_to_panic_status(raw_class)

  RETURN PanicResult(status, mag_mean, dir_variance, fall_detected)
END
```

### Risk Score Computation

```pascal
ALGORITHM predict_risk(density_result, panic_result, event_meta, risk_model)
INPUT: density_result: DensityResult, panic_result: PanicResult, event_meta: EventMetadata
OUTPUT: RiskReport

PRECONDITIONS:
  - density_result and panic_result are valid (not None)
  - event_meta.expected_capacity > 0
  - risk_model is loaded

POSTCONDITIONS:
  - 0.0 <= report.risk_score <= 1.0
  - report.risk_level correctly maps from risk_score
  - report.alert_message is non-empty string

BEGIN
  occupancy_ratio ← density_result.person_count / event_meta.expected_capacity

  feature_vector ← [
    density_result.density_per_m2,
    encode_density_level(density_result.level),
    encode_panic_status(panic_result.status),
    panic_result.motion_magnitude_mean,
    panic_result.motion_direction_variance,
    float(panic_result.fall_detected),
    occupancy_ratio
  ]

  risk_score ← risk_model.predict_proba(feature_vector)[1]  // P(dangerous)
  risk_level ← classify_risk_level(risk_score)
  message ← build_alert_message(risk_level, density_result, panic_result, event_meta)

  RETURN RiskReport(timestamp=now(), risk_score, risk_level, density_result, panic_result, message)
END

ALGORITHM classify_risk_level(score)
BEGIN
  IF score <= 0.25 THEN RETURN SAFE
  ELSE IF score <= 0.50 THEN RETURN WARNING
  ELSE IF score <= 0.75 THEN RETURN DANGER
  ELSE RETURN CRITICAL
  END IF
END
```

## Key Functions with Formal Specifications

### `generate_gaussian_heatmap(bboxes, frame_shape)`

```python
def generate_gaussian_heatmap(
    bboxes: list[tuple[int, int, int, int]],
    frame_shape: tuple[int, int]
) -> np.ndarray:
```

**Preconditions:**
- `frame_shape` is `(H, W)` with `H > 0` and `W > 0`
- Each bbox is `(x1, y1, x2, y2)` with `0 <= x1 < x2 <= W` and `0 <= y1 < y2 <= H`

**Postconditions:**
- Returns `ndarray` of shape `(H, W)` with dtype `float32`
- All values in `[0.0, 1.0]` after normalisation
- Peaks located at centroid of each bounding box

**Loop Invariant:** For each processed bbox, the heatmap accumulation remains non-negative.

### `compute_farneback_optical_flow(prev, curr)`

```python
def compute_farneback_optical_flow(
    prev: np.ndarray,
    curr: np.ndarray
) -> np.ndarray:
```

**Preconditions:**
- `prev.shape == curr.shape`
- Both arrays are single-channel (grayscale) `uint8`

**Postconditions:**
- Returns flow array of shape `(H, W, 2)` with dtype `float32`
- `flow[y, x]` is the `(dx, dy)` displacement vector at pixel `(x, y)`

### `EmergencyAlertAgent.evaluate_and_alert(report)`

```python
def evaluate_and_alert(self, report: RiskReport) -> list[AlertRecord]:
```

**Preconditions:**
- `report.risk_level` is a valid `RiskLevel` enum value
- At least one alert channel is configured

**Postconditions:**
- Returns one `AlertRecord` per configured channel
- Each record has `sent_at` timestamp set
- If channel dispatch fails, `record.success = False` and `record.error` is non-empty
- No exception is raised (errors are captured in records)

## Example Usage

```python
from datetime import datetime
from pipeline import run_monitoring_pipeline
from models import EventMetadata, SystemConfig

event = EventMetadata(
    location="Stadium Gate 2",
    expected_capacity=5000,
    area_m2=2000.0,
    entry_exit_points=["Gate 1", "Gate 2", "Gate 3"],
    start_time=datetime(2025, 8, 1, 18, 0)
)

config = SystemConfig(
    fps=5,
    yolo_weights="weights/yolov8n.pt",
    behaviour_model="weights/panic_classifier.pkl",
    risk_model="weights/risk_rf.pkl",
    blur_faces=True,
    alert_channels=["sms", "email", "dashboard"],
    alert_threshold="danger"
)

# Start monitoring from RTSP stream
run_monitoring_pipeline(
    source="rtsp://192.168.1.10:554/stream1",
    event_meta=event,
    config=config
)

# Or from a recorded video file
run_monitoring_pipeline(
    source="recordings/event_2025_07_31.mp4",
    event_meta=event,
    config=config
)
```

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Density classification is exhaustive and mutually exclusive

*For any* non-negative density value (persons/m²), `classify_density` must return exactly one `DensityLevel` value, and the returned level must correspond to the correct threshold band (LOW < 1, MEDIUM 1–2, HIGH 2–4, CRITICAL > 4).

**Validates: Requirements 3.3**

### Property 2: Risk score is always in [0.0, 1.0]

*For any* valid combination of DensityResult, PanicResult, and EventMetadata, the `risk_score` in the produced RiskReport must lie in the closed interval `[0.0, 1.0]`.

**Validates: Requirements 5.1**

### Property 3: Risk level correctly maps from score

*For any* `risk_score` in `[0.0, 1.0]`, `classify_risk_level` must return SAFE when score ≤ 0.25, WARNING when 0.25 < score ≤ 0.50, DANGER when 0.50 < score ≤ 0.75, and CRITICAL when score > 0.75. The mapping must be exhaustive and mutually exclusive.

**Validates: Requirements 5.2**

### Property 4: Density is consistent with person count and area

*For any* `person_count >= 0` and `area_m2 > 0`, the `density_per_m2` field in the returned DensityResult must equal `person_count / area_m2` within floating-point tolerance (< 1e-6).

**Validates: Requirements 3.2**

### Property 5: Alert agent never raises — all errors captured in records

*For any* RiskReport (including those with edge-case or malformed data), `EmergencyAlertAgent.evaluate_and_alert` must return a list of AlertRecord objects without raising an unhandled exception, and every record must have a non-null `sent_at` timestamp.

**Validates: Requirements 6.6**

### Property 6: Heatmap shape matches frame shape and values are normalised

*For any* set of bounding boxes and frame shape `(H, W)` with `H > 0` and `W > 0`, `generate_gaussian_heatmap` must return an ndarray of shape `(H, W)` with all values in `[0.0, 1.0]`.

**Validates: Requirements 3.4**

### Property 7: Frame metadata is preserved through preprocessing

*For any* Frame with a given `camera_id` and `timestamp`, the ProcessedFrame returned by `FramePreprocessor.preprocess` must carry the identical `camera_id` and `timestamp` values.

**Validates: Requirements 2.3**

### Property 8: Optical flow metrics are mathematically consistent

*For any* pair of ProcessedFrames with identical spatial dimensions, the `motion_magnitude_mean` in the returned PanicResult must equal the mean of the per-pixel optical flow magnitudes, and `motion_direction_variance` must equal the variance of the per-pixel flow angles.

**Validates: Requirements 4.2, 4.3**

### Property 9: Alert channel coverage is complete

*For any* EmergencyAlertAgent configured with N channels, a call to `evaluate_and_alert` must return exactly N AlertRecords — one per channel — regardless of whether individual dispatches succeed or fail.

**Validates: Requirements 6.2, 6.3**

### Property 10: Confidence threshold filtering is respected

*For any* set of detections with varying confidence scores and a configured threshold T, the `person_count` in the DensityResult must equal the number of detections whose confidence is ≥ T.

**Validates: Requirements 3.5**

### Property 11: Graceful degradation on model failure

*For any* agent (CrowdDensityAgent, PanicDetectionAgent) whose underlying model is configured to raise an exception, the agent must return a safe default result (person_count = 0 or status = NORMAL respectively) without propagating the exception, and the subsequent RiskReport must carry `data_quality = LOW`.

**Validates: Requirements 11.1, 11.3**

### Property 12: Risk report is always pushed to dashboard

*For any* frame processed by the Pipeline that produces a RiskReport, the Dashboard update function must be called exactly once with that report.

**Validates: Requirements 7.5**

### Property 13: Alert triggered for all DANGER and CRITICAL reports

*For any* RiskReport whose `risk_level` is DANGER or CRITICAL, the Pipeline must invoke `EmergencyAlertAgent.evaluate_and_alert` with that report.

**Validates: Requirements 6.1**

### Property 14: Occupancy ratio is mathematically consistent

*For any* `person_count >= 0` and `expected_capacity > 0`, the `occupancy_ratio` used in the risk feature vector must equal `person_count / expected_capacity` within floating-point tolerance (< 1e-6).

**Validates: Requirements 5.4**

## Error Handling

### Video Stream Disconnection

**Condition**: RTSP stream drops or file ends unexpectedly.
**Response**: `VideoIngestionService.get_frame()` returns `None`; pipeline skips the frame and logs a warning.
**Recovery**: Automatic reconnection with exponential backoff (max 5 retries); alert sent if stream is down > 30 seconds.

### Model Inference Failure

**Condition**: YOLOv8 or behaviour model raises an exception (OOM, corrupt frame).
**Response**: Agent catches the exception, returns a safe default result (`DensityResult` with count=0, `PanicResult` with status=NORMAL).
**Recovery**: Logs error with frame ID; pipeline continues with degraded data; risk agent flags `data_quality=LOW` in report.

### Alert Dispatch Failure

**Condition**: Twilio API timeout, email server unreachable.
**Response**: `AlertRecord.success = False`, error message captured.
**Recovery**: Retry up to 3 times with 5-second delay; fallback to next available channel; dashboard alert always attempted last as guaranteed local channel.

### Overcapacity / Invalid Event Metadata

**Condition**: `area_m2 <= 0` or `expected_capacity <= 0`.
**Response**: `RiskPredictionAgent.predict()` raises `ValueError` with descriptive message.
**Recovery**: Caller must validate `EventMetadata` before starting pipeline.

## Testing Strategy

### Unit Testing Approach

Each agent is tested in isolation with mocked dependencies:
- `CrowdDensityAgent`: mock YOLOv8 detections, verify density calculation and heatmap shape
- `PanicDetectionAgent`: synthetic optical flow arrays, verify magnitude/variance computation
- `RiskPredictionAgent`: fixed feature vectors, verify score-to-level mapping
- `EmergencyAlertAgent`: mock Twilio/email clients, verify retry logic and record creation

### Property-Based Testing Approach

**Property Test Library**: `hypothesis`

Key properties to test:
- For any `person_count >= 0` and `area_m2 > 0`, `density_per_m2 = person_count / area_m2` and level classification is consistent
- For any `risk_score` in `[0.0, 1.0]`, `classify_risk_level` returns a valid `RiskLevel`
- For any valid `Frame`, `FramePreprocessor.preprocess()` returns a `ProcessedFrame` with correct output shape
- Alert agent always returns a list (never raises) for any `RiskReport`

### Integration Testing Approach

- End-to-end test using a short pre-recorded video clip with known crowd counts
- Verify that a video with simulated high-density frames triggers `CRITICAL` risk and dispatches alerts
- Multi-camera test: two simultaneous streams processed independently, results merged on dashboard

## Performance Considerations

- Target latency: < 500ms per frame at 5 FPS on a single GPU (NVIDIA T4 or better)
- YOLOv8n (nano) recommended for edge deployment; YOLOv8m for higher accuracy on server
- Frame preprocessing and agent inference can be parallelised using `concurrent.futures.ThreadPoolExecutor`
- Heatmap generation is CPU-bound; use NumPy vectorised operations (no Python loops)
- Dashboard updates throttled to 2 FPS to reduce WebSocket overhead

## Security Considerations

- Face blurring applied before any frame is stored or transmitted (GDPR compliance)
- RTSP streams authenticated with credentials stored in environment variables (not hardcoded)
- Alert channels (Twilio, email) use API keys from environment; never logged
- Dashboard access protected by authentication (Streamlit `st.secrets` or reverse proxy with auth)
- No raw video frames stored by default; only anonymised heatmaps and metadata persisted

## Dependencies

| Library | Version | Purpose |
|---|---|---|
| `ultralytics` | >=8.0 | YOLOv8 person detection |
| `opencv-python` | >=4.8 | Frame capture, optical flow, preprocessing |
| `torch` / `torchvision` | >=2.0 | Deep learning inference backend |
| `scikit-learn` | >=1.3 | Risk prediction Random Forest model |
| `numpy` | >=1.24 | Numerical operations, heatmap generation |
| `pandas` | >=2.0 | Historical analytics, event metadata |
| `streamlit` | >=1.30 | Live dashboard |
| `twilio` | >=8.0 | SMS alert dispatch |
| `mediapipe` | >=0.10 | Pose estimation for fall detection |
| `hypothesis` | >=6.0 | Property-based testing |
| `pytest` | >=7.0 | Unit and integration testing |
