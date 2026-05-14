"""
Pipeline orchestration — coordinates all agents for continuous crowd safety monitoring.

Requirements: 7.1, 7.2, 7.3, 7.4, 7.5, 7.6, 1.5, 1.6, 6.1, 11.2
"""

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Optional

import numpy as np

from src.alerts import EmergencyAlertAgent
from src.density import CrowdDensityAgent
from src.ingestion import VideoIngestionService
from src.models import (
    DataQuality,
    DensityLevel,
    DensityResult,
    EventMetadata,
    PanicResult,
    PanicStatus,
    RiskLevel,
    RiskReport,
    SystemConfig,
)
from src.panic import PanicDetectionAgent
from src.preprocessor import FramePreprocessor
from src.risk import RiskPredictionAgent

logger = logging.getLogger(__name__)

# Seconds of no frames before a stream-down alert is dispatched (req 1.6)
_STREAM_DOWN_THRESHOLD = 30.0


def _make_stream_down_report(event_meta: EventMetadata) -> RiskReport:
    """Build a safe-default RiskReport for a stream-down alert."""
    safe_density = DensityResult(
        person_count=0,
        density_per_m2=0.0,
        level=DensityLevel.LOW,
        heatmap=np.zeros((1, 1), dtype=np.float32),
    )
    safe_panic = PanicResult(
        status=PanicStatus.NORMAL,
        motion_magnitude_mean=0.0,
        motion_direction_variance=0.0,
        fall_detected=False,
    )
    return RiskReport(
        timestamp=datetime.now(timezone.utc),
        camera_id="",
        risk_score=1.0,
        risk_level=RiskLevel.CRITICAL,
        density=safe_density,
        panic=safe_panic,
        alert_message="Video stream unavailable",
        data_quality=DataQuality.LOW,
    )


def run_monitoring_pipeline(
    source: str,
    event_meta: EventMetadata,
    config: SystemConfig,
    dashboard=None,
) -> None:
    """Run the crowd safety monitoring pipeline until the stream ends or fails.

    Initialises all six components, then loops: ingest → preprocess →
    density + panic (parallel) → risk → dashboard → alert.

    Args:
        source:     RTSP URL, local file path, or webcam device index as string.
        event_meta: Event context (location, capacity, area, gates, start time).
        config:     System configuration (FPS, model paths, channels, etc.).
        dashboard:  Optional dashboard object with an ``update(report)`` method.
                    When None, dashboard updates are skipped.
    """
    # --- Initialise all components (req 7.1) ---
    ingestor = VideoIngestionService(source, fps_target=config.fps)
    preprocessor = FramePreprocessor()
    density_agent = CrowdDensityAgent(
        model_path=config.yolo_weights,
        confidence_threshold=config.confidence_threshold,
    )
    panic_agent = PanicDetectionAgent(model_path=config.behaviour_model)
    risk_agent = RiskPredictionAgent(model_path=config.risk_model)
    alert_agent = EmergencyAlertAgent(config.alert_channels)

    ingestor.start()

    prev_frame = None
    last_frame_time: Optional[float] = time.monotonic()
    stream_down_alerted = False

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            while ingestor.is_running():
                frame = ingestor.get_frame()

                # --- Handle None frame (req 7.4) ---
                if frame is None:
                    now = time.monotonic()

                    # Check if stream has been down > 30 seconds (req 1.6)
                    if last_frame_time is not None:
                        elapsed = now - last_frame_time
                        if elapsed > _STREAM_DOWN_THRESHOLD and not stream_down_alerted:
                            logger.warning(
                                "Stream unavailable for %.1f seconds — dispatching stream-down alert.",
                                elapsed,
                            )
                            stream_down_report = _make_stream_down_report(event_meta)
                            alert_agent.evaluate_and_alert(stream_down_report)
                            stream_down_alerted = True

                    time.sleep(0.05)
                    continue

                # Successful frame — reset stream-down tracking
                last_frame_time = time.monotonic()
                stream_down_alerted = False

                # --- Preprocess (req 7.2) ---
                logger.debug("Pipeline: preprocessing frame camera_id=%s", frame.camera_id)
                processed = preprocessor.preprocess(frame, blur_faces=config.blur_faces)

                # --- Parallel density + panic (req 7.3, 12.3) ---
                logger.debug("Pipeline: running density+panic agents")
                density_future = executor.submit(
                    density_agent.analyze, processed, event_meta.area_m2
                )

                # Pass prev_frame only from the second frame onward (req 7.6)
                if prev_frame is not None:
                    panic_future = executor.submit(
                        panic_agent.analyze, processed, prev_frame
                    )
                else:
                    panic_future = executor.submit(panic_agent.analyze, processed, None)

                density_result = density_future.result()
                panic_result = panic_future.result()
                logger.debug(
                    "Pipeline: density=%s persons=%d panic=%s",
                    density_result.level.value,
                    density_result.person_count,
                    panic_result.status.value,
                )

                # --- Risk prediction ---
                try:
                    report = risk_agent.predict(density_result, panic_result, event_meta)
                    logger.info(
                        "Pipeline: risk=%s score=%.2f persons=%d",
                        report.risk_level.value,
                        report.risk_score,
                        density_result.person_count,
                    )
                except Exception as exc:
                    logger.error("RiskPredictionAgent failed: %s", exc)
                    prev_frame = processed
                    continue

                # --- Dashboard update (req 7.5) ---
                if dashboard is not None:
                    try:
                        dashboard.update(report)
                    except Exception as exc:
                        logger.error("Dashboard update failed: %s", exc)

                # --- Alert on DANGER or CRITICAL (req 6.1) ---
                if report.risk_level in (RiskLevel.DANGER, RiskLevel.CRITICAL):
                    alert_agent.evaluate_and_alert(report)

                # --- Maintain prev_frame reference (req 7.6) ---
                prev_frame = processed

    except Exception as exc:
        logger.critical("Pipeline encountered a fatal error: %s", exc, exc_info=True)
    finally:
        ingestor.stop()

    # --- Graceful halt after retries exhausted (req 11.2) ---
    if not ingestor.is_running():
        logger.critical(
            "VideoIngestionService halted for source=%s — all reconnection retries exhausted.",
            source,
        )
