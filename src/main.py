"""
Entry point for the AI Crowd Safety Monitoring System.

Reads configuration from environment variables (with optional JSON config file
override via CONFIG_FILE env var), validates EventMetadata, and starts the
monitoring pipeline.

Requirements: 10.1, 10.2, 10.4, 11.4
"""

import json
import logging
import os
import sys
from datetime import datetime, timezone
from typing import Any

from src.models import EventMetadata, SystemConfig
from src.pipeline import run_monitoring_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)


def _load_config_file(path: str) -> dict[str, Any]:
    """Load a JSON config file and return its contents as a dict."""
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Could not load config file %s: %s", path, exc)
        return {}


def _get(env_key: str, file_cfg: dict, default: Any = None) -> Any:
    """Return env var if set, else file config value, else default.

    Environment variables always take precedence over the config file.
    """
    val = os.environ.get(env_key)
    if val is not None:
        return val
    return file_cfg.get(env_key, default)


def build_config(file_cfg: dict | None = None) -> tuple[str, EventMetadata, SystemConfig]:
    """Build source, EventMetadata, and SystemConfig from env vars / config file.

    Returns:
        (source, event_meta, config)

    Raises:
        ValueError: if required env vars are missing or EventMetadata is invalid.
    """
    if file_cfg is None:
        file_cfg = {}

    # --- Required ---
    source = _get("VIDEO_SOURCE", file_cfg)
    if not source:
        raise ValueError("VIDEO_SOURCE environment variable is required.")

    raw_capacity = _get("EVENT_CAPACITY", file_cfg)
    if raw_capacity is None:
        raise ValueError("EVENT_CAPACITY environment variable is required.")
    try:
        expected_capacity = int(raw_capacity)
    except (TypeError, ValueError):
        raise ValueError(f"EVENT_CAPACITY must be an integer, got: {raw_capacity!r}")

    raw_area = _get("EVENT_AREA_M2", file_cfg)
    if raw_area is None:
        raise ValueError("EVENT_AREA_M2 environment variable is required.")
    try:
        area_m2 = float(raw_area)
    except (TypeError, ValueError):
        raise ValueError(f"EVENT_AREA_M2 must be a float, got: {raw_area!r}")

    # --- Validate EventMetadata fields (req 11.4) ---
    if area_m2 <= 0:
        raise ValueError(f"EVENT_AREA_M2 must be > 0, got {area_m2}")
    if expected_capacity <= 0:
        raise ValueError(f"EVENT_CAPACITY must be > 0, got {expected_capacity}")

    # --- Optional with defaults ---
    camera_id = _get("CAMERA_ID", file_cfg, "cam-0")

    raw_fps = _get("FPS_TARGET", file_cfg, "5")
    try:
        fps = int(raw_fps)
    except (TypeError, ValueError):
        fps = 5

    yolo_weights = _get("YOLO_WEIGHTS", file_cfg, "weights/yolov8n.pt")
    behaviour_model = _get("BEHAVIOUR_MODEL", file_cfg, "weights/panic_classifier.pkl")
    risk_model = _get("RISK_MODEL", file_cfg, "weights/risk_rf.pkl")

    raw_blur = _get("BLUR_FACES", file_cfg, "false")
    blur_faces = str(raw_blur).lower() in ("1", "true", "yes")

    raw_channels = _get("ALERT_CHANNELS", file_cfg, "dashboard")
    alert_channels = [ch.strip() for ch in str(raw_channels).split(",") if ch.strip()]

    alert_threshold = _get("ALERT_THRESHOLD", file_cfg, "danger")

    location = _get("EVENT_LOCATION", file_cfg, "Unknown")

    raw_entry_exit = _get("EVENT_ENTRY_EXIT_POINTS", file_cfg, "")
    entry_exit_points = [p.strip() for p in str(raw_entry_exit).split(",") if p.strip()]

    raw_start_time = _get("EVENT_START_TIME", file_cfg)
    if raw_start_time:
        try:
            start_time = datetime.fromisoformat(str(raw_start_time))
        except ValueError:
            logger.warning("Invalid EVENT_START_TIME %r — using current time.", raw_start_time)
            start_time = datetime.now(timezone.utc)
    else:
        start_time = datetime.now(timezone.utc)

    event_meta = EventMetadata(
        location=location,
        expected_capacity=expected_capacity,
        area_m2=area_m2,
        entry_exit_points=entry_exit_points,
        start_time=start_time,
    )

    config = SystemConfig(
        fps=fps,
        yolo_weights=yolo_weights,
        behaviour_model=behaviour_model,
        risk_model=risk_model,
        blur_faces=blur_faces,
        alert_channels=alert_channels,
        alert_threshold=alert_threshold,
    )

    return source, event_meta, config


def main() -> None:
    """Parse config, validate, and start the monitoring pipeline."""
    # Load optional JSON config file first (env vars override it)
    config_file_path = os.environ.get("CONFIG_FILE")
    file_cfg: dict = {}
    if config_file_path:
        file_cfg = _load_config_file(config_file_path)

    try:
        source, event_meta, config = build_config(file_cfg)
    except ValueError as exc:
        logger.critical("Configuration error: %s", exc)
        sys.exit(1)

    logger.info(
        "Starting monitoring pipeline — source=%s location=%s capacity=%d area=%.1f m²",
        source,
        event_meta.location,
        event_meta.expected_capacity,
        event_meta.area_m2,
    )

    run_monitoring_pipeline(source, event_meta, config)


if __name__ == "__main__":
    main()
