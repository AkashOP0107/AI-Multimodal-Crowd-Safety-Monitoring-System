"""
RiskPredictionAgent — fuses density and panic signals into a risk score.

Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 11.3
"""

import logging
from datetime import datetime, timezone
from typing import Optional

import numpy as np

from src.models import (
    DataQuality,
    DensityLevel,
    DensityResult,
    EventMetadata,
    PanicResult,
    PanicStatus,
    RiskLevel,
    RiskReport,
)

logger = logging.getLogger(__name__)

# Encoding maps (req 5.3)
_DENSITY_LEVEL_ENCODING = {
    DensityLevel.LOW: 0,
    DensityLevel.MEDIUM: 1,
    DensityLevel.HIGH: 2,
    DensityLevel.CRITICAL: 3,
}

_PANIC_STATUS_ENCODING = {
    PanicStatus.NORMAL: 0,
    PanicStatus.SUSPICIOUS: 1,
    PanicStatus.PANIC: 2,
}

# Heuristic weights for fallback scoring (normalised to sum ≈ 1)
# Features: [density_per_m2, encoded_level, encoded_panic, mag_mean, dir_var, fall_detected, occupancy_ratio]
_HEURISTIC_WEIGHTS = np.array([0.20, 0.15, 0.25, 0.10, 0.05, 0.15, 0.10], dtype=np.float64)

# Normalisation denominators for each feature (approximate max values)
_HEURISTIC_NORMS = np.array([10.0, 3.0, 2.0, 20.0, 10.0, 1.0, 2.0], dtype=np.float64)

# Safe-default sentinel values produced by agents on failure
_SAFE_DEFAULT_PANIC = PanicResult(
    status=PanicStatus.NORMAL,
    motion_magnitude_mean=0.0,
    motion_direction_variance=0.0,
    fall_detected=False,
)


def classify_risk_level(risk_score: float) -> RiskLevel:
    """Map a risk score in [0.0, 1.0] to a RiskLevel.

    Thresholds (req 5.2):
        SAFE    : risk_score <= 0.25
        WARNING : 0.25 < risk_score <= 0.50
        DANGER  : 0.50 < risk_score <= 0.75
        CRITICAL: risk_score > 0.75

    Args:
        risk_score: Float in [0.0, 1.0].

    Returns:
        Corresponding RiskLevel enum value.
    """
    if risk_score <= 0.25:
        return RiskLevel.SAFE
    elif risk_score <= 0.50:
        return RiskLevel.WARNING
    elif risk_score <= 0.75:
        return RiskLevel.DANGER
    else:
        return RiskLevel.CRITICAL


def _is_safe_default_panic(panic: PanicResult) -> bool:
    """Return True when the PanicResult matches the safe-default sentinel."""
    return (
        panic.status == PanicStatus.NORMAL
        and panic.motion_magnitude_mean == 0.0
        and panic.motion_direction_variance == 0.0
        and not panic.fall_detected
    )


def _is_safe_default_density(density: DensityResult) -> bool:
    """Return True when the DensityResult matches the safe-default sentinel (person_count=0)."""
    return density.person_count == 0 and density.density_per_m2 == 0.0


class RiskPredictionAgent:
    """Fuse crowd density and panic signals into a RiskReport.

    Args:
        model_path: Optional path to a trained scikit-learn risk model (joblib file).
                    If None or the file does not exist, a heuristic fallback is used.
    """

    def __init__(self, model_path: Optional[str] = None) -> None:
        self._model = None
        if model_path is not None:
            try:
                import joblib

                self._model = joblib.load(model_path)
                logger.info("RiskPredictionAgent: loaded model from %s", model_path)
            except Exception as exc:
                logger.warning(
                    "RiskPredictionAgent: could not load model from %s — using heuristic fallback. Error: %s",
                    model_path,
                    exc,
                )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def predict(
        self,
        density: DensityResult,
        panic: PanicResult,
        event: EventMetadata,
    ) -> RiskReport:
        """Produce a RiskReport from density, panic, and event metadata.

        Args:
            density: Output from CrowdDensityAgent.
            panic:   Output from PanicDetectionAgent.
            event:   Event metadata including area and capacity.

        Returns:
            RiskReport with risk_score, risk_level, alert_message, and data_quality.

        Raises:
            ValueError: If event.area_m2 <= 0 or event.expected_capacity <= 0 (req 5.6).
        """
        # Validation (req 5.6)
        if event.area_m2 <= 0:
            raise ValueError(
                f"EventMetadata.area_m2 must be > 0, got {event.area_m2}"
            )
        if event.expected_capacity <= 0:
            raise ValueError(
                f"EventMetadata.expected_capacity must be > 0, got {event.expected_capacity}"
            )

        # Occupancy ratio (req 5.4)
        occupancy_ratio = density.person_count / event.expected_capacity

        # Feature vector (req 5.3)
        features = self._build_features(density, panic, occupancy_ratio)

        # Risk score (req 5.1)
        risk_score = self._compute_risk_score(features)

        # Ensure high density or raw crowd size inherently raises the risk score
        if density.level == DensityLevel.CRITICAL or density.person_count > 60 or occupancy_ratio >= 0.9:
            risk_score = max(risk_score, 0.76)  # Force at least CRITICAL risk
        elif density.level == DensityLevel.HIGH or density.person_count > 30 or occupancy_ratio >= 0.7:
            risk_score = max(risk_score, 0.51)  # Force at least DANGER risk (>50%)

        # Risk level (req 5.2)
        risk_level = classify_risk_level(risk_score)

        # Data quality (req 11.3)
        data_quality = (
            DataQuality.LOW
            if _is_safe_default_density(density) or _is_safe_default_panic(panic)
            else DataQuality.HIGH
        )

        # Alert message (req 5.5)
        alert_message = self._build_alert_message(
            risk_level, density, panic, risk_score
        )

        return RiskReport(
            timestamp=datetime.now(timezone.utc),
            camera_id="",
            risk_score=risk_score,
            risk_level=risk_level,
            density=density,
            panic=panic,
            alert_message=alert_message,
            data_quality=data_quality,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_features(
        self,
        density: DensityResult,
        panic: PanicResult,
        occupancy_ratio: float,
    ) -> np.ndarray:
        """Build the 7-element feature vector (req 5.3)."""
        return np.array(
            [
                density.density_per_m2,
                _DENSITY_LEVEL_ENCODING[density.level],
                _PANIC_STATUS_ENCODING[panic.status],
                panic.motion_magnitude_mean,
                panic.motion_direction_variance,
                float(panic.fall_detected),
                occupancy_ratio,
            ],
            dtype=np.float64,
        )

    def _compute_risk_score(self, features: np.ndarray) -> float:
        """Compute risk score using the loaded model or heuristic fallback."""
        score = None
        if self._model is not None:
            try:
                # Expect a classifier with predict_proba; use probability of highest class
                proba = self._model.predict_proba(features.reshape(1, -1))[0]
                # Map class probabilities to a scalar score in [0, 1]
                n_classes = len(proba)
                weights = np.linspace(0.0, 1.0, n_classes)
                score = float(np.dot(proba, weights))
            except Exception as exc:
                logger.warning(
                    "RiskPredictionAgent: model inference failed — using heuristic. Error: %s",
                    exc,
                )

        if score is None:
            # Heuristic fallback: weighted normalised sum clamped to [0, 1]
            normalised = features / _HEURISTIC_NORMS
            score = float(np.dot(normalised, _HEURISTIC_WEIGHTS))
            
        return float(np.clip(score, 0.0, 1.0))

    @staticmethod
    def _build_alert_message(
        risk_level: RiskLevel,
        density: DensityResult,
        panic: PanicResult,
        risk_score: float,
    ) -> str:
        """Build a human-readable alert message (req 5.5)."""
        fall_note = " Fall detected." if panic.fall_detected else ""
        return (
            f"Risk level: {risk_level.value.upper()} (score={risk_score:.2f}). "
            f"Density: {density.density_per_m2:.2f} p/m² ({density.level.value}, "
            f"{density.person_count} persons). "
            f"Panic status: {panic.status.value}.{fall_note}"
        )
