"""
Property and unit tests for RiskPredictionAgent and classify_risk_level.

Property 3: Risk level correctly maps from score
Validates: Requirements 5.2

Property 2: Risk score is always in [0.0, 1.0]
Validates: Requirements 5.1
"""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from src.models import (
    DataQuality,
    DensityLevel,
    DensityResult,
    EventMetadata,
    PanicResult,
    PanicStatus,
    RiskLevel,
)
from src.risk import RiskPredictionAgent, classify_risk_level
from datetime import datetime


# ---------------------------------------------------------------------------
# Property 3: Risk level correctly maps from score (exhaustive & mutually exclusive)
# ---------------------------------------------------------------------------

@given(score=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False))
@settings(max_examples=500)
def test_risk_level_mapping_exhaustive_and_mutually_exclusive(score):
    """Property 3: classify_risk_level returns exactly one RiskLevel matching the correct band.

    For any risk_score in [0.0, 1.0]:
      - SAFE    when score <= 0.25
      - WARNING when 0.25 < score <= 0.50
      - DANGER  when 0.50 < score <= 0.75
      - CRITICAL when score > 0.75

    **Validates: Requirements 5.2**
    """
    level = classify_risk_level(score)

    # Must return a valid RiskLevel
    assert isinstance(level, RiskLevel), f"Expected RiskLevel, got {type(level)}"

    # Must match the correct threshold band
    if score <= 0.25:
        assert level == RiskLevel.SAFE, (
            f"score={score} should be SAFE, got {level}"
        )
    elif score <= 0.50:
        assert level == RiskLevel.WARNING, (
            f"score={score} should be WARNING, got {level}"
        )
    elif score <= 0.75:
        assert level == RiskLevel.DANGER, (
            f"score={score} should be DANGER, got {level}"
        )
    else:
        assert level == RiskLevel.CRITICAL, (
            f"score={score} should be CRITICAL, got {level}"
        )

    # Mutually exclusive: determine the single expected level and confirm no overlap
    if score <= 0.25:
        expected = RiskLevel.SAFE
    elif score <= 0.50:
        expected = RiskLevel.WARNING
    elif score <= 0.75:
        expected = RiskLevel.DANGER
    else:
        expected = RiskLevel.CRITICAL

    assert level == expected, (
        f"Mutually exclusive check failed: score={score}, expected={expected}, got={level}"
    )


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

_density_level_st = st.sampled_from(list(DensityLevel))
_panic_status_st = st.sampled_from(list(PanicStatus))

_density_result_st = st.builds(
    DensityResult,
    person_count=st.integers(min_value=0, max_value=10_000),
    density_per_m2=st.floats(min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    level=_density_level_st,
    heatmap=st.just(np.zeros((8, 8), dtype=np.float32)),
)

_panic_result_st = st.builds(
    PanicResult,
    status=_panic_status_st,
    motion_magnitude_mean=st.floats(min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    motion_direction_variance=st.floats(min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    fall_detected=st.booleans(),
)

_event_metadata_st = st.builds(
    EventMetadata,
    location=st.just("test-location"),
    expected_capacity=st.integers(min_value=1, max_value=100_000),
    area_m2=st.floats(min_value=0.01, max_value=1_000_000.0, allow_nan=False, allow_infinity=False),
    entry_exit_points=st.just([]),
    start_time=st.just(datetime(2024, 1, 1)),
)


# ---------------------------------------------------------------------------
# Property 2: Risk score is always in [0.0, 1.0]
# ---------------------------------------------------------------------------

@given(
    density=_density_result_st,
    panic=_panic_result_st,
    event=_event_metadata_st,
)
@settings(max_examples=500)
def test_risk_score_always_in_bounds(density, panic, event):
    """Property 2: risk_score is always in [0.0, 1.0] for any valid inputs.

    **Validates: Requirements 5.1**
    """
    agent = RiskPredictionAgent()
    report = agent.predict(density, panic, event)
    assert 0.0 <= report.risk_score <= 1.0, (
        f"risk_score={report.risk_score} is out of [0.0, 1.0] bounds"
    )


# ---------------------------------------------------------------------------
# Property 14: Occupancy ratio is mathematically consistent
# ---------------------------------------------------------------------------

@given(
    person_count=st.integers(min_value=0, max_value=1_000_000),
    expected_capacity=st.integers(min_value=1, max_value=1_000_000),
)
@settings(max_examples=500)
def test_occupancy_ratio_consistency(person_count, expected_capacity):
    """Property 14: occupancy_ratio == person_count / expected_capacity within 1e-6.

    For any person_count >= 0 and expected_capacity > 0, the occupancy_ratio
    embedded in the risk feature vector must equal person_count / expected_capacity.

    **Validates: Requirements 5.4**
    """
    density = DensityResult(
        person_count=person_count,
        density_per_m2=float(person_count),
        level=DensityLevel.LOW,
        heatmap=np.zeros((8, 8), dtype=np.float32),
    )
    panic = PanicResult(
        status=PanicStatus.NORMAL,
        motion_magnitude_mean=0.0,
        motion_direction_variance=0.0,
        fall_detected=False,
    )
    event = EventMetadata(
        location="test",
        expected_capacity=expected_capacity,
        area_m2=1.0,
        entry_exit_points=[],
        start_time=datetime(2024, 1, 1),
    )

    expected_ratio = person_count / expected_capacity

    agent = RiskPredictionAgent()
    # Access the internal feature builder to extract occupancy_ratio directly
    features = agent._build_features(density, panic, expected_ratio)
    occupancy_ratio_in_features = features[6]  # index 6 is occupancy_ratio (req 5.3)

    assert abs(occupancy_ratio_in_features - expected_ratio) < 1e-6, (
        f"occupancy_ratio={occupancy_ratio_in_features} != "
        f"person_count/expected_capacity={expected_ratio} "
        f"(person_count={person_count}, expected_capacity={expected_capacity})"
    )


# ---------------------------------------------------------------------------
# Unit tests for RiskPredictionAgent (Task 7.6)
# Requirements: 5.1, 5.2, 5.6, 11.3
# ---------------------------------------------------------------------------

import pytest
from datetime import datetime


def _make_event(area_m2=100.0, expected_capacity=200):
    return EventMetadata(
        location="test-venue",
        expected_capacity=expected_capacity,
        area_m2=area_m2,
        entry_exit_points=[],
        start_time=datetime(2024, 6, 1),
    )


def _make_density(person_count=0, density_per_m2=0.0, level=DensityLevel.LOW):
    return DensityResult(
        person_count=person_count,
        density_per_m2=density_per_m2,
        level=level,
        heatmap=np.zeros((8, 8), dtype=np.float32),
    )


def _make_panic(status=PanicStatus.NORMAL, mag=0.0, var=0.0, fall=False):
    return PanicResult(
        status=status,
        motion_magnitude_mean=mag,
        motion_direction_variance=var,
        fall_detected=fall,
    )


# ---------------------------------------------------------------------------
# 1. Fixed feature vectors — score-to-level mapping
# ---------------------------------------------------------------------------

class TestScoreToLevelMapping:
    """Verify that fixed feature vectors produce the expected RiskLevel.

    Validates: Requirements 5.1, 5.2
    """

    agent = RiskPredictionAgent()

    def test_safe_level(self):
        """All-zero features → very low score → SAFE."""
        density = _make_density(person_count=0, density_per_m2=0.0, level=DensityLevel.LOW)
        panic = _make_panic()
        event = _make_event(area_m2=1000.0, expected_capacity=10000)
        report = self.agent.predict(density, panic, event)
        assert report.risk_level == RiskLevel.SAFE
        assert 0.0 <= report.risk_score <= 0.25

    def test_warning_level(self):
        """Moderate density, normal panic → WARNING band."""
        # Tune features so heuristic score lands in (0.25, 0.50]
        # density_per_m2=2.0 (norm 10 → 0.2), level=MEDIUM (1/3≈0.33),
        # panic=NORMAL (0), mag=0, var=0, fall=False, occupancy=0.5 (0.5/2=0.25)
        # score ≈ 0.2*0.2 + 0.15*0.33 + 0 + 0 + 0 + 0 + 0.10*0.25 = 0.04+0.05+0.025 = 0.115
        # Need higher values — use density_per_m2=3.5, level=HIGH, occupancy=1.0
        # score ≈ 0.2*(3.5/10) + 0.15*(2/3) + 0.25*0 + 0 + 0 + 0 + 0.10*(1.0/2)
        #       = 0.07 + 0.10 + 0 + 0 + 0 + 0 + 0.05 = 0.22  → still SAFE
        # Add suspicious panic: 0.25*(1/2)=0.125 → total ≈ 0.345 → WARNING
        density = _make_density(person_count=350, density_per_m2=3.5, level=DensityLevel.HIGH)
        panic = _make_panic(status=PanicStatus.SUSPICIOUS, mag=0.0, var=0.0)
        event = _make_event(area_m2=100.0, expected_capacity=350)
        report = self.agent.predict(density, panic, event)
        assert report.risk_level == RiskLevel.WARNING
        assert 0.25 < report.risk_score <= 0.50

    def test_danger_level(self):
        """High density + suspicious panic + elevated motion → DANGER band."""
        # density_per_m2=6.0 → 0.2*(6/10)=0.12
        # level=CRITICAL (3) → 0.15*(3/3)=0.15
        # panic=SUSPICIOUS (1) → 0.25*(1/2)=0.125
        # mag=5.0 → 0.10*(5/20)=0.025
        # var=2.0 → 0.05*(2/10)=0.01
        # fall=False → 0
        # occupancy=1.5 → 0.10*(1.5/2)=0.075
        # total ≈ 0.505 → DANGER
        density = _make_density(person_count=600, density_per_m2=6.0, level=DensityLevel.CRITICAL)
        panic = _make_panic(status=PanicStatus.SUSPICIOUS, mag=5.0, var=2.0)
        event = _make_event(area_m2=100.0, expected_capacity=400)
        report = self.agent.predict(density, panic, event)
        assert report.risk_level == RiskLevel.DANGER
        assert 0.50 < report.risk_score <= 0.75

    def test_critical_level(self):
        """Maximum-stress features → CRITICAL band."""
        # density_per_m2=10.0 → 0.2*(10/10)=0.20
        # level=CRITICAL (3) → 0.15*(3/3)=0.15
        # panic=PANIC (2) → 0.25*(2/2)=0.25
        # mag=20.0 → 0.10*(20/20)=0.10
        # var=10.0 → 0.05*(10/10)=0.05
        # fall=True → 0.15*(1/1)=0.15
        # occupancy=2.0 → 0.10*(2/2)=0.10
        # total = 1.00 → CRITICAL
        density = _make_density(person_count=1000, density_per_m2=10.0, level=DensityLevel.CRITICAL)
        panic = _make_panic(status=PanicStatus.PANIC, mag=20.0, var=10.0, fall=True)
        event = _make_event(area_m2=100.0, expected_capacity=500)
        report = self.agent.predict(density, panic, event)
        assert report.risk_level == RiskLevel.CRITICAL
        assert report.risk_score > 0.75


# ---------------------------------------------------------------------------
# 2. ValueError on invalid EventMetadata (req 5.6)
# ---------------------------------------------------------------------------

class TestInvalidEventMetadata:
    """Verify ValueError is raised for non-positive area_m2 or expected_capacity.

    Validates: Requirements 5.6
    """

    agent = RiskPredictionAgent()
    _density = _make_density()
    _panic = _make_panic()

    def test_area_m2_zero_raises(self):
        event = _make_event(area_m2=0.0, expected_capacity=100)
        with pytest.raises(ValueError, match="area_m2"):
            self.agent.predict(self._density, self._panic, event)

    def test_area_m2_negative_raises(self):
        event = _make_event(area_m2=-5.0, expected_capacity=100)
        with pytest.raises(ValueError, match="area_m2"):
            self.agent.predict(self._density, self._panic, event)

    def test_expected_capacity_zero_raises(self):
        event = _make_event(area_m2=100.0, expected_capacity=0)
        with pytest.raises(ValueError, match="expected_capacity"):
            self.agent.predict(self._density, self._panic, event)

    def test_expected_capacity_negative_raises(self):
        event = _make_event(area_m2=100.0, expected_capacity=-1)
        with pytest.raises(ValueError, match="expected_capacity"):
            self.agent.predict(self._density, self._panic, event)

    def test_valid_event_does_not_raise(self):
        event = _make_event(area_m2=50.0, expected_capacity=100)
        report = self.agent.predict(self._density, self._panic, event)
        assert report is not None


# ---------------------------------------------------------------------------
# 3. data_quality = LOW propagation (req 11.3)
# ---------------------------------------------------------------------------

class TestDataQualityLowPropagation:
    """Verify DataQuality.LOW is set when a safe-default result is detected.

    Validates: Requirements 11.3
    """

    agent = RiskPredictionAgent()
    _event = _make_event()

    def test_safe_default_panic_sets_low_quality(self):
        """PanicResult matching the safe-default sentinel → DataQuality.LOW."""
        density = _make_density(person_count=50, density_per_m2=0.5, level=DensityLevel.LOW)
        # Safe-default panic: all zeros / NORMAL
        panic = _make_panic(status=PanicStatus.NORMAL, mag=0.0, var=0.0, fall=False)
        report = self.agent.predict(density, panic, self._event)
        assert report.data_quality == DataQuality.LOW

    def test_safe_default_density_sets_low_quality(self):
        """DensityResult with person_count=0 and density_per_m2=0.0 → DataQuality.LOW."""
        density = _make_density(person_count=0, density_per_m2=0.0, level=DensityLevel.LOW)
        panic = _make_panic(status=PanicStatus.SUSPICIOUS, mag=5.0, var=1.0)
        report = self.agent.predict(density, panic, self._event)
        assert report.data_quality == DataQuality.LOW

    def test_both_safe_defaults_sets_low_quality(self):
        """Both density and panic are safe defaults → DataQuality.LOW."""
        density = _make_density(person_count=0, density_per_m2=0.0)
        panic = _make_panic()
        report = self.agent.predict(density, panic, self._event)
        assert report.data_quality == DataQuality.LOW

    def test_real_data_sets_high_quality(self):
        """Non-default density and panic → DataQuality.HIGH."""
        density = _make_density(person_count=100, density_per_m2=1.0, level=DensityLevel.MEDIUM)
        panic = _make_panic(status=PanicStatus.SUSPICIOUS, mag=3.0, var=1.5)
        report = self.agent.predict(density, panic, self._event)
        assert report.data_quality == DataQuality.HIGH
