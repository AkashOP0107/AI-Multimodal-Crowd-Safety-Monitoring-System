"""
Property-based tests for generate_gaussian_heatmap and CrowdDensityAgent.

**Validates: Requirements 3.4, 3.2**
"""

import numpy as np
import pytest
from unittest.mock import MagicMock, patch
from datetime import datetime
from hypothesis import given, settings
from hypothesis import strategies as st

from src.density import generate_gaussian_heatmap, _classify_density, CrowdDensityAgent
from src.models import DensityLevel, ProcessedFrame


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

@st.composite
def frame_shapes(draw):
    """Generate valid (H, W) frame shapes with H and W in [10, 512]."""
    h = draw(st.integers(min_value=10, max_value=512))
    w = draw(st.integers(min_value=10, max_value=512))
    return (h, w)


@st.composite
def bbox_lists(draw, frame_shape):
    """Generate a list of valid bounding boxes within the given frame shape."""
    H, W = frame_shape
    n = draw(st.integers(min_value=0, max_value=10))
    bboxes = []
    for _ in range(n):
        x1 = draw(st.integers(min_value=0, max_value=W - 2))
        x2 = draw(st.integers(min_value=x1 + 1, max_value=W))
        y1 = draw(st.integers(min_value=0, max_value=H - 2))
        y2 = draw(st.integers(min_value=y1 + 1, max_value=H))
        bboxes.append((x1, y1, x2, y2))
    return bboxes


# ---------------------------------------------------------------------------
# Property 6: Heatmap shape matches frame shape and values are normalised
# ---------------------------------------------------------------------------

@given(shape=frame_shapes().flatmap(lambda s: st.tuples(st.just(s), bbox_lists(s))))
@settings(max_examples=100)
def test_heatmap_shape_and_normalisation(shape):
    """Property 6: Output shape equals (H, W), dtype is float32, values in [0.0, 1.0].

    **Validates: Requirements 3.4**
    """
    frame_shape, bboxes = shape
    H, W = frame_shape

    result = generate_gaussian_heatmap(bboxes, frame_shape)

    # Shape must match frame shape
    assert result.shape == (H, W), f"Expected shape {(H, W)}, got {result.shape}"

    # dtype must be float32
    assert result.dtype == np.float32, f"Expected float32, got {result.dtype}"

    # All values must be in [0.0, 1.0]
    assert float(result.min()) >= 0.0, f"Min value {result.min()} is below 0.0"
    assert float(result.max()) <= 1.0, f"Max value {result.max()} is above 1.0"


def test_heatmap_empty_bboxes():
    """Empty bbox list produces an all-zero heatmap of the correct shape and dtype."""
    H, W = 64, 128
    result = generate_gaussian_heatmap([], (H, W))

    assert result.shape == (H, W)
    assert result.dtype == np.float32
    assert float(result.max()) == 0.0


# ---------------------------------------------------------------------------
# Property 4: Density is consistent with person count and area
# ---------------------------------------------------------------------------

@given(
    person_count=st.integers(min_value=0, max_value=100),
    area_m2=st.floats(min_value=1e-6, max_value=1e6),
)
@settings(max_examples=100, deadline=None)
def test_density_calculation_consistency(person_count, area_m2):
    """Property 4: density_per_m2 == person_count / area_m2 within 1e-6.

    **Validates: Requirements 3.2**
    """
    # Build fake bounding boxes — one per person, each 10x10 pixels
    fake_bboxes = [(i * 11, 0, i * 11 + 10, 10) for i in range(person_count)]
    fake_boxes_list = [_make_fake_box(x1, y1, x2, y2) for x1, y1, x2, y2 in fake_bboxes]

    fake_boxes_obj = MagicMock()
    fake_boxes_obj.__iter__ = lambda self: iter(fake_boxes_list)

    fake_result = MagicMock()
    fake_result.boxes = fake_boxes_obj

    # Build a dummy frame (100x200 BGR image)
    frame = ProcessedFrame(
        camera_id="test",
        timestamp=datetime(2024, 1, 1),
        data=np.zeros((100, 200, 3), dtype=np.uint8),
    )

    # Bypass __init__ (which does a lazy `from ultralytics import YOLO`) by
    # creating the agent without calling __init__, then injecting a mock model.
    agent = object.__new__(CrowdDensityAgent)
    agent.confidence_threshold = 0.5
    agent._model = MagicMock()
    agent._model.predict.return_value = [fake_result]

    result = agent.analyze(frame, area_m2)

    expected_density = person_count / area_m2
    assert abs(result.density_per_m2 - expected_density) < 1e-6, (
        f"density_per_m2={result.density_per_m2} != {expected_density} "
        f"(person_count={person_count}, area_m2={area_m2})"
    )


# ---------------------------------------------------------------------------
# Property 1: Density classification is exhaustive and mutually exclusive
# ---------------------------------------------------------------------------

@given(density=st.floats(min_value=0.0, max_value=1e6, allow_nan=False, allow_infinity=False))
@settings(max_examples=200)
def test_density_classification_exhaustive_and_mutually_exclusive(density):
    """Property 1: classify_density returns exactly one DensityLevel matching the correct band.

    **Validates: Requirements 3.3**
    """
    level = _classify_density(density)

    # Exactly one DensityLevel must be returned
    assert isinstance(level, DensityLevel), f"Expected DensityLevel, got {type(level)}"

    # The returned level must match the correct threshold band
    if density < 1.0:
        assert level == DensityLevel.LOW, f"density={density} should be LOW, got {level}"
    elif density < 2.0:
        assert level == DensityLevel.MEDIUM, f"density={density} should be MEDIUM, got {level}"
    elif density < 4.0:
        assert level == DensityLevel.HIGH, f"density={density} should be HIGH, got {level}"
    else:
        assert level == DensityLevel.CRITICAL, f"density={density} should be CRITICAL, got {level}"

    # Mutually exclusive: no other level should match
    all_levels = set(DensityLevel)
    matching = {
        DensityLevel.LOW if density < 1.0 else None,
        DensityLevel.MEDIUM if 1.0 <= density < 2.0 else None,
        DensityLevel.HIGH if 2.0 <= density < 4.0 else None,
        DensityLevel.CRITICAL if density >= 4.0 else None,
    } - {None}
    assert len(matching) == 1, f"Expected exactly one matching level, got {matching}"
    assert level in matching


def _make_fake_box(x1: int, y1: int, x2: int, y2: int):
    """Create a mock YOLO box with the given coordinates, conf=1.0, cls=0."""
    box = MagicMock()
    box.conf = [1.0]
    box.cls = [0]
    coords = MagicMock()
    coords.tolist.return_value = [float(x1), float(y1), float(x2), float(y2)]
    box.xyxy = [coords]
    return box


# ---------------------------------------------------------------------------
# Property 10: Confidence threshold filtering is respected
# ---------------------------------------------------------------------------

@st.composite
def detection_lists_with_threshold(draw):
    """Generate a list of (confidence, bbox) detections and a threshold in (0, 1)."""
    threshold = draw(st.floats(min_value=0.01, max_value=0.99))
    n = draw(st.integers(min_value=0, max_value=20))
    detections = []
    for _ in range(n):
        conf = draw(st.floats(min_value=0.0, max_value=1.0))
        detections.append(conf)
    return threshold, detections


@given(data=detection_lists_with_threshold())
@settings(max_examples=200, deadline=None)
def test_confidence_threshold_filtering(data):
    """Property 10: person_count equals the number of detections with confidence >= threshold.

    **Validates: Requirements 3.5**
    """
    threshold, confidences = data

    # Build mock YOLO boxes — one per detection, each with a distinct confidence
    fake_boxes_list = []
    for conf in confidences:
        box = MagicMock()
        box.conf = [conf]
        box.cls = [0]  # person class
        coords = MagicMock()
        coords.tolist.return_value = [0.0, 0.0, 10.0, 10.0]
        box.xyxy = [coords]
        fake_boxes_list.append(box)

    fake_boxes_obj = MagicMock()
    fake_boxes_obj.__iter__ = lambda self: iter(fake_boxes_list)

    fake_result = MagicMock()
    fake_result.boxes = fake_boxes_obj

    frame = ProcessedFrame(
        camera_id="cam-threshold-test",
        timestamp=datetime(2024, 1, 1),
        data=np.zeros((100, 200, 3), dtype=np.uint8),
    )

    agent = object.__new__(CrowdDensityAgent)
    agent.confidence_threshold = threshold
    agent._model = MagicMock()
    agent._model.predict.return_value = [fake_result]

    result = agent.analyze(frame, area_m2=100.0)

    expected_count = sum(1 for c in confidences if c >= threshold)
    assert result.person_count == expected_count, (
        f"person_count={result.person_count} != {expected_count} "
        f"(threshold={threshold}, confidences={confidences})"
    )


# ---------------------------------------------------------------------------
# Unit tests for CrowdDensityAgent (Requirements 3.1, 3.6)
# ---------------------------------------------------------------------------

def _make_agent_with_mock(detections: list, exception=None) -> "CrowdDensityAgent":
    """Create a CrowdDensityAgent with a mocked YOLO model.

    Args:
        detections: List of (x1, y1, x2, y2, conf) tuples for mock detections.
        exception: If provided, the mock model will raise this exception.
    """
    agent = object.__new__(CrowdDensityAgent)
    agent.confidence_threshold = 0.5
    agent._model = MagicMock()

    if exception is not None:
        agent._model.predict.side_effect = exception
    else:
        fake_boxes_list = [_make_fake_box(x1, y1, x2, y2) for x1, y1, x2, y2, _ in detections]
        # Override conf for each box
        for i, (_, _, _, _, conf) in enumerate(detections):
            fake_boxes_list[i].conf = [conf]

        fake_boxes_obj = MagicMock()
        fake_boxes_obj.__iter__ = lambda self: iter(fake_boxes_list)

        fake_result = MagicMock()
        fake_result.boxes = fake_boxes_obj
        agent._model.predict.return_value = [fake_result]

    return agent


def _make_frame(h: int = 100, w: int = 200) -> ProcessedFrame:
    return ProcessedFrame(
        camera_id="unit-test-cam",
        timestamp=datetime(2024, 6, 1),
        data=np.zeros((h, w, 3), dtype=np.uint8),
    )


class TestCrowdDensityAgentAnalyze:
    """Unit tests for CrowdDensityAgent.analyze() — Requirements 3.1, 3.6."""

    def test_density_calculation_with_known_detections(self):
        """Req 3.1/3.2: density_per_m2 == person_count / area_m2 for a concrete example."""
        # 5 persons detected, area = 10 m² → density = 0.5 persons/m²
        detections = [
            (0, 0, 10, 10, 1.0),
            (20, 0, 30, 10, 1.0),
            (40, 0, 50, 10, 1.0),
            (60, 0, 70, 10, 1.0),
            (80, 0, 90, 10, 1.0),
        ]
        agent = _make_agent_with_mock(detections)
        frame = _make_frame()

        result = agent.analyze(frame, area_m2=10.0)

        assert result.person_count == 5
        assert abs(result.density_per_m2 - 0.5) < 1e-9

    def test_heatmap_shape_matches_frame(self):
        """Req 3.1/3.4: heatmap shape must equal (H, W) of the input frame."""
        detections = [(10, 10, 50, 50, 0.9), (60, 20, 100, 80, 0.8)]
        agent = _make_agent_with_mock(detections)
        frame = _make_frame(h=120, w=160)

        result = agent.analyze(frame, area_m2=50.0)

        assert result.heatmap.shape == (120, 160)
        assert result.heatmap.dtype == np.float32

    def test_density_level_low(self):
        """Req 3.3: density < 1.0 → DensityLevel.LOW."""
        # 1 person, 10 m² → 0.1 persons/m²
        detections = [(0, 0, 10, 10, 1.0)]
        agent = _make_agent_with_mock(detections)
        frame = _make_frame()

        result = agent.analyze(frame, area_m2=10.0)

        assert result.level == DensityLevel.LOW

    def test_density_level_medium(self):
        """Req 3.3: 1.0 <= density < 2.0 → DensityLevel.MEDIUM."""
        # 15 persons, 10 m² → 1.5 persons/m²
        detections = [(i * 11, 0, i * 11 + 10, 10, 1.0) for i in range(15)]
        agent = _make_agent_with_mock(detections)
        frame = _make_frame(h=100, w=300)

        result = agent.analyze(frame, area_m2=10.0)

        assert result.level == DensityLevel.MEDIUM

    def test_density_level_high(self):
        """Req 3.3: 2.0 <= density < 4.0 → DensityLevel.HIGH."""
        # 30 persons, 10 m² → 3.0 persons/m²
        detections = [(i * 11, 0, i * 11 + 10, 10, 1.0) for i in range(30)]
        agent = _make_agent_with_mock(detections)
        frame = _make_frame(h=100, w=400)

        result = agent.analyze(frame, area_m2=10.0)

        assert result.level == DensityLevel.HIGH

    def test_density_level_critical(self):
        """Req 3.3: density >= 4.0 → DensityLevel.CRITICAL."""
        # 50 persons, 10 m² → 5.0 persons/m²
        detections = [(i * 11, 0, i * 11 + 10, 10, 1.0) for i in range(50)]
        agent = _make_agent_with_mock(detections)
        frame = _make_frame(h=100, w=600)

        result = agent.analyze(frame, area_m2=10.0)

        assert result.level == DensityLevel.CRITICAL

    def test_no_detections_returns_zero_density(self):
        """Req 3.1: zero detections → person_count=0, density=0.0, level=LOW."""
        agent = _make_agent_with_mock([])
        frame = _make_frame()

        result = agent.analyze(frame, area_m2=25.0)

        assert result.person_count == 0
        assert result.density_per_m2 == 0.0
        assert result.level == DensityLevel.LOW
        assert result.heatmap.shape == (100, 200)
        assert float(result.heatmap.max()) == 0.0

    def test_graceful_degradation_on_model_exception(self):
        """Req 3.6: model exception → DensityResult with person_count=0, no exception raised."""
        agent = _make_agent_with_mock([], exception=RuntimeError("CUDA out of memory"))
        frame = _make_frame(h=80, w=120)

        result = agent.analyze(frame, area_m2=20.0)

        assert result.person_count == 0
        assert result.density_per_m2 == 0.0
        assert result.heatmap.shape == (80, 120)

    def test_graceful_degradation_logs_error(self):
        """Req 3.6: model exception is logged with the frame's camera_id."""
        agent = _make_agent_with_mock([], exception=ValueError("bad input"))
        frame = _make_frame()

        with patch("src.density.logger") as mock_logger:
            agent.analyze(frame, area_m2=10.0)
            mock_logger.error.assert_called_once()
            call_args = mock_logger.error.call_args
            # The log message should reference the camera_id
            assert "unit-test-cam" in str(call_args)
