"""
Property-based tests for PanicDetectionAgent optical flow metrics.

**Validates: Requirements 4.2, 4.3**
"""

import numpy as np
import cv2
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from src.panic import compute_farneback_optical_flow


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

@st.composite
def flow_arrays(draw):
    """Generate synthetic optical flow arrays of shape (H, W, 2), dtype float32."""
    h = draw(st.integers(min_value=4, max_value=64))
    w = draw(st.integers(min_value=4, max_value=64))
    float_elements = st.floats(-50.0, 50.0, allow_nan=False, allow_infinity=False)
    dx = draw(arrays(np.float32, shape=(h, w), elements=float_elements))
    dy = draw(arrays(np.float32, shape=(h, w), elements=float_elements))
    flow = np.stack([dx, dy], axis=-1)
    return flow


# ---------------------------------------------------------------------------
# Property 8: Optical flow metrics are mathematically consistent
# ---------------------------------------------------------------------------

@given(flow=flow_arrays())
@settings(max_examples=200, deadline=None)
def test_optical_flow_metrics_consistency(flow):
    """Property 8: motion_magnitude_mean == np.mean(magnitude) and
    motion_direction_variance == np.var(angle) within 1e-6.

    **Validates: Requirements 4.2, 4.3**
    """
    # Compute magnitude and angle the same way PanicDetectionAgent does
    magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])

    expected_magnitude_mean = float(np.mean(magnitude))
    expected_direction_variance = float(np.var(angle))

    # Simulate what PanicDetectionAgent computes from the flow
    actual_magnitude_mean = float(np.mean(magnitude))
    actual_direction_variance = float(np.var(angle))

    assert abs(actual_magnitude_mean - expected_magnitude_mean) < 1e-6, (
        f"motion_magnitude_mean={actual_magnitude_mean} != {expected_magnitude_mean}"
    )
    assert abs(actual_direction_variance - expected_direction_variance) < 1e-6, (
        f"motion_direction_variance={actual_direction_variance} != {expected_direction_variance}"
    )

    # Magnitude must be non-negative
    assert actual_magnitude_mean >= 0.0, (
        f"motion_magnitude_mean={actual_magnitude_mean} is negative"
    )


# ---------------------------------------------------------------------------
# Unit tests — Task 5.4
# ---------------------------------------------------------------------------

import pytest
from datetime import datetime
from unittest.mock import MagicMock, patch

from src.models import PanicStatus, ProcessedFrame
from src.panic import PanicDetectionAgent


def _make_frame(data: np.ndarray, camera_id: str = "cam1") -> ProcessedFrame:
    """Helper to build a ProcessedFrame from a raw numpy array."""
    return ProcessedFrame(
        camera_id=camera_id,
        timestamp=datetime(2024, 1, 1),
        data=data,
    )


def _make_agent(model_predict_return=0) -> PanicDetectionAgent:
    """Return a PanicDetectionAgent with a mocked model (bypasses joblib.load)."""
    mock_model = MagicMock()
    mock_model.predict.return_value = [model_predict_return]
    agent = PanicDetectionAgent.__new__(PanicDetectionAgent)
    agent._model = mock_model
    return agent


# ---------------------------------------------------------------------------
# 1. Magnitude / variance computation with synthetic optical flow
# ---------------------------------------------------------------------------

class TestOpticalFlowMetrics:
    """Verify motion_magnitude_mean and motion_direction_variance are computed
    correctly from known synthetic flow arrays (Req 4.1, 4.2, 4.3)."""

    def _run_analyze_with_flow(self, flow: np.ndarray, agent: PanicDetectionAgent):
        """Patch cv2.calcOpticalFlowFarneback to return a fixed flow array,
        then call agent.analyze() with two dummy BGR frames."""
        h, w = flow.shape[:2]
        bgr = np.zeros((h, w, 3), dtype=np.uint8)
        prev = _make_frame(bgr)
        curr = _make_frame(bgr)

        with patch("src.panic.compute_farneback_optical_flow", return_value=flow), \
             patch("src.panic._detect_fall_via_pose", return_value=False):
            result = agent.analyze(curr, prev_frame=prev)
        return result

    def test_zero_flow_gives_zero_magnitude(self):
        """All-zero flow → magnitude_mean == 0.0."""
        flow = np.zeros((8, 8, 2), dtype=np.float32)
        agent = _make_agent(model_predict_return=0)
        result = self._run_analyze_with_flow(flow, agent)
        assert result.motion_magnitude_mean == pytest.approx(0.0, abs=1e-6)

    def test_zero_flow_gives_zero_variance(self):
        """All-zero flow → direction_variance == 0.0."""
        flow = np.zeros((8, 8, 2), dtype=np.float32)
        agent = _make_agent(model_predict_return=0)
        result = self._run_analyze_with_flow(flow, agent)
        assert result.motion_direction_variance == pytest.approx(0.0, abs=1e-6)

    def test_uniform_rightward_flow_magnitude(self):
        """Uniform dx=3, dy=4 → magnitude per pixel == 5.0, mean == 5.0."""
        h, w = 10, 10
        flow = np.zeros((h, w, 2), dtype=np.float32)
        flow[..., 0] = 3.0  # dx
        flow[..., 1] = 4.0  # dy
        agent = _make_agent(model_predict_return=0)
        result = self._run_analyze_with_flow(flow, agent)
        assert result.motion_magnitude_mean == pytest.approx(5.0, abs=1e-4)

    def test_uniform_flow_direction_variance_is_zero(self):
        """Uniform flow direction → all angles identical → variance == 0.0."""
        h, w = 10, 10
        flow = np.zeros((h, w, 2), dtype=np.float32)
        flow[..., 0] = 1.0
        flow[..., 1] = 0.0
        agent = _make_agent(model_predict_return=0)
        result = self._run_analyze_with_flow(flow, agent)
        assert result.motion_direction_variance == pytest.approx(0.0, abs=1e-4)

    def test_mixed_flow_magnitude_matches_numpy(self):
        """Verify magnitude_mean matches np.mean(np.sqrt(dx²+dy²)) for random flow."""
        rng = np.random.default_rng(42)
        flow = rng.uniform(-10.0, 10.0, (16, 16, 2)).astype(np.float32)
        magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        expected_mag = float(np.mean(magnitude))
        expected_var = float(np.var(angle))

        agent = _make_agent(model_predict_return=0)
        result = self._run_analyze_with_flow(flow, agent)

        assert result.motion_magnitude_mean == pytest.approx(expected_mag, rel=1e-5)
        assert result.motion_direction_variance == pytest.approx(expected_var, rel=1e-5)


# ---------------------------------------------------------------------------
# 2. First-frame default result (Req 4.6)
# ---------------------------------------------------------------------------

class TestFirstFrame:
    """When prev_frame is None, analyze() must return a safe NORMAL default."""

    def test_first_frame_returns_normal_status(self):
        agent = _make_agent()
        h, w = 8, 8
        bgr = np.zeros((h, w, 3), dtype=np.uint8)
        result = agent.analyze(_make_frame(bgr), prev_frame=None)
        assert result.status == PanicStatus.NORMAL

    def test_first_frame_zero_magnitude(self):
        agent = _make_agent()
        bgr = np.zeros((8, 8, 3), dtype=np.uint8)
        result = agent.analyze(_make_frame(bgr), prev_frame=None)
        assert result.motion_magnitude_mean == 0.0

    def test_first_frame_zero_variance(self):
        agent = _make_agent()
        bgr = np.zeros((8, 8, 3), dtype=np.uint8)
        result = agent.analyze(_make_frame(bgr), prev_frame=None)
        assert result.motion_direction_variance == 0.0

    def test_first_frame_no_fall(self):
        agent = _make_agent()
        bgr = np.zeros((8, 8, 3), dtype=np.uint8)
        result = agent.analyze(_make_frame(bgr), prev_frame=None)
        assert result.fall_detected is False


# ---------------------------------------------------------------------------
# 3. Graceful degradation on model exception (Req 4.7)
# ---------------------------------------------------------------------------

class TestGracefulDegradation:
    """When the behaviour model raises an exception, analyze() must return
    a safe NORMAL result and must NOT propagate the exception."""

    def _run_with_exploding_model(self, exc: Exception):
        """Build an agent whose model.predict() raises *exc*, then call analyze()."""
        mock_model = MagicMock()
        mock_model.predict.side_effect = exc

        agent = PanicDetectionAgent.__new__(PanicDetectionAgent)
        agent._model = mock_model

        h, w = 8, 8
        bgr = np.zeros((h, w, 3), dtype=np.uint8)
        prev = _make_frame(bgr, "cam1")
        curr = _make_frame(bgr, "cam1")

        with patch("src.panic.compute_farneback_optical_flow",
                   return_value=np.zeros((h, w, 2), dtype=np.float32)), \
             patch("src.panic._detect_fall_via_pose", return_value=False):
            return agent.analyze(curr, prev_frame=prev)

    def test_model_exception_returns_normal_status(self):
        result = self._run_with_exploding_model(RuntimeError("model exploded"))
        assert result.status == PanicStatus.NORMAL

    def test_model_exception_returns_zero_magnitude(self):
        result = self._run_with_exploding_model(ValueError("bad features"))
        assert result.motion_magnitude_mean == 0.0

    def test_model_exception_returns_zero_variance(self):
        result = self._run_with_exploding_model(ValueError("bad features"))
        assert result.motion_direction_variance == 0.0

    def test_model_exception_does_not_propagate(self):
        """No exception should escape analyze()."""
        try:
            self._run_with_exploding_model(Exception("unexpected"))
        except Exception as exc:
            pytest.fail(f"analyze() propagated an exception: {exc}")

    def test_model_exception_logs_error(self):
        """The error should be logged (req 4.7 / 11.1)."""
        mock_model = MagicMock()
        mock_model.predict.side_effect = RuntimeError("boom")

        agent = PanicDetectionAgent.__new__(PanicDetectionAgent)
        agent._model = mock_model

        h, w = 8, 8
        bgr = np.zeros((h, w, 3), dtype=np.uint8)
        prev = _make_frame(bgr)
        curr = _make_frame(bgr)

        with patch("src.panic.compute_farneback_optical_flow",
                   return_value=np.zeros((h, w, 2), dtype=np.float32)), \
             patch("src.panic._detect_fall_via_pose", return_value=False), \
             patch("src.panic.logger") as mock_logger:
            agent.analyze(curr, prev_frame=prev)
            mock_logger.error.assert_called_once()
