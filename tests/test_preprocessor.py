"""
Property-based tests for FramePreprocessor.

**Validates: Requirements 2.3**
"""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.models import Frame
from src.preprocessor import FramePreprocessor


def _minimal_bgr_image() -> np.ndarray:
    """Return a small valid BGR uint8 image array."""
    return np.zeros((8, 8, 3), dtype=np.uint8)


# ---------------------------------------------------------------------------
# Property 7: Frame metadata is preserved through preprocessing
# ---------------------------------------------------------------------------

@given(
    camera_id=st.text(),
    timestamp=st.datetimes(),
)
@settings(max_examples=100)
def test_metadata_preserved_through_preprocessing(camera_id: str, timestamp):
    """Property 7: ProcessedFrame.camera_id and .timestamp must equal the source Frame's values.

    **Validates: Requirements 2.3**
    """
    frame = Frame(camera_id=camera_id, timestamp=timestamp, data=_minimal_bgr_image())
    preprocessor = FramePreprocessor()
    processed = preprocessor.preprocess(frame)

    assert processed.camera_id == frame.camera_id
    assert processed.timestamp == frame.timestamp


# ---------------------------------------------------------------------------
# Unit tests for output shape and face blurring (Requirements 2.1, 2.2)
# ---------------------------------------------------------------------------

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch


def _make_frame(height: int = 100, width: int = 200) -> Frame:
    """Return a Frame with a synthetic BGR image of the given dimensions."""
    data = np.zeros((height, width, 3), dtype=np.uint8)
    return Frame(camera_id="cam-1", timestamp=datetime.now(timezone.utc), data=data)


def test_output_shape_matches_model_input_dimensions():
    """Resized image shape must equal (height, width, 3) of model_input_size.

    **Validates: Requirements 2.1**
    """
    # Default 640x640
    preprocessor = FramePreprocessor()
    processed = preprocessor.preprocess(_make_frame(100, 200))
    assert processed.resized.shape == (640, 640, 3)

    # Custom 320x320
    preprocessor_small = FramePreprocessor(model_input_size=(320, 320))
    processed_small = preprocessor_small.preprocess(_make_frame(100, 200))
    assert processed_small.resized.shape == (320, 320, 3)


def test_face_blurring_applied_when_enabled():
    """_blur_faces must be called when blur_faces=True.

    **Validates: Requirements 2.2**
    """
    preprocessor = FramePreprocessor()
    with patch.object(preprocessor, "_blur_faces", wraps=preprocessor._blur_faces) as mock_blur:
        preprocessor.preprocess(_make_frame(), blur_faces=True)
        mock_blur.assert_called_once()


def test_face_blurring_skipped_when_disabled():
    """_blur_faces must NOT be called when blur_faces=False.

    **Validates: Requirements 2.2**
    """
    preprocessor = FramePreprocessor()
    with patch.object(preprocessor, "_blur_faces", wraps=preprocessor._blur_faces) as mock_blur:
        preprocessor.preprocess(_make_frame(), blur_faces=False)
        mock_blur.assert_not_called()
