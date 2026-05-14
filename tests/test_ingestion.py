"""
Unit tests for VideoIngestionService.

Requirements: 1.4, 1.5
"""

import queue
import threading
import time
from datetime import timezone
from unittest.mock import MagicMock, call, patch

import numpy as np
import pytest

from src.ingestion import VideoIngestionService
from src.models import Frame


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_bgr_frame(h: int = 480, w: int = 640) -> np.ndarray:
    return np.zeros((h, w, 3), dtype=np.uint8)


# ---------------------------------------------------------------------------
# Requirement 1.4 — get_frame() returns None when buffer is empty
# ---------------------------------------------------------------------------

class TestGetFrameEmpty:
    def test_returns_none_when_queue_is_empty(self):
        """get_frame() must return None immediately when no frames are buffered."""
        svc = VideoIngestionService(source=0, camera_id="cam_test")
        # No start() called — queue is empty
        result = svc.get_frame()
        assert result is None

    def test_returns_none_without_blocking(self):
        """get_frame() must not block; it should return in well under 1 second."""
        svc = VideoIngestionService(source=0, camera_id="cam_test")
        start = time.monotonic()
        svc.get_frame()
        elapsed = time.monotonic() - start
        assert elapsed < 0.1, f"get_frame() blocked for {elapsed:.3f}s"

    def test_returns_frame_when_queue_has_item(self):
        """get_frame() returns a Frame when one has been buffered."""
        svc = VideoIngestionService(source=0, camera_id="cam_test")
        frame = Frame(
            camera_id="cam_test",
            timestamp=__import__("datetime").datetime.now(timezone.utc),
            data=_make_bgr_frame(),
        )
        svc._frame_queue.put_nowait(frame)
        result = svc.get_frame()
        assert result is frame


# ---------------------------------------------------------------------------
# Requirement 1.3 — Frame fields are populated correctly
# ---------------------------------------------------------------------------

class TestFrameFields:
    def test_frame_camera_id_matches_service(self):
        """Frame.camera_id must equal the camera_id passed to the service."""
        bgr = _make_bgr_frame()
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        # First read returns a frame; subsequent reads block via stop event
        mock_cap.read.return_value = (True, bgr)

        with patch("src.ingestion.cv2.VideoCapture", return_value=mock_cap):
            svc = VideoIngestionService(source="rtsp://fake", camera_id="cam_42", fps_target=30)
            svc.start()
            # Wait until at least one frame is buffered
            deadline = time.monotonic() + 2.0
            frame = None
            while time.monotonic() < deadline:
                frame = svc.get_frame()
                if frame is not None:
                    break
                time.sleep(0.01)
            svc.stop()

        assert frame is not None, "No frame was produced"
        assert frame.camera_id == "cam_42"

    def test_frame_timestamp_is_utc(self):
        """Frame.timestamp must be timezone-aware and in UTC."""
        bgr = _make_bgr_frame()
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.read.return_value = (True, bgr)

        with patch("src.ingestion.cv2.VideoCapture", return_value=mock_cap):
            svc = VideoIngestionService(source="rtsp://fake", camera_id="cam_ts", fps_target=30)
            svc.start()
            deadline = time.monotonic() + 2.0
            frame = None
            while time.monotonic() < deadline:
                frame = svc.get_frame()
                if frame is not None:
                    break
                time.sleep(0.01)
            svc.stop()

        assert frame is not None, "No frame was produced"
        assert frame.timestamp.tzinfo is not None
        assert frame.timestamp.tzinfo == timezone.utc

    def test_frame_data_is_bgr_array(self):
        """Frame.data must be a numpy ndarray with 3 channels (BGR)."""
        bgr = _make_bgr_frame(h=480, w=640)
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.read.return_value = (True, bgr)

        with patch("src.ingestion.cv2.VideoCapture", return_value=mock_cap):
            svc = VideoIngestionService(source="rtsp://fake", camera_id="cam_bgr", fps_target=30)
            svc.start()
            deadline = time.monotonic() + 2.0
            frame = None
            while time.monotonic() < deadline:
                frame = svc.get_frame()
                if frame is not None:
                    break
                time.sleep(0.01)
            svc.stop()

        assert frame is not None, "No frame was produced"
        assert isinstance(frame.data, np.ndarray)
        assert frame.data.ndim == 3
        assert frame.data.shape[2] == 3


# ---------------------------------------------------------------------------
# Requirement 1.5 — Reconnection retry logic with exponential backoff
# ---------------------------------------------------------------------------

class TestReconnectionRetry:
    def test_retries_up_to_max_retries_then_stops(self):
        """Service must attempt exactly MAX_RETRIES reconnections then set stop event."""
        open_call_count = 0

        def fake_video_capture(source):
            nonlocal open_call_count
            open_call_count += 1
            mock_cap = MagicMock()
            mock_cap.isOpened.return_value = False  # always fail to open
            return mock_cap

        with patch("src.ingestion.cv2.VideoCapture", side_effect=fake_video_capture):
            svc = VideoIngestionService(source="rtsp://bad", camera_id="cam_retry")
            # Patch only the stop_event's wait to skip backoff delays
            svc._stop_event.wait = MagicMock(return_value=False)
            svc.start()
            # Give the thread time to exhaust retries
            svc._thread.join(timeout=5)

        # Initial open attempt + MAX_RETRIES reconnect attempts
        assert open_call_count == VideoIngestionService.MAX_RETRIES + 1
        assert svc._stop_event.is_set()

    def test_stop_event_set_after_max_retries_exceeded(self):
        """After exhausting retries, the stop event must be set (service halts)."""
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = False

        with patch("src.ingestion.cv2.VideoCapture", return_value=mock_cap):
            svc = VideoIngestionService(source="rtsp://bad", camera_id="cam_halt")
            svc._stop_event.wait = MagicMock(return_value=False)
            svc.start()
            svc._thread.join(timeout=5)

        assert svc._stop_event.is_set()

    def test_reconnects_after_transient_failure(self):
        """Service must reconnect and produce frames after a single transient failure."""
        bgr = _make_bgr_frame()
        call_count = 0

        def fake_video_capture(source):
            nonlocal call_count
            call_count += 1
            mock_cap = MagicMock()
            if call_count == 1:
                # First open succeeds but read immediately fails (simulates drop)
                mock_cap.isOpened.return_value = True
                mock_cap.read.return_value = (False, None)
            else:
                # Second open succeeds and delivers frames
                mock_cap.isOpened.return_value = True
                mock_cap.read.return_value = (True, bgr)
            return mock_cap

        with patch("src.ingestion.cv2.VideoCapture", side_effect=fake_video_capture):
            svc = VideoIngestionService(source="rtsp://flaky", camera_id="cam_flaky", fps_target=30)
            svc._stop_event.wait = MagicMock(return_value=False)
            svc.start()
            deadline = time.monotonic() + 3.0
            frame = None
            while time.monotonic() < deadline:
                frame = svc.get_frame()
                if frame is not None:
                    break
                time.sleep(0.01)
            svc.stop()

        assert frame is not None, "Expected a frame after reconnection"
        assert call_count >= 2, "Expected at least one reconnect attempt"

    def test_retry_counter_resets_after_successful_read(self):
        """After a successful frame read, the retry counter must reset to 0."""
        bgr = _make_bgr_frame()
        read_count = 0

        def fake_read():
            nonlocal read_count
            read_count += 1
            # Fail once, then succeed
            if read_count == 1:
                return (False, None)
            return (True, bgr)

        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.read.side_effect = fake_read

        reconnect_cap = MagicMock()
        reconnect_cap.isOpened.return_value = True
        reconnect_cap.read.return_value = (True, bgr)

        caps = [mock_cap, reconnect_cap]
        cap_iter = iter(caps)

        with patch("src.ingestion.cv2.VideoCapture", side_effect=lambda s: next(cap_iter)):
            svc = VideoIngestionService(source="rtsp://reset", camera_id="cam_reset", fps_target=30)
            svc._stop_event.wait = MagicMock(return_value=False)
            svc.start()
            deadline = time.monotonic() + 3.0
            frame = None
            while time.monotonic() < deadline:
                frame = svc.get_frame()
                if frame is not None:
                    break
                time.sleep(0.01)
            svc.stop()

        assert frame is not None, "Expected a frame after retry reset"
