"""
VideoIngestionService — captures and buffers frames from CCTV/file/webcam sources.

Requirements: 1.1, 1.2, 1.3, 1.4, 1.5
"""

import logging
import queue
import threading
import time
from datetime import datetime, timezone
from typing import Optional, Union

import cv2

from src.models import Frame

logger = logging.getLogger(__name__)


class VideoIngestionService:
    """Ingest video from RTSP URLs, local file paths, or webcam device indices.

    Frames are decoded in a background thread and placed into a bounded queue.
    `get_frame()` is non-blocking and returns None when the queue is empty.
    On connection loss, exponential backoff reconnection is attempted up to 5 times.
    """

    MAX_RETRIES = 5

    def __init__(
        self,
        source: Union[str, int],
        fps_target: int = 5,
        camera_id: str = "cam_0",
    ) -> None:
        self.source = source
        self.fps_target = fps_target
        self.camera_id = camera_id

        self._frame_queue: queue.Queue[Frame] = queue.Queue(maxsize=30)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start the background capture thread."""
        if self._thread is not None and self._thread.is_alive():
            logger.warning("VideoIngestionService already running for %s", self.source)
            return

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._capture_loop,
            name=f"ingestion-{self.camera_id}",
            daemon=True,
        )
        self._thread.start()
        logger.info("VideoIngestionService started for source=%s camera_id=%s", self.source, self.camera_id)

    def stop(self) -> None:
        """Signal the background thread to stop and wait for it to finish."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        logger.info("VideoIngestionService stopped for camera_id=%s", self.camera_id)

    def get_frame(self) -> Optional[Frame]:
        """Return the next buffered Frame, or None if the queue is empty (non-blocking)."""
        try:
            return self._frame_queue.get_nowait()
        except queue.Empty:
            return None

    def is_running(self) -> bool:
        """Return True if the capture thread is active and has not been stopped."""
        return not self._stop_event.is_set() and (
            self._thread is not None and self._thread.is_alive()
        )

    def is_connected(self) -> bool:
        """Return True if the service is running (alias for is_running)."""
        return self.is_running()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _open_capture(self) -> Optional[cv2.VideoCapture]:
        """Open a cv2.VideoCapture for the configured source."""
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            return None
        return cap

    def _capture_loop(self) -> None:
        """Background thread: read frames, handle reconnection with exponential backoff."""
        frame_interval = 1.0 / max(self.fps_target, 1)
        retry = 0

        cap = self._open_capture()

        while not self._stop_event.is_set():
            # --- reconnect if needed ---
            if cap is None or not cap.isOpened():
                if retry >= self.MAX_RETRIES:
                    logger.critical(
                        "VideoIngestionService: max retries (%d) exceeded for source=%s. Stopping.",
                        self.MAX_RETRIES,
                        self.source,
                    )
                    self._stop_event.set()
                    break

                delay = 2 ** retry  # 1, 2, 4, 8, 16 seconds
                logger.warning(
                    "VideoIngestionService: connection lost for source=%s. Retry %d/%d in %ds.",
                    self.source,
                    retry + 1,
                    self.MAX_RETRIES,
                    delay,
                )
                self._stop_event.wait(timeout=delay)
                if self._stop_event.is_set():
                    break

                cap = self._open_capture()
                retry += 1
                continue

            # --- read a frame ---
            loop_start = time.monotonic()
            ret, bgr = cap.read()

            if not ret:
                # Connection lost — release and trigger reconnect
                cap.release()
                cap = None
                continue

            # Successful read — reset retry counter
            retry = 0

            timestamp = datetime.now(timezone.utc)
            frame = Frame(
                camera_id=self.camera_id,
                timestamp=timestamp,
                data=bgr,
            )

            try:
                self._frame_queue.put_nowait(frame)
            except queue.Full:
                # Drop oldest frame to make room
                try:
                    self._frame_queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self._frame_queue.put_nowait(frame)
                except queue.Full:
                    pass

            # --- throttle to fps_target ---
            elapsed = time.monotonic() - loop_start
            sleep_time = frame_interval - elapsed
            if sleep_time > 0:
                self._stop_event.wait(timeout=sleep_time)

        if cap is not None:
            cap.release()
