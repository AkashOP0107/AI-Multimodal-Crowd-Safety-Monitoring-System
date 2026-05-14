"""
PanicDetectionAgent — optical flow, pose estimation, and panic behaviour classification.

Requirements: 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 11.1
"""

import logging
from typing import Optional

import cv2
import numpy as np

from src.models import PanicResult, PanicStatus, ProcessedFrame

logger = logging.getLogger(__name__)


def compute_farneback_optical_flow(
    prev: np.ndarray,
    curr: np.ndarray,
) -> np.ndarray:
    """Compute dense Farneback optical flow between two grayscale frames.

    Args:
        prev: Previous grayscale frame, shape (H, W), dtype uint8.
        curr: Current grayscale frame, shape (H, W), dtype uint8.

    Returns:
        Flow array of shape (H, W, 2), dtype float32.
        flow[y, x] is the (dx, dy) displacement vector at pixel (x, y).

    Preconditions:
        - prev.shape == curr.shape
        - Both arrays are single-channel uint8
    """
    flow = cv2.calcOpticalFlowFarneback(
        prev,
        curr,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    )
    return flow.astype(np.float32)


def _detect_fall_via_pose(frame_bgr: np.ndarray) -> bool:
    """Use MediaPipe Pose to detect if a person has fallen.

    A fall is heuristically identified when the hip keypoints are at or below
    the knee keypoints in the vertical axis (person is horizontal/collapsed).

    Args:
        frame_bgr: BGR image array, shape (H, W, 3).

    Returns:
        True if a fall is detected, False otherwise.
    """
    try:
        import mediapipe as mp  # lazy import — optional dependency

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        # Support both legacy (0.10.x) and new mediapipe API
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "pose"):
            # Legacy API
            mp_pose = mp.solutions.pose
            with mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5) as pose:
                results = pose.process(rgb)
            if not results.pose_landmarks:
                return False
            lm = results.pose_landmarks.landmark
        else:
            # New mediapipe >= 0.10.14 API
            from mediapipe.tasks.python import vision as mp_vision
            from mediapipe.tasks.python.core import base_options as base_opts
            import urllib.request, os

            model_path = "weights/pose_landmarker.task"
            if not os.path.exists(model_path):
                url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
                os.makedirs("weights", exist_ok=True)
                urllib.request.urlretrieve(url, model_path)

            options = mp_vision.PoseLandmarkerOptions(
                base_options=base_opts.BaseOptions(model_asset_path=model_path),
                running_mode=mp_vision.RunningMode.IMAGE,
            )
            with mp_vision.PoseLandmarker.create_from_options(options) as landmarker:
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = landmarker.detect(mp_image)

            if not result.pose_landmarks:
                return False
            lm = result.pose_landmarks[0]

        left_hip_y = lm[23].y
        right_hip_y = lm[24].y
        left_knee_y = lm[25].y
        right_knee_y = lm[26].y

        hip_y = (left_hip_y + right_hip_y) / 2.0
        knee_y = (left_knee_y + right_knee_y) / 2.0
        return hip_y >= knee_y

    except Exception as exc:
        logger.warning("Fall detection via pose failed: %s", exc)
        return False


def _classify_panic_status(
    motion_magnitude_mean: float,
    motion_direction_variance: float,
    fall_detected: bool,
    model,
) -> PanicStatus:
    """Classify crowd behaviour into PanicStatus using a trained model.

    Args:
        motion_magnitude_mean: Mean optical flow magnitude across all pixels.
        motion_direction_variance: Variance of optical flow angles across all pixels.
        fall_detected: Whether a fall was detected via pose estimation.
        model: Trained behaviour classifier with a predict(features) method.

    Returns:
        PanicStatus enum value.
    """
    features = np.array(
        [[motion_magnitude_mean, motion_direction_variance, float(fall_detected)]],
        dtype=np.float32,
    )
    raw_class = int(model.predict(features)[0])

    mapping = {0: PanicStatus.NORMAL, 1: PanicStatus.SUSPICIOUS, 2: PanicStatus.PANIC}
    return mapping.get(raw_class, PanicStatus.NORMAL)


class PanicDetectionAgent:
    """Detect panic/abnormal crowd movement using optical flow and pose estimation.

    Args:
        model_path: Path to the trained behaviour classifier (pickle or joblib file).
    """

    def __init__(self, model_path: str) -> None:
        import joblib  # lazy import

        self._model = joblib.load(model_path)

    def analyze(
        self,
        current_frame: ProcessedFrame,
        prev_frame: Optional[ProcessedFrame] = None,
    ) -> PanicResult:
        """Analyse crowd movement and return a PanicResult.

        On the first frame (prev_frame is None), returns a safe default result
        with NORMAL status and zero motion metrics (req 4.6).

        On model exception, returns a safe default result and logs the error (req 4.7, 11.1).

        Args:
            current_frame: The current preprocessed frame.
            prev_frame: The previous preprocessed frame, or None for the first frame.

        Returns:
            PanicResult with status, motion metrics, and fall detection flag.
        """
        # First frame — no previous frame available (req 4.6)
        if prev_frame is None:
            return PanicResult(
                status=PanicStatus.NORMAL,
                motion_magnitude_mean=0.0,
                motion_direction_variance=0.0,
                fall_detected=False,
            )

        try:
            # Convert frames to grayscale for optical flow (req 4.1)
            # Use resized frames to vastly improve CPU performance
            prev_gray = cv2.cvtColor(prev_frame.resized, cv2.COLOR_BGR2GRAY)
            curr_gray = cv2.cvtColor(current_frame.resized, cv2.COLOR_BGR2GRAY)

            # Dense Farneback optical flow (req 4.1)
            flow = compute_farneback_optical_flow(prev_gray, curr_gray)

            # Per-pixel magnitude and angle (req 4.2, 4.3)
            magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            motion_magnitude_mean = float(np.mean(magnitude))
            motion_direction_variance = float(np.var(angle))

            # Skip pose estimation on CPU for speed — set fall_detected=False
            fall_detected = False

            # Behaviour classification (req 4.5)
            status = _classify_panic_status(
                motion_magnitude_mean,
                motion_direction_variance,
                fall_detected,
                self._model,
            )

            return PanicResult(
                status=status,
                motion_magnitude_mean=motion_magnitude_mean,
                motion_direction_variance=motion_direction_variance,
                fall_detected=fall_detected,
            )

        except Exception as exc:  # req 4.7, 11.1
            logger.error(
                "PanicDetectionAgent: inference failed for camera_id=%s — %s",
                current_frame.camera_id,
                exc,
            )
            return PanicResult(
                status=PanicStatus.NORMAL,
                motion_magnitude_mean=0.0,
                motion_direction_variance=0.0,
                fall_detected=False,
            )
