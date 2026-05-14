"""
FramePreprocessor — resizes frames to model input dimensions and optionally blurs faces.

Requirements: 2.1, 2.2, 2.3, 9.1, 10.3
"""

import cv2
import numpy as np

from src.models import Frame, ProcessedFrame

# Default YOLOv8 input size
DEFAULT_MODEL_INPUT_SIZE = (640, 640)


class FramePreprocessor:
    """Resize frames and optionally blur detected faces for GDPR compliance.

    Args:
        model_input_size: Target (width, height) for the resized frame.
    """

    def __init__(self, model_input_size: tuple[int, int] = DEFAULT_MODEL_INPUT_SIZE) -> None:
        self.model_input_size = model_input_size
        self._face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

    def preprocess(self, frame: Frame, blur_faces: bool = False) -> ProcessedFrame:
        """Return a ProcessedFrame with resized image and optional face blurring.

        The ``data`` field holds the (optionally face-blurred) original-resolution
        image.  The ``resized`` field holds the image scaled to ``model_input_size``.
        ``camera_id`` and ``timestamp`` are preserved from the source Frame.

        Args:
            frame: Raw input frame.
            blur_faces: When True, blur all detected faces before the frame is
                        passed to any agent or stored (requirements 2.2, 9.1, 10.3).

        Returns:
            ProcessedFrame with preserved metadata, blurred data, and resized image.
        """
        image = frame.data.copy()

        # Apply face blurring on the original-resolution image (req 2.2, 9.1, 10.3)
        if blur_faces:
            image = self._blur_faces(image)

        # Resize to model input dimensions (req 2.1)
        resized = cv2.resize(image, self.model_input_size)

        return ProcessedFrame(
            camera_id=frame.camera_id,   # req 2.3
            timestamp=frame.timestamp,   # req 2.3
            data=image,
            resized=resized,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _blur_faces(self, image: np.ndarray) -> np.ndarray:
        """Detect faces with Haar cascade and apply Gaussian blur to each region."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self._face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
        )

        for (x, y, w, h) in faces:
            roi = image[y : y + h, x : x + w]
            # Kernel size must be odd; use ~1/3 of the face region, minimum 15
            ksize = max(15, (min(w, h) // 3) | 1)
            image[y : y + h, x : x + w] = cv2.GaussianBlur(roi, (ksize, ksize), 0)

        return image
