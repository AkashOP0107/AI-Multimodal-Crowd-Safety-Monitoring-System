"""
CrowdDensityAgent — YOLOv8 person detection, density computation, and Gaussian heatmap generation.

Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 11.1, 12.4
"""

import logging

import numpy as np

from src.models import DensityLevel, DensityResult, ProcessedFrame

logger = logging.getLogger(__name__)


def generate_gaussian_heatmap(
    bboxes: list[tuple[int, int, int, int]],
    frame_shape: tuple[int, int],
) -> np.ndarray:
    """Generate a normalised Gaussian density heatmap from bounding boxes.

    Uses fully vectorised NumPy operations (meshgrid) — no Python loops over pixels.

    Args:
        bboxes: List of (x1, y1, x2, y2) bounding boxes.
        frame_shape: (H, W) of the output heatmap.

    Returns:
        float32 ndarray of shape (H, W) with values in [0.0, 1.0].
    """
    H, W = frame_shape
    heatmap = np.zeros((H, W), dtype=np.float32)

    if not bboxes:
        return heatmap

    # Build coordinate grids once — shape (H, W)
    ys = np.arange(H, dtype=np.float32)
    xs = np.arange(W, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(xs, ys)  # both (H, W)

    for x1, y1, x2, y2 in bboxes:
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        w = x2 - x1
        h = y2 - y1
        sigma = max(w, h) / 6.0
        if sigma <= 0:
            sigma = 1.0

        # Vectorised Gaussian — shape (H, W)
        dx = grid_x - cx
        dy = grid_y - cy
        gaussian = np.exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma))
        heatmap += gaussian

    # Normalise to [0, 1]
    max_val = heatmap.max()
    if max_val > 0:
        heatmap /= max_val

    return heatmap


def _classify_density(density_per_m2: float) -> DensityLevel:
    """Map a density value to a DensityLevel threshold band."""
    if density_per_m2 < 1.0:
        return DensityLevel.LOW
    elif density_per_m2 < 2.0:
        return DensityLevel.MEDIUM
    elif density_per_m2 < 4.0:
        return DensityLevel.HIGH
    else:
        return DensityLevel.CRITICAL


class CrowdDensityAgent:
    """Detect persons with YOLOv8, compute crowd density, and generate a heatmap.

    Args:
        model_path: Path to YOLOv8 weights file.
        confidence_threshold: Minimum detection confidence to count a person (default 0.5).
    """

    def __init__(self, model_path: str, confidence_threshold: float = 0.5) -> None:
        from ultralytics import YOLO  # lazy import to avoid hard dependency at module load

        self.confidence_threshold = confidence_threshold
        self._model = YOLO(model_path)
        self.tracked_ids = set()

    def analyze(self, frame: ProcessedFrame, area_m2: float) -> DensityResult:
        """Run person detection and return a DensityResult.

        Args:
            frame: Preprocessed frame whose ``data`` field is the BGR image.
            area_m2: Physical area covered by the camera view in square metres.

        Returns:
            DensityResult with person count, density, level, and heatmap.
            On model exception, returns a safe default result with person_count=0.
        """
        H, W = frame.data.shape[:2]

        try:
            # Added imgsz=1024 for higher resolution of small people in dense crowds
            # Added iou=0.6 to allow bounding boxes to overlap more without being suppressed
            results = self._model.track(
                frame.data, 
                classes=[0], 
                persist=True, 
                verbose=False, 
                imgsz=1024, 
                iou=0.6,
                conf=0.15
            )
        except Exception as exc:  # req 3.6, 11.1
            logger.error(
                "CrowdDensityAgent: model inference failed for camera_id=%s — %s",
                frame.camera_id,
                exc,
            )
            return DensityResult(
                person_count=0,
                density_per_m2=0.0,
                level=DensityLevel.LOW,
                heatmap=np.zeros((H, W), dtype=np.float32),
            )

        # Filter by confidence and class=0 (person) — req 3.5
        bboxes: list[tuple[int, int, int, int]] = []
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                if cls == 0 and conf >= self.confidence_threshold:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    bboxes.append((int(x1), int(y1), int(x2), int(y2)))
                    if box.id is not None:
                        self.tracked_ids.add(int(box.id[0]))

        current_frame_persons = len(bboxes)
        person_count = len(self.tracked_ids) if self.tracked_ids else current_frame_persons
        density_per_m2 = current_frame_persons / area_m2  # req 3.2
        level = _classify_density(density_per_m2)  # req 3.3
        heatmap = generate_gaussian_heatmap(bboxes, (H, W))  # req 3.4

        return DensityResult(
            person_count=person_count,
            density_per_m2=density_per_m2,
            level=level,
            heatmap=heatmap,
        )
