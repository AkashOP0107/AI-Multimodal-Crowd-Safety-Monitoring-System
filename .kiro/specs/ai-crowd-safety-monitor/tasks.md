# Implementation Plan: AI Multimodal Crowd Safety Monitoring System

## Overview

Incremental implementation of the crowd safety pipeline in Python: data models → video ingestion → frame preprocessing → crowd density agent → panic detection agent → risk prediction agent → emergency alert agent → pipeline orchestration → Streamlit dashboard → integration wiring.

## Tasks

- [x] 1. Set up project structure, data models, and dependencies
  - Create directory layout: `src/`, `tests/`, `weights/`, `config/`
  - Create `requirements.txt` with all dependencies (ultralytics, opencv-python, torch, scikit-learn, numpy, pandas, streamlit, twilio, mediapipe, hypothesis, pytest)
  - Implement all data models in `src/models.py`: `Frame`, `ProcessedFrame`, `DensityResult`, `PanicResult`, `RiskReport`, `AlertRecord`, `EventMetadata`, `SystemConfig`, and all enums (`DensityLevel`, `PanicStatus`, `RiskLevel`)
  - _Requirements: 1.3, 3.2, 3.3, 5.1, 5.2, 6.3_

- [x] 2. Implement VideoIngestionService
  - [x] 2.1 Implement `VideoIngestionService` in `src/ingestion.py`
    - Accept RTSP URLs, file paths, and webcam indices as `source`
    - Decode and buffer frames at configurable `fps_target`
    - Emit `Frame` objects with `camera_id`, UTC `timestamp`, and BGR `data`
    - Return `None` from `get_frame()` when no frame is available (non-blocking)
    - Implement exponential backoff reconnection (max 5 retries)
    - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.5_

  - [x] 2.2 Write unit tests for VideoIngestionService
    - Test `get_frame()` returns `None` when buffer is empty
    - Test `Frame` fields are populated correctly
    - Test reconnection retry logic with mocked `cv2.VideoCapture`
    - _Requirements: 1.4, 1.5_

- [x] 3. Implement FramePreprocessor
  - [x] 3.1 Implement `FramePreprocessor` in `src/preprocessor.py`
    - Resize frame to model input dimensions
    - Apply face blurring when `blur_faces=True` using OpenCV face detection
    - Preserve `camera_id` and `timestamp` from source `Frame` in returned `ProcessedFrame`
    - _Requirements: 2.1, 2.2, 2.3, 9.1, 10.3_

  - [x] 3.2 Write property test for FramePreprocessor metadata preservation
    - **Property 7: Frame metadata is preserved through preprocessing**
    - **Validates: Requirements 2.3**
    - Use `hypothesis` to generate arbitrary `camera_id` strings and `datetime` timestamps; assert `ProcessedFrame.camera_id == Frame.camera_id` and `ProcessedFrame.timestamp == Frame.timestamp`

  - [x] 3.3 Write unit tests for FramePreprocessor
    - Test output shape matches model input dimensions
    - Test face blurring is applied when enabled and skipped when disabled
    - _Requirements: 2.1, 2.2_

- [x] 4. Implement CrowdDensityAgent
  - [x] 4.1 Implement `generate_gaussian_heatmap` in `src/density.py`
    - Accept `bboxes: list[tuple[int,int,int,int]]` and `frame_shape: tuple[int,int]`
    - Use NumPy vectorised operations (no Python loops over pixels)
    - Normalise output to `[0.0, 1.0]`, shape `(H, W)`, dtype `float32`
    - _Requirements: 3.4, 12.4_

  - [x] 4.2 Write property test for heatmap shape and normalisation
    - **Property 6: Heatmap shape matches frame shape and values are normalised**
    - **Validates: Requirements 3.4**
    - Use `hypothesis` to generate valid `(H, W)` shapes and bbox lists; assert output shape and value range

  - [x] 4.3 Implement `CrowdDensityAgent` in `src/density.py`
    - Run YOLOv8 person detection (class 0), filter by confidence threshold
    - Compute `density_per_m2 = person_count / area_m2`
    - Classify into `DensityLevel` using threshold bands
    - Call `generate_gaussian_heatmap` to produce heatmap
    - On model exception: return `DensityResult(person_count=0, ...)` and log error with frame ID
    - _Requirements: 3.1, 3.2, 3.3, 3.5, 3.6, 11.1_

  - [x] 4.4 Write property test for density calculation consistency
    - **Property 4: Density is consistent with person count and area**
    - **Validates: Requirements 3.2**
    - Use `hypothesis` to generate `person_count >= 0` and `area_m2 > 0`; assert `density_per_m2 == person_count / area_m2` within 1e-6

  - [x] 4.5 Write property test for density classification exhaustiveness
    - **Property 1: Density classification is exhaustive and mutually exclusive**
    - **Validates: Requirements 3.3**
    - Use `hypothesis` to generate non-negative floats; assert exactly one `DensityLevel` is returned and it matches the correct threshold band

  - [x] 4.6 Write property test for confidence threshold filtering
    - **Property 10: Confidence threshold filtering is respected**
    - **Validates: Requirements 3.5**
    - Use `hypothesis` to generate detection lists with varying confidence scores; assert `person_count` equals count of detections with confidence ≥ threshold

  - [x] 4.7 Write unit tests for CrowdDensityAgent
    - Mock YOLOv8 detections; verify density calculation and heatmap shape
    - Test graceful degradation when model raises exception
    - _Requirements: 3.1, 3.6_

- [x] 5. Implement PanicDetectionAgent
  - [x] 5.1 Implement `compute_farneback_optical_flow` in `src/panic.py`
    - Accept two grayscale `uint8` arrays of identical shape
    - Return flow array of shape `(H, W, 2)` dtype `float32`
    - _Requirements: 4.1_

  - [x] 5.2 Implement `PanicDetectionAgent` in `src/panic.py`
    - Compute dense Farneback optical flow between `prev_frame` and `current_frame`
    - Compute `motion_magnitude_mean` as mean of per-pixel magnitudes
    - Compute `motion_direction_variance` as variance of per-pixel angles
    - Run MediaPipe pose estimation to set `fall_detected`
    - Classify behaviour via trained model into `PanicStatus`
    - On first frame (no prev): return `PanicResult(status=NORMAL, ...)` with zero metrics
    - On model exception: return `PanicResult(status=NORMAL, ...)` and log error
    - _Requirements: 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 11.1_

  - [x] 5.3 Write property test for optical flow metric consistency
    - **Property 8: Optical flow metrics are mathematically consistent**
    - **Validates: Requirements 4.2, 4.3**
    - Use `hypothesis` to generate synthetic flow arrays; assert `motion_magnitude_mean` equals `np.mean(magnitude)` and `motion_direction_variance` equals `np.var(angle)` within 1e-6

  - [x] 5.4 Write unit tests for PanicDetectionAgent
    - Synthetic optical flow arrays; verify magnitude/variance computation
    - Test first-frame default result
    - Test graceful degradation on model exception
    - _Requirements: 4.1, 4.6, 4.7_

- [x] 6. Checkpoint — Ensure all tests pass
  - Run `pytest tests/` and confirm all implemented tests pass. Ask the user if questions arise.

- [x] 7. Implement RiskPredictionAgent
  - [x] 7.1 Implement `classify_risk_level` in `src/risk.py`
    - Map `risk_score` to `RiskLevel`: SAFE ≤ 0.25, WARNING ≤ 0.50, DANGER ≤ 0.75, CRITICAL > 0.75
    - _Requirements: 5.2_

  - [x] 7.2 Write property test for risk level mapping
    - **Property 3: Risk level correctly maps from score**
    - **Validates: Requirements 5.2**
    - Use `hypothesis` to generate floats in `[0.0, 1.0]`; assert mapping is exhaustive and mutually exclusive

  - [x] 7.3 Implement `RiskPredictionAgent` in `src/risk.py`
    - Validate `area_m2 > 0` and `expected_capacity > 0`; raise `ValueError` otherwise
    - Compute `occupancy_ratio = person_count / expected_capacity`
    - Build feature vector: `[density_per_m2, encoded_level, encoded_panic, mag_mean, dir_var, fall_detected, occupancy_ratio]`
    - Call risk model to produce `risk_score` in `[0.0, 1.0]`
    - Classify into `RiskLevel` via `classify_risk_level`
    - Populate non-empty `alert_message` describing risk, density, and panic status
    - Set `data_quality = LOW` when either input agent returned a safe default
    - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 11.3_

  - [x] 7.4 Write property test for risk score bounds
    - **Property 2: Risk score is always in [0.0, 1.0]**
    - **Validates: Requirements 5.1**
    - Use `hypothesis` to generate valid `DensityResult`, `PanicResult`, and `EventMetadata` combinations; assert `0.0 <= risk_score <= 1.0`

  - [x] 7.5 Write property test for occupancy ratio consistency
    - **Property 14: Occupancy ratio is mathematically consistent**
    - **Validates: Requirements 5.4**
    - Use `hypothesis` to generate `person_count >= 0` and `expected_capacity > 0`; assert `occupancy_ratio == person_count / expected_capacity` within 1e-6

  - [x] 7.6 Write unit tests for RiskPredictionAgent
    - Fixed feature vectors; verify score-to-level mapping
    - Test `ValueError` on invalid `EventMetadata`
    - Test `data_quality = LOW` propagation
    - _Requirements: 5.1, 5.2, 5.6, 11.3_

- [x] 8. Implement EmergencyAlertAgent
  - [x] 8.1 Implement `EmergencyAlertAgent` in `src/alerts.py`
    - Dispatch alerts through all configured channels (SMS via Twilio, email, alarm, dashboard)
    - Source Twilio and email credentials from environment variables only
    - Retry failed channels up to 3 times with 5-second delay
    - Return one `AlertRecord` per channel with `channel`, `sent_at`, `success`, and `error`
    - Attempt dashboard channel last as guaranteed local fallback
    - Never raise unhandled exceptions; capture all errors in `AlertRecord`
    - _Requirements: 6.1, 6.2, 6.3, 6.4, 6.5, 6.6, 6.7, 6.8, 9.3_

  - [x] 8.2 Write property test for alert channel coverage
    - **Property 9: Alert channel coverage is complete**
    - **Validates: Requirements 6.2, 6.3**
    - Use `hypothesis` to generate channel lists of size 1–5; assert `len(evaluate_and_alert(report)) == len(channels)` for any `RiskReport`

  - [x] 8.3 Write property test for no unhandled exceptions
    - **Property 5: Alert agent never raises — all errors captured in records**
    - **Validates: Requirements 6.6**
    - Use `hypothesis` to generate arbitrary `RiskReport` values including edge cases; assert no exception is raised and every `AlertRecord.sent_at` is non-null

  - [x] 8.4 Write unit tests for EmergencyAlertAgent
    - Mock Twilio and email clients; verify retry logic and `AlertRecord` creation
    - Test dashboard channel is always last
    - Test all-channels-fail scenario populates `error` fields
    - _Requirements: 6.4, 6.5, 6.7, 6.8_

- [x] 9. Implement pipeline orchestration
  - [x] 9.1 Implement `run_monitoring_pipeline` in `src/pipeline.py`
    - Initialise all six components from `SystemConfig` and `EventMetadata`
    - Main loop: get frame → preprocess → run `CrowdDensityAgent` and `PanicDetectionAgent` → run `RiskPredictionAgent` → push to dashboard → invoke `EmergencyAlertAgent` if `risk_level` in `{DANGER, CRITICAL}`
    - Skip iteration silently when `get_frame()` returns `None`
    - Maintain `prev_frame` reference; pass to `PanicDetectionAgent` from second frame onward
    - Halt gracefully and log critical error if `VideoIngestionService` exhausts all reconnection retries
    - Dispatch stream-down alert via `EmergencyAlertAgent` if stream unavailable > 30 seconds
    - _Requirements: 7.1, 7.2, 7.3, 7.4, 7.5, 7.6, 1.5, 1.6, 6.1, 11.2_

  - [x] 9.2 Write property test for dashboard update on every report
    - **Property 12: Risk report is always pushed to dashboard**
    - **Validates: Requirements 7.5**
    - Use `hypothesis` to generate frame sequences; assert dashboard update is called exactly once per processed frame

  - [x] 9.3 Write property test for alert triggered on DANGER/CRITICAL
    - **Property 13: Alert triggered for all DANGER and CRITICAL reports**
    - **Validates: Requirements 6.1**
    - Use `hypothesis` to generate `RiskReport` values with `risk_level` in `{DANGER, CRITICAL}`; assert `evaluate_and_alert` is called for each

  - [x] 9.4 Write property test for graceful degradation on model failure
    - **Property 11: Graceful degradation on model failure**
    - **Validates: Requirements 11.1, 11.3**
    - Use `hypothesis` with agents configured to raise exceptions; assert pipeline returns safe defaults and `data_quality = LOW` without propagating exceptions

  - [x] 9.5 Write integration tests for pipeline orchestration
    - End-to-end test using a short pre-recorded video clip with known crowd counts
    - Verify high-density frames produce `CRITICAL` risk and trigger alert dispatch
    - _Requirements: 7.1–7.6, 6.1_

- [x] 10. Checkpoint — Ensure all tests pass
  - Run `pytest tests/` and confirm all implemented tests pass. Ask the user if questions arise.

- [x] 11. Implement Streamlit dashboard
  - [x] 11.1 Implement `Dashboard` class in `src/dashboard.py`
    - Display live video feed per active camera
    - Render crowd density heatmap overlaid on camera view when `DensityResult` is received
    - Display current `RiskLevel` and `risk_score` when `RiskReport` is received
    - Display alert notifications in alert panel when an alert is dispatched
    - Throttle dashboard updates to a maximum of 2 FPS
    - Support independent feeds and heatmaps per camera when multiple cameras are configured
    - _Requirements: 8.1, 8.2, 8.3, 8.4, 8.5, 8.6_

  - [x] 11.2 Write unit tests for Dashboard
    - Test heatmap overlay rendering with mock `DensityResult`
    - Test risk indicator updates with mock `RiskReport`
    - Test alert panel notification display
    - _Requirements: 8.2, 8.3, 8.4_

- [x] 12. Wire everything together and validate configuration
  - [x] 12.1 Create `src/main.py` entry point
    - Parse `SystemConfig` and `EventMetadata` from environment / config file
    - Validate `EventMetadata` fields before starting pipeline (raise `ValueError` on invalid values)
    - Call `run_monitoring_pipeline(source, event_meta, config)`
    - _Requirements: 10.1, 10.2, 10.4, 11.4_

  - [x] 12.2 Implement concurrent agent execution in pipeline
    - Use `concurrent.futures.ThreadPoolExecutor` to run `CrowdDensityAgent` and `PanicDetectionAgent` in parallel per frame
    - _Requirements: 12.3_

  - [x] 12.3 Write integration test for multi-camera processing
    - Instantiate two independent pipeline instances with separate `VideoIngestionService` sources
    - Assert results are processed independently and merged correctly on the dashboard
    - _Requirements: 10.5, 8.6_

- [x] 13. Final checkpoint — Ensure all tests pass
  - Run `pytest tests/` and confirm all implemented tests pass. Ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for a faster MVP
- Each task references specific requirements for traceability
- Property tests use `hypothesis`; unit and integration tests use `pytest`
- Checkpoints ensure incremental validation at logical milestones
- All credentials (RTSP, Twilio, email) must come from environment variables — never hardcoded
