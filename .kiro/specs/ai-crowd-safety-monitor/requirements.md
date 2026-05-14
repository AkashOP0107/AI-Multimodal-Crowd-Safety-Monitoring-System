# Requirements Document

## Introduction

This document defines the requirements for the AI Multimodal Crowd Safety Monitoring System — an AI-powered pipeline that ingests live CCTV footage, detects dangerous crowd conditions (overcrowding, panic movement, stampede risk), and automatically dispatches alerts to authorities via SMS, email, alarm, and a live dashboard. The system is composed of four cooperative agents (Crowd Density, Panic Detection, Risk Prediction, Emergency Alert) orchestrated by a central pipeline, with a Streamlit dashboard for real-time situational awareness.

## Glossary

- **System**: The AI Multimodal Crowd Safety Monitoring System as a whole
- **Pipeline**: The central orchestration loop that coordinates all agents
- **VideoIngestionService**: Component responsible for capturing and buffering frames from CCTV streams
- **FramePreprocessor**: Component that resizes, normalises, and optionally blurs faces in frames
- **CrowdDensityAgent**: Agent that detects persons via YOLOv8, counts them, computes density, and generates a heatmap
- **PanicDetectionAgent**: Agent that identifies abnormal crowd movement using optical flow and pose estimation
- **RiskPredictionAgent**: Agent that fuses density and panic signals with event metadata to produce a risk score
- **EmergencyAlertAgent**: Agent that dispatches alerts through configured channels when risk exceeds threshold
- **Dashboard**: The Streamlit-based live monitoring interface
- **Frame**: A single decoded video image with camera ID and timestamp
- **ProcessedFrame**: A Frame that has been resized and normalised by the FramePreprocessor
- **DensityResult**: Output of the CrowdDensityAgent containing person count, density, level, and heatmap
- **PanicResult**: Output of the PanicDetectionAgent containing panic status, motion metrics, and fall detection flag
- **RiskReport**: Output of the RiskPredictionAgent containing risk score, risk level, and alert message
- **AlertRecord**: Record of a single alert dispatch attempt including channel, timestamp, success flag, and error
- **EventMetadata**: Contextual information about the monitored event (location, capacity, area, gates, start time)
- **DensityLevel**: Enumeration — LOW (< 1 p/m²), MEDIUM (1–2 p/m²), HIGH (2–4 p/m²), CRITICAL (> 4 p/m²)
- **PanicStatus**: Enumeration — NORMAL, SUSPICIOUS, PANIC
- **RiskLevel**: Enumeration — SAFE (0–25%), WARNING (26–50%), DANGER (51–75%), CRITICAL (76–100%)

---

## Requirements

### Requirement 1: Video Ingestion

**User Story:** As a system operator, I want the system to ingest live and recorded video streams, so that crowd monitoring can operate continuously from any supported source.

#### Acceptance Criteria

1. THE VideoIngestionService SHALL accept RTSP URLs, local file paths, and webcam device indices as video sources.
2. WHEN a video source is provided, THE VideoIngestionService SHALL decode and buffer frames at a configurable target FPS.
3. WHEN a frame is decoded, THE VideoIngestionService SHALL emit a Frame object containing a camera ID, a UTC timestamp, and the raw BGR image array.
4. WHEN `get_frame()` is called and no frame is available, THE VideoIngestionService SHALL return `None` without blocking indefinitely.
5. IF the video source connection is lost, THEN THE VideoIngestionService SHALL attempt automatic reconnection with exponential backoff for a maximum of 5 retries.
6. IF the video source remains unavailable for more than 30 seconds after the first disconnection, THEN THE System SHALL dispatch an alert through the EmergencyAlertAgent.

---

### Requirement 2: Frame Preprocessing

**User Story:** As a system operator, I want frames to be normalised and optionally anonymised before analysis, so that agents receive consistent input and privacy regulations are respected.

#### Acceptance Criteria

1. WHEN a Frame is provided to the FramePreprocessor, THE FramePreprocessor SHALL return a ProcessedFrame resized to the model input dimensions.
2. WHERE face blurring is enabled, THE FramePreprocessor SHALL apply face blurring to all detected faces before the ProcessedFrame is passed to any agent or stored.
3. THE FramePreprocessor SHALL preserve the camera ID and timestamp from the source Frame in the returned ProcessedFrame.

---

### Requirement 3: Crowd Density Detection

**User Story:** As a safety officer, I want the system to count people and measure crowd density in real time, so that I can identify overcrowding before it becomes dangerous.

#### Acceptance Criteria

1. WHEN a ProcessedFrame is provided, THE CrowdDensityAgent SHALL detect all persons using a YOLOv8 model and return a DensityResult.
2. THE CrowdDensityAgent SHALL compute `density_per_m2` as `person_count / area_m2` for any `area_m2 > 0`.
3. THE CrowdDensityAgent SHALL classify density into DensityLevel according to the thresholds: LOW (< 1 p/m²), MEDIUM (1–2 p/m²), HIGH (2–4 p/m²), CRITICAL (> 4 p/m²).
4. THE CrowdDensityAgent SHALL generate a Gaussian heatmap of shape `(H, W)` with all values normalised to `[0.0, 1.0]`, where peaks are located at the centroid of each detected bounding box.
5. THE CrowdDensityAgent SHALL only count detections whose confidence score meets or exceeds the configured confidence threshold.
6. IF the YOLOv8 model raises an exception during inference, THEN THE CrowdDensityAgent SHALL return a DensityResult with `person_count = 0` and log the error with the associated frame ID.

---

### Requirement 4: Panic Detection

**User Story:** As a safety officer, I want the system to detect abnormal crowd movement patterns, so that panic or stampede conditions can be identified early.

#### Acceptance Criteria

1. WHEN a current ProcessedFrame and a previous ProcessedFrame of identical spatial dimensions are provided, THE PanicDetectionAgent SHALL compute dense optical flow using the Farneback algorithm and return a PanicResult.
2. THE PanicDetectionAgent SHALL compute `motion_magnitude_mean` as the mean of the optical flow magnitude across all pixels.
3. THE PanicDetectionAgent SHALL compute `motion_direction_variance` as the variance of the optical flow angle across all pixels.
4. THE PanicDetectionAgent SHALL run pose estimation on the current frame to set `fall_detected` to `True` if a fall is identified.
5. THE PanicDetectionAgent SHALL classify behaviour into PanicStatus (NORMAL, SUSPICIOUS, PANIC) using a trained behaviour model applied to the extracted motion features.
6. WHEN no previous frame is available (first frame of a stream), THE PanicDetectionAgent SHALL return a PanicResult with `status = NORMAL` and zero motion metrics.
7. IF the behaviour model raises an exception during inference, THEN THE PanicDetectionAgent SHALL return a PanicResult with `status = NORMAL` and log the error with the associated frame ID.

---

### Requirement 5: Risk Prediction

**User Story:** As a safety officer, I want the system to fuse crowd density and panic signals into a single risk score, so that I can assess overall danger level at a glance.

#### Acceptance Criteria

1. WHEN a DensityResult, a PanicResult, and an EventMetadata are provided, THE RiskPredictionAgent SHALL produce a RiskReport with a `risk_score` in the range `[0.0, 1.0]`.
2. THE RiskPredictionAgent SHALL classify `risk_score` into RiskLevel: SAFE (≤ 0.25), WARNING (0.25–0.50], DANGER (0.50–0.75], CRITICAL (> 0.75).
3. THE RiskPredictionAgent SHALL include `density_per_m2`, encoded DensityLevel, encoded PanicStatus, `motion_magnitude_mean`, `motion_direction_variance`, `fall_detected`, and `occupancy_ratio` as features for the risk model.
4. THE RiskPredictionAgent SHALL compute `occupancy_ratio` as `person_count / expected_capacity`.
5. THE RiskPredictionAgent SHALL populate `alert_message` in the RiskReport with a non-empty human-readable string describing the risk level, density, and panic status.
6. IF `area_m2 <= 0` or `expected_capacity <= 0` is provided in EventMetadata, THEN THE RiskPredictionAgent SHALL raise a `ValueError` with a descriptive message.

---

### Requirement 6: Emergency Alert Dispatch

**User Story:** As an authority, I want to receive immediate notifications when dangerous crowd conditions are detected, so that I can respond before an incident escalates.

#### Acceptance Criteria

1. WHEN a RiskReport with `risk_level` of DANGER or CRITICAL is produced, THE Pipeline SHALL invoke the EmergencyAlertAgent.
2. WHEN invoked, THE EmergencyAlertAgent SHALL attempt to dispatch an alert through every configured channel (SMS, email, alarm, dashboard).
3. THE EmergencyAlertAgent SHALL return one AlertRecord per configured channel, each containing the channel name, a `sent_at` timestamp, a `success` flag, and an `error` field.
4. IF a channel dispatch fails, THEN THE EmergencyAlertAgent SHALL retry up to 3 times with a 5-second delay before marking the AlertRecord as failed.
5. IF all retries for a channel are exhausted, THEN THE EmergencyAlertAgent SHALL set `AlertRecord.success = False` and populate `AlertRecord.error` with the failure reason.
6. THE EmergencyAlertAgent SHALL never raise an unhandled exception; all errors SHALL be captured in the corresponding AlertRecord.
7. THE EmergencyAlertAgent SHALL always attempt the dashboard alert channel last as a guaranteed local fallback.
8. WHEN dispatching an SMS alert, THE EmergencyAlertAgent SHALL use the Twilio API with credentials sourced from environment variables.

---

### Requirement 7: Pipeline Orchestration

**User Story:** As a system operator, I want the monitoring pipeline to coordinate all agents continuously, so that every frame is analysed and results are surfaced in real time.

#### Acceptance Criteria

1. THE Pipeline SHALL initialise the VideoIngestionService, FramePreprocessor, CrowdDensityAgent, PanicDetectionAgent, RiskPredictionAgent, and EmergencyAlertAgent before processing begins.
2. WHEN a Frame is retrieved, THE Pipeline SHALL pass it through the FramePreprocessor before forwarding to any agent.
3. WHEN a ProcessedFrame is available, THE Pipeline SHALL invoke the CrowdDensityAgent and PanicDetectionAgent before invoking the RiskPredictionAgent.
4. WHEN `get_frame()` returns `None`, THE Pipeline SHALL skip that iteration and continue to the next frame without error.
5. WHEN a RiskReport is produced, THE Pipeline SHALL push it to the Dashboard.
6. THE Pipeline SHALL maintain a reference to the previous ProcessedFrame and pass it to the PanicDetectionAgent on each iteration after the first.

---

### Requirement 8: Live Dashboard

**User Story:** As a safety officer, I want a live dashboard showing CCTV feeds, heatmaps, risk indicators, and alerts, so that I can monitor the situation at a glance.

#### Acceptance Criteria

1. THE Dashboard SHALL display the live video feed from each active camera.
2. WHEN a DensityResult is received, THE Dashboard SHALL render the crowd density heatmap overlaid on the camera view.
3. WHEN a RiskReport is received, THE Dashboard SHALL display the current risk level and risk score.
4. WHEN an alert is dispatched, THE Dashboard SHALL display a notification in the alert panel.
5. THE Dashboard SHALL update the displayed RiskReport at a maximum rate of 2 FPS to limit WebSocket overhead.
6. WHERE multiple cameras are configured, THE Dashboard SHALL display feeds and heatmaps for each camera independently.

---

### Requirement 9: Privacy and Security

**User Story:** As a data protection officer, I want the system to protect personal data and secure credentials, so that the deployment complies with privacy regulations and is resistant to unauthorised access.

#### Acceptance Criteria

1. WHERE face blurring is enabled, THE FramePreprocessor SHALL apply blurring before any frame is stored or transmitted outside the local processing pipeline.
2. THE System SHALL source all RTSP stream credentials from environment variables and SHALL NOT hardcode them in source code or configuration files.
3. THE System SHALL source all alert channel API keys (Twilio, email) from environment variables and SHALL NOT log them.
4. THE System SHALL NOT persist raw video frames by default; only anonymised heatmaps and metadata SHALL be stored.
5. THE Dashboard SHALL require authentication before granting access to live feeds and reports.

---

### Requirement 10: Configuration and Deployment

**User Story:** As a system operator, I want to configure the system through a single configuration object, so that I can adapt it to different venues and deployment environments without modifying source code.

#### Acceptance Criteria

1. THE System SHALL accept a `SystemConfig` object specifying target FPS, model weight paths, face blur flag, alert channels, and alert threshold.
2. THE System SHALL accept an `EventMetadata` object specifying location, expected capacity, monitored area in m², entry/exit points, and event start time.
3. WHERE `blur_faces = True` is set in `SystemConfig`, THE FramePreprocessor SHALL apply face blurring to every frame.
4. THE System SHALL support running from both a live RTSP stream and a pre-recorded video file using the same pipeline entry point.
5. WHERE multiple cameras are configured, THE System SHALL process each camera stream independently and merge results on the Dashboard.

---

### Requirement 11: Error Handling and Resilience

**User Story:** As a system operator, I want the pipeline to degrade gracefully under failure conditions, so that monitoring continues even when individual components encounter errors.

#### Acceptance Criteria

1. IF a model inference failure occurs in any agent, THEN THE agent SHALL return a safe default result and log the error with the frame ID, without propagating the exception to the Pipeline.
2. IF the VideoIngestionService fails to reconnect after 5 retries, THEN THE System SHALL log a critical error and halt the pipeline gracefully.
3. WHEN an agent returns a safe default result due to an error, THE RiskPredictionAgent SHALL include a `data_quality = LOW` flag in the RiskReport.
4. IF `EventMetadata` contains invalid values (`area_m2 <= 0` or `expected_capacity <= 0`), THEN THE System SHALL raise a `ValueError` before the pipeline starts.

---

### Requirement 12: Performance

**User Story:** As a system operator, I want the pipeline to process frames within latency bounds, so that alerts are issued in near real time.

#### Acceptance Criteria

1. THE Pipeline SHALL process each frame end-to-end (ingestion through risk report) within 500 milliseconds on a system equipped with an NVIDIA T4 GPU or equivalent.
2. THE Pipeline SHALL support a target processing rate of 5 frames per second.
3. THE CrowdDensityAgent and PanicDetectionAgent SHALL be invocable concurrently for the same frame to reduce per-frame latency.
4. THE CrowdDensityAgent SHALL generate heatmaps using NumPy vectorised operations without Python-level loops over individual pixels.
