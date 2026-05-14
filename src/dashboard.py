"""
Dashboard — Streamlit-based live monitoring UI for AI Crowd Safety Monitor.

Requirements: 8.1, 8.2, 8.3, 8.4, 8.5, 8.6
"""

import logging
import time
from datetime import datetime, timezone
from typing import Optional

import numpy as np

from src.models import AlertRecord, Frame, RiskLevel, RiskReport

logger = logging.getLogger(__name__)

# 2 FPS → minimum 500 ms between updates per camera
_MIN_UPDATE_INTERVAL = 0.5

# Risk level → display colour (req 8.3)
_RISK_COLOURS = {
    RiskLevel.SAFE: "green",
    RiskLevel.WARNING: "orange",
    RiskLevel.DANGER: "orangered",
    RiskLevel.CRITICAL: "red",
}


def _heatmap_overlay(frame_rgb: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Blend a float32 HxW heatmap onto an RGB frame using the 'jet' colormap."""
    try:
        import matplotlib.cm as cm  # type: ignore

        h, w = frame_rgb.shape[:2]
        # Normalise heatmap to [0, 1]
        hm = heatmap.astype(np.float32)
        hm_min, hm_max = hm.min(), hm.max()
        if hm_max > hm_min:
            hm = (hm - hm_min) / (hm_max - hm_min)

        # Resize heatmap to match frame dimensions
        import cv2  # type: ignore
        hm_resized = cv2.resize(hm, (w, h), interpolation=cv2.INTER_LINEAR)

        # Apply jet colormap → RGBA float [0,1]
        coloured = cm.jet(hm_resized)[:, :, :3]  # drop alpha channel
        coloured_uint8 = (coloured * 255).astype(np.uint8)

        # Alpha blend
        blended = (
            (1 - alpha) * frame_rgb.astype(np.float32)
            + alpha * coloured_uint8.astype(np.float32)
        ).clip(0, 255).astype(np.uint8)
        return blended
    except Exception as exc:
        logger.warning("Heatmap overlay failed: %s", exc)
        return frame_rgb


class Dashboard:
    """Per-camera state container and Streamlit renderer.

    Designed to work both as a Streamlit app (``streamlit run``) and as a
    component called from the pipeline without an active Streamlit session.
    All Streamlit calls are wrapped in try/except so pipeline calls never raise.
    """

    def __init__(self) -> None:
        # Per-camera state keyed by camera_id
        self._frames: dict[str, np.ndarray] = {}          # latest RGB frame
        self._reports: dict[str, RiskReport] = {}         # latest RiskReport
        self._last_update: dict[str, float] = {}          # monotonic time of last update
        self._alerts: list[AlertRecord] = []              # global alert history

    # ------------------------------------------------------------------
    # Public interface called by the pipeline
    # ------------------------------------------------------------------

    def push_frame(self, frame: Frame) -> None:
        """Store the latest video frame for a camera (BGR → RGB conversion)."""
        try:
            import cv2  # type: ignore
            rgb = cv2.cvtColor(frame.data, cv2.COLOR_BGR2RGB)
        except Exception:
            rgb = frame.data  # fallback: use as-is
        self._frames[frame.camera_id] = rgb

    def update(self, report: RiskReport) -> None:
        """Called by the pipeline with each new RiskReport. Throttled to 2 FPS per camera."""
        camera_id = report.camera_id
        now = time.monotonic()

        last = self._last_update.get(camera_id, 0.0)
        if now - last < _MIN_UPDATE_INTERVAL:
            return  # throttle: skip update (req 8.5)

        self._last_update[camera_id] = now
        self._reports[camera_id] = report

        # Attempt a live Streamlit rerun if a session is active
        try:
            import streamlit as st  # type: ignore
            st.rerun()
        except Exception:
            pass  # no active Streamlit session — that's fine

    def push_alert(self, records: list[AlertRecord]) -> None:
        """Called when alerts are dispatched; appends to the alert history."""
        self._alerts.extend(records)

        # Attempt a live Streamlit rerun
        try:
            import streamlit as st  # type: ignore
            st.rerun()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Streamlit rendering
    # ------------------------------------------------------------------

    def render(self) -> None:
        """Render the full Streamlit UI. Call this from the Streamlit script body."""
        try:
            import streamlit as st  # type: ignore
        except ImportError:
            logger.error("Streamlit is not installed; cannot render dashboard.")
            return

        st.title("AI Crowd Safety Monitor")

        # Persist state across reruns via session_state
        if "dashboard" not in st.session_state:
            st.session_state["dashboard"] = self

        dash: Dashboard = st.session_state["dashboard"]

        camera_ids = list(dash._reports.keys()) or list(dash._frames.keys())

        if not camera_ids:
            st.info("Waiting for camera feeds…")
            return

        # --- Per-camera panels (req 8.1, 8.2, 8.6) ---
        for cam_id in camera_ids:
            st.subheader(f"Camera: {cam_id}")
            col_feed, col_info = st.columns([3, 1])

            report: Optional[RiskReport] = dash._reports.get(cam_id)
            frame_rgb: Optional[np.ndarray] = dash._frames.get(cam_id)

            with col_feed:
                if frame_rgb is not None:
                    display = frame_rgb.copy()
                    # Overlay heatmap if density data is available (req 8.2)
                    if report is not None and report.density is not None:
                        display = _heatmap_overlay(display, report.density.heatmap)
                    st.image(display, channels="RGB", use_container_width=True)
                else:
                    st.write("No feed available")

            with col_info:
                if report is not None:
                    colour = _RISK_COLOURS.get(report.risk_level, "grey")
                    # Risk level badge (req 8.3)
                    st.markdown(
                        f"<span style='color:{colour}; font-size:1.4em; font-weight:bold;'>"
                        f"⬤ {report.risk_level.value.upper()}</span>",
                        unsafe_allow_html=True,
                    )
                    # Risk score (req 8.3)
                    st.metric("Risk Score", f"{report.risk_score:.0%}")
                    st.caption(f"Updated: {report.timestamp.strftime('%H:%M:%S')}")
                else:
                    st.write("No risk data yet")

            st.divider()

        # --- Alert panel (req 8.4) ---
        st.subheader("Alert Notifications")
        alerts = dash._alerts
        if not alerts:
            st.write("No alerts dispatched yet.")
        else:
            for record in reversed(alerts[-50:]):  # show most recent 50
                icon = "✅" if record.success else "❌"
                ts = record.sent_at.strftime("%Y-%m-%d %H:%M:%S")
                st.write(f"{icon} **{record.channel}** — {ts}" + (f" — {record.error}" if record.error else ""))


# ---------------------------------------------------------------------------
# Utility Functions
# ---------------------------------------------------------------------------

def build_safety_concerns(reports: dict) -> list:
    concerns = []
    if not reports:
        return concerns
    all_reports = list(reports.values())
    max_report = max(all_reports, key=lambda r: r.risk_score)
    from src.models import RiskLevel, PanicStatus, DensityLevel

    if max_report.risk_level in (RiskLevel.DANGER, RiskLevel.CRITICAL):
        concerns.append({
            "level": "CRITICAL" if max_report.risk_level == RiskLevel.CRITICAL else "HIGH",
            "icon": "🔴",
            "title": f"High Risk Detected — {max_report.risk_level.value.upper()}",
            "detail": f"Peak risk score: {max_report.risk_score:.0%}. {max_report.alert_message}",
        })
    elif max_report.risk_level == RiskLevel.WARNING:
        concerns.append({
            "level": "MEDIUM", "icon": "🟠",
            "title": "Elevated Risk Level — WARNING",
            "detail": f"Risk score reached {max_report.risk_score:.0%}. Monitor closely.",
        })

    max_density = max(all_reports, key=lambda r: r.density.density_per_m2)
    if max_density.density.level in (DensityLevel.HIGH, DensityLevel.CRITICAL):
        concerns.append({
            "level": "HIGH" if max_density.density.level == DensityLevel.CRITICAL else "MEDIUM",
            "icon": "👥",
            "title": f"Overcrowding — {max_density.density.level.value.upper()} density",
            "detail": f"Peak density: {max_density.density.density_per_m2:.2f} p/m² ({max_density.density.person_count} persons).",
        })

    panic_reports = [r for r in all_reports if r.panic.status == PanicStatus.PANIC]
    suspicious_reports = [r for r in all_reports if r.panic.status == PanicStatus.SUSPICIOUS]
    if panic_reports:
        concerns.append({
            "level": "CRITICAL", "icon": "🚨",
            "title": "Panic Behaviour Detected",
            "detail": f"Panic movement in {len(panic_reports)} frame(s). Max magnitude: {max(r.panic.motion_magnitude_mean for r in panic_reports):.2f}.",
        })
    elif suspicious_reports:
        concerns.append({
            "level": "MEDIUM", "icon": "⚠️",
            "title": "Suspicious Movement Detected",
            "detail": f"Abnormal crowd movement in {len(suspicious_reports)} frame(s).",
        })

    fall_reports = [r for r in all_reports if r.panic.fall_detected]
    if fall_reports:
        concerns.append({
            "level": "HIGH", "icon": "🩺",
            "title": "Fall Detected",
            "detail": f"Person fall detected in {len(fall_reports)} frame(s). Immediate attention required.",
        })

    if not concerns:
        concerns.append({
            "level": "SAFE", "icon": "✅",
            "title": "No Safety Concerns Detected",
            "detail": f"Analysis complete. Max risk score: {max_report.risk_score:.0%}. Crowd density within safe limits.",
        })
    return concerns


# ---------------------------------------------------------------------------
# Streamlit entry-point: ``streamlit run src/dashboard.py``
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    _dash = Dashboard()
    _dash.render()
