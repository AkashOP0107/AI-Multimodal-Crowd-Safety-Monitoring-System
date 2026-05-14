"""
Streamlit dashboard for AI Crowd Safety Monitor.
Step 1: Profile screen (name, email, phone)
Step 2: Configure video source — auto-starts on upload
Step 3: Live results + Safety concerns report after completion

Run with (PowerShell):
    $env:PYTHONPATH="."; streamlit run app.py --server.runOnSave false
"""

import os
import queue
import tempfile
import threading
from datetime import datetime, timezone

import cv2
import numpy as np
import streamlit as st

st.set_page_config(page_title="AI Crowd Safety Monitor", layout="wide")

# ---------------------------------------------------------------------------
# Module-level shared state — survives Streamlit reruns
# ---------------------------------------------------------------------------
if "_report_queue" not in st.session_state:
    st.session_state["_report_queue"] = queue.Queue(maxsize=100)
if "_log_queue" not in st.session_state:
    st.session_state["_log_queue"] = queue.Queue(maxsize=500)

_report_queue = st.session_state["_report_queue"]
_log_queue = st.session_state["_log_queue"]


class _QueueDashboard:
    def update(self, report) -> None:
        try:
            _report_queue.put_nowait(report)
        except queue.Full:
            try:
                _report_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                _report_queue.put_nowait(report)
            except queue.Full:
                pass

    def push_alert(self, records) -> None:
        pass


def _run_pipeline(source: str, capacity: int, area: float) -> None:
    from src.models import EventMetadata, SystemConfig
    from src.pipeline import run_monitoring_pipeline
    try:
        event_meta = EventMetadata(
            location="Monitored Area",
            expected_capacity=capacity,
            area_m2=area,
            entry_exit_points=[],
            start_time=datetime.now(timezone.utc),
        )
        import json
        with open("config/config.json", "r") as f:
            cfg_data = json.load(f)
        config = SystemConfig(**cfg_data)
        _log_queue.put_nowait(f"[START] source={source}")
        run_monitoring_pipeline(source, event_meta, config, dashboard=_QueueDashboard())
        _log_queue.put_nowait("[DONE] Analysis complete")
    except Exception as exc:
        _log_queue.put_nowait(f"[ERROR] {exc}")


# ---------------------------------------------------------------------------
# Session state init
# ---------------------------------------------------------------------------
_defaults = {
    "profile_done": False,
    "user_name": "",
    "user_email": "",
    "user_phone": "",
    "pipeline_thread": None,
    "reports": {},
    "log": [],
    "tmp_video_path": None,
    "analysis_done": False,
    "notifications_sent": False,
    "last_upload": None,
    "frames_processed": 0,
    "live_alert_sent": False,
    "demo_messages": [],
}
for k, v in _defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ---------------------------------------------------------------------------
# Always drain queues first — before any rendering
# ---------------------------------------------------------------------------
while not _report_queue.empty():
    try:
        r = _report_queue.get_nowait()
        st.session_state["reports"][r.camera_id] = r
        st.session_state["frames_processed"] += 1
    except queue.Empty:
        break

while not _log_queue.empty():
    try:
        st.session_state["log"].append(_log_queue.get_nowait())
    except queue.Empty:
        break

st.session_state["log"] = st.session_state["log"][-200:]

# Detect pipeline completion
pipeline_thread = st.session_state.get("pipeline_thread")
pipeline_running = pipeline_thread is not None and pipeline_thread.is_alive()

if pipeline_thread is not None and not pipeline_running and not st.session_state["analysis_done"]:
    st.session_state["analysis_done"] = True
    st.rerun()

# Guard: if analysis_done but no reports, reset so source selection shows
if st.session_state["analysis_done"] and not st.session_state["reports"]:
    st.session_state["analysis_done"] = False
    st.session_state["pipeline_thread"] = None

# ---------------------------------------------------------------------------
# STEP 1 — Profile / Login screen
# ---------------------------------------------------------------------------
if not st.session_state["profile_done"]:
    st.title("AI Crowd Safety Monitor")
    st.markdown("---")
    _, col_center, _ = st.columns([1, 2, 1])
    with col_center:
        st.subheader("Create Your Profile")
        st.caption("Your contact details are used to send safety alerts after analysis.")
        name = st.text_input("Full Name", placeholder="John Smith")
        email = st.text_input("Email Address", placeholder="you@example.com")
        phone = st.text_input("Phone Number", placeholder="+919876543210",
                              help="E.164 format e.g. +919876543210")
        if st.button("Continue to Dashboard", type="primary", use_container_width=True):
            errors = []
            if not name.strip():
                errors.append("Name is required.")
            if not email.strip() or "@" not in email:
                errors.append("Valid email is required.")
            if not phone.strip():
                errors.append("Phone number is required.")
            if errors:
                for e in errors:
                    st.error(e)
            else:
                st.session_state["profile_done"] = True
                st.session_state["user_name"] = name.strip()
                st.session_state["user_email"] = email.strip()
                st.session_state["user_phone"] = phone.strip()
                st.rerun()
    st.stop()

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
col_title, col_user = st.columns([4, 1])
with col_title:
    st.title("AI Crowd Safety Monitor")
with col_user:
    st.markdown(
        f"<div style='text-align:right; padding-top:12px'>"
        f"👤 <b>{st.session_state['user_name']}</b><br>"
        f"<small>{st.session_state['user_email']}</small></div>",
        unsafe_allow_html=True,
    )
    if st.button("Logout", use_container_width=True):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()

# ---------------------------------------------------------------------------
# STEP 2 — Video source (only when not running and not done)
# ---------------------------------------------------------------------------
if not pipeline_running and not st.session_state["analysis_done"]:
    st.subheader("Configure Video Source")
    source_type = st.radio(
        "Select input type:",
        ["Upload a video file", "Live webcam (index)", "RTSP stream URL"],
        horizontal=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        capacity = st.number_input("Expected capacity (persons)", min_value=1, value=100, step=10)
    with col2:
        area = st.number_input("Monitored area (m²)", min_value=1.0, value=50.0, step=10.0)

    source = None

    if source_type == "Upload a video file":
        uploaded = st.file_uploader(
            "Upload a crowd video — monitoring starts automatically",
            type=["mp4", "avi", "mov", "mkv"],
        )
        if uploaded is not None and st.session_state.get("last_upload") != uploaded.name:
            suffix = os.path.splitext(uploaded.name)[1]
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            tmp.write(uploaded.read())
            tmp.flush()
            tmp.close()
            st.session_state["tmp_video_path"] = tmp.name
            st.session_state["last_upload"] = uploaded.name
            source = tmp.name

    elif source_type == "Live webcam (index)":
        cam_idx = st.number_input("Webcam index", min_value=0, max_value=10, value=0, step=1)
        if st.button("Start Webcam", type="primary"):
            source = str(int(cam_idx))

    else:
        rtsp_url = st.text_input("RTSP URL", placeholder="rtsp://192.168.1.10:554/stream1")
        if rtsp_url.strip() and st.button("Start Stream", type="primary"):
            source = rtsp_url.strip()

    if source:
        t = threading.Thread(
            target=_run_pipeline,
            args=(source, int(capacity), float(area)),
            daemon=True,
            name="pipeline",
        )
        t.start()
        st.session_state["pipeline_thread"] = t
        st.session_state["analysis_done"] = False
        st.session_state["notifications_sent"] = False
        st.session_state["live_alert_sent"] = False
        st.session_state["reports"] = {}
        st.rerun()

# ---------------------------------------------------------------------------
# Live status bar while running
# ---------------------------------------------------------------------------
if pipeline_running:
    frames_processed = st.session_state["frames_processed"]
    st.info(f"Analysing video... {frames_processed} frame(s) processed so far.")
    if st.button("Stop Analysis"):
        st.session_state["pipeline_thread"] = None
        st.session_state["analysis_done"] = False
        st.rerun()

# ---------------------------------------------------------------------------
# Live results (shown while running AND has data)
# ---------------------------------------------------------------------------
if st.session_state["reports"]:
    from src.dashboard import _heatmap_overlay, _RISK_COLOURS

    if pipeline_running:
        st.markdown("---")
        st.subheader("Live Analysis")

    for cam_id, report in st.session_state["reports"].items():
        if pipeline_running and report.risk_score > 0.70 and not st.session_state.get("live_alert_sent"):
            st.session_state["live_alert_sent"] = True
            from src.notifier import send_sms_alert, send_email_alert
            time_str = report.timestamp.strftime('%H:%M:%S')
            notify_text = (
                f"🚨 **URGENT SAFETY ALERT**\n\n"
                f"**Time:** {time_str}\n"
                f"**Risk Score:** {report.risk_score:.0%}\n\n"
                f"**Details:** {report.alert_message}\n\n"
                f"⚠️ *Immediate response required. Dispatch personnel.*"
            )
            subject = f"[LIVE SAFETY ALERT] Risk Score {report.risk_score:.0%}"
            phone = st.session_state.get("user_phone", "")
            email = st.session_state.get("user_email", "")
            if phone:
                ok, err = send_sms_alert(phone, notify_text)
                if not ok:
                    st.session_state["demo_messages"].append(f"📱 **SMS to {phone}**\n\n{notify_text}")
            if email:
                ok, err = send_email_alert(email, subject, notify_text)
                if not ok:
                    st.session_state["demo_messages"].append(f"📧 **Email to {email}**\n\n**Subject:** {subject}\n\n{notify_text}")
            st.toast("Live safety alert dispatched!", icon="🚨")

        col_info, col_hm = st.columns([1, 2])
        with col_info:
            colour = _RISK_COLOURS.get(report.risk_level, "grey")
            st.markdown(
                f"<span style='color:{colour}; font-size:1.6em; font-weight:bold;'>"
                f"⬤ {report.risk_level.value.upper()}</span>",
                unsafe_allow_html=True,
            )
            st.metric("Risk Score", f"{report.risk_score:.0%}")
            st.metric("Total Unique Persons", report.density.person_count)
            st.metric("Density", f"{report.density.density_per_m2:.2f} p/m²")
            st.caption(f"Panic: {report.panic.status.value}")
            st.caption(f"Updated: {report.timestamp.strftime('%H:%M:%S')}")
            
        with col_hm:
            if report.density.heatmap is not None and report.density.heatmap.size > 0:
                hm_norm = np.clip(report.density.heatmap, 0, 1)
                hm_uint8 = (hm_norm * 255).astype(np.uint8)
                hm_color = cv2.applyColorMap(hm_uint8, cv2.COLORMAP_JET)
                hm_rgb = cv2.cvtColor(hm_color, cv2.COLOR_BGR2RGB)
                st.image(hm_rgb, caption="Density Heatmap", use_container_width=True)
            else:
                st.info("Heatmap not available")

# ---------------------------------------------------------------------------
# Safety Concerns Report (after analysis completes)
# ---------------------------------------------------------------------------
if st.session_state["analysis_done"] and st.session_state["reports"]:
    st.markdown("---")
    st.header("Safety Concerns Report")
    st.caption(f"Analysis completed at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    from src.dashboard import build_safety_concerns
    concerns = build_safety_concerns(st.session_state["reports"])
    colour_map = {"CRITICAL": "#ff4444", "HIGH": "#ff8800", "MEDIUM": "#ffcc00", "SAFE": "#00cc44"}

    for c in concerns:
        bg = colour_map.get(c["level"], "#888888")
        st.markdown(
            f"""<div style="background:{bg}22; border-left:5px solid {bg};
                padding:12px 16px; border-radius:6px; margin-bottom:10px;">
                <span style="font-size:1.3em">{c['icon']}</span>
                <strong style="font-size:1.1em; color:{bg}"> [{c['level']}] {c['title']}</strong>
                <p style="margin:4px 0 0 0; color:#333">{c['detail']}</p>
            </div>""",
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.subheader("Analysis Summary")
    all_r = list(st.session_state["reports"].values())
    max_r = max(all_r, key=lambda r: r.risk_score)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Peak Risk Score", f"{max_r.risk_score:.0%}")
    c2.metric("Risk Level", max_r.risk_level.value.upper())
    c3.metric("Max Persons", max(r.density.person_count for r in all_r))
    c4.metric("Max Density", f"{max(r.density.density_per_m2 for r in all_r):.2f} p/m²")

    st.markdown("---")
    st.subheader("AI Safety Analysis (GPT-4o)")
    with st.spinner("Generating AI safety analysis..."):
        from src.llm_analyst import generate_llm_safety_analysis
        llm_analysis = generate_llm_safety_analysis(st.session_state["reports"])

    if llm_analysis:
        st.markdown(llm_analysis)
    else:
        st.info("LLM analysis unavailable. Set OPENAI_API_KEY to enable GPT-4o analysis.")

    if not st.session_state.get("notifications_sent"):
        from src.notifier import send_sms_alert, send_email_alert
        notify_text = llm_analysis if llm_analysis else max_r.alert_message
        subject = f"[CROWD SAFETY ALERT] {max_r.risk_level.value.upper()} — Risk Score {max_r.risk_score:.0%}"
        st.markdown("---")
        st.subheader("Notifications")
        
        if max_r.risk_score > 0.70:
            phone = st.session_state.get("user_phone", "")
            email = st.session_state.get("user_email", "")
            if phone:
                ok, err = send_sms_alert(phone, notify_text)
                if ok:
                    st.success(f"SMS sent to {phone}")
                else:
                    st.error(f"SMS failed: {err}")
                    st.session_state["demo_messages"].append(f"📱 **SMS to {phone}**\n\n{notify_text}")
            if email:
                ok, err = send_email_alert(email, subject, notify_text)
                if ok:
                    st.success(f"Email sent to {email}")
                else:
                    st.error(f"Email failed: {err}")
                    st.session_state["demo_messages"].append(f"📧 **Email to {email}**\n\n**Subject:** {subject}\n\n{notify_text}")
        else:
            st.info(f"Notifications bypassed: Peak risk score ({max_r.risk_score:.0%}) is below the 70% threshold.")
            
        st.session_state["notifications_sent"] = True

    if st.button("Analyse Another Video"):
        st.session_state["reports"] = {}
        st.session_state["analysis_done"] = False
        st.session_state["pipeline_thread"] = None
        st.session_state["notifications_sent"] = False
        st.session_state["live_alert_sent"] = False
        st.session_state["last_upload"] = None
        tmp = st.session_state.get("tmp_video_path")
        if tmp and os.path.exists(tmp):
            try:
                os.remove(tmp)
            except Exception:
                pass
        st.session_state["tmp_video_path"] = None
        st.rerun()

# ---------------------------------------------------------------------------
# Demo Mode UI
# ---------------------------------------------------------------------------
if st.session_state.get("demo_messages"):
    st.sidebar.markdown("---")
    st.sidebar.subheader("📱 Simulated User Device")
    for msg in reversed(st.session_state["demo_messages"]):
        with st.sidebar.container(border=True):
            st.markdown(msg)

# ---------------------------------------------------------------------------
# Log + auto-refresh
# ---------------------------------------------------------------------------
with st.expander("Pipeline log"):
    for entry in reversed(st.session_state["log"][-30:]):
        st.text(entry)

if pipeline_running:
    import time
    time.sleep(2)
    st.rerun()
