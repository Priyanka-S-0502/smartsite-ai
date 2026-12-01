from __future__ import annotations
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import json
import tempfile
import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from app.config import settings
from app.main import SmartSitePipeline
from app.database.db import DatabaseManager
from app.monitoring.zone_monitor import ZoneMonitor, SafetyZone
from app.reports.report_generator import ReportGenerator

st.set_page_config(
    page_title="SmartSite AI | Industrial Safety Command Center",
    page_icon="🦺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Interactive Animated Cyber-Industrial Background & Glassmorphism CSS ---
st.markdown(
    """
    <style>
    @keyframes gridMove {
        0% { background-position: 0px 0px, 0px 0px, 0% 50%; }
        50% { background-position: 40px 40px, 40px 40px, 100% 50%; }
        100% { background-position: 80px 80px, 80px 80px, 0% 50%; }
    }
    @keyframes pulseGlow {
        0%, 100% { box-shadow: 0 0 18px rgba(245, 158, 11, 0.25); }
        50% { box-shadow: 0 0 32px rgba(56, 189, 248, 0.40); }
    }
    @keyframes scanLine {
        0% { transform: translateX(-100%); }
        100% { transform: translateX(100%); }
    }

    /* Animated Blueprint Grid + Deep Radial Gradient Canvas */
    [data-testid="stAppViewContainer"] {
        background-color: #060b19;
        background-image:
            linear-gradient(rgba(56, 189, 248, 0.07) 1px, transparent 1px),
            linear-gradient(90deg, rgba(56, 189, 248, 0.07) 1px, transparent 1px),
            radial-gradient(circle at 15% 20%, rgba(245, 158, 11, 0.16) 0%, transparent 45%),
            radial-gradient(circle at 85% 75%, rgba(14, 165, 233, 0.18) 0%, transparent 50%);
        background-size: 40px 40px, 40px 40px, 140% 140%, 140% 140%;
        animation: gridMove 18s linear infinite;
        color: #f1f5f9;
    }

    [data-testid="stHeader"] {
        background: rgba(6, 11, 25, 0.65);
        backdrop-filter: blur(10px);
    }

    /* Frosted Dark Glass Sidebar */
    [data-testid="stSidebar"] {
        background: rgba(15, 23, 42, 0.82);
        backdrop-filter: blur(16px);
        border-right: 1px solid rgba(56, 189, 248, 0.22);
    }
    [data-testid="stSidebar"] * {
        color: #e2e8f0 !important;
    }

    /* Global Text Readability on Dark Canvas */
    h1, h2, h3, h4, p, label, .stMarkdown {
        color: #f1f5f9 !important;
    }

    /* Animated Hero Banner with Light Sweep */
    .hero-banner {
        position: relative;
        overflow: hidden;
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.92) 0%, rgba(30, 41, 59, 0.88) 55%, rgba(180, 83, 9, 0.85) 100%);
        backdrop-filter: blur(14px);
        padding: 1.5rem 1.9rem;
        border-radius: 16px;
        color: #f8fafc;
        margin-bottom: 1.3rem;
        border: 1px solid rgba(245, 158, 11, 0.45);
        border-left: 6px solid #f59e0b;
        animation: pulseGlow 5s ease-in-out infinite;
    }
    .hero-banner::after {
        content: "";
        position: absolute;
        top: 0; left: 0; width: 100%; height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.08), transparent);
        animation: scanLine 6s infinite linear;
        pointer-events: none;
    }
    .hero-title {
        font-size: 1.8rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.4px;
        text-shadow: 0 2px 10px rgba(0, 0, 0, 0.4);
    }
    .hero-sub {
        font-size: 0.96rem;
        color: #cbd5e1;
        margin-top: 0.35rem;
    }
    .status-pill {
        display: inline-block;
        padding: 0.28rem 0.85rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        background: rgba(16, 185, 129, 0.18);
        color: #34d399;
        border: 1px solid #10b981;
        margin-top: 0.6rem;
    }

    /* Interactive Glassmorphic KPI Cards with Hover Lift */
    div[data-testid="stMetric"] {
        background: rgba(15, 23, 42, 0.75);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-top: 4px solid #f59e0b;
        padding: 16px 18px;
        border-radius: 12px;
        transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-4px);
        border-color: #38bdf8;
        box-shadow: 0 8px 24px rgba(56, 189, 248, 0.22);
    }
    div[data-testid="stMetricValue"] {
        color: #38bdf8 !important;
        font-weight: 800 !important;
    }
    div[data-testid="stMetricLabel"] {
        color: #cbd5e1 !important;
    }

    /* Interactive Expander & Form Containers */
    div[data-testid="stExpander"], div[data-testid="stForm"] {
        background: rgba(15, 23, 42, 0.72);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 12px;
    }

    /* Glowing Primary Action Buttons */
    button[kind="primary"] {
        background: linear-gradient(90deg, #f59e0b, #ea580c) !important;
        color: #ffffff !important;
        border: none !important;
        font-weight: 700 !important;
        border-radius: 8px !important;
        transition: transform 0.18s ease, box-shadow 0.18s ease !important;
    }
    button[kind="primary"]:hover {
        transform: scale(1.02);
        box-shadow: 0 0 18px rgba(245, 158, 11, 0.55) !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Initialize backend services in session state
if "db" not in st.session_state:
    st.session_state.db = DatabaseManager()
if "zone_monitor" not in st.session_state:
    st.session_state.zone_monitor = ZoneMonitor()

db: DatabaseManager = st.session_state.db
zone_monitor: ZoneMonitor = st.session_state.zone_monitor

# --- Sidebar Navigation ---
with st.sidebar:
    st.markdown("## 🦺 SmartSite AI")
    st.caption("Autonomous Site Safety Command Center")

    PAGES = [
        "🏠 Executive Command Center",
        "🎥 Live Vision & Video Studio",
        "🪖 PPE Compliance Inspector",
        "🚧 Interactive Zone Designer",
        "⚠️ Near-Miss & Fall Monitor",
        "🗂️ Human Verification Queue",
        "📈 Analytics & PDF/CSV Reports",
        "🧠 Model Evaluation Lab",
        "⚙️ Cameras & Thresholds",
    ]
    selected_page = st.radio("Command Modules", PAGES)
    st.divider()

    summary_side = db.get_analytics_summary()
    st.markdown("**Live Site Telemetry**")
    s1, s2 = st.columns(2)
    s1.metric("Alerts", summary_side["total_incidents"])
    s2.metric("Pending", summary_side["pending_reviews"])

    st.info(
        "AI Governance: Automated risk detections assist safety officers and require human verification."
    )


def render_hero(title: str, subtitle: str, badge: str = "SYSTEM ONLINE • YOLOv8 + BYTETRACK ACTIVE") -> None:
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-title">{title}</div>
            <div class="hero-sub">{subtitle}</div>
            <div class="status-pill">● {badge}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def get_pipeline(camera_id: str, conf: float, cooldown: int, enable_pose: bool = False) -> SmartSitePipeline:
    return SmartSitePipeline(
        camera_id=camera_id,
        conf_threshold=conf,
        cooldown_seconds=cooldown,
        enable_sound=False,
        enable_pose=enable_pose,
    )


# ==============================================================================
# 1. EXECUTIVE COMMAND CENTER
# ==============================================================================
if selected_page == "🏠 Executive Command Center":
    render_hero(
        "SmartSite AI — Construction Safety Command Center",
        "Real-time PPE compliance, polygon restricted-zone protection, proximity monitoring & human-in-the-loop incident triage.",
    )

    summary = db.get_analytics_summary()
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Workers Tracked", summary["total_workers_logged"])
    c2.metric("Total Incidents", summary["total_incidents"])
    c3.metric("PPE Violations", summary["ppe_violations"])
    c4.metric("High / Critical", summary["high_priority_incidents"])
    c5.metric("Pending Review", summary["pending_reviews"])

    st.write("")
    col_l, col_r = st.columns([1.2, 1])

    with col_l:
        st.subheader("📊 Incident Breakdown by Hazard Type")
        if summary["by_type"]:
            df_type = pd.DataFrame([{"Hazard Type": k, "Count": v} for k, v in summary["by_type"].items()])
            fig = px.bar(
                df_type,
                x="Hazard Type",
                y="Count",
                color="Hazard Type",
                text_auto=True,
                template="plotly_dark",
                color_discrete_sequence=["#f59e0b", "#ef4444", "#38bdf8", "#a855f7"],
            )
            fig.update_layout(
                showlegend=False,
                height=340,
                paper_bgcolor="rgba(15,23,42,0.65)",
                plot_bgcolor="rgba(15,23,42,0.35)",
                margin=dict(t=20, b=20, l=10, r=10),
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No incidents recorded yet. Open **🎥 Live Vision & Video Studio** to run your first scan!")

    with col_r:
        st.subheader("🎯 Severity Risk Gauge")
        if summary["by_severity"]:
            df_sev = pd.DataFrame([{"Severity": k, "Count": v} for k, v in summary["by_severity"].items()])
            color_map = {"LOW": "#38bdf8", "MEDIUM": "#f59e0b", "HIGH": "#f97316", "CRITICAL": "#ef4444"}
            fig_pie = px.pie(
                df_sev,
                names="Severity",
                values="Count",
                hole=0.48,
                template="plotly_dark",
                color="Severity",
                color_discrete_map=color_map,
            )
            fig_pie.update_layout(
                height=340,
                paper_bgcolor="rgba(15,23,42,0.65)",
                margin=dict(t=20, b=20, l=10, r=10),
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        else:
            st.info("Severity distribution will populate automatically once alerts are triggered.")

    st.subheader("🕒 Recent Safety Events Feed")
    incidents = db.get_incidents(limit=10)
    if incidents:
        df_recent = pd.DataFrame(incidents)[
            ["incident_id", "camera_id", "track_id", "incident_type", "risk_level", "confidence", "review_status", "timestamp"]
        ]
        st.dataframe(df_recent, use_container_width=True, hide_index=True)


# ==============================================================================
# 2. LIVE VISION & VIDEO STUDIO
# ==============================================================================
elif selected_page == "🎥 Live Vision & Video Studio":
    render_hero(
        "Live Vision & Video Inspection Studio",
        "Run real-time YOLOv8 + ByteTrack + Zone & PPE analysis on sample site images, uploaded videos, or your live webcam.",
        badge="INFERENCE ENGINE READY",
    )

    cameras = db.list_cameras()
    cam_ids = [c["camera_id"] for c in cameras] or ["CAM-01"]

    tab_sample, tab_upload, tab_webcam = st.tabs([
        "🖼️ One-Click Test Dataset Gallery",
        "📁 Upload Site Video / Image",
        "📷 Live Webcam Stream",
    ])

    with tab_sample:
        test_dir = settings.DATASETS_DIR / "processed" / "test" / "images"
        sample_imgs = sorted([p for p in test_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]) if test_dir.exists() else []

        if not sample_imgs:
            st.warning("No test images found in datasets/processed/test/images.")
        else:
            g1, g2, g3 = st.columns([2, 1, 1])
            chosen_name = g1.selectbox("Choose an Unseen Construction Site Test Image", [p.name for p in sample_imgs[:30]])
            gal_conf = g2.slider("Confidence Threshold", 0.20, 0.80, 0.40, 0.05, key="gal_conf")
            gal_cam = g3.selectbox("Assign Camera", cam_ids, key="gal_cam")

            chosen_path = test_dir / chosen_name
            raw_bgr = cv2.imread(str(chosen_path))
            h, w = raw_bgr.shape[:2]
            if w > 800:
                raw_bgr = cv2.resize(raw_bgr, (800, int(h * (800 / w))))

            if st.button("🔍 Analyze Selected Site Image", type="primary"):
                pipeline = get_pipeline(gal_cam, gal_conf, cooldown=0)
                res = pipeline.process_frame(raw_bgr, fps=1.0)

                col_before, col_after = st.columns(2)
                col_before.image(cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB), caption="Original Site Frame", use_container_width=True)
                col_after.image(cv2.cvtColor(res.annotated_frame, cv2.COLOR_BGR2RGB), caption="SmartSite AI Safety Overlay", use_container_width=True)

                st.subheader("Per-Worker Compliance & Risk Breakdown")
                if res.workers:
                    worker_rows = [
                        {
                            "Worker ID": f"Worker #{wk.track_id}",
                            "Helmet": wk.helmet_status,
                            "Safety Vest": wk.vest_status,
                            "Overall": wk.compliance_status,
                            "Confidence": round(wk.worker_conf, 2),
                            "Evidence Notes": "; ".join(wk.evidence_notes) or "All visible PPE verified",
                        }
                        for wk in res.workers
                    ]
                    st.dataframe(pd.DataFrame(worker_rows), use_container_width=True, hide_index=True)
                else:
                    st.info("No workers detected in this frame (try lowering the confidence slider).")

                if res.incidents:
                    for inc in res.incidents:
                        st.warning(f"**[{inc.risk_level}] {inc.incident_type}** — {inc.explanation}")

    with tab_upload:
        u1, u2, u3 = st.columns(3)
        up_cam = u1.selectbox("Camera ID", cam_ids, key="up_cam")
        up_conf = u2.slider("Confidence", 0.25, 0.85, 0.45, 0.05, key="up_conf")
        up_max_frames = u3.number_input("Max Video Frames", 10, 600, 90, 10)

        uploaded = st.file_uploader("Upload MP4/AVI Video or JPG/PNG Image", type=["mp4", "avi", "mov", "jpg", "jpeg", "png"])
        if uploaded and st.button("▶ Run AI Analysis on Uploaded File", type="primary"):
            pipeline = get_pipeline(up_cam, up_conf, settings.ALERT_COOLDOWN_SECONDS)
            suffix = Path(uploaded.name).suffix.lower()

            if suffix in {".jpg", ".jpeg", ".png"}:
                arr = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr.shape[1] > 800:
                    bgr = cv2.resize(bgr, (800, int(bgr.shape[0] * (800 / bgr.shape[1]))))
                res = pipeline.process_frame(bgr, fps=1.0)
                st.image(cv2.cvtColor(res.annotated_frame, cv2.COLOR_BGR2RGB), use_container_width=True)
                st.success(f"Detected {len(res.workers)} worker(s) | Logged {len(res.dispatched_alerts)} new alert(s).")
            else:
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uploaded.read())
                    tmp_path = Path(tmp.name)

                cap = cv2.VideoCapture(str(tmp_path))
                vid_box = st.empty()
                prog = st.progress(0)
                count = 0
                while cap.isOpened() and count < up_max_frames:
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        break
                    if frame.shape[1] > 800:
                        frame = cv2.resize(frame, (800, int(frame.shape[0] * (800 / frame.shape[1]))))
                    res = pipeline.process_frame(frame, fps=6.0)
                    vid_box.image(cv2.cvtColor(res.annotated_frame, cv2.COLOR_BGR2RGB), use_container_width=True)
                    count += 1
                    prog.progress(min(count / up_max_frames, 1.0))
                cap.release()
                tmp_path.unlink(missing_ok=True)
                st.success(f"Completed video scan ({count} frames processed).")

    with tab_webcam:
        w1, w2, w3 = st.columns(3)
        wc_cam = w1.selectbox("Camera ID", cam_ids, key="wc_cam")
        wc_conf = w2.slider("Confidence", 0.25, 0.85, 0.45, 0.05, key="wc_conf")
        wc_frames = w3.number_input("Capture Frames", 15, 500, 60, 15)

        if st.button("📷 Start Live Webcam Monitoring", type="primary"):
            pipeline = get_pipeline(wc_cam, wc_conf, settings.ALERT_COOLDOWN_SECONDS)
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                st.error("Could not access webcam index 0.")
            else:
                cam_slot = st.empty()
                metrics_slot = st.empty()
                for idx in range(int(wc_frames)):
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        break
                    if frame.shape[1] > 800:
                        frame = cv2.resize(frame, (800, int(frame.shape[0] * (800 / frame.shape[1]))))
                    res = pipeline.process_frame(frame, fps=5.5)
                    cam_slot.image(cv2.cvtColor(res.annotated_frame, cv2.COLOR_BGR2RGB), use_container_width=True)
                    metrics_slot.info(
                        f"Frame {idx + 1}/{int(wc_frames)} | Workers: {len(res.workers)} | "
                        f"Active Incidents: {len(res.incidents)} | Saved Alerts: {len(res.dispatched_alerts)}"
                    )
                cap.release()
                st.success("Webcam monitoring session completed.")


# ==============================================================================
# 3. PPE COMPLIANCE INSPECTOR
# ==============================================================================
elif selected_page == "🪖 PPE Compliance Inspector":
    render_hero(
        "PPE Compliance & Occlusion-Aware Inspector",
        "Tracks Hardhat and Reflective Vest compliance per worker while preventing false violations on cropped or distant subjects.",
    )
    ppe_rows = [i for i in db.get_incidents(limit=150) if "PPE" in i["incident_type"]]
    if ppe_rows:
        st.dataframe(pd.DataFrame(ppe_rows), use_container_width=True, hide_index=True)
    else:
        st.info("No PPE violations logged yet. Analyze a site image or webcam feed to populate this view.")


# ==============================================================================
# 4. INTERACTIVE ZONE DESIGNER
# ==============================================================================
elif selected_page == "🚧 Interactive Zone Designer":
    render_hero(
        "Interactive Polygon Restricted-Zone Designer",
        "Adjust polygon coordinates visually with sliders, preview the danger boundary in real time, and configure authorization rules.",
    )

    col_editor, col_preview = st.columns([1, 1.2])

    with col_editor:
        st.subheader("1. Configure Polygon Coordinates (800×600 Canvas)")
        z_id = st.text_input("Zone ID", value="ZONE-01")
        z_name = st.text_input("Zone Name", value="Restricted Machinery Perimeter")
        z_risk = st.selectbox("Hazard Severity", ["MEDIUM", "HIGH", "CRITICAL"], index=1)

        x_left, x_right = st.slider("Horizontal Span (X1 to X2)", 0, 800, (420, 780), step=10)
        y_top, y_bottom = st.slider("Vertical Span (Y1 to Y2)", 0, 600, (120, 560), step=10)
        slant = st.slider("Perspective Top Slant (Trapezoid Offset px)", -120, 120, 0, step=10)

        poly_coords = [
            [max(0, x_left + slant), y_top],
            [min(800, x_right - slant), y_top],
            [x_right, y_bottom],
            [x_left, y_bottom],
        ]

        req_ppe = st.checkbox("Authorize workers with verified full PPE", value=True)
        wl_str = st.text_input("Whitelisted Worker Tracking IDs (comma-separated)", value="")

        if st.button("💾 Save Restricted Zone to System", type="primary"):
            wl_ids = [int(x.strip()) for x in wl_str.split(",") if x.strip().isdigit()]
            zone_monitor.add_or_update_zone(
                SafetyZone(
                    zone_id=z_id,
                    name=z_name,
                    polygon=poly_coords,
                    risk_level=z_risk,
                    allow_authorized_only=True,
                    require_full_ppe=req_ppe,
                    allowed_track_ids=wl_ids,
                )
            )
            st.success(f"Zone '{z_name}' saved with vertices {poly_coords}!")

    with col_preview:
        st.subheader("2. Live Zone Geometry Preview")
        canvas = np.zeros((600, 800, 3), dtype=np.uint8)
        canvas[:] = (15, 23, 42)

        for gx in range(0, 801, 100):
            cv2.line(canvas, (gx, 0), (gx, 600), (51, 65, 85), 1)
            cv2.putText(canvas, str(gx), (gx + 4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (148, 163, 184), 1)
        for gy in range(0, 601, 100):
            cv2.line(canvas, (0, gy), (800, gy), (51, 65, 85), 1)
            cv2.putText(canvas, str(gy), (4, gy + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (148, 163, 184), 1)

        overlay = canvas.copy()
        pts = np.array(poly_coords, dtype=np.int32)
        cv2.fillPoly(overlay, [pts], (0, 69, 255))
        cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0, canvas)
        cv2.polylines(canvas, [pts], True, (0, 165, 255), 3)

        for idx, (px_x, px_y) in enumerate(poly_coords):
            cv2.circle(canvas, (px_x, px_y), 6, (255, 255, 255), -1)
            cv2.putText(canvas, f"P{idx+1}({px_x},{px_y})", (px_x + 8, px_y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        cv2.putText(canvas, f"{z_name} [{z_risk}]", (poly_coords[0][0] + 10, poly_coords[0][1] + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        st.image(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB), caption="Interactive 800x600 Camera Frame Zone Preview", use_container_width=True)


# ==============================================================================
# 5. NEAR-MISS & FALL MONITOR
# ==============================================================================
elif selected_page == "⚠️ Near-Miss & Fall Monitor":
    render_hero(
        "Spatial Near-Miss & Temporal Fall Analysis",
        "Monitors worker-machinery image-space proximity and multi-frame horizontal ground dwell time.",
    )
    t_nm, t_fall = st.tabs(["🚜 Machinery Near-Miss Log", "🆘 Temporal Fall Alerts"])
    with t_nm:
        st.info("Note: Image-space pixel distance estimates proximity; planar homography calibration is required for physical meter enforcement.")
        nm = [i for i in db.get_incidents(limit=100) if i["incident_type"] == "NEAR_MISS"]
        st.dataframe(pd.DataFrame(nm), use_container_width=True, hide_index=True) if nm else st.write("No near-miss events recorded yet.")
    with t_fall:
        st.info("Temporal Guardrail: Single-frame crouching or bending is filtered out; alerts require sustained horizontal posture.")
        fl = [i for i in db.get_incidents(limit=100) if i["incident_type"] == "POSSIBLE_FALL"]
        st.dataframe(pd.DataFrame(fl), use_container_width=True, hide_index=True) if fl else st.write("No possible fall events recorded yet.")


# ==============================================================================
# 6. HUMAN VERIFICATION QUEUE
# ==============================================================================
elif selected_page == "🗂️ Human Verification Queue":
    render_hero(
        "Human-in-the-Loop Incident Verification Queue",
        "Inspect captured visual evidence, audit AI explanations, and classify alerts as VERIFIED or FALSE_POSITIVE.",
    )

    f1, f2 = st.columns(2)
    r_filt = f1.selectbox("Filter Severity", ["ALL", "LOW", "MEDIUM", "HIGH", "CRITICAL"])
    s_filt = f2.selectbox("Filter Review Status", ["ALL", "PENDING", "VERIFIED", "FALSE_POSITIVE"])

    rows = db.get_incidents(
        risk_level=None if r_filt == "ALL" else r_filt,
        review_status=None if s_filt == "ALL" else s_filt,
        limit=100,
    )

    if not rows:
        st.info("No incidents match the selected filters.")
    else:
        for inc in rows:
            with st.expander(
                f"#{inc['incident_id']} • [{inc['risk_level']}] {inc['incident_type']} • Cam: {inc['camera_id']} • Worker #{inc['track_id']} • ({inc['review_status']})",
                expanded=(inc["review_status"] == "PENDING"),
            ):
                c_img, c_info = st.columns([1, 1.8])
                with c_img:
                    ep = Path(inc["evidence_image_path"]) if inc["evidence_image_path"] else None
                    if ep and ep.exists():
                        st.image(str(ep), caption="Captured Evidence Snapshot", use_container_width=True)
                    else:
                        st.caption("No snapshot image attached.")
                with c_info:
                    st.write(f"**Timestamp:** {inc['timestamp']} | **Confidence:** {inc['confidence']}")
                    st.write(f"**AI Reasoning:** {inc['explanation']}")
                    st.write(f"**Recommended Action:** {inc['recommended_action']}")

                    b1, b2, _ = st.columns([1, 1, 2])
                    if b1.button("✅ Mark Verified", key=f"ver_{inc['incident_id']}"):
                        db.update_incident_review(inc["incident_id"], "VERIFIED", "Confirmed by Safety Officer")
                        st.rerun()
                    if b2.button("❌ False Positive", key=f"fp_{inc['incident_id']}"):
                        db.update_incident_review(inc["incident_id"], "FALSE_POSITIVE", "Dismissed as false alarm")
                        st.rerun()


# ==============================================================================
# 7. ANALYTICS & REPORTS
# ==============================================================================
elif selected_page == "📈 Analytics & PDF/CSV Reports":
    render_hero(
        "Safety Analytics & Automated Compliance Exports",
        "Generate executive PDF safety summaries and raw CSV incident logs for site audits.",
    )
    rg = ReportGenerator(db)
    c1, c2 = st.columns(2)
    with c1:
        if st.button("📄 Export Incident Log (CSV)", type="primary"):
            p = rg.export_csv()
            with open(p, "rb") as f:
                st.download_button("⬇ Download CSV File", f, file_name=p.name, mime="text/csv")
    with c2:
        if st.button("📑 Export Executive Summary (PDF)", type="primary"):
            p = rg.export_pdf()
            with open(p, "rb") as f:
                st.download_button("⬇ Download PDF Report", f, file_name=p.name, mime="application/pdf")


# ==============================================================================
# 8. MODEL EVALUATION LAB
# ==============================================================================
elif selected_page == "🧠 Model Evaluation Lab":
    render_hero(
        "Deep Learning Model Evaluation & Validation Curves",
        "Inspect fine-tuned YOLOv8n training progression, mAP@50, Precision, Recall, and Confusion Matrix.",
    )
    train_dir = settings.MODELS_TRAINED_DIR / "ppe_yolov8n"
    res_csv = train_dir / "results.csv"

    if res_csv.exists():
        df_m = pd.read_csv(res_csv)
        df_m.columns = [c.strip() for c in df_m.columns]
        m_cols = [c for c in df_m.columns if "mAP50" in c or "precision" in c or "recall" in c]
        if m_cols:
            st.subheader("Validation Metrics Progression")
            st.line_chart(df_m[m_cols])
        st.dataframe(df_m.tail(10), use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    if (train_dir / "confusion_matrix.png").exists():
        c1.image(str(train_dir / "confusion_matrix.png"), caption="Confusion Matrix", use_container_width=True)
    if (train_dir / "results.png").exists():
        c2.image(str(train_dir / "results.png"), caption="Training & Validation Curves", use_container_width=True)


# ==============================================================================
# 9. CAMERAS & THRESHOLDS
# ==============================================================================
elif selected_page == "⚙️ Cameras & Thresholds":
    render_hero(
        "Camera Streams & System Settings",
        "Manage multi-camera site feeds (webcam, RTSP, or video files) and inspect active system thresholds.",
    )
    st.dataframe(pd.DataFrame(db.list_cameras()), use_container_width=True, hide_index=True)

    with st.form("cam_reg_form"):
        st.subheader("Add or Update Camera Feed")
        c1, c2 = st.columns(2)
        cid = c1.text_input("Camera ID", value="CAM-02")
        cname = c2.text_input("Camera Name", value="East Scaffolding & Material Hoist")
        c3, c4, c5 = st.columns(3)
        cloc = c3.text_input("Site Sector", value="Sector B")
        curi = c4.text_input("Source URI (0, RTSP URL, or file path)", value="0")
        cstat = c5.selectbox("Status", ["ACTIVE", "INACTIVE", "MAINTENANCE"])

        if st.form_submit_button("Save Camera", type="primary"):
            db.upsert_camera(cid, cname, cloc, curi, cstat)
            st.success(f"Camera {cid} saved.")
            st.rerun()
