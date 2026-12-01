# SmartSite AI — Real-Time Construction Site Safety Monitoring System

End-to-end Computer Vision and Deep Learning safety command center built with **YOLOv8**, **ByteTrack**, **OpenCV**, **FastAPI**, **SQLite**, and **Streamlit**.

## Key Capabilities
- **PPE Compliance Detection:** Fine-tuned YOLOv8n detector with anatomical head/torso association and border-occlusion guardrails.
- **Multi-Object Worker Tracking:** Persistent worker IDs via ByteTrack with per-worker cooldown alert deduplication.
- **Polygon Restricted-Zone Monitoring:** Perspective-aware geometric boundaries (cv2.pointPolygonTest) with PPE and whitelist authorization rules.
- **Near-Miss & Temporal Fall Analysis:** Machinery proximity tracking and multi-frame posture dwell verification.
- **Human-in-the-Loop Command Center:** Interactive 9-module Streamlit dashboard with evidence capture, verification queue, and PDF/CSV audit exports.
