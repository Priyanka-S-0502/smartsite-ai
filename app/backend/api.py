from __future__ import annotations
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from app.config import settings
from app.database.db import DatabaseManager

app = FastAPI(
    title="SmartSite AI REST API",
    description="Backend API for real-time construction safety monitoring, incident management, and analytics.",
    version="1.0.0",
)

db = DatabaseManager()


# --- Pydantic Request / Response Models ---
class CameraCreateRequest(BaseModel):
    camera_id: str = Field(..., min_length=2, max_length=32, examples=["CAM-02"])
    name: str = Field(..., min_length=2, max_length=100, examples=["East Scaffolding Zone"])
    location: str = Field(..., min_length=2, max_length=100, examples=["Sector B"])
    source_uri: str = Field(..., min_length=1, examples=["0"])
    status: str = Field(default="ACTIVE", pattern="^(ACTIVE|INACTIVE|MAINTENANCE)$")


class IncidentCreateRequest(BaseModel):
    camera_id: str = Field(..., examples=["CAM-01"])
    track_id: Optional[int] = Field(default=None, examples=[1])
    incident_type: str = Field(..., examples=["PPE_VIOLATION"])
    confidence: float = Field(..., ge=0.0, le=1.0, examples=[0.88])
    risk_level: str = Field(..., pattern="^(LOW|MEDIUM|HIGH|CRITICAL)$", examples=["MEDIUM"])
    explanation: str = Field(default="")
    recommended_action: str = Field(default="")
    evidence_image_path: str = Field(default="")


class IncidentReviewRequest(BaseModel):
    review_status: str = Field(..., pattern="^(PENDING|VERIFIED|FALSE_POSITIVE)$")
    human_verification_result: str = Field(..., min_length=2, max_length=250)


# --- Endpoints ---
@app.get("/health", tags=["System"])
def health_check():
    return {"status": "healthy", "app": settings.APP_NAME, "env": settings.APP_ENV}


@app.get("/model/info", tags=["Models"])
def get_model_info():
    ppe_weights = settings.MODELS_TRAINED_DIR / "ppe_best.pt"
    worker_weights = settings.MODELS_PRETRAINED_DIR / "yolov8n.pt"
    return {
        "worker_detector": {
            "architecture": "YOLOv8n (COCO Pretrained + ByteTrack)",
            "weights_available": worker_weights.exists(),
        },
        "ppe_detector": {
            "architecture": "YOLOv8n Fine-Tuned on Construction Site Safety",
            "weights_available": ppe_weights.exists(),
            "weights_path": str(ppe_weights),
        },
        "default_confidence_threshold": settings.DEFAULT_CONFIDENCE_THRESHOLD,
        "alert_cooldown_seconds": settings.ALERT_COOLDOWN_SECONDS,
    }


@app.get("/cameras", tags=["Cameras"])
def list_cameras():
    return {"cameras": db.list_cameras()}


@app.post("/cameras", tags=["Cameras"])
def create_or_update_camera(payload: CameraCreateRequest):
    cam = db.upsert_camera(
        camera_id=payload.camera_id,
        name=payload.name,
        location=payload.location,
        source_uri=payload.source_uri,
        status=payload.status,
    )
    return {"message": "Camera saved", "camera": cam}


@app.post("/incidents", tags=["Incidents"])
def create_incident(payload: IncidentCreateRequest):
    inc_id = db.create_incident(
        camera_id=payload.camera_id,
        track_id=payload.track_id,
        incident_type=payload.incident_type,
        confidence=payload.confidence,
        risk_level=payload.risk_level,
        explanation=payload.explanation,
        recommended_action=payload.recommended_action,
        evidence_image_path=payload.evidence_image_path,
    )
    return {"message": "Incident logged", "incident_id": inc_id}


@app.get("/incidents", tags=["Incidents"])
def list_incidents(
    risk_level: Optional[str] = Query(default=None),
    review_status: Optional[str] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
):
    rows = db.get_incidents(risk_level=risk_level, review_status=review_status, limit=limit)
    return {"count": len(rows), "incidents": rows}


@app.patch("/incidents/{incident_id}/review", tags=["Incidents"])
def review_incident(incident_id: int, payload: IncidentReviewRequest):
    updated = db.update_incident_review(
        incident_id=incident_id,
        review_status=payload.review_status,
        human_verification_result=payload.human_verification_result,
    )
    if not updated:
        raise HTTPException(status_code=404, detail=f"Incident ID {incident_id} not found")
    return {"message": "Incident review updated", "incident_id": incident_id}


@app.get("/analytics/summary", tags=["Analytics"])
def analytics_summary():
    return db.get_analytics_summary()
