from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, status

from . import ml_service
from .schemas import ApprovalPredictionOut, ApprovalPredictionPayload


router = APIRouter(prefix="/ml", tags=["machine learning"])


def unavailable(error: Exception) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail=f"ML model is not available: {error}",
    )


@router.get("/status")
def status() -> dict[str, Any]:
    return ml_service.model_status()


@router.get("/approval/metadata")
def approval_metadata() -> dict[str, Any]:
    return ml_service.model_metadata()


@router.get("/approval/features")
def approval_features() -> dict[str, Any]:
    metadata = ml_service.model_metadata()
    return {
        "target": metadata.get("target", "is_approved"),
        "feature_columns": metadata.get("feature_columns", []),
        "notes": metadata.get("notes", []),
    }


@router.get("/approval/options")
def approval_options() -> dict[str, Any]:
    return ml_service.model_options()


@router.get("/approval/sample")
def approval_sample() -> dict[str, Any]:
    return ml_service.sample_payload()


@router.post("/approval/predict", response_model=ApprovalPredictionOut)
def approval_predict(payload: ApprovalPredictionPayload) -> dict[str, Any]:
    try:
        return ml_service.predict_approval(payload.model_dump(exclude_none=True))
    except Exception as error:
        raise unavailable(error) from error
