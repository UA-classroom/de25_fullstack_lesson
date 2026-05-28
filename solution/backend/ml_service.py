from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd


BACKEND_DIR = Path(__file__).resolve().parent
LECTURE_DIR = BACKEND_DIR.parent.parent
ARTIFACT_DIR = LECTURE_DIR / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "myh_approval_model.joblib"
METADATA_PATH = ARTIFACT_DIR / "model_metadata.json"
OPTIONS_PATH = ARTIFACT_DIR / "model_options.json"
SAMPLE_PAYLOAD_PATH = ARTIFACT_DIR / "sample_prediction_payload.json"

if str(LECTURE_DIR) not in sys.path:
    sys.path.insert(0, str(LECTURE_DIR))

from myh_ml.modeling import DEFAULT_FEATURE_VALUES, FEATURE_COLUMNS, coerce_feature_payload  # noqa: E402


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _yes_no(value: str | bool | None) -> str | None:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned in {"true", "yes", "ja", "1"}:
            return "yes"
        if cleaned in {"false", "no", "nej", "0"}:
            return "no"
    return value


def clean_payload(payload: dict[str, Any]) -> dict[str, Any]:
    cleaned = payload.copy()
    cleaned["multiple_municipalities"] = _yes_no(cleaned.get("multiple_municipalities"))
    cleaned["narrow_occupation_area"] = _yes_no(cleaned.get("narrow_occupation_area"))
    return coerce_feature_payload(cleaned)


@lru_cache(maxsize=1)
def load_model_bundle():
    import joblib

    model = joblib.load(MODEL_PATH)
    metadata = _read_json(METADATA_PATH)
    return model, metadata


def model_status() -> dict[str, Any]:
    metadata = _read_json(METADATA_PATH)
    return {
        "model_file_exists": MODEL_PATH.exists(),
        "metadata_file_exists": METADATA_PATH.exists(),
        "sample_payload_file_exists": SAMPLE_PAYLOAD_PATH.exists(),
        "model_path": str(MODEL_PATH),
        "model_name": metadata.get("model_name"),
        "target": metadata.get("target", "is_approved"),
        "feature_count": len(metadata.get("feature_columns", FEATURE_COLUMNS)),
        "loaded": load_model_bundle.cache_info().currsize > 0,
    }


def model_metadata() -> dict[str, Any]:
    metadata = _read_json(METADATA_PATH)
    if metadata:
        return metadata

    return {
        "model_name": "unknown",
        "target": "is_approved",
        "threshold": 0.5,
        "feature_columns": FEATURE_COLUMNS,
    }


def model_options() -> dict[str, Any]:
    return _read_json(OPTIONS_PATH)


def sample_payload() -> dict[str, Any]:
    payload = _read_json(SAMPLE_PAYLOAD_PATH)
    if payload:
        return payload
    return DEFAULT_FEATURE_VALUES.copy()


def predict_approval(payload: dict[str, Any]) -> dict[str, Any]:
    model, metadata = load_model_bundle()
    threshold = float(metadata.get("threshold", 0.5))
    features = clean_payload(payload)
    row = pd.DataFrame([features], columns=FEATURE_COLUMNS)
    probability = float(model.predict_proba(row)[0, 1])
    predicted_label = "approved" if probability >= threshold else "rejected"

    return {
        "predicted_label": predicted_label,
        "is_approved": predicted_label == "approved",
        "approval_probability": probability,
        "threshold": threshold,
        "model_name": metadata.get("model_name", "unknown"),
        "target": metadata.get("target", "is_approved"),
        "used_features": features,
    }
