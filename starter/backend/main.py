from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .database import get_connection


app = FastAPI(title="MYH Funding Portal API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("select 1")
            cursor.fetchone()
    return {"status": "ok", "database": "connected"}


@app.get("/lookups")
def lookups() -> dict:
    return {
        "education_areas": [],
        "counties": [],
        "study_forms": [],
    }


@app.get("/historical-applications")
def historical_applications() -> list[dict]:
    return []


@app.get("/ml/status")
def ml_status() -> dict:
    return {
        "message": "Add public model endpoints here after training the model.",
    }
