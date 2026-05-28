from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, EmailStr, Field


ApplicationStatus = Literal["submitted", "needs_review", "approved", "rejected", "withdrawn"]


class UserRegister(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8)
    full_name: str = Field(min_length=2, max_length=120)
    organization_name: str = Field(min_length=2, max_length=160)


class UserLogin(BaseModel):
    email: EmailStr
    password: str


class UserOut(BaseModel):
    id: int
    email: EmailStr
    full_name: str
    organization_name: str
    role: str
    created_at: datetime


class TokenOut(BaseModel):
    access_token: str
    token_type: str
    expires_at: datetime
    user: UserOut


class ApprovalPredictionPayload(BaseModel):
    source_year: int | None = Field(default=None, ge=2010, le=2035)
    education_area: str | None = Field(default=None, max_length=160)
    education_name: str | None = Field(default=None, max_length=240)
    county: str | None = Field(default=None, max_length=120)
    municipality: str | None = Field(default=None, max_length=120)
    yh_credits: int | None = Field(default=None, ge=1, le=900)
    study_form: str | None = Field(default=None, max_length=80)
    study_pace_pct: int | None = Field(default=None, ge=1, le=100)
    provider: str | None = Field(default=None, max_length=240)
    provider_type: str | None = Field(default=None, max_length=120)
    multiple_municipalities: str | bool | None = None
    municipality_count: float | None = Field(default=None, ge=1)
    degree_type: str | None = Field(default=None, max_length=160)
    sun5_name: str | None = Field(default=None, max_length=240)
    seqf_level: float | None = Field(default=None, ge=1, le=8)
    narrow_occupation_area: str | bool | None = None
    applied_rounds: float | None = Field(default=None, ge=1)

    model_config = {
        "json_schema_extra": {
            "example": {
                "source_year": 2025,
                "education_area": "Data/IT",
                "education_name": "Data Engineer",
                "county": "Stockholm",
                "municipality": "Stockholm",
                "yh_credits": 400,
                "study_form": "Bunden",
                "study_pace_pct": 100,
                "provider": "Demo YH AB",
                "provider_type": "Privat",
                "multiple_municipalities": "no",
                "municipality_count": 1,
                "degree_type": "Yrkeshogskoleexamen",
                "sun5_name": "Utbildningar inom systemhantering och programmering",
                "seqf_level": 5,
                "narrow_occupation_area": "no",
                "applied_rounds": 3,
            }
        }
    }


class ApprovalPredictionOut(BaseModel):
    predicted_label: Literal["approved", "rejected"]
    is_approved: bool
    approval_probability: float
    threshold: float
    model_name: str
    target: str
    used_features: dict[str, object]


class EmployerReferenceCreate(BaseModel):
    organization_name: str = Field(min_length=2, max_length=160)
    contact_name: str = Field(min_length=2, max_length=120)
    contact_email: EmailStr
    can_offer_lia: bool = True
    intends_to_hire: bool = True
    co_funding_description: str = Field(default="", max_length=600)


class FundingApplicationCreate(BaseModel):
    education_name: str = Field(min_length=2, max_length=240)
    education_area_id: int
    county: str = Field(min_length=2, max_length=120)
    municipality: str = Field(min_length=2, max_length=120)
    yh_credits: int = Field(ge=100, le=900)
    study_form: str = Field(min_length=2, max_length=80)
    study_pace_pct: int = Field(ge=25, le=100)
    application_round: str = Field(default="2026", min_length=4, max_length=20)
    funding_type: Literal["state_grant", "without_state_grant"] = "state_grant"
    teaching_language: Literal["Swedish", "English"] = "Swedish"
    is_new_program: bool = True
    planned_start_year: int = Field(default=2028, ge=2026, le=2035)
    requested_rounds: int = Field(ge=1, le=6)
    seats_per_round: int = Field(ge=5, le=80)
    student_places: int = Field(ge=5, le=500)
    narrow_occupation_area: bool = False
    nli_required: bool = False
    labor_market_need: str = Field(min_length=20, max_length=2000)
    employer_involvement_summary: str = Field(min_length=20, max_length=2000)
    lia_plan: str = Field(min_length=20, max_length=2000)
    co_funding_description: str = Field(default="", max_length=2000)
    motivation: str = Field(min_length=20, max_length=2000)
    employer_references: list[EmployerReferenceCreate] = Field(default_factory=list, max_length=20)
    source_historical_application_id: int | None = None


class FundingApplicationUpdate(BaseModel):
    education_name: str | None = Field(default=None, min_length=2, max_length=240)
    education_area_id: int | None = None
    county: str | None = Field(default=None, min_length=2, max_length=120)
    municipality: str | None = Field(default=None, min_length=2, max_length=120)
    yh_credits: int | None = Field(default=None, ge=100, le=900)
    study_form: str | None = Field(default=None, min_length=2, max_length=80)
    study_pace_pct: int | None = Field(default=None, ge=25, le=100)
    application_round: str | None = Field(default=None, min_length=4, max_length=20)
    funding_type: Literal["state_grant", "without_state_grant"] | None = None
    teaching_language: Literal["Swedish", "English"] | None = None
    is_new_program: bool | None = None
    planned_start_year: int | None = Field(default=None, ge=2026, le=2035)
    requested_rounds: int | None = Field(default=None, ge=1, le=6)
    seats_per_round: int | None = Field(default=None, ge=5, le=80)
    student_places: int | None = Field(default=None, ge=5, le=500)
    narrow_occupation_area: bool | None = None
    nli_required: bool | None = None
    labor_market_need: str | None = Field(default=None, min_length=20, max_length=2000)
    employer_involvement_summary: str | None = Field(default=None, min_length=20, max_length=2000)
    lia_plan: str | None = Field(default=None, min_length=20, max_length=2000)
    co_funding_description: str | None = Field(default=None, max_length=2000)
    motivation: str | None = Field(default=None, min_length=20, max_length=2000)


class AdminDecision(BaseModel):
    status: Literal["needs_review", "approved", "rejected"]
    admin_note: str = Field(default="", max_length=2000)
