from __future__ import annotations

from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query, Response, status
from fastapi.middleware.cors import CORSMiddleware
from psycopg2 import IntegrityError
from psycopg2.extras import RealDictCursor

from .database import get_connection
from .ml_routes import router as ml_router
from .schemas import (
    AdminDecision,
    ApplicationStatus,
    FundingApplicationCreate,
    FundingApplicationUpdate,
    TokenOut,
    UserLogin,
    UserOut,
    UserRegister,
)
from .security import create_database_token, get_current_user, hash_password, oauth2_scheme, require_admin, verify_password


app = FastAPI(title="MYH Funding Portal API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(ml_router)


def user_out(row: dict) -> dict:
    return {
        "id": row["id"],
        "email": row["email"],
        "full_name": row["full_name"],
        "organization_name": row["organization_name"],
        "role": row["role"],
        "created_at": row["created_at"],
    }


def get_or_create_location(connection, county: str, municipality: str) -> int:
    with connection.cursor() as cursor:
        cursor.execute(
            """
            insert into locations (county, municipality)
            values (%s, %s)
            on conflict (county, municipality) do update
            set county = excluded.county
            returning id
            """,
            (county, municipality),
        )
        return cursor.fetchone()[0]


def ensure_area_exists(connection, education_area_id: int) -> None:
    with connection.cursor() as cursor:
        cursor.execute("select id from education_areas where id = %s", (education_area_id,))
        if cursor.fetchone() is None:
            raise HTTPException(status_code=404, detail="Education area not found")


def application_query(where_sql: str, params: tuple = (), limit: int = 100, offset: int = 0):
    with get_connection() as connection:
        with connection.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute(
                f"""
                select
                    funding_applications.id,
                    funding_applications.education_name,
                    funding_applications.yh_credits,
                    funding_applications.study_form,
                    funding_applications.study_pace_pct,
                    funding_applications.application_round,
                    funding_applications.funding_type,
                    funding_applications.teaching_language,
                    funding_applications.is_new_program,
                    funding_applications.planned_start_year,
                    funding_applications.requested_rounds,
                    funding_applications.seats_per_round,
                    funding_applications.student_places,
                    funding_applications.narrow_occupation_area,
                    funding_applications.nli_required,
                    funding_applications.labor_market_need,
                    funding_applications.employer_involvement_summary,
                    funding_applications.lia_plan,
                    funding_applications.co_funding_description,
                    funding_applications.status,
                    funding_applications.motivation,
                    funding_applications.admin_note,
                    funding_applications.created_at,
                    funding_applications.updated_at,
                    funding_applications.decided_at,
                    education_areas.name as education_area,
                    education_areas.id as education_area_id,
                    locations.county,
                    locations.municipality,
                    users.email as applicant_email,
                    users.full_name as applicant_name,
                    users.organization_name,
                    coalesce(
                        (
                            select json_agg(
                                json_build_object(
                                    'id', employer_references.id,
                                    'organization_name', employer_references.organization_name,
                                    'contact_name', employer_references.contact_name,
                                    'contact_email', employer_references.contact_email,
                                    'can_offer_lia', employer_references.can_offer_lia,
                                    'intends_to_hire', employer_references.intends_to_hire,
                                    'co_funding_description', employer_references.co_funding_description
                                )
                                order by employer_references.organization_name
                            )
                            from employer_references
                            where employer_references.application_id = funding_applications.id
                        ),
                        '[]'::json
                    ) as employer_references
                from funding_applications
                join education_areas on education_areas.id = funding_applications.education_area_id
                join locations on locations.id = funding_applications.location_id
                join users on users.id = funding_applications.user_id
                {where_sql}
                order by funding_applications.created_at desc
                limit %s offset %s
                """,
                (*params, limit, offset),
            )
            return cursor.fetchall()


@app.get("/health")
def health() -> dict:
    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("select 1")
            cursor.fetchone()
    return {"status": "ok", "database": "connected"}


@app.post("/auth/register", response_model=TokenOut, status_code=status.HTTP_201_CREATED)
def register(payload: UserRegister) -> dict:
    with get_connection() as connection:
        try:
            with connection.cursor(cursor_factory=RealDictCursor) as cursor:
                cursor.execute(
                    """
                    insert into users (email, full_name, organization_name, password_hash, role)
                    values (%s, %s, %s, %s, 'provider')
                    returning id, email, full_name, organization_name, role, created_at
                    """,
                    (
                        payload.email.lower(),
                        payload.full_name,
                        payload.organization_name,
                        hash_password(payload.password),
                    ),
                )
                user = cursor.fetchone()
        except IntegrityError:
            raise HTTPException(status_code=409, detail="Email is already registered")

    token = create_database_token(user["id"])
    return {**token, "user": user_out(user)}


@app.post("/auth/login", response_model=TokenOut)
def login(payload: UserLogin) -> dict:
    with get_connection() as connection:
        with connection.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute(
                """
                select id, email, full_name, organization_name, role, created_at, password_hash
                from users
                where email = %s
                """,
                (payload.email.lower(),),
            )
            user = cursor.fetchone()

    if not user or not verify_password(payload.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Invalid email or password")

    token = create_database_token(user["id"])
    return {**token, "user": user_out(user)}


@app.delete("/auth/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(
    current_user: Annotated[dict, Depends(get_current_user)],
    token: Annotated[str, Depends(oauth2_scheme)],
):
    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("delete from auth_tokens where token = %s", (token,))
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.get("/auth/me", response_model=UserOut)
def me(current_user: Annotated[dict, Depends(get_current_user)]) -> dict:
    return current_user


@app.get("/lookups")
def lookups() -> dict:
    with get_connection() as connection:
        with connection.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute("select id, name from education_areas order by name")
            areas = cursor.fetchall()
            cursor.execute("select distinct county from locations order by county")
            counties = [row["county"] for row in cursor.fetchall()]
            cursor.execute("select distinct study_form from historical_applications where study_form is not null order by study_form")
            study_forms = [row["study_form"] for row in cursor.fetchall()]
    return {"education_areas": areas, "counties": counties, "study_forms": study_forms}


@app.get("/historical-applications")
def historical_applications(
    education_area_id: int | None = None,
    decision: str | None = None,
    q: str | None = None,
    limit: int = Query(default=25, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> list[dict]:
    conditions = []
    params: list[object] = []
    if education_area_id:
        conditions.append("historical_applications.education_area_id = %s")
        params.append(education_area_id)
    if decision:
        conditions.append("historical_applications.decision_label = %s")
        params.append(decision)
    if q:
        conditions.append("historical_applications.education_name ilike %s")
        params.append(f"%{q}%")

    where = "where " + " and ".join(conditions) if conditions else ""
    with get_connection() as connection:
        with connection.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute(
                f"""
                select
                    historical_applications.id,
                    historical_applications.application_number,
                    historical_applications.source_year,
                    historical_applications.education_name,
                    historical_applications.education_area_id,
                    historical_applications.decision_label,
                    historical_applications.yh_credits,
                    historical_applications.study_form,
                    education_areas.name as education_area,
                    locations.county,
                    locations.municipality,
                    providers.name as provider,
                    providers.provider_type
                from historical_applications
                join education_areas on education_areas.id = historical_applications.education_area_id
                join locations on locations.id = historical_applications.location_id
                join providers on providers.id = historical_applications.provider_id
                {where}
                order by historical_applications.source_year desc, historical_applications.education_name
                limit %s offset %s
                """,
                (*params, limit, offset),
            )
            return cursor.fetchall()


@app.get("/stats/summary")
def summary_stats() -> dict:
    with get_connection() as connection:
        with connection.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute(
                """
                select
                    count(*) as historical_count,
                    avg(case when decision_label = 'approved' then 1 else 0 end) as historical_approval_rate
                from historical_applications
                """
            )
            historical = cursor.fetchone()
            cursor.execute(
                """
                select status, count(*) as count
                from funding_applications
                group by status
                order by status
                """
            )
            statuses = cursor.fetchall()
    return {"historical": historical, "current_applications": statuses}


@app.post("/applications", status_code=status.HTTP_201_CREATED)
def create_application(
    payload: FundingApplicationCreate,
    current_user: Annotated[dict, Depends(get_current_user)],
) -> dict:
    with get_connection() as connection:
        ensure_area_exists(connection, payload.education_area_id)
        location_id = get_or_create_location(connection, payload.county, payload.municipality)
        with connection.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute(
                """
                insert into funding_applications (
                    user_id,
                    education_name,
                    education_area_id,
                    location_id,
                    yh_credits,
                    study_form,
                    study_pace_pct,
                    application_round,
                    funding_type,
                    teaching_language,
                    is_new_program,
                    planned_start_year,
                    requested_rounds,
                    seats_per_round,
                    student_places,
                    narrow_occupation_area,
                    nli_required,
                    labor_market_need,
                    employer_involvement_summary,
                    lia_plan,
                    co_funding_description,
                    motivation,
                    source_historical_application_id
                )
                values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                returning id
                """,
                (
                    current_user["id"],
                    payload.education_name,
                    payload.education_area_id,
                    location_id,
                    payload.yh_credits,
                    payload.study_form,
                    payload.study_pace_pct,
                    payload.application_round,
                    payload.funding_type,
                    payload.teaching_language,
                    payload.is_new_program,
                    payload.planned_start_year,
                    payload.requested_rounds,
                    payload.seats_per_round,
                    payload.student_places,
                    payload.narrow_occupation_area,
                    payload.nli_required,
                    payload.labor_market_need,
                    payload.employer_involvement_summary,
                    payload.lia_plan,
                    payload.co_funding_description,
                    payload.motivation,
                    payload.source_historical_application_id,
                ),
            )
            created = cursor.fetchone()
            for employer_reference in payload.employer_references:
                cursor.execute(
                    """
                    insert into employer_references (
                        application_id,
                        organization_name,
                        contact_name,
                        contact_email,
                        can_offer_lia,
                        intends_to_hire,
                        co_funding_description
                    )
                    values (%s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        created["id"],
                        employer_reference.organization_name,
                        employer_reference.contact_name,
                        str(employer_reference.contact_email),
                        employer_reference.can_offer_lia,
                        employer_reference.intends_to_hire,
                        employer_reference.co_funding_description,
                    ),
                )

    return application_query("where funding_applications.id = %s", (created["id"],), 1, 0)[0]


@app.get("/applications/mine")
def my_applications(
    current_user: Annotated[dict, Depends(get_current_user)],
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> list[dict]:
    return application_query("where funding_applications.user_id = %s", (current_user["id"],), limit, offset)


@app.patch("/applications/{application_id}")
def update_application(
    application_id: int,
    payload: FundingApplicationUpdate,
    current_user: Annotated[dict, Depends(get_current_user)],
) -> dict:
    updates = payload.model_dump(exclude_unset=True)
    if not updates:
        raise HTTPException(status_code=400, detail="No updates provided")

    with get_connection() as connection:
        with connection.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute(
                """
                select user_id, status
                from funding_applications
                where id = %s
                """,
                (application_id,),
            )
            application = cursor.fetchone()
        if not application:
            raise HTTPException(status_code=404, detail="Application not found")
        if application["user_id"] != current_user["id"]:
            raise HTTPException(status_code=403, detail="You can only edit your own applications")
        if application["status"] not in {"submitted", "needs_review"}:
            raise HTTPException(status_code=400, detail="Decided applications cannot be edited")

        location_id = None
        if "county" in updates or "municipality" in updates:
            existing = application_query("where funding_applications.id = %s", (application_id,), 1, 0)[0]
            county = updates.pop("county", existing["county"])
            municipality = updates.pop("municipality", existing["municipality"])
            location_id = get_or_create_location(connection, county, municipality)

        if "education_area_id" in updates:
            ensure_area_exists(connection, updates["education_area_id"])

        set_clauses = []
        params = []
        for column, value in updates.items():
            set_clauses.append(f"{column} = %s")
            params.append(value)
        if location_id:
            set_clauses.append("location_id = %s")
            params.append(location_id)
        set_clauses.append("updated_at = now()")
        params.append(application_id)

        with connection.cursor() as cursor:
            cursor.execute(
                f"""
                update funding_applications
                set {", ".join(set_clauses)}
                where id = %s
                """,
                tuple(params),
            )

    return application_query("where funding_applications.id = %s", (application_id,), 1, 0)[0]


@app.post("/applications/{application_id}/withdraw")
def withdraw_application(
    application_id: int,
    current_user: Annotated[dict, Depends(get_current_user)],
) -> dict:
    with get_connection() as connection:
        with connection.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute(
                """
                update funding_applications
                set status = 'withdrawn', updated_at = now()
                where id = %s and user_id = %s and status in ('submitted', 'needs_review')
                returning id
                """,
                (application_id, current_user["id"]),
            )
            row = cursor.fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Application not found or cannot be withdrawn")
    return application_query("where funding_applications.id = %s", (application_id,), 1, 0)[0]


@app.get("/admin/applications")
def admin_applications(
    admin: Annotated[dict, Depends(require_admin)],
    status_filter: ApplicationStatus | None = Query(default=None, alias="status"),
    limit: int = Query(default=100, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> list[dict]:
    if status_filter:
        return application_query("where funding_applications.status = %s", (status_filter,), limit, offset)
    return application_query("", (), limit, offset)


@app.patch("/admin/applications/{application_id}/decision")
def decide_application(
    application_id: int,
    payload: AdminDecision,
    admin: Annotated[dict, Depends(require_admin)],
) -> dict:
    with get_connection() as connection:
        with connection.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute(
                """
                update funding_applications
                set
                    status = %s,
                    admin_note = %s,
                    decided_by = %s,
                    decided_at = now(),
                    updated_at = now()
                where id = %s
                returning id
                """,
                (payload.status, payload.admin_note, admin["id"], application_id),
            )
            row = cursor.fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Application not found")
    return application_query("where funding_applications.id = %s", (application_id,), 1, 0)[0]
