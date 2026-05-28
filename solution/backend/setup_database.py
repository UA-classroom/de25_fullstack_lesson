from __future__ import annotations

import os
from pathlib import Path
import sys
from urllib.parse import urlparse, urlunparse

from dotenv import load_dotenv
import pandas as pd
import psycopg2
from psycopg2 import extensions, sql
from psycopg2.extras import execute_values
from pwdlib import PasswordHash


BACKEND_DIR = Path(__file__).resolve().parent
LECTURE_DIR = BACKEND_DIR.parent.parent
DATASET_PATH = LECTURE_DIR / "dataset" / "myh_applications_for_ml.parquet"

load_dotenv(BACKEND_DIR / ".env")

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:postgres123@localhost:5432/myh_funding_demo",
)

password_hash = PasswordHash.recommended()


SCHEMA_SQL = """
create table if not exists users (
    id serial primary key,
    email text not null unique,
    full_name text not null,
    organization_name text not null,
    password_hash text not null,
    role text not null default 'provider' check (role in ('provider', 'admin')),
    created_at timestamptz not null default now()
);

create table if not exists auth_tokens (
    id serial primary key,
    token text not null unique,
    user_id integer not null references users(id) on delete cascade,
    created_at timestamptz not null default now(),
    expires_at timestamptz not null
);

create table if not exists education_areas (
    id serial primary key,
    name text not null unique
);

create table if not exists locations (
    id serial primary key,
    county text not null,
    municipality text not null,
    unique (county, municipality)
);

create table if not exists providers (
    id serial primary key,
    name text not null,
    provider_type text not null,
    unique (name, provider_type)
);

create table if not exists historical_applications (
    id serial primary key,
    application_number text not null unique,
    source_year integer not null,
    source_file text,
    source_sheet text,
    education_name text not null,
    education_area_id integer not null references education_areas(id),
    location_id integer not null references locations(id),
    provider_id integer not null references providers(id),
    yh_credits integer,
    study_form text,
    study_pace_pct integer,
    applied_rounds integer,
    approved_rounds integer,
    degree_type text,
    sun5_code text,
    sun5_name text,
    seqf_level integer,
    decision text,
    decision_label text not null,
    is_approved boolean not null,
    created_at timestamptz not null default now()
);

create table if not exists funding_applications (
    id serial primary key,
    user_id integer not null references users(id) on delete cascade,
    education_name text not null,
    education_area_id integer not null references education_areas(id),
    location_id integer not null references locations(id),
    yh_credits integer not null,
    study_form text not null,
    study_pace_pct integer not null,
    application_round text not null default '2026',
    funding_type text not null default 'state_grant'
        check (funding_type in ('state_grant', 'without_state_grant')),
    teaching_language text not null default 'Swedish'
        check (teaching_language in ('Swedish', 'English')),
    is_new_program boolean not null default true,
    planned_start_year integer not null default 2028,
    requested_rounds integer not null,
    seats_per_round integer not null,
    student_places integer not null,
    narrow_occupation_area boolean not null default false,
    nli_required boolean not null default false,
    labor_market_need text not null default '',
    employer_involvement_summary text not null default '',
    lia_plan text not null default '',
    co_funding_description text not null default '',
    motivation text not null,
    status text not null default 'submitted'
        check (status in ('submitted', 'needs_review', 'approved', 'rejected', 'withdrawn')),
    admin_note text not null default '',
    source_historical_application_id integer references historical_applications(id),
    decided_by integer references users(id),
    decided_at timestamptz,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

create table if not exists employer_references (
    id serial primary key,
    application_id integer not null references funding_applications(id) on delete cascade,
    organization_name text not null,
    contact_name text not null,
    contact_email text not null,
    can_offer_lia boolean not null default true,
    intends_to_hire boolean not null default true,
    co_funding_description text not null default '',
    created_at timestamptz not null default now()
);

create index if not exists historical_applications_year_idx on historical_applications(source_year);
create index if not exists historical_applications_decision_idx on historical_applications(decision_label);
create index if not exists funding_applications_user_idx on funding_applications(user_id);
create index if not exists funding_applications_status_idx on funding_applications(status);
create index if not exists auth_tokens_token_idx on auth_tokens(token);
create index if not exists employer_references_application_idx on employer_references(application_id);
"""


RESET_SQL = """
drop table if exists funding_applications cascade;
drop table if exists employer_references cascade;
drop table if exists historical_applications cascade;
drop table if exists auth_tokens cascade;
drop table if exists users cascade;
drop table if exists providers cascade;
drop table if exists locations cascade;
drop table if exists education_areas cascade;
"""


def maintenance_url(database_url: str) -> tuple[str, str]:
    parsed = urlparse(database_url)
    database_name = parsed.path.lstrip("/") or "postgres"
    maintenance = parsed._replace(path="/postgres")
    return urlunparse(maintenance), database_name


def ensure_database_exists() -> None:
    admin_url, database_name = maintenance_url(DATABASE_URL)
    connection = psycopg2.connect(admin_url)
    connection.set_isolation_level(extensions.ISOLATION_LEVEL_AUTOCOMMIT)
    try:
        with connection.cursor() as cursor:
            cursor.execute("select 1 from pg_database where datname = %s", (database_name,))
            if cursor.fetchone() is None:
                cursor.execute(
                    sql.SQL("create database {}").format(sql.Identifier(database_name))
                )
    finally:
        connection.close()


def value_or_none(value):
    if pd.isna(value):
        return None
    return value


def text_or_unknown(value) -> str:
    if pd.isna(value) or str(value).strip() == "":
        return "Unknown"
    return str(value).strip()


def int_or_none(value):
    if pd.isna(value):
        return None
    return int(value)


def bool_value(value) -> bool:
    if pd.isna(value):
        return False
    return bool(value)


def create_schema(reset: bool) -> None:
    with psycopg2.connect(DATABASE_URL) as connection:
        with connection.cursor() as cursor:
            if reset:
                cursor.execute(RESET_SQL)
            cursor.execute(SCHEMA_SQL)


def read_dataset() -> pd.DataFrame:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Expected dataset at {DATASET_PATH}")
    return pd.read_parquet(DATASET_PATH)


def seed_lookup_tables(connection, applications: pd.DataFrame) -> None:
    areas = sorted(text_or_unknown(value) for value in applications["education_area"].dropna().unique())
    locations = sorted(
        {
            (text_or_unknown(row.county), text_or_unknown(row.municipality))
            for row in applications[["county", "municipality"]].itertuples(index=False)
        }
    )
    providers = sorted(
        {
            (text_or_unknown(row.provider), text_or_unknown(row.provider_type))
            for row in applications[["provider", "provider_type"]].itertuples(index=False)
        }
    )

    with connection.cursor() as cursor:
        execute_values(
            cursor,
            "insert into education_areas (name) values %s on conflict (name) do nothing",
            [(area,) for area in areas],
        )
        execute_values(
            cursor,
            "insert into locations (county, municipality) values %s on conflict (county, municipality) do nothing",
            locations,
        )
        execute_values(
            cursor,
            "insert into providers (name, provider_type) values %s on conflict (name, provider_type) do nothing",
            providers,
        )


def load_lookup_maps(connection) -> tuple[dict[str, int], dict[tuple[str, str], int], dict[tuple[str, str], int]]:
    with connection.cursor() as cursor:
        cursor.execute("select id, name from education_areas")
        area_map = {name: row_id for row_id, name in cursor.fetchall()}

        cursor.execute("select id, county, municipality from locations")
        location_map = {(county, municipality): row_id for row_id, county, municipality in cursor.fetchall()}

        cursor.execute("select id, name, provider_type from providers")
        provider_map = {(name, provider_type): row_id for row_id, name, provider_type in cursor.fetchall()}

    return area_map, location_map, provider_map


def seed_historical_applications(connection, applications: pd.DataFrame) -> None:
    area_map, location_map, provider_map = load_lookup_maps(connection)
    rows = []

    for row in applications.itertuples(index=False):
        area = text_or_unknown(row.education_area)
        county = text_or_unknown(row.county)
        municipality = text_or_unknown(row.municipality)
        provider = text_or_unknown(row.provider)
        provider_type = text_or_unknown(row.provider_type)

        rows.append(
            (
                row.application_number,
                int(row.source_year),
                value_or_none(row.source_file),
                value_or_none(row.source_sheet),
                text_or_unknown(row.education_name),
                area_map[area],
                location_map[(county, municipality)],
                provider_map[(provider, provider_type)],
                int_or_none(row.yh_credits),
                value_or_none(row.study_form),
                int_or_none(row.study_pace_pct),
                int_or_none(row.applied_rounds),
                int_or_none(row.approved_rounds),
                value_or_none(row.degree_type),
                value_or_none(row.sun5_code),
                value_or_none(row.sun5_name),
                int_or_none(row.seqf_level),
                value_or_none(row.decision),
                text_or_unknown(row.decision_label),
                bool_value(row.is_approved),
            )
        )

    with connection.cursor() as cursor:
        execute_values(
            cursor,
            """
            insert into historical_applications (
                application_number,
                source_year,
                source_file,
                source_sheet,
                education_name,
                education_area_id,
                location_id,
                provider_id,
                yh_credits,
                study_form,
                study_pace_pct,
                applied_rounds,
                approved_rounds,
                degree_type,
                sun5_code,
                sun5_name,
                seqf_level,
                decision,
                decision_label,
                is_approved
            )
            values %s
            on conflict (application_number) do nothing
            """,
            rows,
            page_size=1000,
        )


def upsert_user(connection, email: str, full_name: str, organization_name: str, password: str, role: str) -> int:
    with connection.cursor() as cursor:
        cursor.execute(
            """
            insert into users (email, full_name, organization_name, password_hash, role)
            values (%s, %s, %s, %s, %s)
            on conflict (email) do update
            set
                full_name = excluded.full_name,
                organization_name = excluded.organization_name,
                password_hash = excluded.password_hash,
                role = excluded.role
            returning id
            """,
            (email, full_name, organization_name, password_hash.hash(password), role),
        )
        return cursor.fetchone()[0]


def seed_demo_users_and_applications(connection) -> None:
    admin_id = upsert_user(
        connection,
        "admin@myh.demo",
        "MYH Admin",
        "Myndigheten for yrkeshogskolan",
        "admin12345",
        "admin",
    )
    provider_id = upsert_user(
        connection,
        "provider@demo.se",
        "Demo Provider",
        "Demo YH AB",
        "provider12345",
        "provider",
    )

    with connection.cursor() as cursor:
        cursor.execute("select count(*) from funding_applications")
        if cursor.fetchone()[0] > 0:
            return

        cursor.execute("select id from education_areas where name = 'Data/IT'")
        area_id = cursor.fetchone()[0]
        cursor.execute(
            """
            insert into locations (county, municipality)
            values ('Stockholm', 'Stockholm')
            on conflict (county, municipality) do update
            set county = excluded.county
            returning id
            """
        )
        stockholm_id = cursor.fetchone()[0]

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
                status,
                admin_note,
                decided_by,
                decided_at
            )
            values
                (%s, 'Data Engineer', %s, %s, 400, 'Bunden', 100,
                 '2026', 'state_grant', 'Swedish', true, 2028, 3, 32, 96, false, false,
                 'Regional employers report continued need for data engineers who can build reliable data pipelines and APIs.',
                 'The program has been designed with employers that need junior data engineers and can contribute guest lectures, cases and LIA places.',
                 'Partner companies can receive students for two LIA periods focused on pipeline development, warehouse modeling and API integration.',
                 'Employers contribute guest lectures, project cases and LIA supervision.',
                 'We want to run a practical data engineering program with Python, SQL, APIs and cloud oriented projects.',
                 'submitted', '', null, null),
                (%s, 'AI Data Analyst', %s, %s, 400, 'Distans', 100,
                 '2026', 'state_grant', 'Swedish', false, 2028, 2, 30, 60, false, false,
                 'Employers need analysts who can combine statistics, Python and responsible AI workflows.',
                 'The application is backed by employers that can contribute realistic analytics projects and LIA supervision.',
                 'The LIA plan connects students with analytics teams that work with BI, data quality and model monitoring.',
                 'Employers contribute project data, supervision and guest lectures.',
                 'The program focuses on applied analytics, responsible AI workflows and workplace ready portfolio projects.',
                 'approved', 'Strong regional demand and clear technical profile.', %s, now())
            """,
            (provider_id, area_id, stockholm_id, provider_id, area_id, stockholm_id, admin_id),
        )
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
            select id, 'North Data AB', 'Alex Reference', 'alex.reference@example.com', true, true,
                   'Can provide LIA places and senior engineers for guest lectures.'
            from funding_applications
            where education_name = 'Data Engineer'
            """
        )


def main() -> None:
    reset = len(sys.argv) > 1 and sys.argv[1].lower() == "reset"

    ensure_database_exists()
    create_schema(reset=reset)
    applications = read_dataset()

    with psycopg2.connect(DATABASE_URL) as connection:
        seed_lookup_tables(connection, applications)
        seed_historical_applications(connection, applications)
        seed_demo_users_and_applications(connection)

    print("Database ready")
    print(f"Historical rows: {len(applications)}")
    print("Admin login: admin@myh.demo / admin12345")
    print("Provider login: provider@demo.se / provider12345")


if __name__ == "__main__":
    main()
