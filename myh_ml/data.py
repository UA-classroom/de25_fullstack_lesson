from __future__ import annotations

from pathlib import Path
import re

import pandas as pd


APPLICATION_COLUMNS = [
    "source_year",
    "source_file",
    "source_sheet",
    "application_number",
    "education_name",
    "education_area",
    "decision",
    "decision_label",
    "is_approved",
    "county",
    "municipality",
    "yh_credits",
    "study_form",
    "study_pace_pct",
    "provider",
    "provider_type",
    "multiple_municipalities",
    "municipality_count",
    "county_count",
    "applied_rounds",
    "approved_rounds",
    "degree_type",
    "sun5_code",
    "sun5_name",
    "seqf_level",
    "narrow_occupation_area",
]

PREMADE_DATASET_CANDIDATES = [
    "myh_applications_for_ml.parquet",
    "myh_applications_for_ml.csv",
    "myh_applications_2018_2025.parquet",
    "curated_applications.csv",
]


def resolve_lesson_project_dir(start: Path | str | None = None) -> Path:
    """Find the lesson folder from a notebook, script, or package path."""
    search_roots: list[Path] = []
    if start is not None:
        search_roots.append(Path(start).resolve())
    search_roots.append(Path.cwd().resolve())
    search_roots.append(Path(__file__).resolve().parents[1])

    for root in search_roots:
        candidates = [root, *root.parents]
        for candidate in candidates:
            has_package = (candidate / "myh_ml").is_dir()
            has_dataset = (candidate / "dataset").is_dir() or (candidate / "myh_ml" / "dataset").is_dir()
            has_notebooks = (candidate / "notebooks").is_dir()
            if has_package and (has_dataset or has_notebooks):
                return candidate

    raise FileNotFoundError("Could not find the lesson folder containing myh_ml")


def resolve_dataset_dir(project_dir: Path | str | None = None) -> Path:
    project_path = resolve_lesson_project_dir(project_dir)
    candidates = [
        project_path / "dataset",
        project_path / "myh_ml" / "dataset",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(f"No premade dataset folder found under {project_path}")


def resolve_artifact_dir(project_dir: Path | str | None = None) -> Path:
    project_path = resolve_lesson_project_dir(project_dir)
    artifact_dir = project_path / "artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    return artifact_dir

PREMADE_COLUMN_RENAMES = {
    "diarienummer": "application_number",
    "utbildningsnamn": "education_name",
    "utbildningsomrade": "education_area",
    "beslut": "decision",
    "beslut_normalized": "decision_label",
    "lan": "county",
    "kommun": "municipality",
    "yh_poang": "yh_credits",
    "studieform": "study_form",
    "studietakt_pct": "study_pace_pct",
    "studietakt_procent": "study_pace_pct",
    "utbildningsanordnare": "provider",
    "huvudmannatyp": "provider_type",
    "flera_kommuner": "multiple_municipalities",
    "antal_kommuner": "municipality_count",
    "antal_lan": "county_count",
    "sokta_omgangar": "applied_rounds",
    "beviljade_omgangar": "approved_rounds",
    "typ_av_examen": "degree_type",
    "sun5_inriktning": "sun5_code",
    "sun5_inriktning_namn": "sun5_name",
    "seqf_niva": "seqf_level",
    "smalt_yrkesomrade": "narrow_occupation_area",
    "beviljad": "is_approved",
}


RAW_COLUMN_RENAMES = {
    "utbildningsområde": "education_area",
    "utbildningsnamn": "education_name",
    "län": "county",
    "kommun": "municipality",
    "yh-poäng": "yh_credits",
    "studieform": "study_form",
    "studietakt %": "study_pace_pct",
    "anordnare administrativ enhet": "provider",
    "utbildningsanordnare administrativ enhet": "provider",
    "utbildningsanordnare, administrativ enhet": "provider",
    "huvudmannatyp": "provider_type",
    "diarienummer": "application_number",
    "beslut": "decision",
    "flera studieorter": "multiple_municipalities",
    "flera studiekommuner": "multiple_municipalities",
    "flera kommuner": "multiple_municipalities",
    "antal studieorter": "municipality_count",
    "antal kommuner": "municipality_count",
    "antal län": "county_count",
    "sökta utbildningsomgångar": "applied_rounds",
    "beviljade utbildningsomgångar": "approved_rounds",
    "typ av examen": "degree_type",
    "examenstyp": "degree_type",
    "sun5 inriktning": "sun5_code",
    "sun5 inriktning namn": "sun5_name",
    "seqf nivå": "seqf_level",
    "smalt yrkesområde": "narrow_occupation_area",
}


DECISION_LABELS = {
    "beviljad": "approved",
    "ej beviljad": "rejected",
    "avslag": "rejected",
    "återkallad": "withdrawn",
}


PROVIDER_TYPE_LABELS = {
    "landsting": "Region",
    "region": "Region",
    "kommun": "Kommun",
    "privat": "Privat",
    "statlig": "Statlig",
}


def normalize_column_name(value: object) -> str:
    text = "" if pd.isna(value) else str(value)
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def clean_text(value: object) -> object:
    if pd.isna(value):
        return pd.NA

    text = str(value).strip()
    text = re.sub(r"\s+", " ", text)
    if not text or text.lower() == "nan":
        return pd.NA

    return text


def normalize_yes_no(value: object) -> str:
    text = clean_text(value)
    if pd.isna(text):
        return "unknown"

    normalized = str(text).strip().lower()
    if normalized in {"ja", "true", "1"}:
        return "yes"
    if normalized in {"nej", "false", "0"}:
        return "no"

    return normalized


def normalize_decision(value: object) -> object:
    text = clean_text(value)
    if pd.isna(text):
        return pd.NA

    return DECISION_LABELS.get(str(text).strip().lower(), str(text).strip().lower())


def select_application_sheet(workbook: pd.ExcelFile) -> str:
    if "Tabell 3" in workbook.sheet_names:
        return "Tabell 3"
    if "Lista" in workbook.sheet_names:
        return "Lista"

    raise ValueError(f"Could not find Tabell 3 or Lista in {workbook.io}")


def find_header_row(path: Path, sheet_name: str) -> int:
    preview = pd.read_excel(path, sheet_name=sheet_name, header=None, nrows=15)

    for row_index, row in preview.iterrows():
        values = {normalize_column_name(value) for value in row.tolist()}
        if "diarienummer" in values and "beslut" in values:
            return int(row_index)

    raise ValueError(f"Could not find a header row in {path.name}, sheet {sheet_name}")


def read_application_workbook(path: Path) -> pd.DataFrame:
    workbook = pd.ExcelFile(path)
    sheet_name = select_application_sheet(workbook)
    header_row = find_header_row(path, sheet_name)

    frame = pd.read_excel(path, sheet_name=sheet_name, header=header_row, dtype=object)
    frame = frame.rename(columns=lambda column: RAW_COLUMN_RENAMES.get(normalize_column_name(column), normalize_column_name(column)))
    frame = frame.loc[:, [column for column in frame.columns if column and not str(column).startswith("unnamed")]]

    frame["source_year"] = int(path.stem)
    frame["source_file"] = path.name
    frame["source_sheet"] = sheet_name

    return frame


def clean_applications(frame: pd.DataFrame) -> pd.DataFrame:
    cleaned = frame.copy()

    for column in APPLICATION_COLUMNS:
        if column not in cleaned.columns:
            cleaned[column] = pd.NA

    text_columns = [
        "source_file",
        "source_sheet",
        "application_number",
        "education_name",
        "education_area",
        "decision",
        "county",
        "municipality",
        "study_form",
        "provider",
        "provider_type",
        "degree_type",
        "sun5_code",
        "sun5_name",
    ]
    for column in text_columns:
        cleaned[column] = cleaned[column].map(clean_text)

    cleaned["decision_label"] = cleaned["decision"].map(normalize_decision)
    cleaned["is_approved"] = cleaned["decision_label"].eq("approved")

    cleaned["provider_type"] = cleaned["provider_type"].map(
        lambda value: PROVIDER_TYPE_LABELS.get(str(value).strip().lower(), value) if pd.notna(value) else pd.NA
    )
    cleaned["multiple_municipalities"] = cleaned["multiple_municipalities"].map(normalize_yes_no)
    cleaned["narrow_occupation_area"] = cleaned["narrow_occupation_area"].map(normalize_yes_no)

    numeric_columns = [
        "source_year",
        "yh_credits",
        "study_pace_pct",
        "municipality_count",
        "county_count",
        "applied_rounds",
        "approved_rounds",
        "seqf_level",
    ]
    for column in numeric_columns:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    cleaned = cleaned.dropna(subset=["application_number", "decision_label"])
    cleaned = cleaned[cleaned["application_number"].astype(str).str.startswith("MYH")]
    cleaned = cleaned.sort_values(["source_year", "application_number"]).drop_duplicates("application_number", keep="first")

    return cleaned[APPLICATION_COLUMNS].reset_index(drop=True)


def read_raw_applications(raw_data_dir: Path | str) -> pd.DataFrame:
    raw_path = Path(raw_data_dir)
    frames = [read_application_workbook(path) for path in sorted(raw_path.glob("*.xlsx"))]

    if not frames:
        raise FileNotFoundError(f"No Excel files found in {raw_path}")

    return clean_applications(pd.concat(frames, ignore_index=True))


def write_curated_outputs(applications: pd.DataFrame, output_dir: Path | str) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    applications.to_csv(output_path / "myh_applications_for_ml.csv", index=False)
    applications.to_parquet(output_path / "myh_applications_for_ml.parquet", index=False)


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported dataset format: {path}")


def standardize_premade_applications(frame: pd.DataFrame) -> pd.DataFrame:
    applications = frame.rename(columns=PREMADE_COLUMN_RENAMES).copy()

    if "decision_label" not in applications.columns and "decision" in applications.columns:
        applications["decision_label"] = applications["decision"].map(normalize_decision)

    if "decision" not in applications.columns and "decision_label" in applications.columns:
        applications["decision"] = applications["decision_label"]

    if "is_approved" not in applications.columns:
        applications["is_approved"] = applications["decision_label"].eq("approved")

    for column in APPLICATION_COLUMNS:
        if column not in applications.columns:
            applications[column] = pd.NA

    for column in ["multiple_municipalities", "narrow_occupation_area"]:
        applications[column] = applications[column].map(normalize_yes_no)

    numeric_columns = [
        "source_year",
        "yh_credits",
        "study_pace_pct",
        "municipality_count",
        "county_count",
        "applied_rounds",
        "approved_rounds",
        "seqf_level",
    ]
    for column in numeric_columns:
        applications[column] = pd.to_numeric(applications[column], errors="coerce")

    applications["is_approved"] = applications["is_approved"].astype(bool)
    return applications[APPLICATION_COLUMNS].reset_index(drop=True)


def load_premade_applications(dataset_dir: Path | str, dataset_name: str = "myh_applications_for_ml.parquet") -> pd.DataFrame:
    dataset_path = Path(dataset_dir)
    preferred_path = dataset_path / dataset_name
    if preferred_path.exists():
        return standardize_premade_applications(read_table(preferred_path))

    for candidate in PREMADE_DATASET_CANDIDATES:
        path = dataset_path / candidate
        if path.exists():
            return standardize_premade_applications(read_table(path))

    raise FileNotFoundError(f"No premade MYH dataset found in {dataset_path}")
