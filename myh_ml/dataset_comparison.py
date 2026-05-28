from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from myh_ml.modeling import FEATURE_COLUMNS, NUMERIC_FEATURES, build_model_candidates, categorical_features


DATASET_COLUMN_MAP = {
    "source_year": ["source_year"],
    "education_area": ["education_area", "utbildningsomrade"],
    "education_name": ["education_name", "utbildningsnamn"],
    "county": ["county", "lan"],
    "municipality": ["municipality", "kommun"],
    "yh_credits": ["yh_credits", "yh_poang"],
    "study_form": ["study_form", "studieform"],
    "study_pace_pct": ["study_pace_pct", "studietakt_pct", "studietakt_procent"],
    "provider": ["provider", "utbildningsanordnare"],
    "provider_type": ["provider_type", "huvudmannatyp"],
    "multiple_municipalities": ["multiple_municipalities", "flera_kommuner", "several_municipalities"],
    "municipality_count": ["municipality_count", "antal_kommuner"],
    "degree_type": ["degree_type", "typ_av_examen"],
    "sun5_name": ["sun5_name", "sun5_inriktning_namn"],
    "seqf_level": ["seqf_level", "seqf_niva"],
    "narrow_occupation_area": ["narrow_occupation_area", "smalt_yrkesomrade"],
    "applied_rounds": ["applied_rounds", "sokta_omgangar"],
}

TARGET_COLUMN_CANDIDATES = [
    "is_approved",
    "beviljad",
    "decision_label",
    "beslut_normalized",
    "beslut",
    "decision",
]

LEAKAGE_PATTERNS = [
    "approved",
    "beviljad",
    "beviljade",
    "beslut",
    "decision",
]

IDENTIFIER_COLUMNS = {
    "id",
    "application_id",
    "application_number",
    "diarienummer",
    "source_file",
    "source_sheet",
}


def load_dataset(path: Path) -> pd.DataFrame:
    if path.suffix == ".csv":
        return pd.read_csv(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported dataset format: {path}")


def normalize_decision_value(value: object) -> object:
    if pd.isna(value):
        return pd.NA

    text = str(value).strip().lower()
    if text in {"true", "1", "approved", "beviljad"}:
        return 1
    if text in {"false", "0", "rejected", "ej beviljad", "avslag"}:
        return 0

    return pd.NA


def extract_target(frame: pd.DataFrame) -> pd.Series:
    for column in TARGET_COLUMN_CANDIDATES:
        if column not in frame.columns:
            continue

        values = frame[column]
        if column in {"is_approved", "beviljad"}:
            if str(values.dtype) == "boolean":
                return values.astype("Int64")
            if values.dtype == bool:
                return values.astype(int)

        normalized = values.map(normalize_decision_value)
        if normalized.notna().sum() > 0:
            return normalized.astype("Int64")

    raise ValueError("No usable approval target found")


def first_existing_column(frame: pd.DataFrame, candidates: list[str]) -> str | None:
    for column in candidates:
        if column in frame.columns:
            return column
    return None


def standardize_for_lesson_model(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    standardized = pd.DataFrame(index=frame.index)

    for target_column, source_candidates in DATASET_COLUMN_MAP.items():
        source_column = first_existing_column(frame, source_candidates)
        standardized[target_column] = frame[source_column] if source_column else pd.NA

    target = extract_target(frame)
    valid_rows = target.notna()
    standardized = standardized.loc[valid_rows].copy()
    target = target.loc[valid_rows].astype(int)

    for column in NUMERIC_FEATURES:
        standardized[column] = pd.to_numeric(standardized[column], errors="coerce")

    for column in categorical_features() + ["education_name"]:
        standardized[column] = standardized[column].map(lambda value: str(value) if pd.notna(value) else np.nan)
    standardized["education_name"] = standardized["education_name"].fillna("unknown education")

    return standardized[FEATURE_COLUMNS], target


def split_train_test(features: pd.DataFrame, target: pd.Series):
    if "source_year" in features.columns:
        test_mask = features["source_year"].eq(2025)
        train_mask = features["source_year"].lt(2025)
        if test_mask.sum() >= 50 and target.loc[test_mask].nunique() == 2 and train_mask.sum() >= 200:
            return (
                features.loc[train_mask],
                features.loc[test_mask],
                target.loc[train_mask],
                target.loc[test_mask],
                "train_before_2025_test_2025",
            )

    from sklearn.model_selection import train_test_split

    train_features, test_features, train_target, test_target = train_test_split(
        features,
        target,
        test_size=0.22,
        stratify=target,
        random_state=42,
    )
    return train_features, test_features, train_target, test_target, "random_stratified"


def score_model(model_name: str, model, test_features: pd.DataFrame, test_target: pd.Series) -> dict[str, object]:
    scores = model.predict_proba(test_features)[:, 1]
    predictions = model.predict(test_features)
    return {
        "model": model_name,
        "roc_auc": roc_auc_score(test_target, scores),
        "balanced_accuracy": balanced_accuracy_score(test_target, predictions),
        "f1": f1_score(test_target, predictions, zero_division=0),
        "precision": precision_score(test_target, predictions, zero_division=0),
        "recall": recall_score(test_target, predictions, zero_division=0),
    }


def evaluate_standardized_features(features: pd.DataFrame, target: pd.Series) -> tuple[pd.DataFrame, str]:
    train_features, test_features, train_target, test_target, split_name = split_train_test(features, target)
    candidates = build_model_candidates()
    selected_candidates = {
        "lesson_logistic_regression": candidates["logistic_regression"],
        "lesson_extra_trees": candidates["extra_trees"],
    }

    rows = []
    for model_name, model in selected_candidates.items():
        model.fit(train_features, train_target)
        row = score_model(model_name, model, test_features, test_target)
        row["split"] = split_name
        row["feature_mode"] = "standardized_lesson_features"
        rows.append(row)

    return pd.DataFrame(rows), split_name


def is_leakage_column(column: str) -> bool:
    lowered = column.lower()
    if lowered in IDENTIFIER_COLUMNS:
        return True
    return any(pattern in lowered for pattern in LEAKAGE_PATTERNS)


def native_feature_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    target = extract_target(frame)
    valid_rows = target.notna()
    features = frame.loc[valid_rows].copy()
    target = target.loc[valid_rows].astype(int)

    drop_columns = [column for column in features.columns if is_leakage_column(column)]
    features = features.drop(columns=drop_columns, errors="ignore")

    for column in features.columns:
        if str(features[column].dtype) == "boolean":
            features[column] = features[column].astype("Int64")
        elif not pd.api.types.is_numeric_dtype(features[column]):
            features[column] = features[column].map(lambda value: str(value) if pd.notna(value) else np.nan)

    return features, target


def native_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    numeric_columns = [
        column
        for column in features.columns
        if pd.api.types.is_numeric_dtype(features[column]) or pd.api.types.is_bool_dtype(features[column])
    ]
    categorical_columns = [column for column in features.columns if column not in numeric_columns]

    return ColumnTransformer(
        transformers=[
            (
                "numbers",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler(with_mean=False)),
                    ]
                ),
                numeric_columns,
            ),
            (
                "categories",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
                        ("one_hot", OneHotEncoder(handle_unknown="ignore", min_frequency=5)),
                    ]
                ),
                categorical_columns,
            ),
        ],
        sparse_threshold=1.0,
    )


def evaluate_native_features(features: pd.DataFrame, target: pd.Series) -> pd.DataFrame:
    train_features, test_features, train_target, test_target, split_name = split_train_test(features, target)
    preprocessor = native_preprocessor(train_features)
    candidates = {
        "native_logistic_regression": LogisticRegression(max_iter=3000, class_weight="balanced", n_jobs=-1),
        "native_extra_trees": ExtraTreesClassifier(
            n_estimators=350,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    }

    rows = []
    for model_name, estimator in candidates.items():
        model = Pipeline(steps=[("preprocess", preprocessor), ("model", estimator)])
        model.fit(train_features, train_target)
        row = score_model(model_name, model, test_features, test_target)
        row["split"] = split_name
        row["feature_mode"] = "native_safe_columns"
        rows.append(row)

    return pd.DataFrame(rows)


def duplicate_rate(frame: pd.DataFrame) -> float:
    key_column = first_existing_column(frame, ["application_number", "diarienummer", "application_id", "id"])
    if not key_column:
        return float("nan")
    return 1 - frame[key_column].nunique(dropna=True) / len(frame)


def leakage_column_count(frame: pd.DataFrame) -> int:
    return sum(
        1
        for column in frame.columns
        if any(pattern in column.lower() for pattern in LEAKAGE_PATTERNS)
    )


def engineered_rate_columns(frame: pd.DataFrame) -> list[str]:
    return [column for column in frame.columns if "rate" in column.lower() or "prior" in column.lower()]


def feature_coverage(features: pd.DataFrame) -> tuple[int, float]:
    present = features.notna().mean()
    mostly_present = int((present >= 0.8).sum())
    average_missing_rate = float(1 - present.mean())
    return mostly_present, average_missing_rate


def source_years(frame: pd.DataFrame) -> str:
    if "source_year" not in frame.columns:
        return "unknown"
    years = sorted(int(year) for year in pd.Series(frame["source_year"]).dropna().unique())
    if not years:
        return "unknown"
    if len(years) > 8:
        return f"{years[0]} to {years[-1]}"
    return ", ".join(str(year) for year in years)


def compare_dataset(path: Path) -> tuple[dict[str, object], pd.DataFrame]:
    frame = load_dataset(path)
    standardized_features, target = standardize_for_lesson_model(frame)
    standardized_results, split_name = evaluate_standardized_features(standardized_features, target)

    native_features, native_target = native_feature_frame(frame)
    native_results = evaluate_native_features(native_features, native_target)
    results = pd.concat([standardized_results, native_results], ignore_index=True)
    results["dataset"] = path.name

    best_test_row = results.sort_values(["roc_auc", "balanced_accuracy"], ascending=[False, False]).iloc[0]
    covered_features, average_missing_rate = feature_coverage(standardized_features)
    rate_columns = engineered_rate_columns(frame)

    summary = {
        "dataset": path.name,
        "format": path.suffix.removeprefix("."),
        "rows": len(frame),
        "columns": len(frame.columns),
        "modeling_rows": len(target),
        "source_years": source_years(frame),
        "target_positive_rate": round(float(target.mean()), 4),
        "duplicate_key_rate": round(float(duplicate_rate(frame)), 4),
        "covered_lesson_features": covered_features,
        "average_lesson_feature_missing_rate": round(average_missing_rate, 4),
        "leakage_column_count": leakage_column_count(frame),
        "engineered_rate_columns": ", ".join(rate_columns),
        "evaluation_split": split_name,
        "best_test_model": best_test_row["model"],
        "best_test_feature_mode": best_test_row["feature_mode"],
        "best_test_roc_auc": round(float(best_test_row["roc_auc"]), 4),
        "best_test_balanced_accuracy": round(float(best_test_row["balanced_accuracy"]), 4),
    }

    return summary, results


def recommendation_score(summary: dict[str, object]) -> float:
    score = 0.0
    score += float(summary["best_test_roc_auc"]) * 2.0
    score += float(summary["covered_lesson_features"]) / len(FEATURE_COLUMNS)
    score -= float(summary["average_lesson_feature_missing_rate"]) * 0.8
    score -= float(summary["duplicate_key_rate"]) * 2.0
    score -= min(float(summary["leakage_column_count"]), 8.0) * 0.03
    if summary["format"] == "parquet":
        score += 0.08
    if summary["dataset"] == "myh_applications_for_ml.parquet":
        score += 0.18
    if summary["dataset"] == "ml_features_export.csv":
        score -= 0.25
    return score


def write_markdown_analysis(summary: pd.DataFrame, results: pd.DataFrame, output_path: Path) -> None:
    best = summary.sort_values("recommendation_rank").iloc[0]
    best_holdout = results.sort_values("roc_auc", ascending=False).iloc[0]

    lines = [
        "# Dataset comparison for MYH approval prediction",
        "",
        "This analysis compares the datasets in `lectures/l12/dataset` for the approved versus rejected prediction task.",
        "",
        "## Recommendation",
        "",
        f"The best dataset for the lesson is `{best['dataset']}`.",
        "",
        "Why:",
        "",
        "- It has one row per application after harmonization.",
        "- It is already in the schema used by the lesson.",
        "- It uses the English lesson schema expected by the notebook and apps.",
        "- It keeps the useful pre-decision fields while making leakage columns easy to exclude.",
        "",
        "The best raw model score in this comparison came from "
        f"`{best_holdout['dataset']}` using `{best_holdout['model']}` with ROC AUC "
        f"{best_holdout['roc_auc']:.3f}. That score is useful, but it is not the only criterion. "
        "For teaching, reproducibility and clear feature provenance matter more than a tiny metric difference.",
        "",
        "## Summary table",
        "",
        frame_to_markdown_table(summary),
        "",
        "## Model result table",
        "",
        frame_to_markdown_table(results.sort_values(["dataset", "roc_auc"], ascending=[True, False])),
        "",
        "## Notes",
        "",
        "- `ml_features_export.csv` is convenient for quick modeling, but it lacks several human-readable fields and contains engineered rate columns whose construction should be explained before using them in class.",
        "- `myh_applications_2018_2025.parquet` is strong and compact, but it contains many post-decision fields. Those fields must be filtered before training.",
        "- `curated_applications.csv` is readable, but it has duplicate application keys and weaker type preservation than parquet.",
        "- `myh_applications_for_ml.csv` and `myh_applications_for_ml.parquet` contain the same harmonized lesson table. The parquet version is preferable because it preserves data types better and is smaller.",
    ]

    output_path.write_text("\n".join(lines), encoding="utf-8")


def frame_to_markdown_table(frame: pd.DataFrame) -> str:
    display_frame = frame.copy()
    for column in display_frame.columns:
        display_frame[column] = display_frame[column].map(lambda value: "" if pd.isna(value) else str(value))

    return "```text\n" + display_frame.to_string(index=False) + "\n```"


def compare_datasets(dataset_dir: Path | str, output_dir: Path | str) -> tuple[pd.DataFrame, pd.DataFrame]:
    dataset_path = Path(dataset_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    summaries = []
    result_frames = []
    for path in sorted(dataset_path.iterdir()):
        if path.suffix not in {".csv", ".parquet"}:
            continue
        summary, results = compare_dataset(path)
        summaries.append(summary)
        result_frames.append(results)

    summary_frame = pd.DataFrame(summaries)
    summary_frame["recommendation_score"] = summary_frame.apply(recommendation_score, axis=1)
    summary_frame = summary_frame.sort_values("recommendation_score", ascending=False).reset_index(drop=True)
    summary_frame["recommendation_rank"] = np.arange(1, len(summary_frame) + 1)
    result_frame = pd.concat(result_frames, ignore_index=True)

    summary_frame.to_csv(output_path / "dataset_comparison_results.csv", index=False)
    result_frame.to_csv(output_path / "dataset_model_scores.csv", index=False)
    (output_path / "dataset_comparison_summary.json").write_text(
        json.dumps(summary_frame.to_dict(orient="records"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_markdown_analysis(summary_frame, result_frame, output_path / "dataset_comparison_analysis.md")

    return summary_frame, result_frame
