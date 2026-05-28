from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


FEATURE_COLUMNS = [
    "source_year",
    "education_area",
    "education_name",
    "county",
    "municipality",
    "yh_credits",
    "study_form",
    "study_pace_pct",
    "provider",
    "provider_type",
    "multiple_municipalities",
    "municipality_count",
    "degree_type",
    "sun5_name",
    "seqf_level",
    "narrow_occupation_area",
    "applied_rounds",
]

NUMERIC_FEATURES = [
    "source_year",
    "yh_credits",
    "study_pace_pct",
    "municipality_count",
    "seqf_level",
    "applied_rounds",
]

TEXT_FEATURE = "education_name"

DEFAULT_FEATURE_VALUES = {
    "source_year": 2026,
    "education_area": "Data/IT",
    "education_name": "Data Engineer",
    "county": "Stockholm",
    "municipality": "Stockholm",
    "yh_credits": 400,
    "study_form": "Bunden",
    "study_pace_pct": 100,
    "provider": "Exempel YH",
    "provider_type": "Privat",
    "multiple_municipalities": "no",
    "municipality_count": 1,
    "degree_type": "Yrkeshögskoleexamen",
    "sun5_name": "Utbildningar inom systemhantering och programmering",
    "seqf_level": 5,
    "narrow_occupation_area": "no",
    "applied_rounds": 3,
}


class TextCleaner(BaseEstimator, TransformerMixin):
    def fit(self, values, target=None):
        return self

    def transform(self, values):
        if isinstance(values, pd.DataFrame):
            series = values.iloc[:, 0]
        elif isinstance(values, pd.Series):
            series = values
        else:
            series = pd.Series(np.asarray(values).ravel())

        return series.fillna("").astype(str).str.lower()

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None else [TEXT_FEATURE])


@dataclass(frozen=True)
class Prediction:
    predicted_label: str
    approval_probability: float
    threshold: float

    @property
    def is_approved(self) -> bool:
        return self.predicted_label == "approved"


def categorical_features() -> list[str]:
    return [column for column in FEATURE_COLUMNS if column not in NUMERIC_FEATURES and column != TEXT_FEATURE]


def build_preprocessor() -> ColumnTransformer:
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
                NUMERIC_FEATURES,
            ),
            (
                "categories",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
                        ("one_hot", OneHotEncoder(handle_unknown="ignore", min_frequency=5)),
                    ]
                ),
                categorical_features(),
            ),
            (
                "name_text",
                Pipeline(
                    steps=[
                        ("clean", TextCleaner()),
                        ("tfidf", TfidfVectorizer(min_df=3, ngram_range=(1, 2), max_features=900)),
                    ]
                ),
                [TEXT_FEATURE],
            ),
        ],
        sparse_threshold=1.0,
    )


def sparse_pipeline(estimator) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            ("model", estimator),
        ]
    )


def dense_pipeline(estimator, n_components: int = 120) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            ("svd", TruncatedSVD(n_components=n_components, random_state=42)),
            ("scale", StandardScaler()),
            ("model", estimator),
        ]
    )


def build_model_candidates(random_state: int = 42) -> dict[str, Pipeline]:
    return {
        "dummy_most_frequent": Pipeline(steps=[("model", DummyClassifier(strategy="most_frequent"))]),
        "logistic_regression": sparse_pipeline(
            LogisticRegression(max_iter=3000, class_weight="balanced", n_jobs=-1)
        ),
        "random_forest": sparse_pipeline(
            RandomForestClassifier(
                n_estimators=250,
                min_samples_leaf=4,
                class_weight="balanced_subsample",
                random_state=random_state,
                n_jobs=-1,
            )
        ),
        "extra_trees": sparse_pipeline(
            ExtraTreesClassifier(
                n_estimators=350,
                min_samples_leaf=3,
                class_weight="balanced",
                random_state=random_state,
                n_jobs=-1,
            )
        ),
        "hist_gradient_boosting_svd": dense_pipeline(
            HistGradientBoostingClassifier(
                max_iter=220,
                learning_rate=0.05,
                l2_regularization=0.05,
                random_state=random_state,
            )
        ),
        "mlp_svd": dense_pipeline(
            MLPClassifier(
                hidden_layer_sizes=(96, 32),
                alpha=0.001,
                max_iter=180,
                early_stopping=True,
                random_state=random_state,
            ),
            n_components=140,
        ),
    }


def prepare_model_data(applications: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    modeling_data = applications[applications["decision_label"].isin(["approved", "rejected"])].copy()
    modeling_data["is_approved"] = modeling_data["decision_label"].eq("approved").astype(int)

    for column in FEATURE_COLUMNS:
        if column not in modeling_data.columns:
            modeling_data[column] = pd.NA

    features = modeling_data[FEATURE_COLUMNS].copy()
    for column in NUMERIC_FEATURES:
        features[column] = pd.to_numeric(features[column], errors="coerce")

    for column in categorical_features() + [TEXT_FEATURE]:
        features[column] = features[column].astype(object).where(features[column].notna(), np.nan)

    return features, modeling_data["is_approved"]


def make_evaluation_splits(
    features: pd.DataFrame, target: pd.Series, random_state: int = 42
) -> dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]]:
    random_split = train_test_split(
        features,
        target,
        test_size=0.22,
        stratify=target,
        random_state=random_state,
    )

    time_train = features["source_year"] < 2025
    time_test = features["source_year"] == 2025

    return {
        "random_stratified": random_split,
        "train_2018_to_2024_test_2025": (
            features.loc[time_train],
            features.loc[time_test],
            target.loc[time_train],
            target.loc[time_test],
        ),
    }


def score_estimator(name: str, estimator: Pipeline, features: pd.DataFrame, target: pd.Series) -> dict[str, object]:
    predictions = estimator.predict(features)
    scores = estimator.predict_proba(features)[:, 1]
    tn, fp, fn, tp = confusion_matrix(target, predictions, labels=[0, 1]).ravel()

    return {
        "model": name,
        "accuracy": accuracy_score(target, predictions),
        "balanced_accuracy": balanced_accuracy_score(target, predictions),
        "roc_auc": roc_auc_score(target, scores),
        "average_precision": average_precision_score(target, scores),
        "f1": f1_score(target, predictions, zero_division=0),
        "precision": precision_score(target, predictions, zero_division=0),
        "recall": recall_score(target, predictions, zero_division=0),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def run_experiments(features: pd.DataFrame, target: pd.Series, random_state: int = 42) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    for split_name, split in make_evaluation_splits(features, target, random_state=random_state).items():
        train_features, test_features, train_target, test_target = split
        for model_name, estimator in build_model_candidates(random_state=random_state).items():
            estimator.fit(train_features, train_target)
            result = score_estimator(model_name, estimator, test_features, test_target)
            result["split"] = split_name
            result["train_rows"] = len(train_features)
            result["test_rows"] = len(test_features)
            result["positive_rate_test"] = float(test_target.mean())
            rows.append(result)

    return pd.DataFrame(rows).sort_values(["split", "roc_auc"], ascending=[True, False]).reset_index(drop=True)


def train_final_model(features: pd.DataFrame, target: pd.Series, random_state: int = 42) -> Pipeline:
    model = build_model_candidates(random_state=random_state)["extra_trees"]
    model.fit(features, target)
    return model


def coerce_feature_payload(payload: dict[str, object]) -> dict[str, object]:
    result = DEFAULT_FEATURE_VALUES.copy()
    result.update({key: value for key, value in payload.items() if key in FEATURE_COLUMNS and value is not None})
    return result


def predict_payload(model: Pipeline, payload: dict[str, object], threshold: float = 0.5) -> Prediction:
    row = pd.DataFrame([coerce_feature_payload(payload)], columns=FEATURE_COLUMNS)
    probability = float(model.predict_proba(row)[0, 1])
    label = "approved" if probability >= threshold else "rejected"
    return Prediction(predicted_label=label, approval_probability=probability, threshold=threshold)


def build_options(applications: pd.DataFrame) -> dict[str, list[object]]:
    option_columns = [
        "education_area",
        "county",
        "municipality",
        "study_form",
        "provider_type",
        "multiple_municipalities",
        "degree_type",
        "sun5_name",
        "narrow_occupation_area",
    ]
    options: dict[str, list[object]] = {}

    for column in option_columns:
        values = applications[column].dropna().astype(str)
        if values.empty:
            options[column] = []
            continue

        if column in {"municipality", "sun5_name"}:
            options[column] = values.value_counts().head(80).index.sort_values().tolist()
        else:
            options[column] = sorted(values.unique().tolist())

    providers = applications["provider"].dropna().astype(str).value_counts().head(80)
    options["provider"] = sorted(providers.index.tolist())

    return options


def build_sample_payload(applications: pd.DataFrame) -> dict[str, object]:
    latest = applications[applications["decision_label"].isin(["approved", "rejected"])].sort_values("source_year").tail(1)
    if latest.empty:
        return DEFAULT_FEATURE_VALUES.copy()

    payload = latest.iloc[0][FEATURE_COLUMNS].to_dict()
    return coerce_feature_payload(payload)


def save_model_bundle(
    model: Pipeline,
    output_dir: Path | str,
    results: pd.DataFrame,
    applications: pd.DataFrame,
    threshold: float = 0.5,
    model_name: str = "extra_trees",
    extra_metadata: dict[str, object] | None = None,
) -> dict[str, object]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    model_path = output_path / "myh_approval_model.joblib"
    results_path = output_path / "model_experiment_results.csv"
    metadata_path = output_path / "model_metadata.json"
    options_path = output_path / "model_options.json"
    sample_path = output_path / "sample_prediction_payload.json"

    joblib.dump(model, model_path)
    results.to_csv(results_path, index=False)

    metadata = {
        "model_name": model_name,
        "target": "is_approved",
        "positive_label": "approved",
        "negative_label": "rejected",
        "threshold": threshold,
        "feature_columns": FEATURE_COLUMNS,
        "training_rows": int(len(applications[applications["decision_label"].isin(["approved", "rejected"])])),
        "source_years": sorted(int(year) for year in applications["source_year"].dropna().unique()),
        "notes": [
            "The model predicts whether a MYH application is approved from fields that exist before the decision.",
            "Post-decision columns such as approved rounds are intentionally excluded.",
        ],
    }
    if extra_metadata:
        metadata.update(extra_metadata)

    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    options_path.write_text(json.dumps(build_options(applications), ensure_ascii=False, indent=2), encoding="utf-8")
    sample_path.write_text(json.dumps(build_sample_payload(applications), ensure_ascii=False, indent=2), encoding="utf-8")

    return metadata


def load_model_bundle(artifact_dir: Path | str) -> tuple[Pipeline, dict[str, object]]:
    path = Path(artifact_dir)
    model = joblib.load(path / "myh_approval_model.joblib")
    metadata = json.loads((path / "model_metadata.json").read_text(encoding="utf-8"))
    return model, metadata
