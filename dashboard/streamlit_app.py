from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd
import requests
import streamlit as st


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.append(str(PROJECT_DIR))

from myh_ml.data import resolve_artifact_dir, resolve_lesson_project_dir
from myh_ml.modeling import load_model_bundle, predict_payload

PROJECT_DIR = resolve_lesson_project_dir(PROJECT_DIR)
ARTIFACT_DIR = resolve_artifact_dir(PROJECT_DIR)

st.set_page_config(page_title="MYH approval lab", layout="wide")


def clean_api_url(value: str) -> str:
    return value.strip().rstrip("/")


@st.cache_data(ttl=30)
def get_json(api_url: str, endpoint: str) -> object:
    response = requests.get(f"{api_url}{endpoint}", timeout=10)
    response.raise_for_status()
    return response.json()


@st.cache_resource
def load_local_model():
    return load_model_bundle(ARTIFACT_DIR)


@st.cache_data
def load_local_json(filename: str) -> object:
    return json.loads((ARTIFACT_DIR / filename).read_text(encoding="utf-8"))


def select_value(label: str, values: list[str], current: object) -> str:
    current_text = "" if current is None else str(current)
    choices = [value for value in values if value and value != "nan"]
    if current_text and current_text not in choices:
        choices = [current_text] + choices
    if not choices:
        choices = [current_text]

    return st.selectbox(label, choices, index=0)


def load_experiment_results() -> pd.DataFrame:
    lesson_path = ARTIFACT_DIR / "model_experiment_results.csv"
    advanced_path = ARTIFACT_DIR / "advanced_model_experiment_results.csv"
    path = lesson_path if lesson_path.exists() else advanced_path
    if not path.exists():
        return pd.DataFrame()

    return pd.read_csv(path)


def format_percent(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    return f"{float(value):.1%}"


def majority_baseline_accuracy(row: pd.Series) -> float | None:
    counts = [
        row.get("true_negative", 0) + row.get("false_positive", 0),
        row.get("true_positive", 0) + row.get("false_negative", 0),
    ]
    total = sum(counts)
    if total == 0:
        return None
    return max(counts) / total


def test_results_frame(results: pd.DataFrame) -> pd.DataFrame:
    if results.empty or "split" not in results.columns:
        return pd.DataFrame()
    test_results = results[results["split"].eq("test_2025")].copy()
    if test_results.empty:
        return pd.DataFrame()
    test_results["majority_baseline_accuracy"] = test_results.apply(majority_baseline_accuracy, axis=1)
    test_results["accuracy_lift"] = test_results["accuracy"] - test_results["majority_baseline_accuracy"]
    return test_results.sort_values(["roc_auc", "balanced_accuracy"], ascending=[False, False]).reset_index(drop=True)


def selected_result(results: pd.DataFrame, model_name: str | None, split: str) -> pd.Series | None:
    if results.empty or not model_name:
        return None
    rows = results[results["split"].eq(split) & results["model"].eq(model_name)]
    if rows.empty:
        return None
    return rows.iloc[0]


def metric_row(row: pd.Series, title: str) -> None:
    st.markdown(f"#### {title}")
    baseline = majority_baseline_accuracy(row)
    columns = st.columns(4)
    columns[0].metric("Accuracy", f"{row['accuracy']:.3f}")
    columns[1].metric("Baseline accuracy", f"{baseline:.3f}" if baseline is not None else "")
    columns[2].metric("Accuracy lift", f"{row['accuracy'] - baseline:.3f}" if baseline is not None else "")
    columns[3].metric("ROC AUC", f"{row['roc_auc']:.3f}")

    if baseline is not None:
        st.caption(
            f"Majority-class baseline accuracy for this split is {baseline:.3f}. "
            "The model is only useful if it beats this simple baseline."
        )


def load_dataset_comparison() -> pd.DataFrame:
    path = ARTIFACT_DIR / "dataset_comparison_results.csv"
    if not path.exists():
        return pd.DataFrame()

    return pd.read_csv(path)


st.title("MYH approval lab")

api_url = clean_api_url(st.sidebar.text_input("API URL", "http://127.0.0.1:8000"))
local_model, model_info = load_local_model()
options = load_local_json("model_options.json")
sample = load_local_json("sample_prediction_payload.json")
use_api_predictions = st.sidebar.checkbox("Use API for predictions", value=False)

api_available = True
try:
    api_model_info = get_json(api_url, "/ml/approval/metadata")
    st.sidebar.success("API reachable")
    st.sidebar.caption(f"API model: {api_model_info.get('model_name')}")
except Exception as error:
    api_available = False
    st.sidebar.warning("API unavailable")
    st.sidebar.caption(str(error))

st.sidebar.caption(f"Dashboard model: {model_info.get('model_name')}")

prediction_tab, experiments_tab, datasets_tab = st.tabs(["Prediction", "Model experiments", "Dataset comparison"])

with prediction_tab:
    left, right = st.columns([2, 1], gap="large")

    with left:
        with st.form("prediction_form"):
            st.subheader("Application")
            name = st.text_input("Education name", value=str(sample.get("education_name", "")))

            row_a = st.columns(2)
            with row_a[0]:
                education_area = select_value("Education area", options.get("education_area", []), sample.get("education_area"))
            with row_a[1]:
                county = select_value("County", options.get("county", []), sample.get("county"))

            row_b = st.columns(3)
            with row_b[0]:
                yh_credits = st.number_input("YH credits", min_value=100, max_value=900, value=int(sample.get("yh_credits", 400)), step=10)
            with row_b[1]:
                study_form = select_value("Study form", options.get("study_form", []), sample.get("study_form"))
            with row_b[2]:
                provider_type = select_value("Provider type", options.get("provider_type", []), sample.get("provider_type"))

            study_pace_pct = st.slider(
                "Study pace percent",
                min_value=25,
                max_value=100,
                value=int(sample.get("study_pace_pct", 100)),
                step=25,
            )

            with st.expander("Optional details"):
                row_c = st.columns(3)
                with row_c[0]:
                    municipality = select_value("Municipality", options.get("municipality", []), sample.get("municipality"))
                with row_c[1]:
                    provider = select_value("Provider", options.get("provider", []), sample.get("provider"))
                with row_c[2]:
                    applied_rounds = st.number_input("Applied rounds", min_value=1, max_value=6, value=int(sample.get("applied_rounds", 3)), step=1)

                row_d = st.columns(4)
                with row_d[0]:
                    municipality_count = st.number_input("Municipalities", min_value=1, max_value=20, value=int(sample.get("municipality_count", 1)), step=1)
                with row_d[1]:
                    multiple_municipalities = select_value(
                        "Multiple municipalities",
                        options.get("multiple_municipalities", []),
                        sample.get("multiple_municipalities"),
                    )
                with row_d[2]:
                    degree_type = select_value("Degree type", options.get("degree_type", []), sample.get("degree_type"))
                with row_d[3]:
                    seqf_level = st.number_input("SeQF level", min_value=4, max_value=6, value=int(sample.get("seqf_level", 5)), step=1)

                narrow_occupation_area = select_value(
                    "Narrow occupation area",
                    options.get("narrow_occupation_area", []),
                    sample.get("narrow_occupation_area"),
                )
                sun5_name = select_value("SUN5 name", options.get("sun5_name", []), sample.get("sun5_name"))
            submitted = st.form_submit_button("Predict")

    payload = {
        "source_year": 2026,
        "education_area": education_area,
        "education_name": name,
        "county": county,
        "municipality": municipality,
        "yh_credits": yh_credits,
        "study_form": study_form,
        "study_pace_pct": study_pace_pct,
        "provider": provider,
        "provider_type": provider_type,
        "multiple_municipalities": multiple_municipalities,
        "municipality_count": municipality_count,
        "degree_type": degree_type,
        "sun5_name": sun5_name,
        "seqf_level": seqf_level,
        "narrow_occupation_area": narrow_occupation_area,
        "applied_rounds": applied_rounds,
    }

    with right:
        st.subheader("Model")
        st.metric("Model", model_info.get("model_name"))
        st.metric("Training rows", model_info.get("training_rows"))
        st.metric("Threshold", model_info.get("threshold"))
        st.caption(f"Selected by {model_info.get('selection_metric', 'experiment score')} on {model_info.get('selection_split', 'the available validation split')}.")

        if submitted:
            if use_api_predictions and api_available:
                response = requests.post(f"{api_url}/ml/approval/predict", json=payload, timeout=10)
                response.raise_for_status()
                prediction = response.json()
                prediction_source = "API"
            else:
                prediction_result = predict_payload(local_model, payload, threshold=float(model_info.get("threshold", 0.5)))
                prediction = {
                    "approval_probability": prediction_result.approval_probability,
                    "predicted_label": prediction_result.predicted_label,
                }
                prediction_source = "local model"
            probability = float(prediction["approval_probability"])
            st.subheader("Prediction")
            st.metric("Approval probability", f"{probability:.1%}")
            st.progress(max(0.0, min(1.0, probability)))
            st.metric("Label", prediction["predicted_label"])
            st.caption(f"Prediction source: {prediction_source}")

with experiments_tab:
    results = load_experiment_results()
    if results.empty:
        st.info("No experiment results found yet.")
    else:
        st.subheader("What to focus on")
        st.write(
            "Keep this simple for a first ML demo. Accuracy tells us how often the model is right. "
            "Baseline accuracy tells us what we get by always guessing the most common answer. "
            "ROC AUC is included as a bonus metric, but the main classroom number here is accuracy."
        )

        split_labels = {
            "test_2025": "2025 holdout",
            "validation_2024": "2024 validation",
            "random_stratified": "Random stratified",
            "train_2018_to_2024_test_2025": "2025 holdout",
        }
        available_splits = results["split"].dropna().unique().tolist()
        default_split = "test_2025" if "test_2025" in available_splits else available_splits[0]
        selected_split = st.selectbox(
            "Evaluation split",
            available_splits,
            index=available_splits.index(default_split),
            format_func=lambda value: split_labels.get(value, value),
        )

        split_results = results[results["split"].eq(selected_split)].copy()
        split_results = split_results.sort_values(["accuracy", "roc_auc"], ascending=[False, False])
        model_names = split_results["model"].tolist()
        selected_model = st.selectbox("Model", model_names, index=0)
        selected_rows = split_results[split_results["model"].eq(selected_model)]
        if not selected_rows.empty:
            metric_row(selected_rows.iloc[0], f"{selected_model} on {split_labels.get(selected_split, selected_split)}")

        st.subheader("Experiment table")
        table_results = results.copy()
        table_results["baseline_accuracy"] = table_results.apply(majority_baseline_accuracy, axis=1)
        table_results["accuracy_lift"] = table_results["accuracy"] - table_results["baseline_accuracy"]
        selected_columns = [
            "split",
            "experiment_type",
            "model",
            "accuracy",
            "baseline_accuracy",
            "accuracy_lift",
            "roc_auc",
            "threshold",
        ]
        selected_columns = [column for column in selected_columns if column in table_results.columns]
        st.dataframe(table_results[selected_columns].round(3), use_container_width=True, hide_index=True)

with datasets_tab:
    comparison = load_dataset_comparison()
    if comparison.empty:
        st.info("Dataset comparison has not been generated yet.")
    else:
        st.subheader("Dataset comparison")
        display_columns = [
            "dataset",
            "rows",
            "modeling_rows",
            "source_years",
            "duplicate_key_rate",
            "target_positive_rate",
            "best_test_model",
            "best_test_roc_auc",
            "best_test_balanced_accuracy",
            "recommendation_rank",
        ]
        display_columns = [column for column in display_columns if column in comparison.columns]
        st.dataframe(comparison[display_columns], use_container_width=True, hide_index=True)

        best_dataset = comparison.sort_values("recommendation_rank").iloc[0]
        st.info(
            f"Recommended dataset: {best_dataset['dataset']}. "
            f"Best 2025 ROC AUC: {best_dataset['best_test_roc_auc']:.3f}. "
            f"Best 2025 balanced accuracy: {best_dataset['best_test_balanced_accuracy']:.3f}."
        )
