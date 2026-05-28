from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, SGDClassifier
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from myh_ml.modeling import FEATURE_COLUMNS, NUMERIC_FEATURES, TEXT_FEATURE, TextCleaner, categorical_features


TARGET_ENCODED_FEATURES = [
    "education_area",
    "county",
    "municipality",
    "study_form",
    "provider",
    "provider_type",
    "degree_type",
    "sun5_name",
]


class TargetMeanEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, smoothing: float = 20.0):
        self.smoothing = smoothing

    def fit(self, values, target):
        frame = self._to_frame(values)
        target_series = pd.Series(target).reset_index(drop=True).astype(float)
        self.global_mean_ = float(target_series.mean())
        self.maps_: dict[str, dict[object, float]] = {}

        for column in frame.columns:
            grouped = (
                pd.DataFrame({"value": frame[column].fillna("unknown"), "target": target_series})
                .groupby("value")["target"]
                .agg(["mean", "count"])
            )
            encoded = (
                (grouped["mean"] * grouped["count"] + self.global_mean_ * self.smoothing)
                / (grouped["count"] + self.smoothing)
            )
            self.maps_[column] = encoded.to_dict()

        return self

    def transform(self, values):
        frame = self._to_frame(values)
        encoded_columns = []

        for column in frame.columns:
            mapping = self.maps_.get(column, {})
            encoded = frame[column].fillna("unknown").map(mapping).fillna(self.global_mean_)
            encoded_columns.append(encoded.to_numpy(dtype=float))

        return np.column_stack(encoded_columns)

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = list(self.maps_.keys())
        return np.asarray([f"{feature}_target_mean" for feature in input_features])

    @staticmethod
    def _to_frame(values) -> pd.DataFrame:
        if isinstance(values, pd.DataFrame):
            return values.reset_index(drop=True)
        array = np.asarray(values)
        if array.ndim == 1:
            array = array.reshape(-1, 1)
        return pd.DataFrame(array)


@dataclass(frozen=True)
class TemporalSplits:
    train_features: pd.DataFrame
    validation_features: pd.DataFrame
    test_features: pd.DataFrame
    train_target: pd.Series
    validation_target: pd.Series
    test_target: pd.Series


def make_temporal_splits(features: pd.DataFrame, target: pd.Series) -> TemporalSplits:
    train_mask = features["source_year"] <= 2023
    validation_mask = features["source_year"] == 2024
    test_mask = features["source_year"] == 2025

    return TemporalSplits(
        train_features=features.loc[train_mask],
        validation_features=features.loc[validation_mask],
        test_features=features.loc[test_mask],
        train_target=target.loc[train_mask],
        validation_target=target.loc[validation_mask],
        test_target=target.loc[test_mask],
    )


def build_rich_preprocessor(
    min_frequency: int | float = 4,
    word_max_features: int = 1400,
    char_max_features: int = 900,
    target_smoothing: float = 20.0,
) -> ColumnTransformer:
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
                        ("one_hot", OneHotEncoder(handle_unknown="ignore", min_frequency=min_frequency)),
                    ]
                ),
                categorical_features(),
            ),
            (
                "target_means",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
                        ("target_mean", TargetMeanEncoder(smoothing=target_smoothing)),
                    ]
                ),
                TARGET_ENCODED_FEATURES,
            ),
            (
                "name_words",
                Pipeline(
                    steps=[
                        ("clean", TextCleaner()),
                        (
                            "tfidf",
                            TfidfVectorizer(min_df=2, ngram_range=(1, 2), max_features=word_max_features),
                        ),
                    ]
                ),
                [TEXT_FEATURE],
            ),
            (
                "name_chars",
                Pipeline(
                    steps=[
                        ("clean", TextCleaner()),
                        (
                            "tfidf",
                            TfidfVectorizer(
                                analyzer="char_wb",
                                min_df=3,
                                ngram_range=(3, 5),
                                max_features=char_max_features,
                            ),
                        ),
                    ]
                ),
                [TEXT_FEATURE],
            ),
        ],
        sparse_threshold=1.0,
    )


def sparse_rich_pipeline(estimator, **preprocessor_options) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocess", build_rich_preprocessor(**preprocessor_options)),
            ("model", estimator),
        ]
    )


def dense_rich_pipeline(estimator, n_components: int = 180, **preprocessor_options) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocess", build_rich_preprocessor(**preprocessor_options)),
            ("svd", TruncatedSVD(n_components=n_components, random_state=42)),
            ("scale", StandardScaler()),
            ("model", estimator),
        ]
    )


def class_ratio(target: pd.Series) -> float:
    positives = int(target.sum())
    negatives = int(len(target) - positives)
    return negatives / max(1, positives)


def build_fixed_advanced_candidates(train_target: pd.Series, random_state: int = 42) -> dict[str, Pipeline]:
    ratio = class_ratio(train_target)

    return {
        "logistic_rich": sparse_rich_pipeline(
            LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0, n_jobs=-1)
        ),
        "sgd_log_loss_rich": sparse_rich_pipeline(
            SGDClassifier(loss="log_loss", alpha=0.0002, class_weight="balanced", random_state=random_state)
        ),
        "random_forest_rich": sparse_rich_pipeline(
            RandomForestClassifier(
                n_estimators=450,
                min_samples_leaf=3,
                max_features="sqrt",
                class_weight="balanced_subsample",
                random_state=random_state,
                n_jobs=-1,
            )
        ),
        "extra_trees_rich": sparse_rich_pipeline(
            ExtraTreesClassifier(
                n_estimators=550,
                min_samples_leaf=2,
                max_features="sqrt",
                class_weight="balanced",
                random_state=random_state,
                n_jobs=-1,
            )
        ),
        "lightgbm_rich": sparse_rich_pipeline(
            LGBMClassifier(
                n_estimators=450,
                learning_rate=0.035,
                num_leaves=31,
                min_child_samples=35,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_alpha=0.05,
                reg_lambda=0.5,
                class_weight="balanced",
                random_state=random_state,
                n_jobs=-1,
                verbose=-1,
            )
        ),
        "xgboost_rich": sparse_rich_pipeline(
            XGBClassifier(
                n_estimators=420,
                learning_rate=0.035,
                max_depth=3,
                min_child_weight=3,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_alpha=0.02,
                reg_lambda=1.0,
                scale_pos_weight=ratio,
                objective="binary:logistic",
                eval_metric="logloss",
                random_state=random_state,
                n_jobs=-1,
            )
        ),
        "hist_gradient_boosting_rich_svd": dense_rich_pipeline(
            HistGradientBoostingClassifier(
                max_iter=260,
                learning_rate=0.045,
                max_leaf_nodes=31,
                l2_regularization=0.1,
                random_state=random_state,
            ),
            n_components=180,
        ),
    }


def probability_scores(estimator: Pipeline, features: pd.DataFrame) -> np.ndarray:
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(features)[:, 1]
    decision = estimator.decision_function(features)
    return 1 / (1 + np.exp(-decision))


def best_threshold(target: pd.Series, scores: np.ndarray) -> tuple[float, float]:
    rows = []
    for threshold in np.linspace(0.2, 0.8, 121):
        predictions = (scores >= threshold).astype(int)
        rows.append((threshold, balanced_accuracy_score(target, predictions)))

    return max(rows, key=lambda item: item[1])


def score_predictions(
    model_name: str,
    split_name: str,
    target: pd.Series,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, object]:
    predictions = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(target, predictions, labels=[0, 1]).ravel()

    return {
        "model": model_name,
        "split": split_name,
        "threshold": threshold,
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


def evaluate_candidate(
    model_name: str,
    estimator: Pipeline,
    splits: TemporalSplits,
) -> tuple[list[dict[str, object]], float]:
    estimator.fit(splits.train_features, splits.train_target)
    validation_scores = probability_scores(estimator, splits.validation_features)
    threshold, validation_threshold_score = best_threshold(splits.validation_target, validation_scores)
    test_scores = probability_scores(estimator, splits.test_features)

    rows = [
        score_predictions(model_name, "validation_2024", splits.validation_target, validation_scores, threshold),
        score_predictions(model_name, "test_2025", splits.test_target, test_scores, threshold),
    ]
    rows[0]["threshold_metric"] = validation_threshold_score
    rows[1]["threshold_metric"] = validation_threshold_score

    return rows, threshold


def run_fixed_advanced_experiments(
    features: pd.DataFrame,
    target: pd.Series,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, float]]:
    splits = make_temporal_splits(features, target)
    rows: list[dict[str, object]] = []
    thresholds: dict[str, float] = {}

    for model_name, estimator in build_fixed_advanced_candidates(splits.train_target, random_state=random_state).items():
        result_rows, threshold = evaluate_candidate(model_name, estimator, splits)
        rows.extend(result_rows)
        thresholds[model_name] = threshold

    return pd.DataFrame(rows), thresholds


def objective_factory(
    model_family: str,
    splits: TemporalSplits,
    random_state: int,
) -> Callable[[optuna.Trial], float]:
    ratio = class_ratio(splits.train_target)

    def objective(trial: optuna.Trial) -> float:
        preprocessor_options = {
            "min_frequency": trial.suggest_int("min_frequency", 2, 12),
            "word_max_features": trial.suggest_int("word_max_features", 700, 2200, step=300),
            "char_max_features": trial.suggest_int("char_max_features", 400, 1600, step=300),
            "target_smoothing": trial.suggest_float("target_smoothing", 5.0, 80.0, log=True),
        }

        if model_family == "extra_trees":
            estimator = ExtraTreesClassifier(
                n_estimators=trial.suggest_int("n_estimators", 350, 850, step=100),
                min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 8),
                max_features=trial.suggest_categorical("max_features", ["sqrt", "log2", 0.35, 0.55, 0.75]),
                class_weight="balanced",
                random_state=random_state,
                n_jobs=-1,
            )
            pipeline = sparse_rich_pipeline(estimator, **preprocessor_options)
        elif model_family == "lightgbm":
            estimator = LGBMClassifier(
                n_estimators=trial.suggest_int("n_estimators", 220, 750, step=80),
                learning_rate=trial.suggest_float("learning_rate", 0.01, 0.09, log=True),
                num_leaves=trial.suggest_int("num_leaves", 12, 72),
                min_child_samples=trial.suggest_int("min_child_samples", 15, 90),
                subsample=trial.suggest_float("subsample", 0.65, 1.0),
                colsample_bytree=trial.suggest_float("colsample_bytree", 0.55, 1.0),
                reg_alpha=trial.suggest_float("reg_alpha", 1e-4, 1.0, log=True),
                reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 5.0, log=True),
                class_weight="balanced",
                random_state=random_state,
                n_jobs=-1,
                verbose=-1,
            )
            pipeline = sparse_rich_pipeline(estimator, **preprocessor_options)
        elif model_family == "xgboost":
            estimator = XGBClassifier(
                n_estimators=trial.suggest_int("n_estimators", 180, 620, step=80),
                learning_rate=trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
                max_depth=trial.suggest_int("max_depth", 2, 5),
                min_child_weight=trial.suggest_float("min_child_weight", 1.0, 8.0),
                subsample=trial.suggest_float("subsample", 0.65, 1.0),
                colsample_bytree=trial.suggest_float("colsample_bytree", 0.55, 1.0),
                reg_alpha=trial.suggest_float("reg_alpha", 1e-4, 1.0, log=True),
                reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 5.0, log=True),
                scale_pos_weight=ratio,
                objective="binary:logistic",
                eval_metric="logloss",
                random_state=random_state,
                n_jobs=-1,
            )
            pipeline = sparse_rich_pipeline(estimator, **preprocessor_options)
        elif model_family == "logistic":
            estimator = LogisticRegression(
                max_iter=3000,
                class_weight="balanced",
                C=trial.suggest_float("C", 0.05, 6.0, log=True),
                n_jobs=-1,
            )
            pipeline = sparse_rich_pipeline(estimator, **preprocessor_options)
        else:
            raise ValueError(f"Unknown model family: {model_family}")

        pipeline.fit(splits.train_features, splits.train_target)
        scores = probability_scores(pipeline, splits.validation_features)
        return roc_auc_score(splits.validation_target, scores)

    return objective


def build_pipeline_from_params(
    model_family: str,
    params: dict[str, object],
    train_target: pd.Series,
    random_state: int = 42,
) -> Pipeline:
    preprocessor_keys = {"min_frequency", "word_max_features", "char_max_features", "target_smoothing"}
    preprocessor_options = {key: params[key] for key in preprocessor_keys if key in params}
    model_params = {key: value for key, value in params.items() if key not in preprocessor_keys}
    ratio = class_ratio(train_target)

    if model_family == "extra_trees":
        estimator = ExtraTreesClassifier(
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
            **model_params,
        )
        return sparse_rich_pipeline(estimator, **preprocessor_options)

    if model_family == "lightgbm":
        estimator = LGBMClassifier(
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
            **model_params,
        )
        return sparse_rich_pipeline(estimator, **preprocessor_options)

    if model_family == "xgboost":
        estimator = XGBClassifier(
            scale_pos_weight=ratio,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
            **model_params,
        )
        return sparse_rich_pipeline(estimator, **preprocessor_options)

    if model_family == "logistic":
        estimator = LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            n_jobs=-1,
            **model_params,
        )
        return sparse_rich_pipeline(estimator, **preprocessor_options)

    raise ValueError(f"Unknown model family: {model_family}")


def run_optuna_experiments(
    features: pd.DataFrame,
    target: pd.Series,
    output_dir: Path | str,
    trials_per_family: int = 20,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, object], dict[str, float]]:
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    splits = make_temporal_splits(features, target)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    best_params: dict[str, object] = {}
    thresholds: dict[str, float] = {}

    for model_family in ["logistic", "extra_trees", "lightgbm", "xgboost"]:
        study = optuna.create_study(direction="maximize", study_name=f"myh_{model_family}_roc_auc")
        study.optimize(objective_factory(model_family, splits, random_state), n_trials=trials_per_family)

        model_name = f"optuna_{model_family}_rich"
        best_params[model_name] = {
            "validation_roc_auc": study.best_value,
            "params": study.best_params,
        }
        pipeline = build_pipeline_from_params(model_family, study.best_params, splits.train_target, random_state)
        result_rows, threshold = evaluate_candidate(model_name, pipeline, splits)
        rows.extend(result_rows)
        thresholds[model_name] = threshold

    params_path = output_path / "advanced_model_best_params.json"
    params_path.write_text(json.dumps(best_params, ensure_ascii=False, indent=2), encoding="utf-8")

    return pd.DataFrame(rows), best_params, thresholds


def fit_selected_model_on_all_data(
    model_name: str,
    best_params: dict[str, object],
    features: pd.DataFrame,
    target: pd.Series,
    random_state: int = 42,
) -> Pipeline:
    if not model_name.startswith("optuna_") or not model_name.endswith("_rich"):
        fixed_candidates = build_fixed_advanced_candidates(target, random_state=random_state)
        if model_name not in fixed_candidates:
            raise ValueError(f"Cannot build model {model_name}")
        model = fixed_candidates[model_name]
        model.fit(features, target)
        return model

    model_family = model_name.removeprefix("optuna_").removesuffix("_rich")
    params = best_params[model_name]["params"]
    model = build_pipeline_from_params(model_family, params, target, random_state)
    model.fit(features, target)
    return model


def save_advanced_results(
    fixed_results: pd.DataFrame,
    tuned_results: pd.DataFrame,
    thresholds: dict[str, float],
    output_dir: Path | str,
) -> pd.DataFrame:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    fixed = fixed_results.copy()
    fixed["experiment_type"] = "fixed"
    tuned = tuned_results.copy()
    tuned["experiment_type"] = "optuna"
    all_results = pd.concat([fixed, tuned], ignore_index=True)
    all_results = all_results.sort_values(["split", "roc_auc"], ascending=[True, False]).reset_index(drop=True)

    all_results.to_csv(output_path / "advanced_model_experiment_results.csv", index=False)
    pd.DataFrame(
        [{"model": model, "threshold": threshold} for model, threshold in sorted(thresholds.items())]
    ).to_csv(output_path / "advanced_model_thresholds.csv", index=False)

    return all_results


def save_advanced_model(model: Pipeline, output_dir: Path | str) -> Path:
    path = Path(output_dir) / "advanced_myh_approval_model.joblib"
    joblib.dump(model, path)
    return path
