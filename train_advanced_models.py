from __future__ import annotations

from pathlib import Path
import sys
import warnings

from myh_ml.advanced_modeling import (
    fit_selected_model_on_all_data,
    run_fixed_advanced_experiments,
    run_optuna_experiments,
    save_advanced_model,
    save_advanced_results,
)
from myh_ml.data import load_premade_applications, resolve_artifact_dir, resolve_dataset_dir
from myh_ml.modeling import prepare_model_data, save_model_bundle


warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")

PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = resolve_dataset_dir(PROJECT_DIR)
ARTIFACT_DIR = resolve_artifact_dir(PROJECT_DIR)


def choose_deployment_model(results):
    validation_results = results[results["split"] == "validation_2024"].copy()
    validation_results = validation_results.sort_values(
        ["roc_auc", "balanced_accuracy", "f1"],
        ascending=[False, False, False],
    )
    return validation_results.iloc[0]


def main() -> None:
    applications = load_premade_applications(DATASET_DIR)

    features, target = prepare_model_data(applications)

    fixed_results, fixed_thresholds = run_fixed_advanced_experiments(features, target)
    tuned_results, best_params, tuned_thresholds = run_optuna_experiments(
        features,
        target,
        ARTIFACT_DIR,
        trials_per_family=25,
    )

    thresholds = fixed_thresholds | tuned_thresholds
    results = save_advanced_results(fixed_results, tuned_results, thresholds, ARTIFACT_DIR)
    selected = choose_deployment_model(results)
    selected_model_name = selected["model"]
    selected_threshold = float(thresholds[selected_model_name])

    final_model = fit_selected_model_on_all_data(selected_model_name, best_params, features, target)
    advanced_model_path = save_advanced_model(final_model, ARTIFACT_DIR)

    save_model_bundle(
        final_model,
        ARTIFACT_DIR,
        results,
        applications,
        threshold=selected_threshold,
        model_name=selected_model_name,
        extra_metadata={
            "selection_split": "validation_2024",
            "selection_metric": "roc_auc",
            "advanced_model_path": str(advanced_model_path),
        },
    )

    print("Curated rows:", len(applications))
    print("Dataset:", DATASET_DIR / "myh_applications_for_ml.parquet")
    print("Modeling rows:", len(features))
    print("Approval rate:", round(float(target.mean()), 3))
    print()
    print("Selected model:", selected_model_name)
    print("Selected threshold:", round(selected_threshold, 3))
    print()
    display_columns = [
        "split",
        "experiment_type",
        "model",
        "roc_auc",
        "balanced_accuracy",
        "f1",
        "precision",
        "recall",
        "threshold",
    ]
    print(results[display_columns].round(3).to_string(index=False))
    print()
    print("Saved advanced results:", ARTIFACT_DIR / "advanced_model_experiment_results.csv")
    print("Saved selected API model:", ARTIFACT_DIR / "myh_approval_model.joblib")


if __name__ == "__main__":
    main()
