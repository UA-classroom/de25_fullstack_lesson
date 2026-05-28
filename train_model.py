from __future__ import annotations

from pathlib import Path
import sys
import warnings

from myh_ml.data import load_premade_applications, resolve_artifact_dir, resolve_dataset_dir
from myh_ml.modeling import prepare_model_data, run_experiments, save_model_bundle, train_final_model


warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")

PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = resolve_dataset_dir(PROJECT_DIR)
ARTIFACT_DIR = resolve_artifact_dir(PROJECT_DIR)


def main() -> None:
    applications = load_premade_applications(DATASET_DIR)

    features, target = prepare_model_data(applications)
    results = run_experiments(features, target)

    final_model = train_final_model(features, target)
    metadata = save_model_bundle(final_model, ARTIFACT_DIR, results, applications)

    print("Curated rows:", len(applications))
    print("Dataset:", DATASET_DIR / "myh_applications_for_ml.parquet")
    print("Modeling rows:", len(features))
    print("Approval rate:", round(float(target.mean()), 3))
    print()
    print(results.round(3).to_string(index=False))
    print()
    print("Saved model:", ARTIFACT_DIR / "myh_approval_model.joblib")
    print("Saved metadata:", metadata["model_name"])


if __name__ == "__main__":
    main()
