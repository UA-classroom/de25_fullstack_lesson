from __future__ import annotations

from pathlib import Path
import sys
import warnings

from myh_ml.data import resolve_artifact_dir, resolve_dataset_dir
from myh_ml.dataset_comparison import compare_datasets


warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")

PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = resolve_dataset_dir(PROJECT_DIR)
ARTIFACT_DIR = resolve_artifact_dir(PROJECT_DIR)


def main() -> None:
    summary, results = compare_datasets(DATASET_DIR, ARTIFACT_DIR)

    summary_columns = [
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
    print(summary[summary_columns].to_string(index=False))
    print()
    print("Detailed model scores:")
    print(
        results[
            [
                "dataset",
                "feature_mode",
                "model",
                "split",
                "roc_auc",
                "balanced_accuracy",
                "f1",
            ]
        ]
        .sort_values(["dataset", "roc_auc"], ascending=[True, False])
        .round(3)
        .to_string(index=False)
    )
    print()
    print("Saved:", ARTIFACT_DIR / "dataset_comparison_analysis.md")


if __name__ == "__main__":
    main()
