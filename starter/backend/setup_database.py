from __future__ import annotations

from pathlib import Path


BACKEND_DIR = Path(__file__).resolve().parent
LECTURE_DIR = BACKEND_DIR.parent.parent
DATASET_PATH = LECTURE_DIR / "dataset" / "myh_applications_for_ml.parquet"


def main() -> None:
    print("Starter script")
    print(f"Dataset path: {DATASET_PATH}")
    print("Add table creation and seed logic here during the lesson.")


if __name__ == "__main__":
    main()
