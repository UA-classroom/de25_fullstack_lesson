# MYH approval model summary

## Prediction task

The lesson predicts whether a MYH education program application is approved or rejected.

The target is `is_approved`. Rows with approved or rejected decisions are used for modeling. Withdrawn applications are excluded from training.

## Chosen dataset

We use `dataset/myh_applications_for_ml.parquet`.

Why this dataset:

- It has one row per application.
- It covers application years 2018 to 2025.
- It has 9,843 modeling rows.
- It has no duplicate application keys in the comparison check.
- It already uses the English lesson schema expected by the notebook, model helpers and Streamlit dashboard.
- It preserves data types better than the matching CSV version.

Dataset comparison summary:

- `myh_applications_for_ml.parquet`: best lesson choice. Compact, typed, no duplicate keys, 2025 ROC AUC about 0.736 in the standardized comparison.
- `myh_applications_for_ml.csv`: same rows and model score, but weaker type preservation than parquet.
- `myh_applications_2018_2025.parquet`: strong score, but includes more columns that must be filtered to avoid leakage.
- `curated_applications.csv`: readable, but has duplicate application keys and weaker type preservation.
- `ml_features_export.csv`: more rows, but lacks several human-readable lesson fields and scored lower in the comparison.

## Models trained in the notebook

The notebook trains on applications from 2018 to 2024 and tests on 2025.

Models:

- Baseline most frequent class.
- Logistic regression with scikit-learn.
- Random Forest with scikit-learn.
- Extra Trees with scikit-learn.
- XGBoost.
- LightGBM.
- CatBoost.
- A small PyTorch MLP.
- An Optuna tuned model over tree-based model families.

## Current result

The best saved deployable model is `optuna_best`, using XGBoost settings selected by Optuna.

On the 2025 test split:

- Baseline accuracy: 0.609.
- Extra Trees accuracy: 0.695.
- PyTorch MLP accuracy: 0.669.
- Optuna best accuracy: 0.696.
- Optuna best ROC AUC: 0.737.

The lesson should focus on accuracy for students. ROC AUC is useful as an extra comparison metric, but it does not need to be the main teaching point.

## Artifacts used by Streamlit and later APIs

The notebook writes these files to `artifacts`:

- `myh_approval_model.joblib`
- `model_metadata.json`
- `model_experiment_results.csv`
- `model_options.json`
- `sample_prediction_payload.json`

The dataset comparison artifacts are kept so the dataset choice can be explained without rerunning all comparisons.
