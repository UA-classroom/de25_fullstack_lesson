# de25_fullstack_lesson

Final lesson material for the DE25 Python course.

The lesson starts with the MYH education application dataset, trains approval prediction models, shows the models in Streamlit, then builds a fullstack funding portal with FastAPI, Postgres, raw SQL and React.

Main notebooks:

- `notebooks/myh_ml_final_lesson.ipynb`
- `notebooks/myh_fullstack_portal_walkthrough.ipynb`
- `MODEL_TRAINING_SUMMARY.md` summarizes the model training and dataset choice

Project folders:

- `starter`: scaffold for the fullstack part
- `solution`: finished fullstack app
- `dashboard`: Streamlit app for model exploration and prediction demos
- `dataset`: prepared lesson dataset
- `artifacts`: saved models, metadata and experiment results
- `myh_ml`: shared ML helper code

Run the ML scripts from this folder:

```powershell
python train_model.py
python train_advanced_models.py
python compare_datasets.py
```

Run the Streamlit model dashboard:

```powershell
streamlit run dashboard/streamlit_app.py
```

Run the finished backend from `solution`:

```powershell
cd solution
python backend/setup_database.py reset
python -m uvicorn backend.main:app
```

Run the finished frontend from `solution/frontend`:

```powershell
cd solution/frontend
npm install
npm run dev
```

The React frontend is only the funding portal UI. Model exploration belongs in Streamlit. The FastAPI backend exposes public model endpoints under `/ml` so Streamlit or another client can call the trained model.

Demo logins:

- Provider: `provider@demo.se` with password `provider12345`
- Admin: `admin@myh.demo` with password `admin12345`

Recommended lesson dataset:

- `dataset/myh_applications_for_ml.parquet`

Key generated artifacts:

- `artifacts/myh_approval_model.joblib`
- `artifacts/model_metadata.json`
- `artifacts/model_options.json`
- `artifacts/sample_prediction_payload.json`
- `artifacts/model_experiment_results.csv`
- `artifacts/advanced_model_experiment_results.csv`
