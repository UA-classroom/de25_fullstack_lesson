# MYH Funding Portal API

FastAPI backend using `psycopg2` and raw SQL.

Run from `lectures/l12/solution`:

```powershell
python backend/setup_database.py reset
python -m uvicorn backend.main:app
```

Demo users:

- Provider: `provider@demo.se` with password `provider12345`
- Admin: `admin@myh.demo` with password `admin12345`

Main endpoints:

- `GET /ml/status`
- `GET /ml/approval/metadata`
- `GET /ml/approval/features`
- `GET /ml/approval/options`
- `GET /ml/approval/sample`
- `POST /ml/approval/predict`
- `POST /auth/register`
- `POST /auth/login`
- `GET /auth/me`
- `GET /lookups`
- `GET /historical-applications`
- `POST /applications`
- `GET /applications/mine`
- `GET /admin/applications`
- `PATCH /admin/applications/{application_id}/decision`

The `/ml` endpoints are public. They load the approval prediction model from `lectures/l12/artifacts/myh_approval_model.joblib` and use the metadata saved by the ML notebook.

The React frontend does not showcase the model. Use the Streamlit dashboard for model demos.
