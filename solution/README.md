# Solution app

Finished fullstack funding portal for Lecture 12.

- `backend`: FastAPI, Postgres, `psycopg2`, raw SQL and public ML endpoints
- `frontend`: React, Vite and Tailwind CSS funding portal

The frontend is not a model showcase. Use the Streamlit dashboard in `../dashboard` for model exploration.

Run the backend from this folder:

```powershell
python backend/setup_database.py reset
python -m uvicorn backend.main:app
```

Run the frontend from `solution/frontend`:

```powershell
npm install
npm run dev
```

Demo logins:

- Provider: `provider@demo.se` with password `provider12345`
- Admin: `admin@myh.demo` with password `admin12345`

Public ML endpoints:

- `GET /ml/status`
- `GET /ml/approval/sample`
- `POST /ml/approval/predict`
