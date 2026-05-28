import { useEffect, useMemo, useState } from "react";
import {
  Building2,
  CheckCircle2,
  Clock3,
  FileSearch,
  History,
  LogOut,
  Plus,
  Send,
  ShieldCheck,
  Trash2,
  XCircle,
} from "lucide-react";

const API_URL = "http://127.0.0.1:8000";

const emptyApplication = {
  education_name: "Data Engineer",
  education_area_id: "",
  county: "Stockholm",
  municipality: "Stockholm",
  yh_credits: 400,
  study_form: "Bunden",
  study_pace_pct: 100,
  application_round: "2026",
  funding_type: "state_grant",
  teaching_language: "Swedish",
  is_new_program: true,
  planned_start_year: 2028,
  requested_rounds: 3,
  seats_per_round: 32,
  student_places: 96,
  narrow_occupation_area: false,
  nli_required: false,
  labor_market_need:
    "Employers in the region need data engineers who can build reliable data pipelines, model warehouse data and connect systems through APIs.",
  employer_involvement_summary:
    "The program has been planned together with employers that can contribute guest lectures, real project cases and feedback on course content.",
  lia_plan:
    "Students complete LIA with partner companies where they work on pipeline development, data quality and API integration with guidance from workplace supervisors.",
  co_funding_description:
    "Employers contribute through LIA supervision, guest lectures and practical project cases based on real workplace problems.",
  motivation:
    "We want to run a practical data engineering program where students build real pipelines with Python, SQL, APIs and modern frontend tools.",
  employer_references: [
    {
      organization_name: "North Data AB",
      contact_name: "Alex Reference",
      contact_email: "alex.reference@example.com",
      can_offer_lia: true,
      intends_to_hire: true,
      co_funding_description: "Can provide LIA placements and guest lectures.",
    },
  ],
  source_historical_application_id: null,
};

function classNames(...values) {
  return values.filter(Boolean).join(" ");
}

function statusStyle(status) {
  const styles = {
    submitted: "bg-amber-100 text-amber-900 border-amber-200",
    needs_review: "bg-sky-100 text-sky-900 border-sky-200",
    approved: "bg-emerald-100 text-emerald-900 border-emerald-200",
    rejected: "bg-rose-100 text-rose-900 border-rose-200",
    withdrawn: "bg-zinc-100 text-zinc-700 border-zinc-200",
  };
  return styles[status] ?? styles.submitted;
}

function formatStatus(status) {
  return status.replace("_", " ");
}

function formatFundingType(value) {
  if (value === "without_state_grant") {
    return "Without state grant";
  }
  return "State grant";
}

function Field({ label, children }) {
  return (
    <label className="grid gap-1.5">
      <span className="text-xs font-semibold uppercase tracking-wide text-slate-500">{label}</span>
      {children}
    </label>
  );
}

function Input(props) {
  return (
    <input
      {...props}
      className="min-h-11 w-full rounded-md border border-slate-300 bg-white px-3 text-sm outline-none transition focus:border-teal-600 focus:ring-2 focus:ring-teal-100"
    />
  );
}

function Select(props) {
  return (
    <select
      {...props}
      className="min-h-11 w-full rounded-md border border-slate-300 bg-white px-3 text-sm outline-none transition focus:border-teal-600 focus:ring-2 focus:ring-teal-100"
    />
  );
}

function Textarea(props) {
  return (
    <textarea
      {...props}
      className="min-h-28 w-full resize-y rounded-md border border-slate-300 bg-white px-3 py-2 text-sm outline-none transition focus:border-teal-600 focus:ring-2 focus:ring-teal-100"
    />
  );
}

function CheckboxField({ label, checked, onChange }) {
  return (
    <label className="flex min-h-11 items-center gap-3 rounded-md border border-slate-300 bg-white px-3 text-sm font-semibold text-slate-700">
      <input
        type="checkbox"
        checked={checked}
        onChange={(event) => onChange(event.target.checked)}
        className="h-4 w-4 rounded border-slate-300 text-teal-700 focus:ring-teal-600"
      />
      {label}
    </label>
  );
}

function PrimaryButton({ children, className = "", ...props }) {
  return (
    <button
      {...props}
      className={classNames(
        "inline-flex min-h-11 items-center justify-center gap-2 rounded-md bg-teal-700 px-4 text-sm font-semibold text-white transition hover:bg-teal-800 disabled:cursor-not-allowed disabled:opacity-60",
        className,
      )}
    >
      {children}
    </button>
  );
}

function SecondaryButton({ children, className = "", ...props }) {
  return (
    <button
      {...props}
      className={classNames(
        "inline-flex min-h-10 items-center justify-center gap-2 rounded-md border border-slate-300 bg-white px-3 text-sm font-semibold text-slate-700 transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-60",
        className,
      )}
    >
      {children}
    </button>
  );
}

function useApi(token) {
  return useMemo(() => {
    async function request(path, options = {}) {
      const headers = {
        "Content-Type": "application/json",
        ...(options.headers ?? {}),
      };
      if (token) {
        headers.Authorization = `Bearer ${token}`;
      }

      const response = await fetch(`${API_URL}${path}`, { ...options, headers });
      if (!response.ok) {
        let message = `${response.status} ${response.statusText}`;
        try {
          const data = await response.json();
          message = data.detail ?? message;
        } catch {
          message = `${response.status} ${response.statusText}`;
        }
        throw new Error(message);
      }
      if (response.status === 204) {
        return null;
      }
      return response.json();
    }

    return {
      get: (path) => request(path),
      post: (path, body) => request(path, { method: "POST", body: JSON.stringify(body) }),
      patch: (path, body) => request(path, { method: "PATCH", body: JSON.stringify(body) }),
      delete: (path) => request(path, { method: "DELETE" }),
    };
  }, [token]);
}

function AuthScreen({ onLogin }) {
  const [mode, setMode] = useState("login");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [form, setForm] = useState({
    email: "provider@demo.se",
    password: "provider12345",
    full_name: "Demo Provider",
    organization_name: "Demo YH AB",
  });

  function update(name, value) {
    setForm((current) => ({ ...current, [name]: value }));
  }

  async function submit(event) {
    event.preventDefault();
    setError("");
    setLoading(true);
    try {
      const path = mode === "login" ? "/auth/login" : "/auth/register";
      const body =
        mode === "login"
          ? { email: form.email, password: form.password }
          : form;
      const response = await fetch(`${API_URL}${path}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail ?? "Could not authenticate");
      }
      onLogin(data);
    } catch (submitError) {
      setError(submitError.message);
    } finally {
      setLoading(false);
    }
  }

  function useDemo(email, password) {
    setMode("login");
    setForm((current) => ({ ...current, email, password }));
  }

  return (
    <main className="mx-auto grid min-h-screen w-full max-w-6xl grid-cols-1 gap-6 px-4 py-8 lg:grid-cols-[1fr_420px] lg:items-center">
      <section className="rounded-lg border border-slate-200 bg-white p-6 shadow-sm">
        <div className="mb-8 flex items-center gap-3">
          <div className="grid h-11 w-11 place-items-center rounded-md bg-teal-700 text-white">
            <Building2 size={24} />
          </div>
          <div>
            <h1 className="text-2xl font-bold text-slate-950">MYH Funding Portal</h1>
            <p className="text-sm text-slate-500">Course demo for auth, raw SQL and CRUD workflows</p>
          </div>
        </div>

        <div className="grid gap-4 md:grid-cols-3">
          <div className="rounded-md border border-slate-200 bg-slate-50 p-4">
            <FileSearch className="mb-3 text-teal-700" size={22} />
            <h2 className="font-semibold text-slate-950">Historical MYH data</h2>
            <p className="mt-1 text-sm text-slate-600">The database is seeded from the cleaned application dataset.</p>
          </div>
          <div className="rounded-md border border-slate-200 bg-slate-50 p-4">
            <Send className="mb-3 text-teal-700" size={22} />
            <h2 className="font-semibold text-slate-950">Provider applications</h2>
            <p className="mt-1 text-sm text-slate-600">Users can submit and track new funding applications.</p>
          </div>
          <div className="rounded-md border border-slate-200 bg-slate-50 p-4">
            <ShieldCheck className="mb-3 text-teal-700" size={22} />
            <h2 className="font-semibold text-slate-950">Admin decisions</h2>
            <p className="mt-1 text-sm text-slate-600">Admins can review applications and approve or reject them.</p>
          </div>
        </div>
      </section>

      <section className="rounded-lg border border-slate-200 bg-white p-5 shadow-sm">
        <div className="mb-5 grid grid-cols-2 rounded-md bg-slate-100 p-1">
          <button
            type="button"
            onClick={() => setMode("login")}
            className={classNames("rounded px-3 py-2 text-sm font-semibold", mode === "login" && "bg-white shadow-sm")}
          >
            Log in
          </button>
          <button
            type="button"
            onClick={() => setMode("register")}
            className={classNames("rounded px-3 py-2 text-sm font-semibold", mode === "register" && "bg-white shadow-sm")}
          >
            Register
          </button>
        </div>

        <form className="grid gap-4" onSubmit={submit}>
          <Field label="Email">
            <Input value={form.email} onChange={(event) => update("email", event.target.value)} />
          </Field>
          <Field label="Password">
            <Input type="password" value={form.password} onChange={(event) => update("password", event.target.value)} />
          </Field>
          {mode === "register" ? (
            <>
              <Field label="Full name">
                <Input value={form.full_name} onChange={(event) => update("full_name", event.target.value)} />
              </Field>
              <Field label="Organization">
                <Input value={form.organization_name} onChange={(event) => update("organization_name", event.target.value)} />
              </Field>
            </>
          ) : null}
          {error ? <div className="rounded-md bg-rose-50 p-3 text-sm font-medium text-rose-800">{error}</div> : null}
          <PrimaryButton type="submit" disabled={loading}>
            {mode === "login" ? "Log in" : "Create account"}
          </PrimaryButton>
        </form>

        <div className="mt-5 grid grid-cols-2 gap-2">
          <SecondaryButton type="button" onClick={() => useDemo("provider@demo.se", "provider12345")}>
            Provider demo
          </SecondaryButton>
          <SecondaryButton type="button" onClick={() => useDemo("admin@myh.demo", "admin12345")}>
            Admin demo
          </SecondaryButton>
        </div>
      </section>
    </main>
  );
}

function TopBar({ user, onLogout }) {
  return (
    <header className="sticky top-0 z-10 border-b border-slate-200 bg-white/95 backdrop-blur">
      <div className="mx-auto flex max-w-7xl items-center justify-between gap-4 px-4 py-3">
        <div className="flex items-center gap-3">
          <div className="grid h-10 w-10 place-items-center rounded-md bg-teal-700 text-white">
            <Building2 size={22} />
          </div>
          <div>
            <div className="font-bold text-slate-950">MYH Funding Portal</div>
            <div className="text-xs text-slate-500">{user.organization_name}</div>
          </div>
        </div>
        <div className="flex items-center gap-3">
          <span className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-xs font-semibold text-slate-700">
            {user.role}
          </span>
          <SecondaryButton type="button" onClick={onLogout}>
            <LogOut size={16} />
            Log out
          </SecondaryButton>
        </div>
      </div>
    </header>
  );
}

function SummaryBar({ summary }) {
  const statusCounts = Object.fromEntries((summary?.current_applications ?? []).map((row) => [row.status, row.count]));
  const approvalRate = Number(summary?.historical?.historical_approval_rate ?? 0);

  return (
    <section className="grid gap-3 md:grid-cols-4">
      <div className="rounded-lg border border-slate-200 bg-white p-4 shadow-sm">
        <div className="text-xs font-semibold uppercase tracking-wide text-slate-500">Historical rows</div>
        <div className="mt-2 text-2xl font-bold text-slate-950">{summary?.historical?.historical_count ?? 0}</div>
      </div>
      <div className="rounded-lg border border-slate-200 bg-white p-4 shadow-sm">
        <div className="text-xs font-semibold uppercase tracking-wide text-slate-500">Historical approval rate</div>
        <div className="mt-2 text-2xl font-bold text-slate-950">{Math.round(approvalRate * 100)}%</div>
      </div>
      <div className="rounded-lg border border-slate-200 bg-white p-4 shadow-sm">
        <div className="text-xs font-semibold uppercase tracking-wide text-slate-500">Submitted</div>
        <div className="mt-2 text-2xl font-bold text-slate-950">{statusCounts.submitted ?? 0}</div>
      </div>
      <div className="rounded-lg border border-slate-200 bg-white p-4 shadow-sm">
        <div className="text-xs font-semibold uppercase tracking-wide text-slate-500">Approved</div>
        <div className="mt-2 text-2xl font-bold text-slate-950">{statusCounts.approved ?? 0}</div>
      </div>
    </section>
  );
}

function ApplicationForm({ api, lookups, onCreated }) {
  const defaultArea = lookups.education_areas?.[0]?.id ?? "";
  const [form, setForm] = useState({ ...emptyApplication, education_area_id: defaultArea });
  const [historical, setHistorical] = useState([]);
  const [query, setQuery] = useState("data");
  const [message, setMessage] = useState("");

  useEffect(() => {
    if (!form.education_area_id && defaultArea) {
      setForm((current) => ({ ...current, education_area_id: defaultArea }));
    }
  }, [defaultArea, form.education_area_id]);

  function update(name, value) {
    setForm((current) => {
      const next = { ...current, [name]: value };
      if (name === "requested_rounds" || name === "seats_per_round") {
        const requestedRounds = Number(name === "requested_rounds" ? value : next.requested_rounds);
        const seatsPerRound = Number(name === "seats_per_round" ? value : next.seats_per_round);
        if (requestedRounds > 0 && seatsPerRound > 0) {
          next.student_places = requestedRounds * seatsPerRound;
        }
      }
      return next;
    });
  }

  function addEmployerReference() {
    setForm((current) => ({
      ...current,
      employer_references: [
        ...current.employer_references,
        {
          organization_name: "",
          contact_name: "",
          contact_email: "",
          can_offer_lia: true,
          intends_to_hire: true,
          co_funding_description: "",
        },
      ],
    }));
  }

  function updateEmployerReference(index, name, value) {
    setForm((current) => ({
      ...current,
      employer_references: current.employer_references.map((reference, referenceIndex) =>
        referenceIndex === index ? { ...reference, [name]: value } : reference,
      ),
    }));
  }

  function removeEmployerReference(index) {
    setForm((current) => ({
      ...current,
      employer_references: current.employer_references.filter((_, referenceIndex) => referenceIndex !== index),
    }));
  }

  async function searchHistorical() {
    const params = new URLSearchParams({ q: query, limit: "8" });
    const rows = await api.get(`/historical-applications?${params.toString()}`);
    setHistorical(rows);
  }

  function useHistorical(row) {
    setForm((current) => ({
      ...current,
      education_name: row.education_name,
      education_area_id: row.education_area_id ?? current.education_area_id,
      county: row.county,
      municipality: row.municipality,
      yh_credits: row.yh_credits ?? current.yh_credits,
      study_form: row.study_form ?? current.study_form,
      source_historical_application_id: row.id,
    }));
  }

  async function submit(event) {
    event.preventDefault();
    setMessage("");
    const payload = {
      ...form,
      education_area_id: Number(form.education_area_id),
      yh_credits: Number(form.yh_credits),
      study_pace_pct: Number(form.study_pace_pct),
      planned_start_year: Number(form.planned_start_year),
      requested_rounds: Number(form.requested_rounds),
      seats_per_round: Number(form.seats_per_round),
      student_places: Number(form.student_places),
    };
    await api.post("/applications", payload);
    setMessage("Application submitted");
    onCreated();
  }

  return (
    <section className="grid gap-4 lg:grid-cols-[1fr_360px]">
      <form className="rounded-lg border border-slate-200 bg-white p-5 shadow-sm" onSubmit={submit}>
        <div className="mb-4 flex items-center gap-2">
          <Send className="text-teal-700" size={20} />
          <h2 className="text-lg font-bold text-slate-950">Apply for funding</h2>
        </div>

        <div className="grid gap-4 md:grid-cols-2">
          <Field label="Education name">
            <Input value={form.education_name} onChange={(event) => update("education_name", event.target.value)} />
          </Field>
          <Field label="Education area">
            <Select value={form.education_area_id} onChange={(event) => update("education_area_id", event.target.value)}>
              {lookups.education_areas?.map((area) => (
                <option key={area.id} value={area.id}>
                  {area.name}
                </option>
              ))}
            </Select>
          </Field>
          <Field label="County">
            <Input value={form.county} onChange={(event) => update("county", event.target.value)} list="counties" />
            <datalist id="counties">
              {lookups.counties?.map((county) => (
                <option key={county} value={county} />
              ))}
            </datalist>
          </Field>
          <Field label="Municipality">
            <Input value={form.municipality} onChange={(event) => update("municipality", event.target.value)} />
          </Field>
          <Field label="YH credits">
            <Input type="number" min="100" max="900" value={form.yh_credits} onChange={(event) => update("yh_credits", event.target.value)} />
          </Field>
          <Field label="Study form">
            <Select value={form.study_form} onChange={(event) => update("study_form", event.target.value)}>
              {(lookups.study_forms?.length ? lookups.study_forms : ["Bunden", "Distans"]).map((value) => (
                <option key={value} value={value}>
                  {value}
                </option>
              ))}
            </Select>
          </Field>
          <Field label="Study pace percent">
            <Input type="number" min="25" max="100" value={form.study_pace_pct} onChange={(event) => update("study_pace_pct", event.target.value)} />
          </Field>
          <Field label="Application round">
            <Input value={form.application_round} onChange={(event) => update("application_round", event.target.value)} />
          </Field>
          <Field label="Funding type">
            <Select value={form.funding_type} onChange={(event) => update("funding_type", event.target.value)}>
              <option value="state_grant">State grant</option>
              <option value="without_state_grant">Without state grant</option>
            </Select>
          </Field>
          <Field label="Teaching language">
            <Select value={form.teaching_language} onChange={(event) => update("teaching_language", event.target.value)}>
              <option value="Swedish">Swedish</option>
              <option value="English">English</option>
            </Select>
          </Field>
          <Field label="Program type">
            <Select value={form.is_new_program ? "new" : "continuation"} onChange={(event) => update("is_new_program", event.target.value === "new")}>
              <option value="new">New program</option>
              <option value="continuation">Continuation</option>
            </Select>
          </Field>
          <Field label="Planned start year">
            <Input type="number" min="2026" max="2035" value={form.planned_start_year} onChange={(event) => update("planned_start_year", event.target.value)} />
          </Field>
          <Field label="Requested rounds">
            <Input type="number" min="1" max="6" value={form.requested_rounds} onChange={(event) => update("requested_rounds", event.target.value)} />
          </Field>
          <Field label="Seats per round">
            <Input type="number" min="5" max="80" value={form.seats_per_round} onChange={(event) => update("seats_per_round", event.target.value)} />
          </Field>
          <Field label="Student places">
            <Input type="number" min="5" max="500" value={form.student_places} onChange={(event) => update("student_places", event.target.value)} />
          </Field>
        </div>

        <div className="mt-4 grid gap-3 md:grid-cols-2">
          <CheckboxField
            label="Narrow occupation area"
            checked={form.narrow_occupation_area}
            onChange={(value) => update("narrow_occupation_area", value)}
          />
          <CheckboxField
            label="Nationally equivalent content"
            checked={form.nli_required}
            onChange={(value) => update("nli_required", value)}
          />
        </div>

        <div className="mt-4 grid gap-4">
          <Field label="Labor market need">
            <Textarea value={form.labor_market_need} onChange={(event) => update("labor_market_need", event.target.value)} />
          </Field>
          <Field label="Employer involvement">
            <Textarea value={form.employer_involvement_summary} onChange={(event) => update("employer_involvement_summary", event.target.value)} />
          </Field>
          <Field label="LIA plan">
            <Textarea value={form.lia_plan} onChange={(event) => update("lia_plan", event.target.value)} />
          </Field>
          <Field label="Co-funding">
            <Textarea value={form.co_funding_description} onChange={(event) => update("co_funding_description", event.target.value)} />
          </Field>
          <Field label="Motivation">
            <Textarea value={form.motivation} onChange={(event) => update("motivation", event.target.value)} />
          </Field>
        </div>

        <div className="mt-5 rounded-md border border-slate-200 bg-slate-50 p-4">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="font-semibold text-slate-950">Employer references</h3>
              <p className="text-sm text-slate-600">Organizations that support the application, LIA or hiring need.</p>
            </div>
            <SecondaryButton type="button" onClick={addEmployerReference}>
              <Plus size={16} />
              Add reference
            </SecondaryButton>
          </div>

          <div className="grid gap-3">
            {form.employer_references.map((reference, index) => (
              <div key={index} className="rounded-md border border-slate-200 bg-white p-3">
                <div className="mb-3 flex items-center justify-between gap-3">
                  <span className="text-sm font-semibold text-slate-700">Reference {index + 1}</span>
                  <SecondaryButton type="button" onClick={() => removeEmployerReference(index)} className="min-h-9 px-2 text-rose-700">
                    <Trash2 size={16} />
                  </SecondaryButton>
                </div>
                <div className="grid gap-3 md:grid-cols-2">
                  <Field label="Organization">
                    <Input value={reference.organization_name} onChange={(event) => updateEmployerReference(index, "organization_name", event.target.value)} />
                  </Field>
                  <Field label="Contact name">
                    <Input value={reference.contact_name} onChange={(event) => updateEmployerReference(index, "contact_name", event.target.value)} />
                  </Field>
                  <Field label="Contact email">
                    <Input value={reference.contact_email} onChange={(event) => updateEmployerReference(index, "contact_email", event.target.value)} />
                  </Field>
                  <Field label="Contribution">
                    <Input value={reference.co_funding_description} onChange={(event) => updateEmployerReference(index, "co_funding_description", event.target.value)} />
                  </Field>
                </div>
                <div className="mt-3 grid gap-3 md:grid-cols-2">
                  <CheckboxField
                    label="Can offer LIA"
                    checked={reference.can_offer_lia}
                    onChange={(value) => updateEmployerReference(index, "can_offer_lia", value)}
                  />
                  <CheckboxField
                    label="Intends to hire"
                    checked={reference.intends_to_hire}
                    onChange={(value) => updateEmployerReference(index, "intends_to_hire", value)}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="mt-5 flex items-center justify-between gap-3">
          <PrimaryButton type="submit">
            <Send size={16} />
            Submit application
          </PrimaryButton>
          {message ? <span className="text-sm font-semibold text-emerald-700">{message}</span> : null}
        </div>
      </form>

      <aside className="rounded-lg border border-slate-200 bg-white p-5 shadow-sm">
        <div className="mb-4 flex items-center gap-2">
          <FileSearch className="text-teal-700" size={20} />
          <h2 className="text-lg font-bold text-slate-950">Use historical data</h2>
        </div>
        <div className="flex gap-2">
          <Input value={query} onChange={(event) => setQuery(event.target.value)} />
          <SecondaryButton type="button" onClick={searchHistorical}>
            Search
          </SecondaryButton>
        </div>
        <div className="mt-4 grid gap-3">
          {historical.map((row) => (
            <button
              type="button"
              key={row.id}
              onClick={() => useHistorical(row)}
              className="rounded-md border border-slate-200 p-3 text-left transition hover:border-teal-300 hover:bg-teal-50"
            >
              <div className="font-semibold text-slate-950">{row.education_name}</div>
              <div className="mt-1 text-xs text-slate-500">
                {row.source_year} | {row.decision_label} | {row.county}
              </div>
            </button>
          ))}
        </div>
      </aside>
    </section>
  );
}

function ApplicationList({ title, rows, emptyText }) {
  return (
    <section className="rounded-lg border border-slate-200 bg-white p-5 shadow-sm">
      <div className="mb-4 flex items-center gap-2">
        <History className="text-teal-700" size={20} />
        <h2 className="text-lg font-bold text-slate-950">{title}</h2>
      </div>
      <div className="grid gap-3">
        {rows.length ? (
          rows.map((row) => (
            <article key={row.id} className="rounded-md border border-slate-200 p-4">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div>
                  <h3 className="font-semibold text-slate-950">{row.education_name}</h3>
                  <p className="mt-1 text-sm text-slate-600">
                    {row.education_area} | {row.municipality} | {row.yh_credits} YH credits
                  </p>
                </div>
                <span className={classNames("rounded-full border px-3 py-1 text-xs font-bold capitalize", statusStyle(row.status))}>
                  {formatStatus(row.status)}
                </span>
              </div>
              <p className="mt-3 line-clamp-2 text-sm text-slate-600">{row.motivation}</p>
              <div className="mt-3 grid gap-2 text-xs text-slate-600 md:grid-cols-4">
                <div className="rounded-md bg-slate-50 p-2">
                  <span className="font-semibold text-slate-800">Round:</span> {row.application_round}
                </div>
                <div className="rounded-md bg-slate-50 p-2">
                  <span className="font-semibold text-slate-800">Funding:</span> {formatFundingType(row.funding_type)}
                </div>
                <div className="rounded-md bg-slate-50 p-2">
                  <span className="font-semibold text-slate-800">Places:</span> {row.student_places}
                </div>
                <div className="rounded-md bg-slate-50 p-2">
                  <span className="font-semibold text-slate-800">Start:</span> {row.planned_start_year}
                </div>
              </div>
              {row.employer_references?.length ? (
                <div className="mt-3 text-xs text-slate-600">
                  <span className="font-semibold text-slate-800">Employer references:</span>{" "}
                  {row.employer_references.map((reference) => reference.organization_name).join(", ")}
                </div>
              ) : null}
              {row.admin_note ? <p className="mt-3 rounded-md bg-slate-50 p-3 text-sm text-slate-700">{row.admin_note}</p> : null}
            </article>
          ))
        ) : (
          <div className="rounded-md border border-dashed border-slate-300 p-6 text-center text-sm text-slate-500">{emptyText}</div>
        )}
      </div>
    </section>
  );
}

function ProviderDashboard({ api, lookups, applications, refresh }) {
  return (
    <div className="grid gap-6">
      <ApplicationForm api={api} lookups={lookups} onCreated={refresh} />
      <ApplicationList title="My application history" rows={applications} emptyText="No applications yet" />
    </div>
  );
}

function AdminDashboard({ api, applications, refresh }) {
  const [status, setStatus] = useState("");
  const [noteById, setNoteById] = useState({});

  async function loadFiltered(value) {
    setStatus(value);
    const query = value ? `?status=${value}` : "";
    const rows = await api.get(`/admin/applications${query}`);
    refresh(rows);
  }

  async function decide(id, decision) {
    await api.patch(`/admin/applications/${id}/decision`, {
      status: decision,
      admin_note: noteById[id] ?? "",
    });
    await loadFiltered(status);
  }

  return (
    <section className="rounded-lg border border-slate-200 bg-white p-5 shadow-sm">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <ShieldCheck className="text-teal-700" size={20} />
          <h2 className="text-lg font-bold text-slate-950">Admin review</h2>
        </div>
        <Select value={status} onChange={(event) => loadFiltered(event.target.value)}>
          <option value="">All statuses</option>
          <option value="submitted">Submitted</option>
          <option value="needs_review">Needs review</option>
          <option value="approved">Approved</option>
          <option value="rejected">Rejected</option>
        </Select>
      </div>

      <div className="grid gap-3">
        {applications.map((row) => (
          <article key={row.id} className="rounded-md border border-slate-200 p-4">
            <div className="grid gap-4 lg:grid-cols-[1fr_320px]">
              <div>
                <div className="mb-2 flex flex-wrap items-center gap-2">
                  <h3 className="font-semibold text-slate-950">{row.education_name}</h3>
                  <span className={classNames("rounded-full border px-3 py-1 text-xs font-bold capitalize", statusStyle(row.status))}>
                    {formatStatus(row.status)}
                  </span>
                </div>
                <p className="text-sm text-slate-600">
                  {row.organization_name} | {row.education_area} | {row.municipality} | {row.requested_rounds} rounds
                </p>
                <div className="mt-3 grid gap-2 text-xs text-slate-600 md:grid-cols-4">
                  <div className="rounded-md bg-slate-50 p-2">
                    <span className="font-semibold text-slate-800">Round:</span> {row.application_round}
                  </div>
                  <div className="rounded-md bg-slate-50 p-2">
                    <span className="font-semibold text-slate-800">Funding:</span> {formatFundingType(row.funding_type)}
                  </div>
                  <div className="rounded-md bg-slate-50 p-2">
                    <span className="font-semibold text-slate-800">Places:</span> {row.student_places}
                  </div>
                  <div className="rounded-md bg-slate-50 p-2">
                    <span className="font-semibold text-slate-800">Start:</span> {row.planned_start_year}
                  </div>
                </div>
                <div className="mt-3 flex flex-wrap gap-2 text-xs font-semibold text-slate-700">
                  {row.is_new_program ? <span className="rounded-full bg-teal-50 px-3 py-1 text-teal-800">New program</span> : <span className="rounded-full bg-slate-100 px-3 py-1">Continuation</span>}
                  {row.narrow_occupation_area ? <span className="rounded-full bg-indigo-50 px-3 py-1 text-indigo-800">Narrow occupation area</span> : null}
                  {row.nli_required ? <span className="rounded-full bg-orange-50 px-3 py-1 text-orange-800">NLI</span> : null}
                </div>
                <div className="mt-3 grid gap-3 text-sm text-slate-700">
                  <p><span className="font-semibold text-slate-950">Labor market need:</span> {row.labor_market_need}</p>
                  <p><span className="font-semibold text-slate-950">Employer involvement:</span> {row.employer_involvement_summary}</p>
                  <p><span className="font-semibold text-slate-950">LIA plan:</span> {row.lia_plan}</p>
                  {row.co_funding_description ? <p><span className="font-semibold text-slate-950">Co-funding:</span> {row.co_funding_description}</p> : null}
                  <p><span className="font-semibold text-slate-950">Motivation:</span> {row.motivation}</p>
                </div>
                {row.employer_references?.length ? (
                  <div className="mt-3 grid gap-2 md:grid-cols-2">
                    {row.employer_references.map((reference) => (
                      <div key={reference.id} className="rounded-md border border-slate-200 bg-slate-50 p-3 text-sm">
                        <div className="font-semibold text-slate-950">{reference.organization_name}</div>
                        <div className="text-xs text-slate-600">{reference.contact_name} | {reference.contact_email}</div>
                        <div className="mt-2 text-xs text-slate-600">
                          LIA: {reference.can_offer_lia ? "yes" : "no"} | Hiring need: {reference.intends_to_hire ? "yes" : "no"}
                        </div>
                      </div>
                    ))}
                  </div>
                ) : null}
              </div>
              <div className="grid gap-2">
                <Textarea
                  placeholder="Admin note"
                  value={noteById[row.id] ?? row.admin_note ?? ""}
                  onChange={(event) => setNoteById((current) => ({ ...current, [row.id]: event.target.value }))}
                />
                <div className="grid grid-cols-3 gap-2">
                  <SecondaryButton type="button" onClick={() => decide(row.id, "needs_review")}>
                    <Clock3 size={16} />
                  </SecondaryButton>
                  <SecondaryButton type="button" className="text-emerald-700" onClick={() => decide(row.id, "approved")}>
                    <CheckCircle2 size={16} />
                  </SecondaryButton>
                  <SecondaryButton type="button" className="text-rose-700" onClick={() => decide(row.id, "rejected")}>
                    <XCircle size={16} />
                  </SecondaryButton>
                </div>
              </div>
            </div>
          </article>
        ))}
      </div>
    </section>
  );
}

export default function App() {
  const [auth, setAuth] = useState(() => {
    const saved = localStorage.getItem("myhFundingAuth");
    return saved ? JSON.parse(saved) : null;
  });
  const [lookups, setLookups] = useState({ education_areas: [], counties: [], study_forms: [] });
  const [summary, setSummary] = useState(null);
  const [applications, setApplications] = useState([]);
  const [error, setError] = useState("");
  const api = useApi(auth?.access_token);

  function saveAuth(data) {
    localStorage.setItem("myhFundingAuth", JSON.stringify(data));
    setAuth(data);
  }

  async function logout() {
    try {
      await api.delete("/auth/logout");
    } finally {
      localStorage.removeItem("myhFundingAuth");
      setAuth(null);
    }
  }

  async function loadData(overrideApplications = null) {
    if (!auth) {
      return;
    }
    setError("");
    try {
      const [lookupData, summaryData] = await Promise.all([api.get("/lookups"), api.get("/stats/summary")]);
      setLookups(lookupData);
      setSummary(summaryData);
      if (overrideApplications) {
        setApplications(overrideApplications);
      } else if (auth.user.role === "admin") {
        setApplications(await api.get("/admin/applications"));
      } else {
        setApplications(await api.get("/applications/mine"));
      }
    } catch (loadError) {
      setError(loadError.message);
    }
  }

  useEffect(() => {
    loadData();
  }, [auth]);

  if (!auth) {
    return <AuthScreen onLogin={saveAuth} />;
  }

  return (
    <>
      <TopBar user={auth.user} onLogout={logout} />
      <main className="mx-auto grid max-w-7xl gap-6 px-4 py-6">
        {error ? <div className="rounded-md bg-rose-50 p-3 text-sm font-semibold text-rose-800">{error}</div> : null}
        <SummaryBar summary={summary} />
        {auth.user.role === "admin" ? (
          <AdminDashboard api={api} applications={applications} refresh={(rows) => (rows ? setApplications(rows) : loadData())} />
        ) : (
          <ProviderDashboard api={api} lookups={lookups} applications={applications} refresh={loadData} />
        )}
      </main>
    </>
  );
}
