import { Building2 } from "lucide-react";
import { createRoot } from "react-dom/client";
import "./styles.css";

function App() {
  return (
    <main className="mx-auto grid min-h-screen max-w-5xl gap-6 px-4 py-8">
      <section className="rounded-lg border border-slate-200 bg-white p-6 shadow-sm">
        <div className="mb-4 flex items-center gap-3">
          <div className="grid h-11 w-11 place-items-center rounded-md bg-teal-700 text-white">
            <Building2 size={24} />
          </div>
          <div>
            <h1 className="text-2xl font-bold text-slate-950">MYH Funding Portal</h1>
            <p className="text-sm text-slate-600">Starter frontend for the fullstack lesson</p>
          </div>
        </div>
        <p className="text-sm text-slate-700">
          Start by calling the FastAPI backend, then add pages for login, provider applications and admin review.
        </p>
      </section>
    </main>
  );
}

createRoot(document.getElementById("root")).render(<App />);
