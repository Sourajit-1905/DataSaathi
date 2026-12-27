import { useCallback, useEffect, useId, useRef, useState } from "react";
import { Loader2, AlertCircle } from "lucide-react";
import { edaAPI } from "../../api/api";

/* ── analysis hook ───────────────────────────────────────────────────────────
   Runs POST /eda/{sid}/analyze. The applied filters are attached automatically,
   a stale response never overwrites a newer one, and when the filters change the
   last request is run again so every open analysis reflects the filtered data. */
export function useAnalysis(sessionId, filters, onDone) {
  const [state, setState] = useState({
    result: null,
    loading: false,
    error: null,
  });
  const filtersRef = useRef(filters);
  filtersRef.current = filters;
  const onDoneRef = useRef(onDone);
  onDoneRef.current = onDone;
  const lastBody = useRef(null);
  const seq = useRef(0);
  const filtersKey = JSON.stringify(filters ?? []);

  const run = useCallback(
    async (body) => {
      if (!sessionId || !body) return null;
      lastBody.current = body;
      const mine = ++seq.current;
      setState((s) => ({ ...s, loading: true, error: null }));
      try {
        const payload = { ...body };
        const f = filtersRef.current;
        if (f?.length) payload.filters = f;
        const res = await edaAPI.analyze(sessionId, payload);
        if (mine !== seq.current) return null;
        setState({ result: res?.result ?? null, loading: false, error: null });
        onDoneRef.current?.();
        return res;
      } catch (err) {
        if (mine !== seq.current) return null;
        setState({
          result: null,
          loading: false,
          error: err?.error ?? err?.detail ?? "Analysis failed.",
        });
        return null;
      }
    },
    [sessionId],
  );

  const reset = useCallback(() => {
    seq.current += 1;
    lastBody.current = null;
    setState({ result: null, loading: false, error: null });
  }, []);

  const mounted = useRef(false);
  useEffect(() => {
    if (!mounted.current) {
      mounted.current = true;
      return;
    }
    if (lastBody.current) run(lastBody.current);
  }, [filtersKey, run]);

  return { ...state, run, reset };
}

/* ── small UI pieces ─────────────────────────────────────────────────────── */
const TONES = {
  default: "text-gray-900",
  good: "text-green-600",
  warn: "text-orange-600",
  bad: "text-red-600",
  info: "text-blue-600",
};

export function StatCard({ label, value, sub, tone = "default" }) {
  return (
    <div className="rounded-lg bg-gray-50 px-3 py-2.5">
      <p className="text-xs text-gray-500">{label}</p>
      <p className={`text-sm font-semibold ${TONES[tone] ?? TONES.default}`}>
        {value ?? "—"}
      </p>
      {sub && <p className="mt-0.5 text-xs text-gray-400">{sub}</p>}
    </div>
  );
}

const GRID = {
  3: "lg:grid-cols-3",
  4: "lg:grid-cols-4",
  5: "lg:grid-cols-5",
  6: "lg:grid-cols-6",
};
export function StatGrid({ children, cols = 4 }) {
  return (
    <div
      className={`grid grid-cols-2 gap-2 sm:grid-cols-3 ${GRID[cols] ?? GRID[4]}`}
    >
      {children}
    </div>
  );
}

export function Field({ label, hint, htmlFor, children }) {
  return (
    <div className="min-w-[10rem] flex-1">
      <label className="label" htmlFor={htmlFor}>
        {label}
      </label>
      {children}
      {hint && <p className="mt-1 text-xs text-gray-400">{hint}</p>}
    </div>
  );
}

export function ColumnSelect({
  label,
  value,
  onChange,
  options = [],
  exclude,
  placeholder = "Select a column…",
  hint,
}) {
  const opts = options.filter((o) => o !== exclude);
  const id = useId();
  return (
    <Field label={label} hint={hint} htmlFor={id}>
      <select
        id={id}
        className="select"
        value={value}
        onChange={(e) => onChange(e.target.value)}
      >
        <option value="">{placeholder}</option>
        {opts.map((o) => (
          <option key={o} value={o}>
            {o}
          </option>
        ))}
      </select>
    </Field>
  );
}

export function ChartCard({ title, subtitle, right, children }) {
  return (
    <div className="card">
      <div className="mb-3 flex items-start justify-between gap-3">
        <div>
          <h4 className="text-sm font-semibold text-gray-800">{title}</h4>
          {subtitle && <p className="text-xs text-gray-400">{subtitle}</p>}
        </div>
        {right}
      </div>
      {children}
    </div>
  );
}

export function EmptyHint({ children }) {
  return (
    <div className="rounded-xl border border-dashed border-gray-200 px-4 py-10 text-center text-sm text-gray-400">
      {children}
    </div>
  );
}

export function AnalysisStatus({ loading, error }) {
  if (loading) {
    return (
      <div
        className="flex items-center gap-2 text-sm text-gray-500"
        role="status"
      >
        <Loader2 className="h-4 w-4 animate-spin text-blue-500" /> Analysing…
      </div>
    );
  }
  if (error) {
    return (
      <div
        className="flex items-start gap-2 rounded-lg border border-red-200 bg-red-50 px-3 py-2.5 text-sm text-red-700"
        role="alert"
      >
        <AlertCircle className="mt-0.5 h-4 w-4 flex-shrink-0" />{" "}
        <span>{error}</span>
      </div>
    );
  }
  return null;
}

export function SubTabs({ tabs, value, onChange }) {
  return (
    <div
      className="inline-flex flex-wrap gap-1 rounded-lg bg-gray-100 p-1"
      role="tablist"
    >
      {tabs.map((t) => (
        <button
          key={t.key}
          role="tab"
          aria-selected={value === t.key}
          disabled={t.disabled}
          title={t.hint}
          onClick={() => onChange(t.key)}
          className={`rounded-md px-3 py-1.5 text-sm font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-40
            ${value === t.key ? "bg-white text-blue-700 shadow-sm" : "text-gray-500 hover:text-gray-800"}`}
        >
          {t.label}
        </button>
      ))}
    </div>
  );
}

export function Toggle({ checked, onChange, label, disabled }) {
  return (
    <label
      className={`inline-flex cursor-pointer items-center gap-2 text-sm text-gray-600 ${disabled ? "cursor-not-allowed opacity-50" : ""}`}
    >
      <input
        type="checkbox"
        className="h-4 w-4 rounded border-gray-300 text-blue-600"
        checked={checked}
        disabled={disabled}
        onChange={(e) => onChange(e.target.checked)}
      />
      {label}
    </label>
  );
}

export function Chip({ children, tone = "gray" }) {
  const t = {
    gray: "bg-gray-100 text-gray-600",
    green: "bg-green-100 text-green-700",
    red: "bg-red-100 text-red-700",
    orange: "bg-orange-100 text-orange-700",
    blue: "bg-blue-100 text-blue-700",
    purple: "bg-purple-100 text-purple-700",
  };
  return <span className={`badge ${t[tone] ?? t.gray}`}>{children}</span>;
}
