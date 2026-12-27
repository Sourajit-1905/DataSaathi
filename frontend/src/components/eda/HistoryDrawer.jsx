import { useEffect, useState } from "react";
import { X, History } from "lucide-react";
import { edaAPI } from "../../api/api";
import { Chip } from "./shared";

const LABELS = {
  univariate_numerical: "Univariate · numerical",
  univariate_categorical: "Univariate · categorical",
  bivariate_num_num: "Bivariate · num × num",
  bivariate_num_cat: "Bivariate · num × cat",
  bivariate_cat_cat: "Bivariate · cat × cat",
  time_series: "Time series",
  multivariate: "Multivariate",
  outlier: "Outlier investigation",
  question: "Question",
};

export function describeEntry(e) {
  if (e.question) return e.question;
  if (e.col_x && e.col_y) return `${e.col_x} × ${e.col_y}`;
  if (e.date_col && e.value_col) return `${e.value_col} by ${e.date_col}`;
  if (e.column) return e.column;
  if (Array.isArray(e.columns) && e.columns.length) return e.columns.join(", ");
  return "all numerical columns";
}

export default function HistoryDrawer({
  open,
  onClose,
  sessionId,
  refreshKey,
}) {
  const [state, setState] = useState({
    history: [],
    loading: false,
    error: null,
  });

  useEffect(() => {
    if (!open || !sessionId) return undefined;
    let cancelled = false;
    setState((s) => ({ ...s, loading: true, error: null }));
    edaAPI
      .history(sessionId)
      .then((res) => {
        if (!cancelled)
          setState({
            history: res?.history ?? [],
            loading: false,
            error: null,
          });
      })
      .catch((err) => {
        if (!cancelled)
          setState({
            history: [],
            loading: false,
            error: err?.error ?? "Could not load history.",
          });
      });
    return () => {
      cancelled = true;
    };
  }, [open, sessionId, refreshKey]);

  if (!open) return null;
  const list = [...state.history].reverse();
  return (
    <>
      <div
        className="fixed inset-0 z-30 bg-black/20"
        onClick={onClose}
        aria-hidden="true"
      />
      <aside
        role="dialog"
        aria-label="Analysis history"
        className="fixed inset-y-0 right-0 z-40 flex w-full max-w-sm flex-col bg-white shadow-xl"
      >
        <div className="flex items-center gap-2 border-b border-gray-100 px-5 py-4">
          <History className="h-4 w-4 text-gray-400" />
          <h3 className="flex-1 font-semibold text-gray-900">
            Analysis history{" "}
            {state.history.length > 0 && (
              <span className="font-normal text-gray-400">
                ({state.history.length})
              </span>
            )}
          </h3>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close history"
            className="rounded p-1.5 text-gray-400 hover:bg-gray-100 hover:text-gray-600"
          >
            <X className="h-5 w-5" />
          </button>
        </div>
        <div className="flex-1 overflow-y-auto px-5 py-3">
          {state.loading && (
            <p className="py-6 text-center text-sm text-gray-400">Loading…</p>
          )}
          {state.error && (
            <p className="text-sm text-red-600" role="alert">
              {state.error}
            </p>
          )}
          {!state.loading && !state.error && !list.length && (
            <p className="py-6 text-center text-sm text-gray-400">
              Nothing has been analysed yet.
            </p>
          )}
          <ul className="divide-y divide-gray-50">
            {list.map((e, i) => (
              <li key={i} className="py-3">
                <p className="text-sm font-medium text-gray-800">
                  {LABELS[e.analysis_type] ?? e.analysis_type}
                </p>
                <p
                  className="truncate text-sm text-gray-600"
                  title={describeEntry(e)}
                >
                  {describeEntry(e)}
                </p>
                <div className="mt-1 flex flex-wrap gap-1.5">
                  {e.rows_analysed != null && (
                    <Chip>{e.rows_analysed.toLocaleString()} rows</Chip>
                  )}
                  {e.filter_count > 0 && (
                    <Chip tone="blue">
                      {e.filter_count} filter{e.filter_count === 1 ? "" : "s"}
                    </Chip>
                  )}
                </div>
              </li>
            ))}
          </ul>
        </div>
      </aside>
    </>
  );
}
