import { useState, useCallback, useEffect } from "react";
import { useNavigate } from "react-router-dom";
import { toast } from "react-toastify";
import {
  Eraser,
  RotateCcw,
  ArrowRight,
  Play,
  Eye,
  CheckCircle2,
  AlertCircle,
  Info,
  Clock,
} from "lucide-react";
import { cleanAPI } from "../api/api";
import { useSession } from "../context/SessionContext";
import LoadingSpinner from "../components/LoadingSpinner";
import ErrorMessage from "../components/ErrorMessage";

const ISSUE_TYPES = [
  {
    key: "missing_numerical",
    label: "Missing (num)",
    strategies: ["mean", "median", "mode", "knn", "drop_rows", "flag_only"],
  },
  {
    key: "missing_categorical",
    label: "Missing (cat)",
    strategies: ["mode", "constant", "drop_rows", "flag_only"],
  },
  {
    key: "outliers",
    label: "Outliers",
    strategies: [
      "cap_iqr",
      "cap_zscore",
      "drop_rows",
      "log_transform",
      "flag_only",
    ],
  },
  { key: "duplicates", label: "Duplicates", strategies: ["drop_duplicates"] },
  {
    key: "skewed",
    label: "Skewed",
    strategies: ["log", "sqrt", "box_cox", "yeo_johnson"],
  },
  {
    key: "low_variance",
    label: "Low Variance",
    strategies: ["drop_column", "flag_only"],
  },
  {
    key: "negative_values",
    label: "Negative values",
    strategies: ["abs_value", "set_zero", "set_nan", "drop_rows", "flag_only"],
  },
  {
    key: "type_inconsistency",
    label: "Type issues",
    strategies: ["coerce_numeric", "coerce_datetime", "drop_rows", "flag_only"],
  },
  { key: "imbalanced", label: "Imbalanced", strategies: ["flag_only"] },
];

const STRATEGY_LABELS = {
  mean: "Fill with mean",
  median: "Fill with median",
  mode: "Fill with mode",
  knn: "KNN imputation",
  drop_rows: "Drop affected rows",
  flag_only: "Flag only (add column)",
  constant: "Fill with constant",
  cap_iqr: "Cap at IQR bounds",
  cap_zscore: "Cap at Z-score bounds",
  log_transform: "Log transform",
  drop_duplicates: "Drop duplicate rows",
  log: "Log transform",
  sqrt: "Square root",
  box_cox: "Box-Cox",
  yeo_johnson: "Yeo-Johnson",
  drop_column: "Drop column",
  abs_value: "Absolute value",
  set_zero: "Set to zero",
  set_nan: "Set to NaN (then impute)",
  coerce_numeric: "Coerce to numeric",
  coerce_datetime: "Coerce to datetime",
};

function Badge({ count }) {
  if (!count) return null;
  return (
    <span
      className="ml-1.5 inline-flex items-center justify-center h-4 min-w-[1rem] px-1
                     rounded-full bg-orange-100 text-orange-700 text-xs font-bold"
    >
      {count}
    </span>
  );
}

function HistoryItem({ op }) {
  return (
    <div className="flex items-start gap-3 py-2.5 border-b border-gray-50 last:border-0">
      <CheckCircle2 className="h-4 w-4 text-green-500 flex-shrink-0 mt-0.5" />
      <div className="flex-1 min-w-0">
        <p className="text-sm font-medium text-gray-800">
          {op.issue_type?.replace(/_/g, " ")} — {op.column ?? "dataset"}
        </p>
        <p className="text-xs text-gray-500">
          {STRATEGY_LABELS[op.strategy] ?? op.strategy}
          {op.timestamp && (
            <span className="ml-2 text-gray-400">
              {new Date(op.timestamp).toLocaleTimeString()}
            </span>
          )}
        </p>
        {op.warning && (
          <p className="text-xs text-yellow-600 mt-0.5">{op.warning}</p>
        )}
      </div>
    </div>
  );
}

function PreviewTable({ before, after, columns }) {
  if (!before?.length || !after?.length) return null;
  const cols = columns ?? Object.keys(before[0] ?? {});
  return (
    <div className="mt-3 grid grid-cols-2 gap-3">
      {["Before", "After"].map((label, si) => {
        const rows = si === 0 ? before : after;
        return (
          <div key={label}>
            <p className="text-xs font-medium text-gray-500 mb-1">{label}</p>
            <div className="overflow-x-auto rounded-lg border border-gray-200">
              <table className="table-base text-xs">
                <thead>
                  <tr>
                    {cols.map((c) => (
                      <th key={c}>{c}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {rows.slice(0, 5).map((row, i) => (
                    <tr key={i}>
                      {cols.map((c) => (
                        <td
                          key={c}
                          className={
                            row[c] == null ? "text-gray-300 italic" : ""
                          }
                        >
                          {row[c] == null
                            ? "null"
                            : String(row[c]).slice(0, 30)}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        );
      })}
    </div>
  );
}

export default function Clean() {
  const { sessionId, updateStageStatus } = useSession();
  const navigate = useNavigate();

  const [activeTab, setActiveTab] = useState(0);
  const [recs, setRecs] = useState({});
  const [recsLoading, setRecsLoading] = useState(false);
  const [selColumn, setSelColumn] = useState("");
  const [selStrategy, setSelStrategy] = useState("");
  const [preview, setPreview] = useState(null);
  const [previewLoad, setPreviewLoad] = useState(false);
  const [applying, setApplying] = useState(false);
  const [undoing, setUndoing] = useState(false);
  const [history, setHistory] = useState([]);
  const [error, setError] = useState(null);
  const [hasApplied, setHasApplied] = useState(false);

  const issue = ISSUE_TYPES[activeTab];

  const loadRecs = useCallback(
    async (issueKey) => {
      if (!sessionId || recs[issueKey]) return;
      setRecsLoading(true);
      setError(null);
      try {
        const data = await cleanAPI.recommend(sessionId, issueKey);
        setRecs((prev) => ({
          ...prev,
          [issueKey]: data?.recommendations ?? data ?? [],
        }));
      } catch (err) {
        setError(err.error ?? "Could not load recommendations.");
      } finally {
        setRecsLoading(false);
      }
    },
    [sessionId, recs],
  );

  const loadHistory = useCallback(async () => {
    if (!sessionId) return;
    try {
      const data = await cleanAPI.history(sessionId);
      const list = Array.isArray(data?.operations) ? data.operations
                 : Array.isArray(data?.history) ? data.history
                 : Array.isArray(data) ? data : [];
      setHistory(list);
    } catch {
      /* silent */
    }
  }, [sessionId]);

  useEffect(() => {
    if (sessionId) {
      loadRecs(issue.key);
      loadHistory();
    }
  }, [sessionId, activeTab]); // eslint-disable-line react-hooks/exhaustive-deps

  const switchTab = (idx) => {
    setActiveTab(idx);
    setSelColumn("");
    setSelStrategy("");
    setPreview(null);
    setError(null);
  };

  const handlePreview = async () => {
    if (!selStrategy) return;
    setPreviewLoad(true);
    setPreview(null);
    try {
      const body = { issue_type: issue.key, strategy: selStrategy };
      if (selColumn) body.column = selColumn;
      const data = await cleanAPI.preview(sessionId, body);
      setPreview(data);
    } catch (err) {
      toast.error(err.error ?? "Preview failed.");
    } finally {
      setPreviewLoad(false);
    }
  };

  const handleApply = async () => {
    if (!selStrategy) return;
    setApplying(true);
    setError(null);
    try {
      const body = { issue_type: issue.key, strategy: selStrategy };
      if (selColumn) body.column = selColumn;
      const data = await cleanAPI.apply(sessionId, body);
      toast.success(data?.message ?? "Cleaning applied.");
      if (data?.warning) toast.info(data.warning);
      setPreview(null);
      setSelColumn("");
      setSelStrategy("");
      setRecs((prev) => {
        const n = { ...prev };
        delete n[issue.key];
        return n;
      });
      await loadHistory();
      if (!hasApplied) {
        setHasApplied(true);
        updateStageStatus("clean", "completed");
        updateStageStatus("transform", "in_progress");
      }
    } catch (err) {
      setError(err.error ?? err.detail ?? "Apply failed.");
    } finally {
      setApplying(false);
    }
  };

  const handleUndo = async () => {
    setUndoing(true);
    try {
      await cleanAPI.undo(sessionId);
      toast.success("Last operation undone.");
      setRecs({});
      await loadHistory();
    } catch (err) {
      toast.error(err.error ?? "Nothing to undo.");
    } finally {
      setUndoing(false);
    }
  };

  if (!sessionId) {
    return (
      <div className="max-w-xl mx-auto text-center py-20">
        <Info className="h-10 w-10 text-gray-300 mx-auto mb-3" />
        <p className="text-gray-500">Upload a dataset first.</p>
        <button
          onClick={() => navigate("/upload")}
          className="btn-primary mt-4"
        >
          Go to Upload
        </button>
      </div>
    );
  }

  const issueRecs = recs[issue.key] ?? [];
  const colOptions =
    issue.key === "duplicates"
      ? []
      : issueRecs.map((r) => r.column ?? r).filter(Boolean);
  const autoStrategy =
    issueRecs.find((r) => r.column === selColumn)?.recommended_strategy ??
    issueRecs.find((r) => r.column === selColumn)?.strategy ??
    "";

  return (
    <div className="max-w-5xl mx-auto space-y-5">
      <div className="flex items-center justify-between flex-wrap gap-3">
        <div>
          <h2 className="text-xl font-bold text-gray-900">Clean Dataset</h2>
          <p className="text-sm text-gray-500 mt-0.5">
            Fix data quality issues before analysis.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button
            onClick={handleUndo}
            disabled={undoing || !history.length}
            className="btn-secondary flex items-center gap-1.5 text-sm"
          >
            <RotateCcw className={`h-4 w-4 ${undoing ? "animate-spin" : ""}`} />
            {undoing ? "Undoing…" : "Undo"}
          </button>
          <button
            onClick={() => navigate("/transform")}
            className="btn-primary flex items-center gap-1.5 text-sm"
          >
            Proceed <ArrowRight className="h-4 w-4" />
          </button>
        </div>
      </div>

      <div className="grid lg:grid-cols-3 gap-5">
        <div className="lg:col-span-2 space-y-4">
          <div className="card p-0 overflow-hidden">
            <div className="flex overflow-x-auto border-b border-gray-100">
              {ISSUE_TYPES.map((it, idx) => {
                const count = (recs[it.key] ?? []).length;
                return (
                  <button
                    key={it.key}
                    onClick={() => switchTab(idx)}
                    className={`flex-shrink-0 px-4 py-3 text-sm font-medium border-b-2 transition-colors whitespace-nowrap
                      ${
                        activeTab === idx
                          ? "border-blue-600 text-blue-700 bg-blue-50"
                          : "border-transparent text-gray-500 hover:text-gray-700 hover:bg-gray-50"
                      }`}
                  >
                    {it.label}
                    {count > 0 && <Badge count={count} />}
                  </button>
                );
              })}
            </div>

            <div className="p-5 space-y-4">
              {recsLoading && (
                <LoadingSpinner size="sm" label="Loading recommendations…" />
              )}

              {!recsLoading &&
                issueRecs.length === 0 &&
                issue.key !== "duplicates" && (
                  <div className="flex items-center gap-2 text-sm text-green-700 bg-green-50 rounded-lg px-4 py-3">
                    <CheckCircle2 className="h-4 w-4 flex-shrink-0" />
                    No issues of this type found in your dataset.
                  </div>
                )}

              {issue.key !== "duplicates" && colOptions.length > 0 && (
                <div>
                  <label className="label">Affected column</label>
                  <select
                    className="select"
                    value={selColumn}
                    onChange={(e) => {
                      setSelColumn(e.target.value);
                      setSelStrategy(autoStrategy);
                      setPreview(null);
                    }}
                  >
                    <option value="">Select a column…</option>
                    {colOptions.map((col) => {
                      const rec = issueRecs.find(
                        (r) => (r.column ?? r) === col,
                      );
                      return (
                        <option key={col} value={col}>
                          {col}
                          {rec?.severity ? ` (${rec.severity})` : ""}
                        </option>
                      );
                    })}
                  </select>
                </div>
              )}

              {(selColumn || issue.key === "duplicates") && (
                <div>
                  <label className="label">Cleaning strategy</label>
                  <select
                    className="select"
                    value={selStrategy}
                    onChange={(e) => {
                      setSelStrategy(e.target.value);
                      setPreview(null);
                    }}
                  >
                    <option value="">Select a strategy…</option>
                    {issue.strategies.map((s) => (
                      <option key={s} value={s}>
                        {STRATEGY_LABELS[s] ?? s}
                        {s === autoStrategy ? " ✓ recommended" : ""}
                      </option>
                    ))}
                  </select>
                  {selColumn &&
                    issueRecs.find((r) => r.column === selColumn)
                      ?.rationale && (
                      <p className="mt-1.5 text-xs text-gray-500 flex items-start gap-1">
                        <Info className="h-3.5 w-3.5 flex-shrink-0 mt-0.5 text-blue-400" />
                        {
                          issueRecs.find((r) => r.column === selColumn)
                            .rationale
                        }
                      </p>
                    )}
                </div>
              )}

              {selStrategy && (
                <div className="flex items-center gap-2 pt-1">
                  <button
                    onClick={handlePreview}
                    disabled={previewLoad}
                    className="btn-secondary flex items-center gap-1.5 text-sm"
                  >
                    <Eye className="h-4 w-4" />
                    {previewLoad ? "Loading…" : "Preview"}
                  </button>
                  <button
                    onClick={handleApply}
                    disabled={applying}
                    className="btn-primary flex items-center gap-1.5 text-sm"
                  >
                    <Play className="h-4 w-4" />
                    {applying ? "Applying…" : "Apply"}
                  </button>
                </div>
              )}

              {error && <ErrorMessage message={error} />}

              {previewLoad && (
                <LoadingSpinner size="sm" label="Generating preview…" />
              )}
              {preview && (
                <div>
                  <div className="flex items-center gap-2 mb-2">
                    <Eye className="h-4 w-4 text-blue-500" />
                    <span className="text-sm font-medium text-gray-700">
                      Change preview (5 rows)
                    </span>
                    {preview.rows_affected != null && (
                      <span className="badge bg-blue-100 text-blue-700">
                        {preview.rows_affected.toLocaleString()} rows affected
                      </span>
                    )}
                  </div>
                  <PreviewTable
                    before={preview.before}
                    after={preview.after}
                    columns={
                      preview.columns ?? (selColumn ? [selColumn] : undefined)
                    }
                  />
                </div>
              )}
            </div>
          </div>
        </div>

        <div className="card p-0 overflow-hidden self-start">
          <div className="px-4 py-3 border-b border-gray-100 flex items-center gap-2">
            <Clock className="h-4 w-4 text-gray-400" />
            <h3 className="font-semibold text-gray-800 text-sm">
              History
              {history.length > 0 && (
                <span className="ml-1.5 text-gray-400 font-normal">
                  ({history.length})
                </span>
              )}
            </h3>
          </div>
          <div className="px-4 py-2 max-h-96 overflow-y-auto">
            {history.length === 0 ? (
              <p className="text-xs text-gray-400 py-4 text-center">
                No operations yet.
              </p>
            ) : (
              [...history]
                .reverse()
                .map((op, i) => <HistoryItem key={i} op={op} />)
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
