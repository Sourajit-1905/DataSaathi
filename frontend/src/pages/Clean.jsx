import { useState, useCallback, useEffect } from "react";
import { useNavigate } from "react-router-dom";
import { toast } from "react-toastify";
import {
  RotateCcw,
  ArrowRight,
  Play,
  Eye,
  Sparkles,
  CheckCircle2,
  Info,
  Clock,
} from "lucide-react";
import { cleanAPI } from "../api/api";
import { useSession } from "../context/SessionContext";
import LoadingSpinner from "../components/LoadingSpinner";
import ErrorMessage from "../components/ErrorMessage";

// Mirrors backend VALID_STRATEGIES exactly (routers/clean.py)
const STRATEGIES = {
  missing_numerical: ["mean", "median", "constant", "drop_rows", "drop_column"],
  missing_categorical: ["mode", "constant", "drop_rows", "drop_column"],
  duplicates: ["drop_duplicates", "none"],
  outliers: ["iqr_cap", "zscore_cap", "drop_rows", "keep"],
  type_conversion: ["to_numeric", "to_datetime"],
  string_standardisation: ["trim_whitespace", "lowercase", "titlecase"],
  constant_columns: ["drop_column"],
  identifier_columns: ["drop_column"],
  negative_values: [
    "keep",
    "set_zero",
    "set_nan",
    "drop_rows",
    "abs_value",
    "flag_only",
  ],
};

const LABELS = {
  missing_numerical: "Missing (numerical)",
  missing_categorical: "Missing (categorical)",
  duplicates: "Duplicates",
  outliers: "Outliers",
  type_conversion: "Type issues",
  string_standardisation: "String formatting",
  constant_columns: "Constant columns",
  identifier_columns: "Identifier columns",
  negative_values: "Negative values",
};

const STRATEGY_LABELS = {
  mean: "Fill with mean",
  median: "Fill with median",
  mode: "Fill with mode",
  constant: "Fill with a constant value",
  drop_rows: "Drop affected rows",
  drop_column: "Drop the column",
  drop_duplicates: "Drop duplicate rows",
  none: "Do nothing",
  iqr_cap: "Cap at IQR bounds",
  zscore_cap: "Cap at Z-score bounds",
  keep: "Keep as is",
  to_numeric: "Convert to numeric",
  to_datetime: "Convert to datetime",
  trim_whitespace: "Trim whitespace",
  lowercase: "Lowercase",
  titlecase: "Title Case",
  set_zero: "Set to zero",
  set_nan: "Set to NaN (then impute)",
  abs_value: "Absolute value",
  flag_only: "Flag only (add indicator column)",
};

const ISSUE_ORDER = [
  "missing_numerical",
  "missing_categorical",
  "duplicates",
  "outliers",
  "negative_values",
  "type_conversion",
  "string_standardisation",
  "constant_columns",
  "identifier_columns",
];

// Pull a display name + the rest of an issue item's fields, whatever shape it is.
function itemName(item) {
  if (typeof item === "string") return item;
  return item?.column ?? item?.name ?? JSON.stringify(item).slice(0, 40);
}
function itemFacts(item) {
  if (typeof item !== "object" || item === null) return [];
  return Object.entries(item).filter(([k]) => k !== "column" && k !== "name");
}

function IssueChip({ item, selected, onClick }) {
  const facts = itemFacts(item).slice(0, 3);
  return (
    <button
      type="button"
      onClick={onClick}
      className={`rounded-lg border px-3 py-2 text-left text-sm transition-colors ${
        selected
          ? "border-blue-500 bg-blue-50 text-blue-700"
          : "border-gray-200 text-gray-600 hover:border-blue-300 hover:bg-gray-50"
      }`}
    >
      <div className="font-medium">{itemName(item)}</div>
      {facts.length > 0 && (
        <div className="mt-0.5 text-xs text-gray-400">
          {facts.map(([k, v]) => `${k.replace(/_/g, " ")}: ${v}`).join(" · ")}
        </div>
      )}
    </button>
  );
}

function HistoryItem({ op }) {
  return (
    <div className="flex items-start gap-3 py-2.5 border-b border-gray-50 last:border-0">
      <CheckCircle2 className="h-4 w-4 text-green-500 flex-shrink-0 mt-0.5" />
      <div className="flex-1 min-w-0">
        <p className="text-sm font-medium text-gray-800">
          {LABELS[op.issue_type] ?? op.issue_type?.replace(/_/g, " ")}
          {op.column && <span className="text-gray-500"> — {op.column}</span>}
        </p>
        <p className="text-xs text-gray-500">
          {STRATEGY_LABELS[op.strategy] ?? op.strategy}
          {op.rows_before != null && op.rows_before !== op.rows_after && (
            <span className="ml-2 text-gray-400">
              {op.rows_before}→{op.rows_after} rows
            </span>
          )}
          {op.cols_before != null && op.cols_before !== op.cols_after && (
            <span className="ml-2 text-gray-400">
              {op.cols_before}→{op.cols_after} cols
            </span>
          )}
        </p>
      </div>
    </div>
  );
}

function PreviewBlock({ preview }) {
  if (!preview) return null;
  if (preview.note) {
    return (
      <p className="rounded-lg bg-gray-50 px-3 py-2 text-sm text-gray-500">
        {preview.note}
      </p>
    );
  }
  const before = preview.before,
    after = preview.after;
  if (!Array.isArray(before) || !Array.isArray(after)) {
    return (
      <pre className="overflow-x-auto rounded-lg bg-gray-50 p-3 text-xs text-gray-600">
        {JSON.stringify(preview, null, 2)}
      </pre>
    );
  }
  const cols = Object.keys(before[0] ?? {});
  return (
    <div className="grid grid-cols-2 gap-3">
      {[
        ["Before", before],
        ["After", after],
      ].map(([label, rows]) => (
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
                        className={row[c] == null ? "text-gray-300 italic" : ""}
                      >
                        {row[c] == null ? "null" : String(row[c]).slice(0, 25)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      ))}
    </div>
  );
}

export default function Clean() {
  const { sessionId, updateStageStatus } = useSession();
  const navigate = useNavigate();

  const [issues, setIssues] = useState(null); // { issue_type: [...] } from GET /issues
  const [loadingIssues, setLoadingIssues] = useState(false);
  const [activeType, setActiveType] = useState("");
  const [selItem, setSelItem] = useState(null);
  const [strategy, setStrategy] = useState("");
  const [fillValue, setFillValue] = useState(0);
  const [fillValueStr, setFillValueStr] = useState("Unknown");
  const [rec, setRec] = useState(null);
  const [recLoading, setRecLoading] = useState(false);
  const [preview, setPreview] = useState(null);
  const [previewLoad, setPreviewLoad] = useState(false);
  const [applying, setApplying] = useState(false);
  const [undoing, setUndoing] = useState(false);
  const [history, setHistory] = useState([]);
  const [error, setError] = useState(null);
  const [hasApplied, setHasApplied] = useState(false);

  const loadIssues = useCallback(async () => {
    if (!sessionId) return;
    setLoadingIssues(true);
    setError(null);
    try {
      const data = await cleanAPI.issues(sessionId);
      setIssues(data?.issues ?? {});
      setActiveType(
        (prev) =>
          prev ||
          ISSUE_ORDER.find((t) => (data?.issues?.[t]?.length ?? 0) > 0) ||
          ISSUE_ORDER[0],
      );
    } catch (err) {
      setError(err.error ?? "Could not load issues.");
    } finally {
      setLoadingIssues(false);
    }
  }, [sessionId]);

  const loadHistory = useCallback(async () => {
    if (!sessionId) return;
    try {
      const data = await cleanAPI.history(sessionId);
      setHistory(Array.isArray(data?.history) ? data.history : []);
    } catch {
      /* silent */
    }
  }, [sessionId]);

  useEffect(() => {
    loadIssues();
    loadHistory();
  }, [loadIssues, loadHistory]);

  const resetSelection = () => {
    setSelItem(null);
    setStrategy("");
    setRec(null);
    setPreview(null);
    setError(null);
    setFillValue(0);
    setFillValueStr("Unknown");
  };
  const switchTab = (t) => {
    setActiveType(t);
    resetSelection();
  };

  const isDuplicates = activeType === "duplicates";
  const columnValue = isDuplicates
    ? undefined
    : selItem
      ? itemName(selItem)
      : undefined;
  const canAct = isDuplicates
    ? Boolean(strategy)
    : Boolean(selItem && strategy);

  const buildBody = () => {
    const body = { issue_type: activeType, strategy };
    if (columnValue) body.column = columnValue;
    if (strategy === "constant" && activeType === "missing_numerical")
      body.fill_value = fillValue;
    if (strategy === "constant" && activeType === "missing_categorical")
      body.fill_value_str = fillValueStr;
    return body;
  };

  const getRecommendation = async () => {
    setRecLoading(true);
    try {
      const data = await cleanAPI.recommend(sessionId, {
        issue_type: activeType,
        column: columnValue,
      });
      const r = data?.recommendation;
      setRec(r);
      if (r?.recommended_strategy) setStrategy(r.recommended_strategy);
    } catch (err) {
      toast.error(err.error ?? "Could not get a recommendation.");
    } finally {
      setRecLoading(false);
    }
  };

  const handlePreview = async () => {
    setPreviewLoad(true);
    setPreview(null);
    try {
      const data = await cleanAPI.preview(sessionId, buildBody());
      setPreview(data?.preview);
    } catch (err) {
      toast.error(err.error ?? "Preview failed.");
    } finally {
      setPreviewLoad(false);
    }
  };

  const handleApply = async () => {
    setApplying(true);
    setError(null);
    try {
      const data = await cleanAPI.apply(sessionId, buildBody());
      toast.success(`Applied: ${STRATEGY_LABELS[strategy] ?? strategy}`);
      if (data?.warning) toast.info(data.warning);
      resetSelection();
      await Promise.all([loadIssues(), loadHistory()]);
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
      await Promise.all([loadIssues(), loadHistory()]);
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

  const items = issues?.[activeType];
  const itemList = Array.isArray(items) ? items : [];
  const dupInfo = !Array.isArray(items) ? items : null; // duplicates comes back as an object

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

      {loadingIssues && (
        <LoadingSpinner size="sm" label="Scanning for issues…" />
      )}
      {error && <ErrorMessage message={error} onRetry={loadIssues} />}

      {issues && !loadingIssues && (
        <div className="grid lg:grid-cols-3 gap-5">
          <div className="lg:col-span-2 space-y-4">
            <div className="card p-0 overflow-hidden">
              <div className="flex overflow-x-auto border-b border-gray-100">
                {ISSUE_ORDER.map((t) => {
                  const list = issues[t];
                  const count = Array.isArray(list)
                    ? list.length
                    : list?.duplicate_count > 0
                      ? list.duplicate_count
                      : 0;
                  return (
                    <button
                      key={t}
                      onClick={() => switchTab(t)}
                      className={`flex-shrink-0 px-4 py-3 text-sm font-medium border-b-2 transition-colors whitespace-nowrap
                        ${activeType === t ? "border-blue-600 text-blue-700 bg-blue-50" : "border-transparent text-gray-500 hover:text-gray-700 hover:bg-gray-50"}`}
                    >
                      {LABELS[t]}
                      {count > 0 && (
                        <span className="ml-1.5 inline-flex h-4 min-w-[1rem] items-center justify-center rounded-full bg-orange-100 px-1 text-xs font-bold text-orange-700">
                          {count}
                        </span>
                      )}
                    </button>
                  );
                })}
              </div>

              <div className="p-5 space-y-4">
                {isDuplicates ? (
                  <div className="rounded-lg bg-gray-50 px-4 py-3 text-sm text-gray-700">
                    {dupInfo?.duplicate_count > 0
                      ? `${dupInfo.duplicate_count.toLocaleString()} duplicate row(s) found.`
                      : "No duplicate rows found."}
                  </div>
                ) : itemList.length === 0 ? (
                  <div className="flex items-center gap-2 text-sm text-green-700 bg-green-50 rounded-lg px-4 py-3">
                    <CheckCircle2 className="h-4 w-4 flex-shrink-0" /> No issues
                    of this type found.
                  </div>
                ) : (
                  <div>
                    <label className="label">Affected items</label>
                    <div className="grid gap-2 sm:grid-cols-2">
                      {itemList.map((item, i) => (
                        <IssueChip
                          key={i}
                          item={item}
                          selected={itemName(item) === itemName(selItem)}
                          onClick={() => {
                            setSelItem(item);
                            setStrategy("");
                            setRec(null);
                            setPreview(null);
                          }}
                        />
                      ))}
                    </div>
                  </div>
                )}

                {(selItem || isDuplicates) && (
                  <>
                    <div className="flex items-end gap-3 flex-wrap">
                      <div className="flex-1 min-w-[12rem]">
                        <label className="label">Strategy</label>
                        <select
                          className="select"
                          value={strategy}
                          onChange={(e) => {
                            setStrategy(e.target.value);
                            setPreview(null);
                          }}
                        >
                          <option value="">Select a strategy…</option>
                          {(STRATEGIES[activeType] ?? []).map((s) => (
                            <option key={s} value={s}>
                              {STRATEGY_LABELS[s] ?? s}
                              {s === rec?.recommended_strategy
                                ? " ✓ recommended"
                                : ""}
                            </option>
                          ))}
                        </select>
                      </div>
                      <button
                        onClick={getRecommendation}
                        disabled={recLoading}
                        className="btn-secondary flex items-center gap-1.5 text-sm"
                      >
                        <Sparkles className="h-4 w-4" />{" "}
                        {recLoading ? "Thinking…" : "Get recommendation"}
                      </button>
                    </div>

                    {strategy === "constant" &&
                      activeType === "missing_numerical" && (
                        <div>
                          <label className="label">Fill value</label>
                          <input
                            type="number"
                            className="input"
                            value={fillValue}
                            onChange={(e) =>
                              setFillValue(Number(e.target.value))
                            }
                          />
                        </div>
                      )}
                    {strategy === "constant" &&
                      activeType === "missing_categorical" && (
                        <div>
                          <label className="label">Fill value</label>
                          <input
                            type="text"
                            className="input"
                            value={fillValueStr}
                            onChange={(e) => setFillValueStr(e.target.value)}
                          />
                        </div>
                      )}

                    {rec?.explanation && (
                      <p className="text-xs text-gray-500 flex items-start gap-1">
                        <Sparkles className="h-3.5 w-3.5 flex-shrink-0 mt-0.5 text-blue-400" />{" "}
                        {rec.explanation}
                      </p>
                    )}

                    {canAct && (
                      <div className="flex items-center gap-2 pt-1">
                        <button
                          onClick={handlePreview}
                          disabled={previewLoad}
                          className="btn-secondary flex items-center gap-1.5 text-sm"
                        >
                          <Eye className="h-4 w-4" />{" "}
                          {previewLoad ? "Loading…" : "Preview"}
                        </button>
                        <button
                          onClick={handleApply}
                          disabled={applying}
                          className="btn-primary flex items-center gap-1.5 text-sm"
                        >
                          <Play className="h-4 w-4" />{" "}
                          {applying ? "Applying…" : "Apply"}
                        </button>
                      </div>
                    )}

                    {previewLoad && (
                      <LoadingSpinner size="sm" label="Generating preview…" />
                    )}
                    <PreviewBlock preview={preview} />
                  </>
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
      )}
    </div>
  );
}
