import { useState, useCallback, useEffect } from "react";
import { useNavigate } from "react-router-dom";
import { toast } from "react-toastify";
import {
  RotateCcw,
  ArrowRight,
  Play,
  Eye,
  CheckCircle2,
  Info,
  Clock,
  Sparkles,
  X,
} from "lucide-react";
import { transformAPI } from "../api/api";
import { useSession } from "../context/SessionContext";
import LoadingSpinner from "../components/LoadingSpinner";
import ErrorMessage from "../components/ErrorMessage";

// Mirrors backend VALID_TRANSFORMS exactly (routers/transform.py)
const TRANSFORM_TYPES = [
  { key: "minmax", label: "Min-Max Scale", group: "Scaling", options: [] },
  { key: "zscore", label: "Z-Score", group: "Scaling", options: [] },
  { key: "robust", label: "Robust Scale", group: "Scaling", options: [] },
  { key: "log", label: "Log Transform", group: "Scaling", options: [] },
  { key: "power", label: "Power Transform", group: "Scaling", options: [] },
  {
    key: "label_encode",
    label: "Label Encode",
    group: "Encoding",
    options: [],
  },
  { key: "onehot", label: "One-Hot Encode", group: "Encoding", options: [] },
  { key: "ordinal", label: "Ordinal Encode", group: "Encoding", options: [] },
  {
    key: "frequency",
    label: "Frequency Encode",
    group: "Encoding",
    options: [],
  },
  {
    key: "target_encode",
    label: "Target Encode",
    group: "Encoding",
    options: [{ key: "target_column", label: "Target column", type: "text" }],
  },
  {
    key: "equal_width",
    label: "Equal-Width Bins",
    group: "Binning",
    options: [
      { key: "bins", label: "Number of bins", type: "number", default: 5 },
    ],
  },
  {
    key: "equal_freq",
    label: "Equal-Freq Bins",
    group: "Binning",
    options: [
      { key: "bins", label: "Number of bins", type: "number", default: 5 },
    ],
  },
  {
    key: "custom_bins",
    label: "Custom Bins",
    group: "Binning",
    options: [
      { key: "bin_edges", label: "Bin edges (comma-separated)", type: "text" },
    ],
  },
  {
    key: "polynomial",
    label: "Polynomial Features",
    group: "Feature engineering",
    options: [{ key: "degree", label: "Degree", type: "number", default: 2 }],
  },
  {
    key: "interaction",
    label: "Interaction Term",
    group: "Feature engineering",
    options: [{ key: "other_column", label: "With column", type: "text" }],
  },
  {
    key: "formula",
    label: "Formula (derived)",
    group: "Feature engineering",
    options: [
      { key: "formula", label: "Formula expression", type: "formula" },
      {
        key: "new_column",
        label: "New column name",
        type: "text",
        default: "derived",
      },
    ],
  },
  {
    key: "lag",
    label: "Lag",
    group: "Time series",
    options: [{ key: "periods", label: "Periods", type: "number", default: 1 }],
  },
  {
    key: "rolling_mean",
    label: "Rolling Mean",
    group: "Time series",
    options: [
      { key: "window", label: "Window size", type: "number", default: 3 },
    ],
  },
  {
    key: "extract_year",
    label: "Extract Year",
    group: "Date parts",
    options: [],
  },
  {
    key: "extract_month",
    label: "Extract Month",
    group: "Date parts",
    options: [],
  },
  {
    key: "extract_day",
    label: "Extract Day",
    group: "Date parts",
    options: [],
  },
  {
    key: "extract_dow",
    label: "Extract Day of Week",
    group: "Date parts",
    options: [],
  },
  {
    key: "extract_hour",
    label: "Extract Hour",
    group: "Date parts",
    options: [],
  },
  {
    key: "pca",
    label: "PCA",
    group: "Dimensionality",
    options: [
      { key: "n_components", label: "Components", type: "number", default: 2 },
    ],
  },
  { key: "exclude_ml", label: "Exclude from ML", group: "Other", options: [] },
];
const GROUPS = [...new Set(TRANSFORM_TYPES.map((t) => t.group))];

function HistoryItem({ op }) {
  return (
    <div className="flex items-start gap-3 py-2.5 border-b border-gray-50 last:border-0">
      <CheckCircle2 className="h-4 w-4 text-green-500 flex-shrink-0 mt-0.5" />
      <div className="flex-1 min-w-0">
        <p className="text-sm font-medium text-gray-800">
          {op.transform_type?.replace(/_/g, " ")}
          {op.column && <span className="text-gray-500"> — {op.column}</span>}
        </p>
        {op.new_columns?.length > 0 && (
          <p className="text-xs text-blue-600">+{op.new_columns.join(", ")}</p>
        )}
        {op.note && <p className="text-xs text-gray-400">{op.note}</p>}
        {op.rows_before != null && op.rows_before !== op.rows_after && (
          <p className="text-xs text-gray-400">
            {op.rows_before}→{op.rows_after} rows
          </p>
        )}
      </div>
    </div>
  );
}

function PreviewBlock({ preview }) {
  if (!preview) return null;
  if (preview.note) {
    return (
      <div className="rounded-lg bg-blue-50 px-3 py-2 text-sm text-blue-800">
        {preview.note}
        {preview.new_columns?.length > 0 && (
          <div className="mt-1 text-xs text-blue-600">
            +{preview.new_columns.join(", ")}
          </div>
        )}
      </div>
    );
  }
  // _before_after_stats shape: assumed to be a flat dict of stat -> {before, after} or two flat dicts
  const entries = Object.entries(preview).filter(
    ([, v]) =>
      v !== null && typeof v === "object" && ("before" in v || "after" in v),
  );
  if (entries.length === 0) {
    return (
      <pre className="overflow-x-auto rounded-lg bg-gray-50 p-3 text-xs text-gray-600">
        {JSON.stringify(preview, null, 2)}
      </pre>
    );
  }
  return (
    <div className="overflow-x-auto rounded-lg border border-gray-200">
      <table className="table-base text-xs">
        <thead>
          <tr>
            <th>Statistic</th>
            <th className="text-right">Before</th>
            <th className="text-right">After</th>
          </tr>
        </thead>
        <tbody>
          {entries.map(([stat, v]) => (
            <tr key={stat}>
              <td className="font-medium text-gray-700">
                {stat.replace(/_/g, " ")}
              </td>
              <td className="text-right tabular-nums">
                {String(v.before ?? "—")}
              </td>
              <td className="text-right tabular-nums">
                {String(v.after ?? "—")}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function Transform() {
  const { sessionId, uploadMeta, updateStageStatus } = useSession();
  const navigate = useNavigate();

  const [selType, setSelType] = useState("");
  const [selColumn, setSelColumn] = useState("");
  const [options, setOptions] = useState({});
  const [rec, setRec] = useState(null);
  const [recLoading, setRecLoading] = useState(false);
  const [preview, setPreview] = useState(null);
  const [previewLoad, setPreviewLoad] = useState(false);
  const [applying, setApplying] = useState(false);
  const [undoing, setUndoing] = useState(false);
  const [history, setHistory] = useState([]);
  const [error, setError] = useState(null);
  const [hasApplied, setHasApplied] = useState(false);

  const tDef = TRANSFORM_TYPES.find((t) => t.key === selType);
  const columns = uploadMeta?.column_names ?? [];

  const refreshHistory = useCallback(async () => {
    if (!sessionId) return;
    try {
      const d = await transformAPI.history(sessionId);
      setHistory(Array.isArray(d?.history) ? d.history : []);
    } catch {}
  }, [sessionId]);

  useEffect(() => {
    refreshHistory();
  }, [refreshHistory]);

  const switchType = (key) => {
    setSelType(key);
    setPreview(null);
    setError(null);
    setRec(null);
    const def = TRANSFORM_TYPES.find((t) => t.key === key);
    const defaults = {};
    def?.options.forEach((o) => {
      defaults[o.key] = o.default ?? "";
    });
    setOptions(defaults);
  };

  const getRecommendation = async () => {
    if (!selColumn) return;
    setRecLoading(true);
    try {
      const data = await transformAPI.recommend(sessionId, selColumn);
      const r = data?.recommendation;
      setRec(r);
      if (r?.recommended_transform) switchType(r.recommended_transform);
    } catch (err) {
      toast.error(err.error ?? "Could not get a recommendation.");
    } finally {
      setRecLoading(false);
    }
  };

  const buildBody = () => {
    const cleanOptions = { ...options };
    if (
      "bin_edges" in cleanOptions &&
      typeof cleanOptions.bin_edges === "string"
    ) {
      cleanOptions.bin_edges = cleanOptions.bin_edges
        .split(",")
        .map((s) => Number(s.trim()))
        .filter((n) => !Number.isNaN(n));
    }
    return {
      transform_type: selType,
      column: selColumn,
      options: cleanOptions,
    };
  };

  const handlePreview = async () => {
    setPreviewLoad(true);
    setPreview(null);
    try {
      const data = await transformAPI.preview(sessionId, buildBody());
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
      const data = await transformAPI.apply(sessionId, buildBody());
      toast.success(data?.note ?? `${selType.replace(/_/g, " ")} applied.`);
      setPreview(null);
      setSelType("");
      setSelColumn("");
      setOptions({});
      setRec(null);
      await refreshHistory();
      if (!hasApplied) {
        setHasApplied(true);
        updateStageStatus("transform", "completed");
        updateStageStatus("eda", "in_progress");
      }
    } catch (err) {
      setError(err.error ?? err.detail ?? "Transform failed.");
    } finally {
      setApplying(false);
    }
  };

  const handleUndo = async () => {
    setUndoing(true);
    try {
      await transformAPI.undo(sessionId);
      toast.success("Last transform undone.");
      await refreshHistory();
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

  const canAct = selType && selColumn;

  return (
    <div className="max-w-5xl mx-auto space-y-5">
      <div className="flex items-center justify-between flex-wrap gap-3">
        <div>
          <h2 className="text-xl font-bold text-gray-900">Transform</h2>
          <p className="text-sm text-gray-500 mt-0.5">
            Scale, encode, bin and derive columns.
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
            onClick={() => navigate("/eda")}
            className="btn-primary flex items-center gap-1.5 text-sm"
          >
            Proceed <ArrowRight className="h-4 w-4" />
          </button>
        </div>
      </div>

      <div className="grid lg:grid-cols-3 gap-5">
        <div className="lg:col-span-2 space-y-4">
          <div className="card space-y-4">
            <div>
              <label className="label">Column</label>
              <div className="flex gap-2">
                <select
                  className="select"
                  value={selColumn}
                  onChange={(e) => {
                    setSelColumn(e.target.value);
                    setRec(null);
                    setPreview(null);
                  }}
                >
                  <option value="">Select column…</option>
                  {columns.map((c) => (
                    <option key={c} value={c}>
                      {c}
                    </option>
                  ))}
                </select>
                <button
                  onClick={getRecommendation}
                  disabled={!selColumn || recLoading}
                  className="btn-secondary flex items-center gap-1.5 text-sm flex-shrink-0"
                >
                  <Sparkles className="h-4 w-4" />{" "}
                  {recLoading ? "Thinking…" : "Recommend"}
                </button>
              </div>
              {rec?.explanation && (
                <p className="mt-1.5 text-xs text-gray-500 flex items-start gap-1">
                  <Sparkles className="h-3.5 w-3.5 flex-shrink-0 mt-0.5 text-blue-400" />{" "}
                  {rec.explanation}
                </p>
              )}
            </div>

            <div>
              <label className="label">Transform type</label>
              {GROUPS.map((group) => (
                <div key={group} className="mb-2">
                  <p className="text-xs font-medium text-gray-400 mb-1">
                    {group}
                  </p>
                  <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
                    {TRANSFORM_TYPES.filter((t) => t.group === group).map(
                      (t) => (
                        <button
                          key={t.key}
                          onClick={() => switchType(t.key)}
                          className={`text-left px-3 py-2 rounded-lg border text-sm transition-colors
                          ${selType === t.key ? "border-blue-500 bg-blue-50 text-blue-700 font-medium" : "border-gray-200 text-gray-600 hover:border-blue-300 hover:bg-gray-50"}`}
                        >
                          {t.label}
                          {t.key === rec?.recommended_transform && (
                            <span className="ml-1 text-xs text-green-600">
                              ✓
                            </span>
                          )}
                        </button>
                      ),
                    )}
                  </div>
                </div>
              ))}
            </div>

            {tDef?.options.map((opt) => (
              <div key={opt.key}>
                <label className="label">{opt.label}</label>
                <input
                  type={opt.type === "number" ? "number" : "text"}
                  className="input font-mono"
                  value={options[opt.key] ?? opt.default ?? ""}
                  placeholder={
                    opt.type === "formula"
                      ? "e.g. Age * 2 + Income / 1000"
                      : undefined
                  }
                  onChange={(e) =>
                    setOptions((prev) => ({
                      ...prev,
                      [opt.key]:
                        opt.type === "number"
                          ? Number(e.target.value)
                          : e.target.value,
                    }))
                  }
                />
              </div>
            ))}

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
                <button
                  onClick={() => {
                    setSelType("");
                    setSelColumn("");
                    setPreview(null);
                    setError(null);
                    setRec(null);
                  }}
                  className="p-2 text-gray-400 hover:text-gray-600 rounded-lg hover:bg-gray-100"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
            )}

            {error && <ErrorMessage message={error} />}
            {previewLoad && (
              <LoadingSpinner size="sm" label="Generating preview…" />
            )}
            {preview && <PreviewBlock preview={preview} />}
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
                No transforms yet.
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
