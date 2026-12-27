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
  Lightbulb,
  X,
} from "lucide-react";
import { transformAPI } from "../api/api";
import { useSession } from "../context/SessionContext";
import LoadingSpinner from "../components/LoadingSpinner";
import ErrorMessage from "../components/ErrorMessage";

const TRANSFORM_TYPES = [
  {
    key: "minmax",
    label: "Min-Max Scale",
    desc: "Scale to [0, 1]",
    needsCol: true,
    options: [],
  },
  {
    key: "zscore",
    label: "Z-Score",
    desc: "Mean 0, std 1",
    needsCol: true,
    options: [],
  },
  {
    key: "robust",
    label: "Robust Scale",
    desc: "Scale using IQR",
    needsCol: true,
    options: [],
  },
  {
    key: "log",
    label: "Log Transform",
    desc: "log(x + 1) for skewed data",
    needsCol: true,
    options: [],
  },
  {
    key: "sqrt",
    label: "Square Root",
    desc: "sqrt(x) for skewed data",
    needsCol: true,
    options: [],
  },
  {
    key: "onehot",
    label: "One-Hot Encode",
    desc: "Create binary indicator columns",
    needsCol: true,
    options: [],
  },
  {
    key: "label",
    label: "Label Encode",
    desc: "Integer encode categories",
    needsCol: true,
    options: [],
  },
  {
    key: "equal_width",
    label: "Equal-Width Bins",
    desc: "Bin into N equal-width buckets",
    needsCol: true,
    options: [
      { key: "bins", label: "Number of bins", type: "number", default: 5 },
    ],
  },
  {
    key: "equal_freq",
    label: "Equal-Freq Bins",
    desc: "Bin into N equal-frequency buckets",
    needsCol: true,
    options: [
      { key: "bins", label: "Number of bins", type: "number", default: 5 },
    ],
  },
  {
    key: "formula",
    label: "Formula (derived)",
    desc: "Create a new column from a formula",
    needsCol: false,
    options: [
      {
        key: "formula",
        label: "Formula expression",
        type: "formula",
        default: "",
      },
      {
        key: "new_column",
        label: "New column name",
        type: "text",
        default: "derived",
      },
    ],
  },
  {
    key: "exclude_ml",
    label: "Exclude from ML",
    desc: "Flag column to skip during modelling",
    needsCol: true,
    options: [],
  },
];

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
        {op.timestamp && (
          <p className="text-xs text-gray-400">
            {new Date(op.timestamp).toLocaleTimeString()}
          </p>
        )}
      </div>
    </div>
  );
}

function PreviewTable({ before, after }) {
  if (!before?.length || !after?.length) return null;
  const bCols = Object.keys(before[0] ?? {});
  const aCols = Object.keys(after[0] ?? {});
  return (
    <div className="mt-3 grid grid-cols-2 gap-3">
      {[
        ["Before", before, bCols],
        ["After", after, aCols],
      ].map(([label, rows, cols]) => (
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

function FormulaInput({ value, onChange, columns }) {
  const [show, setShow] = useState(false);
  const [cursor, setCursor] = useState(0);

  const wordAt = (text, pos) => {
    const before = text.slice(0, pos);
    const match = before.match(/[\w`]+$/);
    return match ? match[0] : "";
  };

  const word = wordAt(value, cursor);
  const matches =
    word.length >= 1
      ? columns.filter(
          (c) => c.toLowerCase().includes(word.toLowerCase()) && c !== word,
        )
      : [];

  const insert = (col) => {
    const wordStart = cursor - word.length;
    onChange(value.slice(0, wordStart) + col + value.slice(cursor));
    setShow(false);
  };

  return (
    <div className="relative">
      <input
        type="text"
        value={value}
        onChange={(e) => {
          onChange(e.target.value);
          setCursor(e.target.selectionStart ?? 0);
          setShow(true);
        }}
        onKeyUp={(e) => setCursor(e.target.selectionStart ?? 0)}
        onClick={(e) => setCursor(e.target.selectionStart ?? 0)}
        onBlur={() => setTimeout(() => setShow(false), 150)}
        className="input font-mono"
        placeholder="e.g. Age * 2 + Income / 1000"
        spellCheck={false}
        autoComplete="off"
      />
      {show && matches.length > 0 && (
        <ul
          className="absolute z-10 mt-1 w-full bg-white border border-gray-200 rounded-lg
                       shadow-lg max-h-40 overflow-y-auto"
        >
          {matches.slice(0, 8).map((col) => (
            <li
              key={col}
              className="px-3 py-2 text-sm cursor-pointer hover:bg-blue-50 font-mono"
              onMouseDown={() => insert(col)}
            >
              {col}
            </li>
          ))}
        </ul>
      )}
      <p className="mt-1 text-xs text-gray-400">
        Supported: + − * / ** abs() sqrt() log() log1p() exp() sin() cos()
        floor() ceil()
      </p>
    </div>
  );
}

function RecommendationCard({ rec, onUse }) {
  return (
    <div className="rounded-lg border border-blue-100 bg-blue-50 p-3 flex items-start gap-3">
      <Lightbulb className="h-4 w-4 text-blue-500 flex-shrink-0 mt-0.5" />
      <div className="flex-1 min-w-0">
        <p className="text-sm font-medium text-gray-800">
          {rec.transform_type?.replace(/_/g, " ")}
          {rec.column && <span className="text-blue-700"> — {rec.column}</span>}
        </p>
        {rec.reason && (
          <p className="text-xs text-gray-500 mt-0.5">{rec.reason}</p>
        )}
      </div>
      <button
        onClick={() => onUse(rec)}
        className="text-xs text-blue-600 font-medium hover:text-blue-800 flex-shrink-0"
      >
        Use
      </button>
    </div>
  );
}

export default function Transform() {
  const { sessionId, uploadMeta, updateStageStatus } = useSession();
  const navigate = useNavigate();

  const [recs, setRecs] = useState([]);
  const [recsLoaded, setRecsLoaded] = useState(false);
  const [selType, setSelType] = useState("");
  const [selColumn, setSelColumn] = useState("");
  const [options, setOptions] = useState({});
  const [preview, setPreview] = useState(null);
  const [previewLoad, setPreviewLoad] = useState(false);
  const [applying, setApplying] = useState(false);
  const [undoing, setUndoing] = useState(false);
  const [history, setHistory] = useState([]);
  const [error, setError] = useState(null);
  const [hasApplied, setHasApplied] = useState(false);

  const tDef = TRANSFORM_TYPES.find((t) => t.key === selType);
  const columns = uploadMeta?.column_names ?? [];

  useEffect(() => {
    if (!sessionId) return;
    if (!recsLoaded) {
      transformAPI
        .recommend(sessionId)
        .then((d) => {
          setRecs(d?.recommendations ?? d ?? []);
          setRecsLoaded(true);
        })
        .catch(() => setRecsLoaded(true));
    }
    transformAPI
      .history(sessionId)
      .then((d) => setHistory(d?.operations ?? d ?? []))
      .catch(() => {});
  }, [sessionId]); // eslint-disable-line react-hooks/exhaustive-deps

  const refreshHistory = useCallback(async () => {
    if (!sessionId) return;
    try {
      const d = await transformAPI.history(sessionId);
      setHistory(d?.operations ?? d ?? []);
    } catch {}
  }, [sessionId]);

  const switchType = (key) => {
    setSelType(key);
    setSelColumn("");
    setPreview(null);
    setError(null);
    const def = TRANSFORM_TYPES.find((t) => t.key === key);
    const defaults = {};
    def?.options.forEach((o) => {
      defaults[o.key] = o.default;
    });
    setOptions(defaults);
  };

  const applyRec = (rec) => {
    switchType(rec.transform_type);
    setSelColumn(rec.column ?? "");
  };

  const buildBody = () => {
    const body = { transform_type: selType };
    if (tDef?.needsCol && selColumn) body.column = selColumn;
    if (Object.keys(options).length) body.options = options;
    return body;
  };

  const handlePreview = async () => {
    setPreviewLoad(true);
    setPreview(null);
    try {
      const data = await transformAPI.preview(sessionId, buildBody());
      setPreview(data);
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
      toast.success(data?.message ?? `${selType.replace(/_/g, " ")} applied.`);
      if (data?.note) toast.info(data.note);
      setPreview(null);
      setSelType("");
      setSelColumn("");
      setOptions({});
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

  const canAct = selType && (!tDef?.needsCol || selColumn);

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
          {/* Recommendations */}
          {recs.length > 0 && (
            <div className="card">
              <div className="flex items-center gap-2 mb-3">
                <Lightbulb className="h-4 w-4 text-yellow-500" />
                <h3 className="font-semibold text-gray-800 text-sm">
                  Recommendations
                </h3>
              </div>
              <div className="space-y-2">
                {recs.slice(0, 5).map((rec, i) => (
                  <RecommendationCard key={i} rec={rec} onUse={applyRec} />
                ))}
              </div>
            </div>
          )}

          {/* Builder */}
          <div className="card space-y-4">
            <h3 className="font-semibold text-gray-800">Apply a transform</h3>

            {/* Type grid */}
            <div>
              <label className="label">Transform type</label>
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
                {TRANSFORM_TYPES.map((t) => (
                  <button
                    key={t.key}
                    onClick={() => switchType(t.key)}
                    title={t.desc}
                    className={`text-left px-3 py-2.5 rounded-lg border text-sm transition-colors
                      ${
                        selType === t.key
                          ? "border-blue-500 bg-blue-50 text-blue-700 font-medium"
                          : "border-gray-200 text-gray-600 hover:border-blue-300 hover:bg-gray-50"
                      }`}
                  >
                    <div className="font-medium">{t.label}</div>
                    <div className="text-xs text-gray-400 mt-0.5 truncate">
                      {t.desc}
                    </div>
                  </button>
                ))}
              </div>
            </div>

            {/* Column selector */}
            {tDef?.needsCol && (
              <div>
                <label className="label">Target column</label>
                <select
                  className="select"
                  value={selColumn}
                  onChange={(e) => {
                    setSelColumn(e.target.value);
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
              </div>
            )}

            {/* Dynamic options */}
            {tDef?.options.map((opt) => (
              <div key={opt.key}>
                <label className="label">{opt.label}</label>
                {opt.type === "formula" ? (
                  <FormulaInput
                    value={options[opt.key] ?? ""}
                    onChange={(v) =>
                      setOptions((prev) => ({ ...prev, formula: v }))
                    }
                    columns={columns}
                  />
                ) : (
                  <input
                    type={opt.type === "number" ? "number" : "text"}
                    className="input"
                    value={options[opt.key] ?? opt.default}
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
                )}
              </div>
            ))}

            {/* Actions */}
            {canAct && (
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
                <button
                  onClick={() => {
                    setSelType("");
                    setSelColumn("");
                    setPreview(null);
                    setError(null);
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
            {preview && (
              <div>
                <div className="flex items-center gap-2 mb-1">
                  <Eye className="h-4 w-4 text-blue-500" />
                  <span className="text-sm font-medium text-gray-700">
                    Preview (5 rows)
                  </span>
                  {preview.new_columns?.length > 0 && (
                    <span className="badge bg-green-100 text-green-700">
                      +{preview.new_columns.join(", ")}
                    </span>
                  )}
                </div>
                <PreviewTable before={preview.before} after={preview.after} />
              </div>
            )}
          </div>
        </div>

        {/* History */}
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




