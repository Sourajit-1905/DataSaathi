import { useState, useCallback, useEffect } from "react";
import { useNavigate } from "react-router-dom";
import { toast } from "react-toastify";
import {
  ArrowRight,
  Play,
  Sparkles,
  Search,
  Info,
  Clock,
  CheckCircle2,
  AlertTriangle,
  MessageSquare,
} from "lucide-react";
import { nlpAPI } from "../api/api";
import { useSession } from "../context/SessionContext";
import LoadingSpinner from "../components/LoadingSpinner";
import ErrorMessage from "../components/ErrorMessage";

// Verified against nlp_service.py's exact return shapes.
const ANALYSES = [
  { key: "quality", label: "Text Quality", group: "Quality" },
  { key: "language", label: "Language Detection", group: "Quality" },
  { key: "duplicates", label: "Duplicate Detection", group: "Quality" },
  { key: "noise", label: "Empty / Noise", group: "Quality" },
  { key: "sentiment", label: "Sentiment Summary", group: "Sentiment" },
  {
    key: "sentiment_scores",
    label: "Sentiment Scores (raw)",
    group: "Sentiment",
  },
  {
    key: "sentiment_distribution",
    label: "Sentiment Distribution",
    group: "Sentiment",
  },
  {
    key: "keywords",
    label: "TF-IDF Keywords",
    group: "Keywords",
    options: [{ key: "top_n", label: "Top N", type: "number", default: 20 }],
  },
  {
    key: "word_frequency",
    label: "Word Frequency",
    group: "Keywords",
    options: [{ key: "top_n", label: "Top N", type: "number", default: 30 }],
  },
  {
    key: "word_cloud",
    label: "Word Cloud Data",
    group: "Keywords",
    options: [{ key: "top_n", label: "Top N", type: "number", default: 50 }],
  },
  {
    key: "ngrams",
    label: "N-grams",
    group: "Keywords",
    options: [
      {
        key: "n",
        label: "N (2=bigram, 3=trigram)",
        type: "number",
        default: 2,
      },
      { key: "top_n", label: "Top N", type: "number", default: 20 },
    ],
  },
  {
    key: "topics",
    label: "Topic Modelling (LDA)",
    group: "Topics",
    options: [
      {
        key: "n_topics",
        label: "Number of topics",
        type: "number",
        default: 5,
      },
      {
        key: "top_words",
        label: "Words per topic",
        type: "number",
        default: 8,
      },
    ],
  },
  {
    key: "document_topics",
    label: "Document → Topic",
    group: "Topics",
    options: [
      {
        key: "n_topics",
        label: "Number of topics",
        type: "number",
        default: 5,
      },
    ],
  },
  {
    key: "clusters",
    label: "Cluster Texts",
    group: "Clustering",
    options: [
      {
        key: "n_clusters",
        label: "Number of clusters",
        type: "number",
        default: 5,
      },
    ],
  },
  {
    key: "cluster_keywords",
    label: "Cluster Keywords",
    group: "Clustering",
    options: [
      {
        key: "n_clusters",
        label: "Number of clusters",
        type: "number",
        default: 5,
      },
      {
        key: "top_words",
        label: "Words per cluster",
        type: "number",
        default: 5,
      },
    ],
  },
  {
    key: "cluster_sizes",
    label: "Cluster Sizes",
    group: "Clustering",
    options: [
      {
        key: "n_clusters",
        label: "Number of clusters",
        type: "number",
        default: 5,
      },
    ],
  },
  {
    key: "similar_pairs",
    label: "Most Similar Pairs",
    group: "Similarity",
    options: [{ key: "top_n", label: "Top N", type: "number", default: 5 }],
  },
  { key: "text_stats", label: "Text Statistics", group: "Stats" },
  { key: "readability", label: "Readability", group: "Stats" },
  { key: "entities", label: "Named Entity Patterns", group: "Stats" },
];
const GROUPS = [...new Set(ANALYSES.map((a) => a.group))];

function Warning({ warnings }) {
  if (!warnings?.length) return null;
  return warnings.map((w, i) => (
    <p
      key={i}
      className="flex items-start gap-1.5 text-xs text-orange-600 bg-orange-50 rounded-lg px-3 py-2"
    >
      <AlertTriangle className="h-3.5 w-3.5 flex-shrink-0 mt-0.5" /> {w}
    </p>
  ));
}

// Renders whatever shape the selected analysis_type returns, since the 20 types
// split cleanly into: a dict, a list-of-dicts table, or a list of scalars.
function ResultView({ analysisType, result }) {
  if (result == null) return null;
  if (Array.isArray(result) && result.length && result[0]?.error) {
    return <ErrorMessage message={result[0].error} />;
  }
  if (!Array.isArray(result) && result?.error)
    return <ErrorMessage message={result.error} />;

  // word_cloud_data / word_frequency: list of {word/text, count/weight}
  if (
    ["word_cloud", "word_frequency", "keywords"].includes(analysisType) &&
    Array.isArray(result)
  ) {
    return (
      <div className="flex flex-wrap gap-2">
        {result.map((w, i) => {
          const text = w.word ?? w.term ?? w.text ?? JSON.stringify(w);
          const weight = w.count ?? w.weight ?? w.score ?? w.tfidf;
          return (
            <span
              key={i}
              className="badge bg-blue-50 text-blue-700"
              style={{ fontSize: `${Math.min(16, 11 + (weight ?? 1))}px` }}
            >
              {text}
              {weight != null && (
                <span className="ml-1 text-blue-400">
                  ·{typeof weight === "number" ? weight.toFixed(2) : weight}
                </span>
              )}
            </span>
          );
        })}
      </div>
    );
  }

  // Arrays of flat objects -> a generic table
  if (Array.isArray(result) && result.length && typeof result[0] === "object") {
    const cols = [...new Set(result.flatMap((r) => Object.keys(r)))];
    return (
      <div className="overflow-x-auto rounded-lg border border-gray-200">
        <table className="table-base text-xs">
          <thead>
            <tr>
              {cols.map((c) => (
                <th key={c}>{c.replace(/_/g, " ")}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {result.map((row, i) => (
              <tr key={i}>
                {cols.map((c) => {
                  const v = row[c];
                  return (
                    <td key={c} className={v == null ? "text-gray-300" : ""}>
                      {v == null
                        ? "—"
                        : typeof v === "object"
                          ? JSON.stringify(v)
                          : String(v).slice(0, 80)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    );
  }

  // A plain dict of scalar stats -> stat cards
  if (!Array.isArray(result) && typeof result === "object") {
    const entries = Object.entries(result).filter(
      ([, v]) => typeof v !== "object",
    );
    const nested = Object.entries(result).filter(
      ([, v]) => typeof v === "object" && v !== null,
    );
    return (
      <div className="space-y-3">
        {entries.length > 0 && (
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            {entries.map(([k, v]) => (
              <div key={k} className="rounded-lg bg-gray-50 px-3 py-2">
                <p className="text-xs text-gray-500">{k.replace(/_/g, " ")}</p>
                <p className="text-sm font-semibold text-gray-900">
                  {String(v)}
                </p>
              </div>
            ))}
          </div>
        )}
        {nested.map(([k, v]) => (
          <div key={k}>
            <p className="text-xs font-medium text-gray-500 mb-1">
              {k.replace(/_/g, " ")}
            </p>
            <pre className="overflow-x-auto rounded-lg bg-gray-50 p-3 text-xs text-gray-600">
              {JSON.stringify(v, null, 2)}
            </pre>
          </div>
        ))}
      </div>
    );
  }

  return <p className="text-sm text-gray-500">{String(result)}</p>;
}

function HistoryItem({ op }) {
  return (
    <div className="flex items-start gap-3 py-2.5 border-b border-gray-50 last:border-0">
      <CheckCircle2 className="h-4 w-4 text-green-500 flex-shrink-0 mt-0.5" />
      <div className="flex-1 min-w-0">
        <p className="text-sm font-medium text-gray-800">
          {ANALYSES.find((a) => a.key === op.analysis_type)?.label ??
            op.analysis_type?.replace(/_/g, " ") ??
            "Similarity search"}
        </p>
        <p className="text-xs text-gray-500">
          {op.column}
          {op.query && <span> — "{op.query}"</span>}
        </p>
      </div>
    </div>
  );
}

export default function NLP() {
  const { sessionId, updateStageStatus } = useSession();
  const navigate = useNavigate();

  const [textColumns, setTextColumns] = useState([]);
  const [colsLoading, setColsLoading] = useState(false);
  const [column, setColumn] = useState("");
  const [analysisType, setAnalysisType] = useState("");
  const [options, setOptions] = useState({});
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState(null);
  const [warnings, setWarnings] = useState([]);
  const [error, setError] = useState(null);

  const [query, setQuery] = useState("");
  const [searchLoad, setSearchLoad] = useState(false);
  const [searchRes, setSearchRes] = useState(null);

  const [insights, setInsights] = useState(null);
  const [insightsLoad, setInsightsLoad] = useState(false);

  const [history, setHistory] = useState([]);
  const [hasRun, setHasRun] = useState(false);

  useEffect(() => {
    if (!sessionId) return;
    setColsLoading(true);
    nlpAPI
      .detectColumns(sessionId)
      .then((d) => {
        const cols = d?.columns ?? [];
        setTextColumns(cols);
        const firstText = cols.find((c) => c.is_text_column)?.column;
        if (firstText) setColumn(firstText);
      })
      .catch((err) =>
        toast.error(err.error ?? "Could not detect text columns."),
      )
      .finally(() => setColsLoading(false));
  }, [sessionId]);

  const refreshHistory = useCallback(async () => {
    if (!sessionId) return;
    try {
      const d = await nlpAPI.history(sessionId);
      setHistory(Array.isArray(d?.history) ? d.history : []);
    } catch {}
  }, [sessionId]);

  useEffect(() => {
    refreshHistory();
  }, [refreshHistory]);

  const switchAnalysis = (key) => {
    setAnalysisType(key);
    setResult(null);
    setWarnings([]);
    setError(null);
    const def = ANALYSES.find((a) => a.key === key);
    const defaults = {};
    def?.options?.forEach((o) => {
      defaults[o.key] = o.default;
    });
    setOptions(defaults);
  };

  const runAnalysis = async () => {
    if (!column || !analysisType) return;
    setRunning(true);
    setError(null);
    setResult(null);
    setWarnings([]);
    try {
      const data = await nlpAPI.run(sessionId, {
        analysis_type: analysisType,
        column,
        options,
      });
      setResult(data?.result);
      setWarnings(data?.warnings ?? []);
      await refreshHistory();
      if (!hasRun) {
        setHasRun(true);
        updateStageStatus("nlp", "completed");
        updateStageStatus("ml", "in_progress");
      }
    } catch (err) {
      setError(err.error ?? err.detail ?? "Analysis failed.");
    } finally {
      setRunning(false);
    }
  };

  const runSearch = async () => {
    if (!column || query.trim().length < 2) return;
    setSearchLoad(true);
    setSearchRes(null);
    try {
      const data = await nlpAPI.question(sessionId, {
        column,
        query,
        top_n: 5,
      });
      setSearchRes(data?.results ?? []);
      await refreshHistory();
    } catch (err) {
      toast.error(err.error ?? "Search failed.");
    } finally {
      setSearchLoad(false);
    }
  };

  const loadInsights = async () => {
    if (!column) return;
    setInsightsLoad(true);
    try {
      const data = await nlpAPI.insights(sessionId, column);
      setInsights(data);
    } catch (err) {
      toast.error(err.error ?? "Could not load insights.");
    } finally {
      setInsightsLoad(false);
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

  const aDef = ANALYSES.find((a) => a.key === analysisType);
  const allColumns = textColumns.map((c) => c.column);
  const selCol = textColumns.find((c) => c.column === column);

  return (
    <div className="max-w-5xl mx-auto space-y-5">
      <div className="flex items-center justify-between flex-wrap gap-3">
        <div>
          <h2 className="text-xl font-bold text-gray-900">NLP Analysis</h2>
          <p className="text-sm text-gray-500 mt-0.5">
            Analyse free-text columns.
          </p>
        </div>
        <button
          onClick={() => navigate("/ml")}
          className="btn-primary flex items-center gap-1.5 text-sm"
        >
          Proceed <ArrowRight className="h-4 w-4" />
        </button>
      </div>

      {colsLoading && (
        <LoadingSpinner size="sm" label="Detecting text columns…" />
      )}

      {!colsLoading && textColumns.length === 0 && (
        <div className="card text-center text-sm text-gray-500 py-10">
          No columns were found in this dataset.
        </div>
      )}

      {!colsLoading && textColumns.length > 0 && (
        <>
          <div className="card">
            <label className="label">Text column</label>
            <select
              className="select"
              value={column}
              onChange={(e) => {
                setColumn(e.target.value);
                setResult(null);
                setInsights(null);
              }}
            >
              {textColumns.map((c) => (
                <option key={c.column} value={c.column}>
                  {c.column}
                  {c.is_text_column ? "" : " (not detected as free text)"} — avg{" "}
                  {c.avg_word_count} words
                </option>
              ))}
            </select>
            {selCol && !selCol.is_text_column && (
              <p className="mt-1.5 text-xs text-orange-600">
                This column wasn't auto-detected as free text — results may be
                weak.
              </p>
            )}
          </div>

          <div className="grid lg:grid-cols-3 gap-5">
            <div className="lg:col-span-2 space-y-4">
              <div className="card space-y-4">
                <h3 className="font-semibold text-gray-800">Run an analysis</h3>
                {GROUPS.map((group) => (
                  <div key={group}>
                    <p className="text-xs font-medium text-gray-400 mb-1">
                      {group}
                    </p>
                    <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
                      {ANALYSES.filter((a) => a.group === group).map((a) => (
                        <button
                          key={a.key}
                          onClick={() => switchAnalysis(a.key)}
                          className={`text-left px-3 py-2 rounded-lg border text-sm transition-colors
                            ${analysisType === a.key ? "border-blue-500 bg-blue-50 text-blue-700 font-medium" : "border-gray-200 text-gray-600 hover:border-blue-300 hover:bg-gray-50"}`}
                        >
                          {a.label}
                        </button>
                      ))}
                    </div>
                  </div>
                ))}

                {aDef?.options?.map((opt) => (
                  <div key={opt.key}>
                    <label className="label">{opt.label}</label>
                    <input
                      type="number"
                      className="input"
                      value={options[opt.key] ?? opt.default}
                      onChange={(e) =>
                        setOptions((p) => ({
                          ...p,
                          [opt.key]: Number(e.target.value),
                        }))
                      }
                    />
                  </div>
                ))}

                {analysisType && (
                  <button
                    onClick={runAnalysis}
                    disabled={running}
                    className="btn-primary flex items-center gap-1.5 text-sm"
                  >
                    <Play className="h-4 w-4" /> {running ? "Running…" : "Run"}
                  </button>
                )}

                {error && <ErrorMessage message={error} />}
                {running && (
                  <LoadingSpinner
                    size="sm"
                    label="Analysing — larger text columns may take a moment…"
                  />
                )}
                <Warning warnings={warnings} />
                {result != null && (
                  <ResultView analysisType={analysisType} result={result} />
                )}
              </div>

              <div className="card space-y-3">
                <h3 className="font-semibold text-gray-800 flex items-center gap-2">
                  <Search className="h-4 w-4 text-blue-500" /> Semantic search
                </h3>
                <div className="flex gap-2">
                  <input
                    className="input"
                    placeholder="Find records similar to…"
                    value={query}
                    onChange={(e) => setQuery(e.target.value)}
                    onKeyDown={(e) => e.key === "Enter" && runSearch()}
                  />
                  <button
                    onClick={runSearch}
                    disabled={searchLoad || query.trim().length < 2}
                    className="btn-secondary flex-shrink-0 text-sm"
                  >
                    {searchLoad ? "Searching…" : "Search"}
                  </button>
                </div>
                {searchRes && (
                  <div className="space-y-2">
                    {searchRes.map((r, i) => (
                      <div
                        key={i}
                        className="rounded-lg bg-gray-50 px-3 py-2 text-sm"
                      >
                        <div className="flex items-center justify-between">
                          <span className="font-medium text-gray-700">
                            #{r.rank}
                          </span>
                          <span className="badge bg-blue-100 text-blue-700">
                            {(r.similarity * 100).toFixed(1)}% match
                          </span>
                        </div>
                        <p className="text-gray-600 mt-0.5">{r.text}</p>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              <div className="card space-y-3">
                <div className="flex items-center justify-between">
                  <h3 className="font-semibold text-gray-800 flex items-center gap-2">
                    <MessageSquare className="h-4 w-4 text-purple-500" />{" "}
                    Insights
                  </h3>
                  <button
                    onClick={loadInsights}
                    disabled={insightsLoad}
                    className="btn-secondary flex items-center gap-1.5 text-sm"
                  >
                    <Sparkles className="h-4 w-4" />{" "}
                    {insightsLoad
                      ? "Generating…"
                      : insights
                        ? "Refresh"
                        : "Generate"}
                  </button>
                </div>
                {insights && (
                  <ul className="space-y-2">
                    {(insights.insights ?? []).map((ins, i) => (
                      <li
                        key={i}
                        className="flex items-start gap-2 text-sm text-gray-700"
                      >
                        <span className="mt-1 h-1.5 w-1.5 rounded-full bg-purple-400 flex-shrink-0" />{" "}
                        {ins}
                      </li>
                    ))}
                  </ul>
                )}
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
                    No analyses yet.
                  </p>
                ) : (
                  [...history]
                    .reverse()
                    .map((op, i) => <HistoryItem key={i} op={op} />)
                )}
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
}

























