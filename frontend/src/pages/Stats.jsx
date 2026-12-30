import { useState, useCallback, useEffect } from "react";
import { useNavigate } from "react-router-dom";
import { toast } from "react-toastify";
import {
  RotateCcw,
  ArrowRight,
  Play,
  Sparkles,
  CheckCircle2,
  XCircle,
  Info,
  Clock,
  FlaskConical,
} from "lucide-react";
import { statsAPI } from "../api/api";
import { useSession } from "../context/SessionContext";
import LoadingSpinner from "../components/LoadingSpinner";
import ErrorMessage from "../components/ErrorMessage";

// Exact param names each test needs, taken from stats_service.run_test's dispatcher.
// type: 'column' | 'columns' (multi) | 'number' | 'text'
const TEST_FIELDS = {
  one_sample_t: [
    { key: "column", type: "column" },
    { key: "pop_mean", type: "number", default: 0, label: "Hypothesised mean" },
  ],
  independent_t: [
    { key: "num_col", type: "column", label: "Numerical column" },
    { key: "cat_col", type: "column", label: "Grouping column (2 groups)" },
  ],
  paired_t: [
    { key: "col_before", type: "column", label: "Before column" },
    { key: "col_after", type: "column", label: "After column" },
  ],
  one_way_anova: [
    { key: "num_col", type: "column", label: "Numerical column" },
    { key: "cat_col", type: "column", label: "Grouping column" },
  ],
  two_way_anova: [
    { key: "num_col", type: "column", label: "Numerical column" },
    { key: "cat_col1", type: "column", label: "Group factor 1" },
    { key: "cat_col2", type: "column", label: "Group factor 2" },
  ],
  repeated_measures_anova: [
    { key: "columns", type: "columns", label: "Repeated measure columns (3+)" },
  ],
  pearson: [
    { key: "col_x", type: "column", label: "Column X" },
    { key: "col_y", type: "column", label: "Column Y" },
  ],
  spearman: [
    { key: "col_x", type: "column", label: "Column X" },
    { key: "col_y", type: "column", label: "Column Y" },
  ],
  kendall: [
    { key: "col_x", type: "column", label: "Column X" },
    { key: "col_y", type: "column", label: "Column Y" },
  ],
  linear_regression: [
    { key: "predictor", type: "column" },
    { key: "outcome", type: "column" },
  ],
  multiple_regression: [
    { key: "predictors", type: "columns", label: "Predictor columns" },
    { key: "outcome", type: "column" },
  ],
  mann_whitney: [
    { key: "num_col", type: "column", label: "Numerical column" },
    { key: "cat_col", type: "column", label: "Grouping column" },
  ],
  wilcoxon: [
    { key: "col_before", type: "column", label: "Before column" },
    { key: "col_after", type: "column", label: "After column" },
  ],
  kruskal_wallis: [
    { key: "num_col", type: "column", label: "Numerical column" },
    { key: "cat_col", type: "column", label: "Grouping column" },
  ],
  chi_square_independence: [
    { key: "col_a", type: "column" },
    { key: "col_b", type: "column" },
  ],
  chi_square_goodness: [{ key: "column", type: "column" }],
  fisher_exact: [
    { key: "col_a", type: "column" },
    { key: "col_b", type: "column" },
  ],
  shapiro_wilk: [{ key: "column", type: "column" }],
  ks_test: [{ key: "column", type: "column" }],
  levene: [
    { key: "num_col", type: "column", label: "Numerical column" },
    { key: "cat_col", type: "column", label: "Grouping column" },
  ],
  bartlett: [
    { key: "num_col", type: "column", label: "Numerical column" },
    { key: "cat_col", type: "column", label: "Grouping column" },
  ],
};
const TEST_LABELS = {
  one_sample_t: "One-Sample t-test",
  independent_t: "Independent t-test",
  paired_t: "Paired t-test",
  one_way_anova: "One-Way ANOVA",
  two_way_anova: "Two-Way ANOVA",
  repeated_measures_anova: "Repeated Measures ANOVA",
  pearson: "Pearson Correlation",
  spearman: "Spearman Correlation",
  kendall: "Kendall's Tau",
  linear_regression: "Linear Regression",
  multiple_regression: "Multiple Regression",
  mann_whitney: "Mann-Whitney U",
  wilcoxon: "Wilcoxon Signed-Rank",
  kruskal_wallis: "Kruskal-Wallis",
  chi_square_independence: "Chi-Square (Independence)",
  chi_square_goodness: "Chi-Square (Goodness of Fit)",
  fisher_exact: "Fisher's Exact Test",
  shapiro_wilk: "Shapiro-Wilk (Normality)",
  ks_test: "Kolmogorov-Smirnov",
  levene: "Levene's Test",
  bartlett: "Bartlett's Test",
};
const ALL_TESTS = Object.keys(TEST_FIELDS);

function AssumptionRow({ name, check }) {
  if (!check || typeof check !== "object") return null;
  return (
    <div className="flex items-start gap-2 text-sm">
      {check.passed ? (
        <CheckCircle2 className="h-4 w-4 text-green-500 flex-shrink-0 mt-0.5" />
      ) : (
        <XCircle className="h-4 w-4 text-orange-500 flex-shrink-0 mt-0.5" />
      )}
      <div>
        <span className="font-medium text-gray-700">
          {name.replace(/_/g, " ")}
        </span>
        {check.reason && (
          <span className="text-gray-500"> — {check.reason}</span>
        )}
      </div>
    </div>
  );
}

function ResultCard({ result }) {
  if (!result) return null;
  if (result.error) return <ErrorMessage message={result.error} />;
  const sig = result.significant;
  return (
    <div className="card space-y-4">
      <div className="flex items-center justify-between">
        <h3 className="font-semibold text-gray-800">
          {TEST_LABELS[result.test] ?? result.test}
        </h3>
        <span
          className={`badge ${sig ? "bg-green-100 text-green-700" : "bg-gray-100 text-gray-600"}`}
        >
          {sig ? "Significant" : "Not significant"}
        </span>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
        <div className="rounded-lg bg-gray-50 px-3 py-2">
          <p className="text-xs text-gray-500">Statistic</p>
          <p className="text-sm font-semibold text-gray-900">
            {result.statistic ?? "—"}
          </p>
        </div>
        <div className="rounded-lg bg-gray-50 px-3 py-2">
          <p className="text-xs text-gray-500">p-value</p>
          <p className="text-sm font-semibold text-gray-900">
            {result.p_value}
          </p>
        </div>
        {result.effect_size &&
          Object.entries(result.effect_size)
            .filter(([k]) => k !== "label")
            .map(([k, v]) => (
              <div key={k} className="rounded-lg bg-gray-50 px-3 py-2">
                <p className="text-xs text-gray-500">{k.replace(/_/g, " ")}</p>
                <p className="text-sm font-semibold text-gray-900">
                  {typeof v === "number" ? v : String(v)}
                </p>
              </div>
            ))}
        {result.effect_size?.label && (
          <div className="rounded-lg bg-gray-50 px-3 py-2">
            <p className="text-xs text-gray-500">Effect size</p>
            <p className="text-sm font-semibold capitalize text-gray-900">
              {result.effect_size.label}
            </p>
          </div>
        )}
        {result.n != null && (
          <div className="rounded-lg bg-gray-50 px-3 py-2">
            <p className="text-xs text-gray-500">n</p>
            <p className="text-sm font-semibold text-gray-900">{result.n}</p>
          </div>
        )}
      </div>

      {result.groups && (
        <div className="overflow-x-auto rounded-lg border border-gray-200">
          <table className="table-base text-xs">
            <thead>
              <tr>
                <th>Group</th>
                <th className="text-right">n</th>
                <th className="text-right">Mean</th>
                <th className="text-right">Std dev</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(result.groups).map(([name, g]) => (
                <tr key={name}>
                  <td className="font-medium text-gray-800">{name}</td>
                  <td className="text-right">{g.n}</td>
                  <td className="text-right">{g.mean}</td>
                  <td className="text-right">{g.std}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {result.coefficients && (
        <div className="overflow-x-auto rounded-lg border border-gray-200">
          <table className="table-base text-xs">
            <thead>
              <tr>
                <th>Term</th>
                <th className="text-right">Coefficient</th>
                <th className="text-right">p-value</th>
              </tr>
            </thead>
            <tbody>
              {typeof result.coefficients.slope === "number" ? (
                <>
                  <tr>
                    <td>Slope</td>
                    <td className="text-right">{result.coefficients.slope}</td>
                    <td className="text-right">—</td>
                  </tr>
                  <tr>
                    <td>Intercept</td>
                    <td className="text-right">
                      {result.coefficients.intercept}
                    </td>
                    <td className="text-right">—</td>
                  </tr>
                </>
              ) : (
                Object.entries(result.coefficients).map(([name, c]) => (
                  <tr key={name}>
                    <td className="font-medium text-gray-800">{name}</td>
                    <td className="text-right">{c.coef}</td>
                    <td
                      className={`text-right ${c.significant ? "text-green-600 font-medium" : ""}`}
                    >
                      {c.p_value}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      )}

      <p
        className={`rounded-lg px-3 py-2 text-sm ${sig ? "bg-blue-50 text-blue-800" : "bg-gray-50 text-gray-600"}`}
      >
        {result.interpretation}
      </p>

      {result.plain_english && (
        <p className="flex items-start gap-1.5 text-xs text-gray-500">
          <Sparkles className="h-3.5 w-3.5 flex-shrink-0 mt-0.5 text-blue-400" />{" "}
          {result.plain_english}
        </p>
      )}

      {result.assumption_checks &&
        Object.keys(result.assumption_checks).length > 0 && (
          <div>
            <h4 className="text-sm font-semibold text-gray-700 mb-2">
              Assumption checks
            </h4>
            <div className="space-y-1.5">
              {Object.entries(result.assumption_checks).map(([name, check]) => (
                <AssumptionRow key={name} name={name} check={check} />
              ))}
            </div>
          </div>
        )}
    </div>
  );
}

function HistoryItem({ op }) {
  return (
    <div className="flex items-start gap-3 py-2.5 border-b border-gray-50 last:border-0">
      {op.significant ? (
        <CheckCircle2 className="h-4 w-4 text-green-500 flex-shrink-0 mt-0.5" />
      ) : (
        <XCircle className="h-4 w-4 text-gray-300 flex-shrink-0 mt-0.5" />
      )}
      <div className="flex-1 min-w-0">
        <p className="text-sm font-medium text-gray-800">
          {TEST_LABELS[op.test_name] ?? op.test_name}
        </p>
        <p className="text-xs text-gray-500">
          p = {op.p_value ?? "—"}{" "}
          {op.significant != null &&
            `· ${op.significant ? "significant" : "not significant"}`}
        </p>
      </div>
    </div>
  );
}

export default function Stats() {
  const { sessionId, uploadMeta, updateStageStatus } = useSession();
  const navigate = useNavigate();
  const columns = uploadMeta?.column_names ?? [];

  const [question, setQuestion] = useState("");
  const [qColumns, setQColumns] = useState([]);
  const [recLoading, setRecLoading] = useState(false);
  const [rec, setRec] = useState(null);
  const [testName, setTestName] = useState("");
  const [fields, setFields] = useState({});
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [error, setError] = useState(null);
  const [hasRun, setHasRun] = useState(false);

  const refreshHistory = useCallback(async () => {
    if (!sessionId) return;
    try {
      const d = await statsAPI.history(sessionId);
      setHistory(Array.isArray(d?.history) ? d.history : []);
    } catch {}
  }, [sessionId]);

  useEffect(() => {
    refreshHistory();
  }, [refreshHistory]);

  const toggleQColumn = (c) =>
    setQColumns((prev) =>
      prev.includes(c) ? prev.filter((x) => x !== c) : [...prev, c],
    );

  const getRecommendation = async () => {
    if (question.trim().length < 3 || qColumns.length === 0) {
      toast.error(
        "Enter a question (3+ chars) and select at least one column.",
      );
      return;
    }
    setRecLoading(true);
    setError(null);
    try {
      const data = await statsAPI.recommend(sessionId, {
        question,
        columns: qColumns,
      });
      const r = data?.recommendation;
      setRec(r);
      if (r?.recommended_test) selectTest(r.recommended_test, qColumns);
    } catch (err) {
      setError(err.error ?? "Could not get a recommendation.");
    } finally {
      setRecLoading(false);
    }
  };

  const selectTest = (name, prefillColumns = []) => {
    setTestName(name);
    setResult(null);
    setError(null);
    const defs = TEST_FIELDS[name] ?? [];
    const next = {};
    let ci = 0;
    defs.forEach((f) => {
      if (f.default !== undefined) next[f.key] = f.default;
      else if (f.type === "column" && prefillColumns[ci]) {
        next[f.key] = prefillColumns[ci];
        ci += 1;
      } else if (f.type === "columns")
        next[f.key] = prefillColumns.length ? prefillColumns : [];
      else next[f.key] = "";
    });
    setFields(next);
  };

  const fieldsComplete =
    testName &&
    (TEST_FIELDS[testName] ?? []).every((f) => {
      const v = fields[f.key];
      if (f.type === "columns") return Array.isArray(v) && v.length > 0;
      if (f.type === "number") return v !== "" && v !== undefined;
      return Boolean(v);
    });

  const runTest = async () => {
    if (!fieldsComplete) return;
    setRunning(true);
    setError(null);
    setResult(null);
    try {
      const data = await statsAPI.run(sessionId, {
        test_name: testName,
        options: fields,
      });
      setResult(data?.result);
      await refreshHistory();
      if (!hasRun) {
        setHasRun(true);
        updateStageStatus("stats", "completed");
        updateStageStatus("nlp", "in_progress");
      }
    } catch (err) {
      setError(err.error ?? err.detail ?? "The test could not be run.");
    } finally {
      setRunning(false);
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

  return (
    <div className="max-w-5xl mx-auto space-y-5">
      <div className="flex items-center justify-between flex-wrap gap-3">
        <div>
          <h2 className="text-xl font-bold text-gray-900">Statistics</h2>
          <p className="text-sm text-gray-500 mt-0.5">
            Run hypothesis tests on your dataset.
          </p>
        </div>
        <button
          onClick={() => navigate("/nlp")}
          className="btn-primary flex items-center gap-1.5 text-sm"
        >
          Proceed <ArrowRight className="h-4 w-4" />
        </button>
      </div>

      <div className="grid lg:grid-cols-3 gap-5">
        <div className="lg:col-span-2 space-y-4">
          <div className="card space-y-3">
            <h3 className="font-semibold text-gray-800 flex items-center gap-2">
              <FlaskConical className="h-4 w-4 text-blue-500" /> Ask a research
              question
            </h3>
            <textarea
              rows={2}
              className="input resize-none"
              placeholder="e.g. Is there a relationship between age and income?"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
            />
            <div>
              <label className="label">Columns involved</label>
              <div className="flex flex-wrap gap-2 max-h-28 overflow-y-auto">
                {columns.map((c) => (
                  <button
                    key={c}
                    type="button"
                    onClick={() => toggleQColumn(c)}
                    className={`rounded-full border px-3 py-1 text-sm ${qColumns.includes(c) ? "border-blue-500 bg-blue-50 text-blue-700" : "border-gray-200 text-gray-600 hover:border-blue-300"}`}
                  >
                    {c}
                  </button>
                ))}
              </div>
            </div>
            <button
              onClick={getRecommendation}
              disabled={recLoading}
              className="btn-secondary flex items-center gap-1.5 text-sm"
            >
              <Sparkles className="h-4 w-4" />{" "}
              {recLoading ? "Thinking…" : "Get recommendation"}
            </button>
            {rec && (
              <div className="rounded-lg bg-blue-50 px-3 py-2 text-sm text-blue-800">
                <p>
                  <b>
                    {TEST_LABELS[rec.recommended_test] ?? rec.recommended_test}
                  </b>{" "}
                  — {rec.rationale}
                </p>
              </div>
            )}
          </div>

          <div className="card space-y-4">
            <h3 className="font-semibold text-gray-800">Run a test</h3>
            <div>
              <label className="label">Test</label>
              <select
                className="select"
                value={testName}
                onChange={(e) => selectTest(e.target.value)}
              >
                <option value="">Select a test…</option>
                {ALL_TESTS.map((t) => (
                  <option key={t} value={t}>
                    {TEST_LABELS[t]}
                    {t === rec?.recommended_test ? " ✓ recommended" : ""}
                  </option>
                ))}
              </select>
            </div>

            {testName &&
              (TEST_FIELDS[testName] ?? []).map((f) => (
                <div key={f.key}>
                  <label className="label">
                    {f.label ?? f.key.replace(/_/g, " ")}
                  </label>
                  {f.type === "column" && (
                    <select
                      className="select"
                      value={fields[f.key] ?? ""}
                      onChange={(e) =>
                        setFields((p) => ({ ...p, [f.key]: e.target.value }))
                      }
                    >
                      <option value="">Select column…</option>
                      {columns.map((c) => (
                        <option key={c} value={c}>
                          {c}
                        </option>
                      ))}
                    </select>
                  )}
                  {f.type === "columns" && (
                    <div className="flex flex-wrap gap-1.5">
                      {columns.map((c) => {
                        const sel = (fields[f.key] ?? []).includes(c);
                        return (
                          <button
                            key={c}
                            type="button"
                            onClick={() =>
                              setFields((p) => ({
                                ...p,
                                [f.key]: sel
                                  ? p[f.key].filter((x) => x !== c)
                                  : [...(p[f.key] ?? []), c],
                              }))
                            }
                            className={`rounded-full border px-2.5 py-1 text-xs ${sel ? "border-blue-500 bg-blue-50 text-blue-700" : "border-gray-200 text-gray-600"}`}
                          >
                            {c}
                          </button>
                        );
                      })}
                    </div>
                  )}
                  {f.type === "number" && (
                    <input
                      type="number"
                      className="input"
                      value={fields[f.key] ?? f.default ?? 0}
                      onChange={(e) =>
                        setFields((p) => ({
                          ...p,
                          [f.key]: Number(e.target.value),
                        }))
                      }
                    />
                  )}
                </div>
              ))}

            {testName && (
              <button
                onClick={runTest}
                disabled={!fieldsComplete || running}
                className="btn-primary flex items-center gap-1.5 text-sm"
              >
                <Play className="h-4 w-4" /> {running ? "Running…" : "Run test"}
              </button>
            )}
          </div>

          {error && <ErrorMessage message={error} />}
          {running && <LoadingSpinner size="sm" label="Running test…" />}
          <ResultCard result={result} />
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
                No tests run yet.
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
