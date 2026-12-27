import { useState } from "react";
import { Send, Sparkles, ArrowRight } from "lucide-react";
import { edaAPI } from "../../api/api";
import { Chip, AnalysisStatus } from "./shared";

const SUGGESTIONS = [
  "Which columns are most correlated?",
  "Are there outliers in my numerical columns?",
  "What does the distribution of my data look like?",
  "Which categories dominate?",
  "Is there a trend over time?",
];

// suggested_analysis from the API -> the tab that shows it
export const ANALYSIS_TAB = {
  univariate_numerical: ["univariate", "Univariate"],
  univariate_categorical: ["univariate", "Univariate"],
  outlier: ["univariate", "Univariate"],
  bivariate_num_num: ["bivariate", "Bivariate"],
  bivariate_num_cat: ["bivariate", "Bivariate"],
  bivariate_cat_cat: ["bivariate", "Bivariate"],
  time_series: ["time", "Time Series"],
  multivariate: ["multivariate", "Multivariate"],
};

export default function QuestionTab({
  sessionId,
  filters,
  onAnalyzed,
  onOpenTab,
}) {
  const [question, setQuestion] = useState("");
  const [items, setItems] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const canAsk = question.trim().length >= 3 && !loading;

  const ask = async (text = question) => {
    const q = text.trim();
    if (q.length < 3 || loading) return;
    setLoading(true);
    setError(null);
    try {
      const res = await edaAPI.question(sessionId, {
        question: q,
        ...(filters?.length ? { filters } : {}),
      });
      setItems((prev) => [
        {
          id: Date.now() + Math.random(),
          question: q,
          answer: res?.answer,
          source: res?.source,
          suggested: res?.suggested_analysis,
        },
        ...prev,
      ]);
      setQuestion("");
      onAnalyzed?.();
    } catch (err) {
      setError(err?.error ?? err?.detail ?? "Could not answer that question.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-4">
      <div className="card space-y-3">
        <label className="label" htmlFor="eda-question">
          Ask a question about your data
        </label>
        <textarea
          id="eda-question"
          rows={2}
          className="input resize-none"
          value={question}
          maxLength={500}
          placeholder="e.g. Which columns are most correlated with price?"
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
              e.preventDefault();
              ask();
            }
          }}
        />
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            className="btn-primary flex items-center gap-1.5 text-sm"
            disabled={!canAsk}
            onClick={() => ask()}
          >
            <Send className="h-4 w-4" /> Ask
          </button>
          <span className="text-xs text-gray-400">
            Ctrl/⌘ + Enter to send
            {filters?.length ? ` · ${filters.length} filter(s) applied` : ""}
          </span>
        </div>
        <div className="flex flex-wrap gap-2">
          {SUGGESTIONS.map((s) => (
            <button
              key={s}
              type="button"
              onClick={() => ask(s)}
              disabled={loading}
              className="rounded-full border border-gray-200 px-3 py-1 text-xs text-gray-600 hover:border-blue-300 hover:text-blue-700 disabled:opacity-50"
            >
              {s}
            </button>
          ))}
        </div>
      </div>
      <AnalysisStatus loading={loading} error={error} />
      <div className="space-y-3">
        {items.map((it) => {
          const target = ANALYSIS_TAB[it.suggested];
          return (
            <div key={it.id} className="card space-y-2">
              <p className="text-sm font-medium text-gray-800">{it.question}</p>
              <p className="whitespace-pre-line text-sm text-gray-600">
                {it.answer}
              </p>
              <div className="flex flex-wrap items-center gap-2">
                <Chip tone={it.source === "gemini" ? "purple" : "gray"}>
                  {it.source === "gemini" ? "AI answer" : "Rule-based answer"}
                </Chip>
                {target && (
                  <button
                    type="button"
                    onClick={() => onOpenTab?.(target[0])}
                    className="inline-flex items-center gap-1 text-xs font-medium text-blue-600 hover:underline"
                  >
                    Open {target[1]} <ArrowRight className="h-3 w-3" />
                  </button>
                )}
              </div>
            </div>
          );
        })}
        {!items.length && !loading && (
          <div className="rounded-xl border border-dashed border-gray-200 px-4 py-10 text-center text-sm text-gray-400">
            <Sparkles className="mx-auto mb-2 h-5 w-5 text-gray-300" />
            Ask in plain English, or tap a suggestion above.
          </div>
        )}
      </div>
    </div>
  );
}
