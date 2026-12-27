import { useCallback, useEffect, useState } from "react";
import { ChevronDown, ChevronUp, Lightbulb, RefreshCw } from "lucide-react";
import { edaAPI } from "../../api/api";
import { Chip } from "./shared";

// The API returns plain sentences, so the tag is inferred from the wording.
const TAGS = [
  ["OUTLIER", /outlier|extreme/i, "orange"],
  ["CORRELATION", /correlat|relationship between/i, "blue"],
  ["TREND", /trend|over time|seasonal|growth|period/i, "green"],
  ["MISSING", /missing|null|empty/i, "red"],
  ["DISTRIBUTION", /skew|distribution|normal|kurtosis|spread/i, "purple"],
  ["IMBALANCE", /imbalanc|dominat|rare|categor|class/i, "orange"],
];
export function tagInsight(text) {
  const hit = TAGS.find(([, re]) => re.test(text));
  return hit ? { tag: hit[0], tone: hit[2] } : { tag: "INSIGHT", tone: "gray" };
}
const asText = (i) =>
  typeof i === "string" ? i : (i?.text ?? i?.insight ?? i?.message ?? "");

export default function InsightsPanel({ sessionId }) {
  const [open, setOpen] = useState(true);
  const [state, setState] = useState({
    insights: [],
    source: null,
    loading: false,
    error: null,
  });

  const load = useCallback(async () => {
    if (!sessionId) return;
    setState((s) => ({ ...s, loading: true, error: null }));
    try {
      const res = await edaAPI.insights(sessionId);
      setState({
        insights: (res?.insights ?? []).map(asText).filter(Boolean),
        source: res?.source ?? null,
        loading: false,
        error: null,
      });
    } catch (err) {
      setState((s) => ({
        ...s,
        loading: false,
        error: err?.error ?? "Could not load insights.",
      }));
    }
  }, [sessionId]);

  useEffect(() => {
    load();
  }, [load]);

  return (
    <div className="card p-0">
      <div className="flex items-center gap-2 px-4 py-3">
        <button
          type="button"
          onClick={() => setOpen((o) => !o)}
          aria-expanded={open}
          className="flex flex-1 items-center gap-2 text-left"
        >
          <Lightbulb className="h-4 w-4 text-yellow-500" />
          <span className="text-sm font-semibold text-gray-800">Insights</span>
          {state.insights.length > 0 && (
            <span className="text-xs text-gray-400">
              {state.insights.length}
            </span>
          )}
          {state.source && (
            <Chip tone={state.source === "gemini" ? "purple" : "gray"}>
              {state.source === "gemini" ? "AI-generated" : "Rule-based"}
            </Chip>
          )}
          {open ? (
            <ChevronUp className="ml-auto h-4 w-4 text-gray-400" />
          ) : (
            <ChevronDown className="ml-auto h-4 w-4 text-gray-400" />
          )}
        </button>
        <button
          type="button"
          onClick={load}
          disabled={state.loading}
          aria-label="Refresh insights"
          className="rounded p-1.5 text-gray-400 hover:bg-gray-100 hover:text-gray-600 disabled:opacity-50"
        >
          <RefreshCw
            className={`h-4 w-4 ${state.loading ? "animate-spin" : ""}`}
          />
        </button>
      </div>
      {open && (
        <div className="border-t border-gray-100 px-4 py-3">
          {state.error && (
            <p className="text-sm text-red-600" role="alert">
              {state.error}
            </p>
          )}
          {!state.error && !state.loading && !state.insights.length && (
            <p className="text-sm text-gray-400">No insights available yet.</p>
          )}
          {state.loading && !state.insights.length && (
            <p className="text-sm text-gray-400">Generating insights…</p>
          )}
          <ul className="space-y-2">
            {state.insights.map((text, i) => {
              const { tag, tone } = tagInsight(text);
              return (
                <li
                  key={i}
                  className="flex items-start gap-2 text-sm text-gray-700"
                >
                  <span className="mt-0.5 flex-shrink-0">
                    <Chip tone={tone}>{tag}</Chip>
                  </span>
                  <span>{text}</span>
                </li>
              );
            })}
          </ul>
        </div>
      )}
    </div>
  );
}
