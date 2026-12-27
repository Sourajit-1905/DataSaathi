import { useCallback, useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { ArrowRight, History, Info } from "lucide-react";
import { useSession } from "../context/SessionContext";
import useColumns from "../hooks/useColumns";
import FilterBar from "../components/eda/FilterBar";
import UnivariateTab from "../components/eda/UnivariateTab";
import BivariateTab from "../components/eda/BivariateTab";
import TimeSeriesTab from "../components/eda/TimeSeriesTab";
import MultivariateTab from "../components/eda/MultivariateTab";
import QuestionTab from "../components/eda/QuestionTab";
import InsightsPanel from "../components/eda/InsightsPanel";
import HistoryDrawer from "../components/eda/HistoryDrawer";

const TABS = [
  { key: "univariate", label: "Univariate" },
  { key: "bivariate", label: "Bivariate" },
  { key: "time", label: "Time Series" },
  { key: "multivariate", label: "Multivariate" },
  { key: "question", label: "Ask a Question" },
];

export default function EDA() {
  const { sessionId, uploadMeta, updateStageStatus } = useSession();
  const navigate = useNavigate();
  const columns = useColumns(sessionId);
  const [tab, setTab] = useState("univariate");
  const [filters, setFilters] = useState([]);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [historyTick, setHistoryTick] = useState(0);
  const marked = useRef(false);

  const showTime = columns.datetime.length > 0;
  const tabs = TABS.filter((t) => t.key !== "time" || showTime);
  useEffect(() => {
    if (tab === "time" && !showTime) setTab("univariate");
  }, [tab, showTime]);

  // The first completed analysis marks the stage as done.
  const onAnalyzed = useCallback(() => {
    setHistoryTick((n) => n + 1);
    if (!marked.current) {
      marked.current = true;
      updateStageStatus("eda", "completed");
      updateStageStatus("stats", "in_progress");
    }
  }, [updateStageStatus]);

  if (!sessionId) {
    return (
      <div className="mx-auto max-w-xl py-20 text-center">
        <Info className="mx-auto mb-3 h-10 w-10 text-gray-300" />
        <p className="text-gray-500">Upload a dataset first to explore it.</p>
        <button
          onClick={() => navigate("/upload")}
          className="btn-primary mt-4"
        >
          Go to Upload
        </button>
      </div>
    );
  }

  const shared = { sessionId, columns, filters, onAnalyzed };
  const pane = (key, node) => (
    <div
      key={key}
      data-pane={key}
      role="tabpanel"
      className={tab === key ? "" : "hidden"}
    >
      {node}
    </div>
  );

  return (
    <div className="mx-auto max-w-6xl space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-xl font-bold text-gray-900">Explore</h2>
          {uploadMeta && (
            <p className="mt-0.5 text-sm text-gray-500">
              {uploadMeta.filename}
            </p>
          )}
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setHistoryOpen(true)}
            className="btn-secondary flex items-center gap-1.5 text-sm"
          >
            <History className="h-4 w-4" /> History
          </button>
          <button
            type="button"
            onClick={() => navigate("/stats")}
            className="btn-primary flex items-center gap-1.5 text-sm"
          >
            Proceed <ArrowRight className="h-4 w-4" />
          </button>
        </div>
      </div>

      {columns.error && (
        <p
          className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-700"
          role="alert"
        >
          {columns.error}
        </p>
      )}
      <FilterBar
        columns={columns.all}
        numericColumns={columns.numeric}
        applied={filters}
        onApply={setFilters}
      />

      <div className="border-b border-gray-200">
        <div className="-mb-px flex flex-wrap gap-1" role="tablist">
          {tabs.map((t) => (
            <button
              key={t.key}
              role="tab"
              aria-selected={tab === t.key}
              onClick={() => setTab(t.key)}
              className={`border-b-2 px-4 py-2.5 text-sm font-medium transition-colors ${
                tab === t.key
                  ? "border-blue-600 text-blue-700"
                  : "border-transparent text-gray-500 hover:text-gray-800"
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>
      </div>
      {!showTime && !columns.loading && (
        <p className="-mt-3 text-xs text-gray-400">
          Time Series appears once a date column is detected (running Profile
          helps).
        </p>
      )}

      {pane("univariate", <UnivariateTab {...shared} />)}
      {pane("bivariate", <BivariateTab {...shared} />)}
      {showTime && pane("time", <TimeSeriesTab {...shared} />)}
      {pane("multivariate", <MultivariateTab {...shared} />)}
      {pane("question", <QuestionTab {...shared} onOpenTab={setTab} />)}

      <InsightsPanel sessionId={sessionId} />
      <HistoryDrawer
        open={historyOpen}
        onClose={() => setHistoryOpen(false)}
        sessionId={sessionId}
        refreshKey={historyTick}
      />
    </div>
  );
}
