import { useState } from "react";
import { Grid3x3 } from "lucide-react";
import CorrelationHeatmap from "../charts/CorrelationHeatmap";
import { fmtNum } from "../../utils/format";
import {
  StatCard,
  StatGrid,
  ChartCard,
  EmptyHint,
  AnalysisStatus,
  Chip,
  useAnalysis,
} from "./shared";

const STRENGTH_TONE = {
  strong: "blue",
  "very strong": "blue",
  moderate: "purple",
  weak: "gray",
  negligible: "gray",
};

export function MultivariateResult({ data }) {
  const pairs = [...(data.pairwise_summary ?? [])].sort(
    (a, b) => Math.abs(b.r) - Math.abs(a.r),
  );
  const strong = data.strong_pairs ?? [];
  return (
    <div className="space-y-4">
      {data.warning && (
        <p className="rounded-lg bg-orange-50 px-3 py-2 text-sm text-orange-800">
          {data.warning}
        </p>
      )}
      <StatGrid cols={3}>
        <StatCard label="Columns analysed" value={fmtNum(data.n_columns)} />
        <StatCard label="Column pairs" value={fmtNum(pairs.length)} />
        <StatCard
          label="Strong pairs (|r| > 0.7)"
          value={fmtNum(strong.length)}
          tone={strong.length ? "info" : "default"}
        />
      </StatGrid>
      <ChartCard
        title="Correlation heatmap"
        subtitle="Pearson r · red = positive, blue = negative"
      >
        <CorrelationHeatmap data={data.heatmap_data} />
      </ChartCard>
      <ChartCard title="Pairs by strength" subtitle="Sorted by |r|">
        <div className="max-h-80 overflow-auto">
          <table className="table-base">
            <thead>
              <tr>
                <th>Column A</th>
                <th>Column B</th>
                <th className="text-right">r</th>
                <th>Strength</th>
                <th>Direction</th>
              </tr>
            </thead>
            <tbody>
              {pairs.map((p) => (
                <tr key={`${p.col1}|${p.col2}`}>
                  <td className="font-medium text-gray-800">{p.col1}</td>
                  <td className="font-medium text-gray-800">{p.col2}</td>
                  <td className="text-right tabular-nums">{p.r.toFixed(3)}</td>
                  <td>
                    <Chip tone={STRENGTH_TONE[p.strength] ?? "gray"}>
                      {p.strength}
                    </Chip>
                  </td>
                  <td className="text-gray-500">{p.direction}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </ChartCard>
    </div>
  );
}

export default function MultivariateTab({
  sessionId,
  columns,
  filters,
  onAnalyzed,
}) {
  const [selected, setSelected] = useState([]);
  const { result, loading, error, run } = useAnalysis(
    sessionId,
    filters,
    onAnalyzed,
  );
  const toggle = (c) =>
    setSelected((s) => (s.includes(c) ? s.filter((x) => x !== c) : [...s, c]));
  const compute = () =>
    run({
      analysis_type: "multivariate",
      ...(selected.length ? { columns: selected } : {}),
    });

  if (columns.numeric.length < 2)
    return (
      <EmptyHint>Correlations need at least two numerical columns.</EmptyHint>
    );
  return (
    <div className="space-y-4">
      <div className="card space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h4 className="text-sm font-semibold text-gray-800">
              Columns to include
            </h4>
            <p className="text-xs text-gray-400">
              Leave empty to use every numerical column (up to 20).
            </p>
          </div>
          <div className="flex gap-3 text-sm">
            <button
              type="button"
              className="text-blue-600 hover:underline"
              onClick={() => setSelected(columns.numeric.slice(0, 20))}
            >
              Select all
            </button>
            <button
              type="button"
              className="text-gray-500 hover:underline"
              onClick={() => setSelected([])}
            >
              Clear
            </button>
          </div>
        </div>
        <div
          className="flex flex-wrap gap-2"
          role="group"
          aria-label="Numerical columns"
        >
          {columns.numeric.map((c) => (
            <button
              key={c}
              type="button"
              aria-pressed={selected.includes(c)}
              onClick={() => toggle(c)}
              className={`rounded-full border px-3 py-1 text-sm transition-colors ${
                selected.includes(c)
                  ? "border-blue-500 bg-blue-50 font-medium text-blue-700"
                  : "border-gray-200 text-gray-600 hover:border-blue-300"
              }`}
            >
              {c}
            </button>
          ))}
        </div>
        <button
          type="button"
          onClick={compute}
          disabled={loading || selected.length === 1}
          className="btn-primary flex items-center gap-1.5 text-sm"
        >
          <Grid3x3 className="h-4 w-4" /> Compute correlations
          {selected.length > 1 ? ` (${selected.length})` : ""}
        </button>
        {selected.length === 1 && (
          <p className="text-xs text-orange-600">
            Select at least two columns, or none for all of them.
          </p>
        )}
      </div>
      <AnalysisStatus loading={loading} error={error} />
      {!result && !loading && !error && (
        <EmptyHint>Pick columns and compute to see how they relate.</EmptyHint>
      )}
      {result && <MultivariateResult data={result} />}
    </div>
  );
}
