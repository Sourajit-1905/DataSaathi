import { useEffect, useId, useState } from "react";
import { Search } from "lucide-react";
import HistogramChart from "../charts/HistogramChart";
import BoxPlotChart from "../charts/BoxPlotChart";
import {
  HorizontalBarChart,
  ParetoChart,
  DensityChart,
} from "../charts/EdaCharts";
import { fmtNum } from "../../utils/format";
import {
  StatCard,
  StatGrid,
  ColumnSelect,
  ChartCard,
  EmptyHint,
  AnalysisStatus,
  SubTabs,
  Chip,
  useAnalysis,
  Field,
} from "./shared";

const asText = (v) => (Array.isArray(v) ? v.map(fmtNum).join(", ") : fmtNum(v));

/* ── results (pure: they only read the API payload) ───────────────────────── */
export function NumericalResult({ data }) {
  const percentiles = Object.entries(data.percentiles ?? {}).sort(
    (a, b) => parseInt(a[0].slice(1), 10) - parseInt(b[0].slice(1), 10),
  );
  const skewTone = Math.abs(data.skewness ?? 0) > 1 ? "warn" : "default";
  return (
    <div className="space-y-4">
      <h3 className="text-base font-semibold text-gray-800">{data.column}</h3>
      <div className="flex flex-wrap items-center gap-2">
        {data.distribution_label && (
          <Chip tone="purple">{data.distribution_label}</Chip>
        )}
        {data.missing > 0 && (
          <Chip tone="orange">{data.missing.toLocaleString()} missing</Chip>
        )}
      </div>
      <StatGrid cols={5}>
        <StatCard label="Count" value={fmtNum(data.count)} />
        <StatCard label="Mean" value={fmtNum(data.mean)} />
        <StatCard label="Median" value={fmtNum(data.median)} />
        <StatCard label="Mode" value={asText(data.mode)} />
        <StatCard label="Std dev" value={fmtNum(data.std)} />
        <StatCard label="Min" value={fmtNum(data.min)} />
        <StatCard label="Max" value={fmtNum(data.max)} />
        <StatCard label="IQR" value={fmtNum(data.iqr)} />
        <StatCard
          label="Skewness"
          value={fmtNum(data.skewness)}
          tone={skewTone}
          sub={skewTone === "warn" ? "Strongly skewed" : undefined}
        />
        <StatCard label="Kurtosis" value={fmtNum(data.kurtosis)} />
      </StatGrid>
      {percentiles.length > 0 && (
        <div className="flex flex-wrap gap-2 text-xs">
          {percentiles.map(([k, v]) => (
            <span
              key={k}
              className="rounded bg-gray-100 px-2 py-1 text-gray-600"
            >
              <b>{k.toUpperCase()}</b> {fmtNum(v)}
            </span>
          ))}
        </div>
      )}
      <div className="grid gap-4 lg:grid-cols-2">
        <ChartCard
          title="Histogram"
          subtitle={`${data.histogram?.counts?.length ?? 0} bins`}
        >
          <HistogramChart histogram={data.histogram} />
        </ChartCard>
        <ChartCard
          title="Box plot"
          subtitle={
            data.box_plot?.outlier_count != null
              ? `${data.box_plot.outlier_count} point(s) beyond the fences`
              : undefined
          }
        >
          <BoxPlotChart
            boxes={[{ name: data.column, ...(data.box_plot ?? {}) }]}
          />
        </ChartCard>
      </div>
      <ChartCard title="Density (KDE)">
        <DensityChart density={data.density} />
      </ChartCard>
    </div>
  );
}

export function OutlierResult({ data }) {
  const iqr = data.iqr_method ?? {};
  const z = data.zscore_method ?? {};
  const impact = data.outlier_contribution ?? {};
  const method = (title, m, rows) => (
    <div className="rounded-lg border border-gray-100 p-3">
      <p className="mb-2 text-sm font-semibold text-gray-800">{title}</p>
      <StatGrid cols={3}>{rows}</StatGrid>
      {m.outlier_sample?.length > 0 && (
        <p className="mt-2 text-xs text-gray-500">
          Examples: {m.outlier_sample.slice(0, 6).map(fmtNum).join(", ")}
        </p>
      )}
    </div>
  );
  return (
    <div className="space-y-3">
      <div className="grid gap-3 md:grid-cols-2">
        {method(
          "IQR method",
          iqr,
          <>
            <StatCard label="Lower bound" value={fmtNum(iqr.lower_bound)} />
            <StatCard label="Upper bound" value={fmtNum(iqr.upper_bound)} />
            <StatCard
              label="Outliers"
              value={`${fmtNum(iqr.outlier_count)} (${iqr.outlier_pct ?? 0}%)`}
              tone={iqr.outlier_count > 0 ? "warn" : "good"}
            />
          </>,
        )}
        {method(
          "Z-score method",
          z,
          <>
            <StatCard label="Threshold" value={`±${z.threshold ?? 3}σ`} />
            <StatCard
              label="Outliers"
              value={`${fmtNum(z.outlier_count)} (${z.outlier_pct ?? 0}%)`}
              tone={z.outlier_count > 0 ? "warn" : "good"}
            />
          </>,
        )}
      </div>
      <div className="grid gap-3 md:grid-cols-2">
        <div className="rounded-lg border border-gray-100 p-3 text-sm">
          <p className="mb-1 font-semibold text-gray-800">Extreme values</p>
          <p className="text-gray-600">
            <span className="text-gray-400">Highest:</span>{" "}
            {(data.extreme_values?.top_5 ?? []).map(fmtNum).join(", ") || "—"}
          </p>
          <p className="text-gray-600">
            <span className="text-gray-400">Lowest:</span>{" "}
            {(data.extreme_values?.bottom_5 ?? []).map(fmtNum).join(", ") ||
              "—"}
          </p>
        </div>
        <div className="rounded-lg border border-gray-100 p-3 text-sm text-gray-600">
          <p className="mb-1 font-semibold text-gray-800">Effect on the mean</p>
          <p>
            {fmtNum(impact.mean_with_outliers)} with outliers →{" "}
            {fmtNum(impact.mean_without_outliers)} without
            {impact.mean_impact != null && (
              <> (shift of {fmtNum(impact.mean_impact)})</>
            )}
            .
          </p>
          {impact.sum_contribution_pct != null && (
            <p className="text-xs text-gray-400">
              Outliers make up {impact.sum_contribution_pct}% of the column
              total.
            </p>
          )}
        </div>
      </div>
    </div>
  );
}

export function CategoricalResult({ data }) {
  const table = data.frequency_table ?? [];
  const top = table.slice(0, 15);
  return (
    <div className="space-y-4">
      <h3 className="text-base font-semibold text-gray-800">{data.column}</h3>
      <StatGrid cols={4}>
        <StatCard label="Count" value={fmtNum(data.count)} />
        <StatCard
          label="Missing"
          value={fmtNum(data.missing)}
          tone={data.missing > 0 ? "warn" : "default"}
        />
        <StatCard label="Unique values" value={fmtNum(data.unique_count)} />
        <StatCard
          label="Categories for 80%"
          value={fmtNum(data.cats_for_80pct)}
          sub={data.unique_count ? `of ${data.unique_count}` : undefined}
        />
      </StatGrid>
      {data.rare_categories?.length > 0 && (
        <div className="flex flex-wrap items-center gap-1.5 text-sm text-gray-600">
          <span>Rare (&lt;{data.rare_threshold_pct}%):</span>
          {data.rare_categories.slice(0, 12).map((c) => (
            <Chip key={String(c.category ?? c)} tone="orange">
              {String(c.category ?? c)}
            </Chip>
          ))}
        </div>
      )}
      <div className="grid gap-4 lg:grid-cols-2">
        <ChartCard
          title="Frequency"
          subtitle={table.length > 15 ? "Top 15 categories" : undefined}
        >
          <HorizontalBarChart data={top} nameKey="category" valueKey="count" />
        </ChartCard>
        <ChartCard title="Pareto" subtitle="Bars: count · line: cumulative %">
          <ParetoChart data={(data.pareto ?? []).slice(0, 15)} />
        </ChartCard>
      </div>
      <ChartCard title="Frequency table">
        <div className="max-h-72 overflow-auto">
          <table className="table-base">
            <thead>
              <tr>
                <th>Category</th>
                <th className="text-right">Count</th>
                <th>Share</th>
              </tr>
            </thead>
            <tbody>
              {table.map((r) => (
                <tr key={String(r.category)}>
                  <td className="font-medium text-gray-800">
                    {String(r.category)}
                  </td>
                  <td className="text-right tabular-nums">
                    {r.count.toLocaleString()}
                  </td>
                  <td>
                    <div className="flex items-center gap-2">
                      <div className="h-1.5 w-28 overflow-hidden rounded bg-gray-100">
                        <div
                          className="h-full rounded bg-blue-400"
                          style={{ width: `${Math.min(100, r.pct)}%` }}
                        />
                      </div>
                      <span className="text-xs text-gray-500">{r.pct}%</span>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </ChartCard>
    </div>
  );
}

/* ── panels (selection + fetching) ────────────────────────────────────────── */
function NumericalPanel({ sessionId, columns, filters, onAnalyzed }) {
  const [column, setColumn] = useState("");
  const [bins, setBins] = useState(20);
  const binsId = useId();
  const main = useAnalysis(sessionId, filters, onAnalyzed);
  const outliers = useAnalysis(sessionId, filters, onAnalyzed);
  const { run: runMain, reset: resetMain } = main;
  const { run: runOutliers, reset: resetOutliers } = outliers;

  useEffect(() => {
    resetOutliers();
    if (!column) {
      resetMain();
      return undefined;
    }
    const timer = setTimeout(
      () =>
        runMain({
          analysis_type: "univariate_numerical",
          column,
          options: { bins },
        }),
      250,
    );
    return () => clearTimeout(timer);
  }, [column, bins, runMain, resetMain, resetOutliers]);

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end gap-4">
        <ColumnSelect
          label="Numerical column"
          value={column}
          onChange={setColumn}
          options={columns.numeric}
        />
        <Field
          label={`Histogram bins: ${bins}`}
          hint="10 – 50"
          htmlFor={binsId}
        >
          <input
            id={binsId}
            type="range"
            min={10}
            max={50}
            step={1}
            value={bins}
            disabled={!column}
            onChange={(e) => setBins(Number(e.target.value))}
            className="w-full accent-blue-600"
          />
        </Field>
      </div>
      <AnalysisStatus loading={main.loading} error={main.error} />
      {!column && (
        <EmptyHint>
          Choose a numerical column to see its distribution.
        </EmptyHint>
      )}
      {main.result && column && (
        <>
          <NumericalResult data={main.result} />
          <div className="card">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h4 className="text-sm font-semibold text-gray-800">
                  Outlier investigation
                </h4>
                <p className="text-xs text-gray-400">
                  Compare the IQR and Z-score methods and see how much the
                  outliers move the mean.
                </p>
              </div>
              <button
                type="button"
                className="btn-secondary flex items-center gap-1.5 text-sm"
                disabled={outliers.loading}
                onClick={() =>
                  runOutliers({ analysis_type: "outlier", column })
                }
              >
                <Search className="h-4 w-4" />{" "}
                {outliers.result ? "Refresh" : "Investigate outliers"}
              </button>
            </div>
            <div className="mt-3 space-y-3">
              <AnalysisStatus
                loading={outliers.loading}
                error={outliers.error}
              />
              {outliers.result && <OutlierResult data={outliers.result} />}
            </div>
          </div>
        </>
      )}
    </div>
  );
}

function CategoricalPanel({ sessionId, columns, filters, onAnalyzed }) {
  const [column, setColumn] = useState("");
  const { result, loading, error, run, reset } = useAnalysis(
    sessionId,
    filters,
    onAnalyzed,
  );
  useEffect(() => {
    if (!column) {
      reset();
      return;
    }
    run({ analysis_type: "univariate_categorical", column });
  }, [column, run, reset]);
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end gap-4">
        <ColumnSelect
          label="Categorical column"
          value={column}
          onChange={setColumn}
          options={columns.categorical}
        />
      </div>
      <AnalysisStatus loading={loading} error={error} />
      {!column && (
        <EmptyHint>
          Choose a categorical column to see its frequencies.
        </EmptyHint>
      )}
      {result && column && <CategoricalResult data={result} />}
    </div>
  );
}

export default function UnivariateTab(props) {
  const [sub, setSub] = useState("numerical");
  return (
    <div className="space-y-4">
      <SubTabs
        value={sub}
        onChange={setSub}
        tabs={[
          { key: "numerical", label: "Numerical" },
          { key: "categorical", label: "Categorical" },
        ]}
      />
      <div className={sub === "numerical" ? "" : "hidden"}>
        <NumericalPanel {...props} />
      </div>
      <div className={sub === "categorical" ? "" : "hidden"}>
        <CategoricalPanel {...props} />
      </div>
    </div>
  );
}
