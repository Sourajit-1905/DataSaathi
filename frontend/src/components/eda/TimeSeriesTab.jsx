import { useEffect, useId, useState } from "react";
import { TrendingUp, TrendingDown, Minus } from "lucide-react";
import { TrendLineChart, GrowthBarChart } from "../charts/EdaCharts";
import { fmtNum } from "../../utils/format";
import {
  StatCard,
  StatGrid,
  ColumnSelect,
  Field,
  ChartCard,
  EmptyHint,
  AnalysisStatus,
  SubTabs,
  Toggle,
  useAnalysis,
} from "./shared";

export const FREQUENCIES = [
  { key: "D", label: "Daily" },
  { key: "W", label: "Weekly" },
  { key: "M", label: "Monthly" },
  { key: "Q", label: "Quarterly" },
  { key: "Y", label: "Yearly" },
];
const DIRECTION = {
  upward: { Icon: TrendingUp, tone: "good", text: "Upward" },
  downward: { Icon: TrendingDown, tone: "bad", text: "Downward" },
  stable: { Icon: Minus, tone: "default", text: "Stable" },
};

export function TimeSeriesResult({ data }) {
  const [metric, setMetric] = useState("mean");
  const [rolling, setRolling] = useState(false);
  const dir = DIRECTION[data.trend_direction];
  const gaps = data.time_gaps?.large_gap_count ?? 0;
  return (
    <div className="space-y-4">
      <StatGrid cols={4}>
        <StatCard
          label="Trend"
          value={
            dir ? (
              <span className="inline-flex items-center gap-1">
                <dir.Icon className="h-4 w-4" />
                {dir.text}
              </span>
            ) : (
              (data.trend_direction ?? "—")
            )
          }
          tone={dir?.tone ?? "default"}
          sub="first half vs second half"
        />
        <StatCard label="Peak period" value={data.peak_period} />
        <StatCard label="Lowest period" value={data.low_period} />
        <StatCard
          label="Records"
          value={fmtNum(data.n_records)}
          sub={
            data.date_range
              ? `${data.date_range.min} → ${data.date_range.max}`
              : undefined
          }
        />
      </StatGrid>
      {gaps > 0 && (
        <p className="rounded-lg bg-orange-50 px-3 py-2 text-sm text-orange-800">
          {gaps} unusually large gap{gaps === 1 ? "" : "s"} in the dates
          (typical spacing is {data.time_gaps.median_gap_days} day
          {data.time_gaps.median_gap_days === 1 ? "" : "s"}). Trends across them
          may be misleading.
        </p>
      )}
      <ChartCard
        title={`${data.value_col} over time`}
        subtitle={`Aggregated by ${FREQUENCIES.find((f) => f.key === data.freq)?.label.toLowerCase() ?? data.freq}`}
        right={
          <div className="flex flex-wrap items-center gap-3">
            <SubTabs
              value={metric}
              onChange={setMetric}
              tabs={[
                { key: "mean", label: "Mean" },
                { key: "sum", label: "Sum" },
                { key: "count", label: "Count" },
              ]}
            />
            <Toggle
              checked={rolling}
              onChange={setRolling}
              label="Rolling average (3 periods)"
              disabled={metric !== "mean"}
            />
          </div>
        }
      >
        <TrendLineChart
          trend={data.trend_data}
          rolling={data.rolling_mean}
          metric={metric}
          showRolling={rolling}
        />
      </ChartCard>
      {data.growth_rates?.length > 0 && (
        <ChartCard
          title="Period-over-period growth"
          subtitle="Change in the aggregated sum"
        >
          <GrowthBarChart data={data.growth_rates} />
        </ChartCard>
      )}
    </div>
  );
}

export default function TimeSeriesTab({
  sessionId,
  columns,
  filters,
  onAnalyzed,
}) {
  const [dateCol, setDateCol] = useState("");
  const [valueCol, setValueCol] = useState("");
  const [freq, setFreq] = useState("M");
  const freqId = useId();
  const { result, loading, error, run, reset } = useAnalysis(
    sessionId,
    filters,
    onAnalyzed,
  );

  const hasDates = columns.datetime.length > 0;
  const dateOptions = hasDates
    ? columns.datetime
    : columns.all.filter((c) => !columns.numeric.includes(c));

  useEffect(() => {
    if (!dateCol || !valueCol) {
      reset();
      return;
    }
    run({
      analysis_type: "time_series",
      date_col: dateCol,
      value_col: valueCol,
      freq,
    });
  }, [dateCol, valueCol, freq, run, reset]);

  if (!columns.numeric.length) {
    return (
      <EmptyHint>
        Time series needs at least one numerical column to track over time.
      </EmptyHint>
    );
  }
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap gap-4">
        <ColumnSelect
          label="Date column"
          value={dateCol}
          onChange={setDateCol}
          options={dateOptions}
          hint={
            hasDates
              ? undefined
              : "No date column was detected, so every non-numeric column is listed."
          }
        />
        <ColumnSelect
          label="Value column"
          value={valueCol}
          onChange={setValueCol}
          options={columns.numeric}
        />
        <Field label="Granularity" htmlFor={freqId}>
          <select
            id={freqId}
            className="select"
            value={freq}
            onChange={(e) => setFreq(e.target.value)}
          >
            {FREQUENCIES.map((f) => (
              <option key={f.key} value={f.key}>
                {f.label}
              </option>
            ))}
          </select>
        </Field>
      </div>
      <AnalysisStatus loading={loading} error={error} />
      {!(dateCol && valueCol) && (
        <EmptyHint>
          Choose a date column and a value column to see the trend.
        </EmptyHint>
      )}
      {result && dateCol && valueCol && <TimeSeriesResult data={result} />}
    </div>
  );
}
