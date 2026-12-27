import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  ComposedChart,
  Line,
  LineChart,
  ReferenceLine,
  Cell,
  AreaChart,
  Area,
} from "recharts";
import { fmtNum } from "../../utils/format";

export const PALETTE = [
  "#3b82f6",
  "#8b5cf6",
  "#10b981",
  "#f59e0b",
  "#ef4444",
  "#06b6d4",
  "#ec4899",
  "#84cc16",
];
const Empty = ({ text = "No data." }) => (
  <p className="py-8 text-center text-sm text-gray-400">{text}</p>
);
const short = (v, n = 14) =>
  String(v).length > n ? `${String(v).slice(0, n - 1)}…` : String(v);

/** Horizontal bars, one per row. Used for category frequencies and group means. */
export function HorizontalBarChart({
  data = [],
  nameKey = "name",
  valueKey = "value",
  color = "#3b82f6",
  unit = "",
  formatter = fmtNum,
}) {
  if (!data.length) return <Empty />;
  const height = Math.max(180, data.length * 30 + 48);
  return (
    <ResponsiveContainer
      width="100%"
      height={height}
      initialDimension={{ width: 520, height }}
    >
      <BarChart
        layout="vertical"
        data={data}
        margin={{ top: 4, right: 24, left: 4, bottom: 4 }}
      >
        <CartesianGrid horizontal={false} strokeDasharray="3 3" />
        <XAxis
          type="number"
          tick={{ fontSize: 11 }}
          tickFormatter={formatter}
        />
        <YAxis
          type="category"
          dataKey={nameKey}
          width={100}
          tick={{ fontSize: 11 }}
          interval={0}
          tickFormatter={(v) => short(v)}
        />
        <Tooltip
          formatter={(v) => [`${formatter(v)}${unit}`, valueKey]}
          cursor={{ fill: "rgba(59,130,246,0.08)" }}
        />
        <Bar
          dataKey={valueKey}
          fill={color}
          radius={[0, 3, 3, 0]}
          isAnimationActive={false}
        />
      </BarChart>
    </ResponsiveContainer>
  );
}

/** Pareto: counts as bars, cumulative % as a line on the right axis, 80% reference. */
export function ParetoChart({ data = [], height = 300 }) {
  if (!data.length) return <Empty />;
  return (
    <ResponsiveContainer
      width="100%"
      height={height}
      initialDimension={{ width: 520, height }}
    >
      <ComposedChart
        data={data}
        margin={{ top: 10, right: 8, left: 0, bottom: 24 }}
      >
        <CartesianGrid strokeDasharray="3 3" vertical={false} />
        <XAxis
          dataKey="category"
          tick={{ fontSize: 11 }}
          interval={0}
          angle={-30}
          textAnchor="end"
          tickFormatter={(v) => short(v, 12)}
          height={56}
        />
        <YAxis
          yAxisId="l"
          tick={{ fontSize: 11 }}
          width={44}
          allowDecimals={false}
        />
        <YAxis
          yAxisId="r"
          orientation="right"
          domain={[0, 100]}
          tick={{ fontSize: 11 }}
          width={40}
          unit="%"
        />
        <Tooltip />
        <ReferenceLine
          yAxisId="r"
          y={80}
          stroke="#9ca3af"
          strokeDasharray="4 4"
        />
        <Bar
          yAxisId="l"
          dataKey="count"
          fill="#3b82f6"
          radius={[3, 3, 0, 0]}
          isAnimationActive={false}
        />
        <Line
          yAxisId="r"
          type="monotone"
          dataKey="cumulative_pct"
          stroke="#ef4444"
          strokeWidth={2}
          dot={{ r: 3 }}
          isAnimationActive={false}
        />
      </ComposedChart>
    </ResponsiveContainer>
  );
}

/** grouped_bar_data = [{ category_a, counts: { b1: n, b2: n } }] */
export function GroupedBarChart({ data = [], stacked = false, height = 300 }) {
  if (!data.length) return <Empty />;
  const series = [];
  const rows = data.map((d) => {
    Object.keys(d.counts ?? {}).forEach((k) => {
      if (!series.includes(k)) series.push(k);
    });
    return { name: d.category_a, ...(d.counts ?? {}) };
  });
  return (
    <ResponsiveContainer
      width="100%"
      height={height}
      initialDimension={{ width: 520, height }}
    >
      <BarChart data={rows} margin={{ top: 10, right: 12, left: 0, bottom: 4 }}>
        <CartesianGrid strokeDasharray="3 3" vertical={false} />
        <XAxis
          dataKey="name"
          tick={{ fontSize: 11 }}
          interval={0}
          tickFormatter={(v) => short(v, 12)}
        />
        <YAxis tick={{ fontSize: 11 }} width={42} allowDecimals={false} />
        <Tooltip cursor={{ fill: "rgba(0,0,0,0.04)" }} />
        <Legend wrapperStyle={{ fontSize: 12 }} />
        {series.map((s, i) => (
          <Bar
            key={s}
            dataKey={s}
            stackId={stacked ? "a" : undefined}
            fill={PALETTE[i % PALETTE.length]}
            isAnimationActive={false}
          />
        ))}
      </BarChart>
    </ResponsiveContainer>
  );
}

/** trend_data merged with rolling_mean (the rolling series is computed on the mean). */
export function TrendLineChart({
  trend = [],
  rolling = [],
  metric = "mean",
  showRolling = false,
  height = 300,
}) {
  if (!trend.length) return <Empty />;
  const rollMap = Object.fromEntries(
    rolling.map((r) => [r.date, r.rolling_mean]),
  );
  const data = trend.map((t) => ({
    date: t.date,
    value: t[metric],
    rolling: rollMap[t.date],
  }));
  const drawRolling = showRolling && metric === "mean";
  return (
    <ResponsiveContainer
      width="100%"
      height={height}
      initialDimension={{ width: 520, height }}
    >
      <LineChart
        data={data}
        margin={{ top: 10, right: 16, left: 0, bottom: 4 }}
      >
        <CartesianGrid strokeDasharray="3 3" vertical={false} />
        <XAxis dataKey="date" tick={{ fontSize: 11 }} minTickGap={28} />
        <YAxis
          tick={{ fontSize: 11 }}
          width={56}
          tickFormatter={fmtNum}
          domain={["auto", "auto"]}
        />
        <Tooltip formatter={(v) => fmtNum(v)} />
        {drawRolling && <Legend wrapperStyle={{ fontSize: 12 }} />}
        <Line
          type="monotone"
          dataKey="value"
          name={metric}
          stroke="#3b82f6"
          strokeWidth={2}
          dot={data.length <= 40}
          isAnimationActive={false}
        />
        {drawRolling && (
          <Line
            type="monotone"
            dataKey="rolling"
            name="rolling avg (3)"
            stroke="#f59e0b"
            strokeWidth={2}
            strokeDasharray="5 4"
            dot={false}
            isAnimationActive={false}
          />
        )}
      </LineChart>
    </ResponsiveContainer>
  );
}

/** growth_rates = [{ period, growth_pct }] — green up, red down. */
export function GrowthBarChart({ data = [], height = 220 }) {
  if (!data.length) return <Empty />;
  return (
    <ResponsiveContainer
      width="100%"
      height={height}
      initialDimension={{ width: 520, height }}
    >
      <BarChart data={data} margin={{ top: 8, right: 12, left: 0, bottom: 4 }}>
        <CartesianGrid strokeDasharray="3 3" vertical={false} />
        <XAxis dataKey="period" tick={{ fontSize: 11 }} minTickGap={28} />
        <YAxis tick={{ fontSize: 11 }} width={44} unit="%" />
        <Tooltip formatter={(v) => [`${v}%`, "growth"]} />
        <ReferenceLine y={0} stroke="#9ca3af" />
        <Bar dataKey="growth_pct" isAnimationActive={false}>
          {data.map((d, i) => (
            <Cell key={i} fill={d.growth_pct >= 0 ? "#10b981" : "#ef4444"} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

/** density = { x: number[], y: number[] } — the kernel density estimate from the API. */
export function DensityChart({ density, height = 200 }) {
  const xs = density?.x ?? [];
  const ys = density?.y ?? [];
  if (!xs.length || xs.length !== ys.length)
    return <Empty text="No density estimate (needs more distinct values)." />;
  const data = xs.map((x, i) => ({ x, y: ys[i] }));
  return (
    <ResponsiveContainer
      width="100%"
      height={height}
      initialDimension={{ width: 520, height }}
    >
      <AreaChart data={data} margin={{ top: 8, right: 12, left: 0, bottom: 4 }}>
        <CartesianGrid strokeDasharray="3 3" vertical={false} />
        <XAxis
          dataKey="x"
          type="number"
          domain={["dataMin", "dataMax"]}
          tick={{ fontSize: 11 }}
          tickFormatter={fmtNum}
        />
        <YAxis hide />
        <Tooltip
          formatter={(v) => [Number(v).toExponential(2), "density"]}
          labelFormatter={(v) => fmtNum(v)}
        />
        <Area
          type="monotone"
          dataKey="y"
          stroke="#8b5cf6"
          fill="#8b5cf6"
          fillOpacity={0.2}
          isAnimationActive={false}
        />
      </AreaChart>
    </ResponsiveContainer>
  );
}
