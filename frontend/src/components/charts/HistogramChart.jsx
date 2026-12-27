import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from "recharts";
import { fmtNum } from "../../utils/format";

function HistTooltip({ active, payload }) {
  if (!active || !payload?.length) return null;
  const d = payload[0].payload;
  return (
    <div className="rounded-lg border border-gray-200 bg-white px-3 py-2 text-xs shadow">
      <p className="font-medium text-gray-700">
        {fmtNum(d.from)} – {fmtNum(d.to)}
      </p>
      <p className="text-gray-500">{d.count.toLocaleString()} values</p>
    </div>
  );
}

/** histogram = { counts, bin_edges, bin_centers } straight from the EDA API. */
export default function HistogramChart({
  histogram,
  height = 260,
  color = "#3b82f6",
}) {
  const counts = histogram?.counts ?? [];
  const edges = histogram?.bin_edges ?? [];
  if (!counts.length || edges.length !== counts.length + 1) {
    return (
      <p className="py-8 text-center text-sm text-gray-400">
        No histogram data.
      </p>
    );
  }
  const data = counts.map((count, i) => ({
    count,
    from: edges[i],
    to: edges[i + 1],
    label: fmtNum((edges[i] + edges[i + 1]) / 2),
  }));
  return (
    <ResponsiveContainer
      width="100%"
      height={height}
      initialDimension={{ width: 520, height }}
    >
      <BarChart
        data={data}
        margin={{ top: 8, right: 12, left: 0, bottom: 4 }}
        barCategoryGap={1}
      >
        <CartesianGrid strokeDasharray="3 3" vertical={false} />
        <XAxis
          dataKey="label"
          tick={{ fontSize: 11 }}
          interval="preserveStartEnd"
          minTickGap={18}
        />
        <YAxis tick={{ fontSize: 11 }} width={42} allowDecimals={false} />
        <Tooltip
          content={<HistTooltip />}
          cursor={{ fill: "rgba(59,130,246,0.08)" }}
        />
        <Bar
          dataKey="count"
          fill={color}
          radius={[2, 2, 0, 0]}
          isAnimationActive={false}
        />
      </BarChart>
    </ResponsiveContainer>
  );
}
