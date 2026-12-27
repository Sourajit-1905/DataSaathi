import {
  ComposedChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from "recharts";
import { fmtNum } from "../../utils/format";

const COLORS = [
  "#3b82f6",
  "#8b5cf6",
  "#10b981",
  "#f59e0b",
  "#ef4444",
  "#06b6d4",
  "#ec4899",
  "#84cc16",
];

/**
 * boxes: [{ name, min, q1, median, q3, max, lower_fence, upper_fence, outlier_count }]
 * Whiskers extend to the most extreme value inside the fences (Tukey), never beyond min/max.
 */
function prepare(boxes) {
  return boxes
    .filter((b) => [b.q1, b.median, b.q3].every(Number.isFinite))
    .map((b, i) => {
      const lowBase = Number.isFinite(b.min) ? b.min : b.lower_fence;
      const highBase = Number.isFinite(b.max) ? b.max : b.upper_fence;
      let lo = Number.isFinite(b.lower_fence)
        ? Math.max(lowBase, b.lower_fence)
        : lowBase;
      let hi = Number.isFinite(b.upper_fence)
        ? Math.min(highBase, b.upper_fence)
        : highBase;
      lo = Math.min(Number.isFinite(lo) ? lo : b.q1, b.q1);
      hi = Math.max(Number.isFinite(hi) ? hi : b.q3, b.q3);
      return {
        ...b,
        lo,
        hi,
        range: [lo, hi],
        color: COLORS[i % COLORS.length],
      };
    });
}

function BoxShape({ x, y, width, height, payload }) {
  if (![x, y, width, height].every(Number.isFinite) || !payload) return null;
  const { q1, median, q3, lo, hi, color } = payload;
  const span = hi - lo;
  const py = (v) => (span > 0 ? y + (height * (hi - v)) / span : y);
  const cx = x + width / 2;
  const bw = Math.min(width * 0.6, 64);
  const bx = cx - bw / 2;
  const cap = bw * 0.4;
  return (
    <g>
      <line
        x1={cx}
        x2={cx}
        y1={py(hi)}
        y2={py(q3)}
        stroke={color}
        strokeWidth={1.5}
      />
      <line
        x1={cx}
        x2={cx}
        y1={py(q1)}
        y2={py(lo)}
        stroke={color}
        strokeWidth={1.5}
      />
      <line
        x1={cx - cap}
        x2={cx + cap}
        y1={py(hi)}
        y2={py(hi)}
        stroke={color}
        strokeWidth={1.5}
      />
      <line
        x1={cx - cap}
        x2={cx + cap}
        y1={py(lo)}
        y2={py(lo)}
        stroke={color}
        strokeWidth={1.5}
      />
      <rect
        x={bx}
        y={py(q3)}
        width={bw}
        height={Math.max(py(q1) - py(q3), 1)}
        fill={color}
        fillOpacity={0.22}
        stroke={color}
        strokeWidth={1.5}
        rx={2}
      />
      <line
        x1={bx}
        x2={bx + bw}
        y1={py(median)}
        y2={py(median)}
        stroke={color}
        strokeWidth={2.5}
      />
    </g>
  );
}

function BoxTooltip({ active, payload }) {
  if (!active || !payload?.length) return null;
  const b = payload[0].payload;
  return (
    <div className="rounded-lg border border-gray-200 bg-white px-3 py-2 text-xs shadow space-y-0.5">
      <p className="font-medium text-gray-700">{b.name}</p>
      <p className="text-gray-500">Upper whisker: {fmtNum(b.hi)}</p>
      <p className="text-gray-500">Q3: {fmtNum(b.q3)}</p>
      <p className="font-medium text-gray-700">Median: {fmtNum(b.median)}</p>
      <p className="text-gray-500">Q1: {fmtNum(b.q1)}</p>
      <p className="text-gray-500">Lower whisker: {fmtNum(b.lo)}</p>
      {b.outlier_count != null && (
        <p className="text-orange-600">{b.outlier_count} outlier(s)</p>
      )}
    </div>
  );
}

export default function BoxPlotChart({ boxes = [], height = 280 }) {
  const data = prepare(boxes);
  if (!data.length)
    return (
      <p className="py-8 text-center text-sm text-gray-400">
        No box plot data.
      </p>
    );
  return (
    <ResponsiveContainer
      width="100%"
      height={height}
      initialDimension={{ width: 520, height }}
    >
      <ComposedChart
        data={data}
        margin={{ top: 12, right: 16, left: 0, bottom: 4 }}
      >
        <CartesianGrid strokeDasharray="3 3" vertical={false} />
        <XAxis dataKey="name" tick={{ fontSize: 11 }} interval={0} />
        <YAxis
          tick={{ fontSize: 11 }}
          width={52}
          domain={["auto", "auto"]}
          tickFormatter={fmtNum}
        />
        <Tooltip
          content={<BoxTooltip />}
          cursor={{ fill: "rgba(0,0,0,0.03)" }}
        />
        <Bar dataKey="range" shape={<BoxShape />} isAnimationActive={false} />
      </ComposedChart>
    </ResponsiveContainer>
  );
}
