import {
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
  ResponsiveContainer,
  Label,
} from "recharts";
import { fmtNum } from "../../utils/format";

/**
 * points: { x: number[], y: number[] }   (the API's scatter_sample)
 * regression: { x: [x0, x1], y: [y0, y1] }   (the API's regression_line)
 */
export default function ScatterPlotChart({
  points,
  regression,
  showLine = true,
  xLabel,
  yLabel,
  height = 320,
}) {
  const xs = points?.x ?? [];
  const ys = points?.y ?? [];
  if (!xs.length || xs.length !== ys.length) {
    return (
      <p className="py-8 text-center text-sm text-gray-400">No scatter data.</p>
    );
  }
  const data = xs.map((x, i) => ({ x, y: ys[i] }));
  const line =
    showLine && regression?.x?.length === 2 && regression?.y?.length === 2
      ? [
          { x: regression.x[0], y: regression.y[0] },
          { x: regression.x[1], y: regression.y[1] },
        ]
      : null;

  return (
    <ResponsiveContainer
      width="100%"
      height={height}
      initialDimension={{ width: 520, height }}
    >
      <ScatterChart margin={{ top: 10, right: 16, bottom: 30, left: 8 }}>
        <CartesianGrid strokeDasharray="3 3" />
        <XAxis
          type="number"
          dataKey="x"
          name={xLabel}
          tick={{ fontSize: 11 }}
          domain={["auto", "auto"]}
          tickFormatter={fmtNum}
        >
          <Label
            value={xLabel}
            position="insideBottom"
            offset={-16}
            style={{ fontSize: 12, fill: "#6b7280" }}
          />
        </XAxis>
        <YAxis
          type="number"
          dataKey="y"
          name={yLabel}
          tick={{ fontSize: 11 }}
          domain={["auto", "auto"]}
          tickFormatter={fmtNum}
          width={56}
        >
          <Label
            value={yLabel}
            angle={-90}
            position="insideLeft"
            offset={4}
            style={{ fontSize: 12, fill: "#6b7280", textAnchor: "middle" }}
          />
        </YAxis>
        <Tooltip
          cursor={{ strokeDasharray: "3 3" }}
          formatter={(v) => fmtNum(v)}
        />
        <Scatter
          data={data}
          fill="#3b82f6"
          fillOpacity={0.55}
          isAnimationActive={false}
        />
        {line && (
          <ReferenceLine
            segment={line}
            stroke="#ef4444"
            strokeWidth={2}
            ifOverflow="extendDomain"
          />
        )}
      </ScatterChart>
    </ResponsiveContainer>
  );
}
