import { useMemo } from "react";

/** Blue (negative) -> white (zero) -> red (positive). */
function colorFor(r) {
  const t = Math.max(-1, Math.min(1, r));
  const mix = (a, b, k) => Math.round(a + (b - a) * k);
  if (t >= 0)
    return `rgb(${mix(255, 239, t)}, ${mix(255, 68, t)}, ${mix(255, 68, t)})`;
  return `rgb(${mix(255, 59, -t)}, ${mix(255, 130, -t)}, ${mix(255, 246, -t)})`;
}

/** data = heatmap_data from the API: [{ row, col, value }] */
export default function CorrelationHeatmap({ data = [] }) {
  const { labels, lookup } = useMemo(() => {
    const labelList = [];
    const map = {};
    data.forEach(({ row, col, value }) => {
      if (!labelList.includes(row)) labelList.push(row);
      map[`${row}||${col}`] = value;
    });
    return { labels: labelList, lookup: map };
  }, [data]);

  if (!labels.length)
    return (
      <p className="py-8 text-center text-sm text-gray-400">
        No correlation data.
      </p>
    );

  const n = labels.length;
  const cell = Math.max(34, Math.min(64, Math.floor(560 / n)));
  const gutter = 110;
  const top = 96;
  const width = gutter + n * cell + 12;
  const height = top + n * cell + 44;

  return (
    <div className="overflow-x-auto">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        width="100%"
        style={{ minWidth: Math.min(width, 420), maxWidth: width }}
        role="img"
        aria-label="Correlation heatmap"
      >
        {labels.map((l, j) => (
          <text
            key={`c${l}`}
            x={gutter + j * cell + cell / 2}
            y={top - 8}
            fontSize="11"
            fill="#4b5563"
            textAnchor="start"
            transform={`rotate(-40 ${gutter + j * cell + cell / 2} ${top - 8})`}
          >
            {String(l).slice(0, 14)}
          </text>
        ))}
        {labels.map((rl, i) => (
          <g key={`r${rl}`}>
            <text
              x={gutter - 8}
              y={top + i * cell + cell / 2 + 4}
              fontSize="11"
              fill="#4b5563"
              textAnchor="end"
            >
              {String(rl).slice(0, 16)}
            </text>
            {labels.map((cl, j) => {
              const v = lookup[`${rl}||${cl}`];
              const has = typeof v === "number";
              return (
                <g key={`${rl}-${cl}`}>
                  <rect
                    x={gutter + j * cell}
                    y={top + i * cell}
                    width={cell - 2}
                    height={cell - 2}
                    rx={3}
                    fill={has ? colorFor(v) : "#f3f4f6"}
                  >
                    <title>{`${rl} × ${cl}: ${has ? v.toFixed(3) : "n/a"}`}</title>
                  </rect>
                  {has && (
                    <text
                      x={gutter + j * cell + (cell - 2) / 2}
                      y={top + i * cell + (cell - 2) / 2 + 4}
                      fontSize={cell < 44 ? 9 : 11}
                      textAnchor="middle"
                      fill={Math.abs(v) > 0.6 ? "#ffffff" : "#374151"}
                    >
                      {v.toFixed(2)}
                    </text>
                  )}
                </g>
              );
            })}
          </g>
        ))}
        <defs>
          <linearGradient id="corr-legend" x1="0" x2="1" y1="0" y2="0">
            <stop offset="0%" stopColor={colorFor(-1)} />
            <stop offset="50%" stopColor={colorFor(0)} />
            <stop offset="100%" stopColor={colorFor(1)} />
          </linearGradient>
        </defs>
        <rect
          x={gutter}
          y={top + n * cell + 12}
          width={Math.min(n * cell, 220)}
          height={10}
          rx={3}
          fill="url(#corr-legend)"
          stroke="#e5e7eb"
        />
        <text x={gutter} y={top + n * cell + 36} fontSize="10" fill="#6b7280">
          -1
        </text>
        <text
          x={gutter + Math.min(n * cell, 220)}
          y={top + n * cell + 36}
          fontSize="10"
          fill="#6b7280"
          textAnchor="end"
        >
          +1
        </text>
      </svg>
    </div>
  );
}
