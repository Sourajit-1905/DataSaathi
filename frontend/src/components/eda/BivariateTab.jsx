import { useEffect, useState } from "react";
import ScatterPlotChart from "../charts/ScatterPlotChart";
import BoxPlotChart from "../charts/BoxPlotChart";
import { HorizontalBarChart, GroupedBarChart } from "../charts/EdaCharts";
import { fmtNum, fmtP } from "../../utils/format";
import {
  StatCard,
  StatGrid,
  ColumnSelect,
  ChartCard,
  EmptyHint,
  AnalysisStatus,
  SubTabs,
  Chip,
  Toggle,
  useAnalysis,
} from "./shared";

const strengthTone = (s) =>
  s === "strong" || s === "very strong" ? "info" : "default";

/* ── numerical × numerical ──────────────────────────────────────────────── */
export function NumNumResult({ data }) {
  const [showLine, setShowLine] = useState(true);
  const { pearson = {}, spearman = {}, relationship = {} } = data;
  const shown = data.scatter_sample?.x?.length ?? 0;
  return (
    <div className="space-y-4">
      <StatGrid cols={4}>
        <StatCard
          label="Pearson r"
          value={fmtNum(pearson.r)}
          sub={`p ${fmtP(pearson.p_value)}${pearson.significant ? " · significant" : ""}`}
          tone={pearson.significant ? "info" : "default"}
        />
        <StatCard
          label="Spearman ρ"
          value={fmtNum(spearman.r)}
          sub={`p ${fmtP(spearman.p_value)}${spearman.significant ? " · significant" : ""}`}
          tone={spearman.significant ? "info" : "default"}
        />
        <StatCard
          label="R²"
          value={fmtNum(relationship.r_squared)}
          sub="share of variance explained"
        />
        <StatCard
          label="Relationship"
          value={`${relationship.strength ?? "—"} · ${relationship.direction ?? "—"}`}
          tone={strengthTone(relationship.strength)}
        />
      </StatGrid>
      {data.trend_summary && (
        <p className="rounded-lg bg-blue-50 px-3 py-2 text-sm text-blue-800">
          {data.trend_summary}
        </p>
      )}
      <ChartCard
        title={`${data.col_y} vs ${data.col_x}`}
        subtitle={
          shown < data.n_pairs
            ? `Showing a sample of ${shown.toLocaleString()} of ${data.n_pairs.toLocaleString()} points`
            : `${shown.toLocaleString()} points`
        }
        right={
          <Toggle
            checked={showLine}
            onChange={setShowLine}
            label="Regression line"
            disabled={!data.regression_line}
          />
        }
      >
        <ScatterPlotChart
          points={data.scatter_sample}
          regression={data.regression_line}
          showLine={showLine}
          xLabel={data.col_x}
          yLabel={data.col_y}
        />
        {data.regression_line && showLine && (
          <p className="mt-2 text-xs text-gray-500">
            {data.col_y} ≈ {fmtNum(data.regression_line.slope)} × {data.col_x} +{" "}
            {fmtNum(data.regression_line.intercept)}
          </p>
        )}
      </ChartCard>
    </div>
  );
}

/* ── numerical × categorical ────────────────────────────────────────────── */
export function NumCatResult({ data }) {
  const [view, setView] = useState("means");
  const stats = data.group_stats ?? {};
  const groups = Object.keys(stats);
  const means = groups
    .map((g) => ({ name: g, mean: stats[g].mean }))
    .sort((a, b) => b.mean - a.mean);
  const boxes = Object.entries(data.box_plot_by_category ?? {}).map(
    ([name, b]) => ({
      name,
      min: stats[name]?.min,
      max: stats[name]?.max,
      ...b,
    }),
  );
  return (
    <div className="space-y-4">
      {data.difference_summary && (
        <p className="rounded-lg bg-blue-50 px-3 py-2 text-sm text-blue-800">
          {data.difference_summary}
        </p>
      )}
      <ChartCard
        title={`${data.num_col} by ${data.cat_col}`}
        subtitle={`${data.group_count} groups`}
        right={
          <SubTabs
            value={view}
            onChange={setView}
            tabs={[
              { key: "means", label: "Group means" },
              { key: "box", label: "Box plots" },
            ]}
          />
        }
      >
        {view === "means" ? (
          <HorizontalBarChart data={means} nameKey="name" valueKey="mean" />
        ) : (
          <BoxPlotChart boxes={boxes} />
        )}
      </ChartCard>
      <ChartCard title="Group statistics">
        <div className="max-h-72 overflow-auto">
          <table className="table-base">
            <thead>
              <tr>
                <th>Group</th>
                <th className="text-right">Count</th>
                <th className="text-right">Mean</th>
                <th className="text-right">Median</th>
                <th className="text-right">Std dev</th>
                <th className="text-right">Min</th>
                <th className="text-right">Max</th>
              </tr>
            </thead>
            <tbody>
              {groups.map((g) => (
                <tr key={g}>
                  <td className="font-medium text-gray-800">{g}</td>
                  <td className="text-right tabular-nums">
                    {stats[g].count.toLocaleString()}
                  </td>
                  {["mean", "median", "std", "min", "max"].map((k) => (
                    <td key={k} className="text-right tabular-nums">
                      {fmtNum(stats[g][k])}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </ChartCard>
    </div>
  );
}

/* ── categorical × categorical ──────────────────────────────────────────── */
export function CatCatResult({ data }) {
  const [stacked, setStacked] = useState(false);
  const chi = data.chi_square ?? {};
  const table = data.contingency_table ?? {};
  const props = data.row_proportions ?? {};
  const rows = Object.keys(table);
  const cols = [...new Set(rows.flatMap((r) => Object.keys(table[r])))];
  return (
    <div className="space-y-4">
      <StatGrid cols={4}>
        <StatCard
          label="Chi-square"
          value={fmtNum(chi.chi2)}
          sub={`${chi.dof ?? "—"} degrees of freedom`}
        />
        <StatCard
          label="p-value"
          value={fmtP(chi.p_value)}
          tone={chi.significant ? "info" : "default"}
        />
        <StatCard
          label={`${data.col_a} values`}
          value={fmtNum(data.unique_a)}
        />
        <StatCard
          label={`${data.col_b} values`}
          value={fmtNum(data.unique_b)}
        />
      </StatGrid>
      {chi.interpretation && (
        <p
          className={`rounded-lg px-3 py-2 text-sm ${chi.significant ? "bg-blue-50 text-blue-800" : "bg-gray-50 text-gray-600"}`}
        >
          {chi.interpretation}
        </p>
      )}
      <ChartCard
        title={`${data.col_a} × ${data.col_b}`}
        right={
          <Toggle checked={stacked} onChange={setStacked} label="Stacked" />
        }
      >
        <GroupedBarChart data={data.grouped_bar_data} stacked={stacked} />
      </ChartCard>
      <ChartCard
        title="Contingency table"
        subtitle="Counts · shading shows the share within each row"
      >
        <div className="overflow-x-auto">
          <table className="table-base">
            <thead>
              <tr>
                <th>{data.col_a}</th>
                {cols.map((c) => (
                  <th key={c} className="text-right">
                    {c}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r}>
                  <td className="font-medium text-gray-800">{r}</td>
                  {cols.map((c) => {
                    const share = props[r]?.[c] ?? 0;
                    return (
                      <td
                        key={c}
                        className="text-right tabular-nums"
                        style={{
                          backgroundColor: `rgba(59,130,246,${(share / 100) * 0.35})`,
                        }}
                        title={`${share}% of ${r}`}
                      >
                        {(table[r]?.[c] ?? 0).toLocaleString()}{" "}
                        <span className="text-xs text-gray-400">
                          ({share}%)
                        </span>
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </ChartCard>
    </div>
  );
}

/* ── panels ─────────────────────────────────────────────────────────────── */
function useAutoRun(analysis, ready, body, deps) {
  const { run, reset } = analysis;
  useEffect(() => {
    if (!ready) {
      reset();
      return;
    }
    run(body);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ready, run, reset, ...deps]);
}

function NumNumPanel({ sessionId, columns, filters, onAnalyzed }) {
  const [x, setX] = useState("");
  const [y, setY] = useState("");
  const a = useAnalysis(sessionId, filters, onAnalyzed);
  useAutoRun(
    a,
    Boolean(x && y && x !== y),
    { analysis_type: "bivariate_num_num", col_x: x, col_y: y },
    [x, y],
  );
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap gap-4">
        <ColumnSelect
          label="X axis"
          value={x}
          onChange={setX}
          options={columns.numeric}
          exclude={y}
        />
        <ColumnSelect
          label="Y axis"
          value={y}
          onChange={setY}
          options={columns.numeric}
          exclude={x}
        />
      </div>
      <AnalysisStatus loading={a.loading} error={a.error} />
      {!(x && y) && (
        <EmptyHint>Choose two numerical columns to compare.</EmptyHint>
      )}
      {a.result && x && y && <NumNumResult data={a.result} />}
    </div>
  );
}

function NumCatPanel({ sessionId, columns, filters, onAnalyzed }) {
  const [num, setNum] = useState("");
  const [cat, setCat] = useState("");
  const a = useAnalysis(sessionId, filters, onAnalyzed);
  useAutoRun(
    a,
    Boolean(num && cat),
    { analysis_type: "bivariate_num_cat", col_x: num, col_y: cat },
    [num, cat],
  );
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap gap-4">
        <ColumnSelect
          label="Numerical column"
          value={num}
          onChange={setNum}
          options={columns.numeric}
        />
        <ColumnSelect
          label="Group by (categorical)"
          value={cat}
          onChange={setCat}
          options={columns.categorical}
        />
      </div>
      <AnalysisStatus loading={a.loading} error={a.error} />
      {!(num && cat) && (
        <EmptyHint>
          Choose a numerical column and a category to group it by.
        </EmptyHint>
      )}
      {a.result && num && cat && <NumCatResult data={a.result} />}
    </div>
  );
}

function CatCatPanel({ sessionId, columns, filters, onAnalyzed }) {
  const [x, setX] = useState("");
  const [y, setY] = useState("");
  const a = useAnalysis(sessionId, filters, onAnalyzed);
  useAutoRun(
    a,
    Boolean(x && y && x !== y),
    { analysis_type: "bivariate_cat_cat", col_x: x, col_y: y },
    [x, y],
  );
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap gap-4">
        <ColumnSelect
          label="First column"
          value={x}
          onChange={setX}
          options={columns.categorical}
          exclude={y}
        />
        <ColumnSelect
          label="Second column"
          value={y}
          onChange={setY}
          options={columns.categorical}
          exclude={x}
        />
      </div>
      <AnalysisStatus loading={a.loading} error={a.error} />
      {!(x && y) && (
        <EmptyHint>
          Choose two categorical columns to test for an association.
        </EmptyHint>
      )}
      {a.result && x && y && <CatCatResult data={a.result} />}
    </div>
  );
}

export default function BivariateTab(props) {
  const [sub, setSub] = useState("nn");
  const { columns } = props;
  return (
    <div className="space-y-4">
      <SubTabs
        value={sub}
        onChange={setSub}
        tabs={[
          {
            key: "nn",
            label: "Numerical × Numerical",
            disabled: columns.numeric.length < 2,
            hint:
              columns.numeric.length < 2
                ? "Needs at least two numerical columns"
                : undefined,
          },
          {
            key: "nc",
            label: "Numerical × Categorical",
            disabled: !columns.numeric.length || !columns.categorical.length,
            hint: "Needs a numerical and a categorical column",
          },
          {
            key: "cc",
            label: "Categorical × Categorical",
            disabled: columns.categorical.length < 2,
            hint:
              columns.categorical.length < 2
                ? "Needs at least two categorical columns"
                : undefined,
          },
        ]}
      />
      <div className={sub === "nn" ? "" : "hidden"}>
        <NumNumPanel {...props} />
      </div>
      <div className={sub === "nc" ? "" : "hidden"}>
        <NumCatPanel {...props} />
      </div>
      <div className={sub === "cc" ? "" : "hidden"}>
        <CatCatPanel {...props} />
      </div>
    </div>
  );
}
