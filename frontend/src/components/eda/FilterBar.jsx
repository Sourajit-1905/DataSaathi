import { useState } from "react";
import { Filter, Plus, X } from "lucide-react";

export const OPERATORS = [
  { key: "eq", label: "=" },
  { key: "neq", label: "≠" },
  { key: "gt", label: ">" },
  { key: "gte", label: "≥" },
  { key: "lt", label: "<" },
  { key: "lte", label: "≤" },
  { key: "contains", label: "contains" },
  { key: "in", label: "is one of" },
  { key: "notnull", label: "is not empty" },
  { key: "isnull", label: "is empty" },
];
const NO_VALUE = new Set(["notnull", "isnull"]);
const MAX_FILTERS = 5;
let nextId = 1;
const blank = () => ({ id: nextId++, column: "", operator: "eq", value: "" });

/** Turn the editable rows into the filter list the API expects. Incomplete rows are dropped. */
export function cleanFilters(rows, numericColumns = []) {
  const numeric = new Set(numericColumns);
  const out = [];
  for (const r of rows) {
    if (!r.column || !r.operator) continue;
    const base = { column: r.column, operator: r.operator };
    if (NO_VALUE.has(r.operator)) {
      out.push(base);
      continue;
    }
    const raw = String(r.value ?? "").trim();
    if (raw === "") continue;
    const asValue = (v) =>
      numeric.has(r.column) && v !== "" && !Number.isNaN(Number(v))
        ? Number(v)
        : v;
    if (r.operator === "in") {
      const items = raw
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean)
        .map(asValue);
      if (items.length) out.push({ ...base, value: items });
    } else {
      out.push({
        ...base,
        value: r.operator === "contains" ? raw : asValue(raw),
      });
    }
  }
  return out.slice(0, MAX_FILTERS);
}

export default function FilterBar({
  columns,
  numericColumns,
  applied,
  onApply,
}) {
  const [open, setOpen] = useState(false);
  const [rows, setRows] = useState([]);

  const update = (id, patch) =>
    setRows((rs) => rs.map((r) => (r.id === id ? { ...r, ...patch } : r)));
  const add = () =>
    setRows((rs) => (rs.length < MAX_FILTERS ? [...rs, blank()] : rs));
  const apply = () => onApply(cleanFilters(rows, numericColumns));
  const clear = () => {
    setRows([]);
    onApply([]);
  };

  return (
    <div className="card p-0">
      <button
        type="button"
        onClick={() => {
          setOpen((o) => !o);
          if (!rows.length) setRows([blank()]);
        }}
        className="flex w-full items-center gap-2 px-4 py-3 text-left"
        aria-expanded={open}
      >
        <Filter className="h-4 w-4 text-gray-400" />
        <span className="text-sm font-semibold text-gray-800">Filters</span>
        {applied.length > 0 && (
          <span className="badge bg-blue-100 text-blue-700">
            {applied.length} active
          </span>
        )}
        <span className="ml-auto text-xs text-gray-400">
          {open ? "Hide" : "Narrow the data every analysis uses"}
        </span>
      </button>

      {open && (
        <div className="space-y-2 border-t border-gray-100 px-4 py-3">
          {rows.map((r) => (
            <div key={r.id} className="flex flex-wrap items-center gap-2">
              <select
                aria-label="Filter column"
                className="select w-44"
                value={r.column}
                onChange={(e) => update(r.id, { column: e.target.value })}
              >
                <option value="">Column…</option>
                {columns.map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </select>
              <select
                aria-label="Filter operator"
                className="select w-36"
                value={r.operator}
                onChange={(e) => update(r.id, { operator: e.target.value })}
              >
                {OPERATORS.map((o) => (
                  <option key={o.key} value={o.key}>
                    {o.label}
                  </option>
                ))}
              </select>
              {!NO_VALUE.has(r.operator) && (
                <input
                  aria-label="Filter value"
                  className="input w-48"
                  value={r.value}
                  placeholder={r.operator === "in" ? "a, b, c" : "value"}
                  onChange={(e) => update(r.id, { value: e.target.value })}
                />
              )}
              <button
                type="button"
                aria-label="Remove filter"
                onClick={() => setRows((rs) => rs.filter((x) => x.id !== r.id))}
                className="rounded p-1.5 text-gray-400 hover:bg-gray-100 hover:text-gray-600"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
          ))}
          <div className="flex flex-wrap items-center gap-2 pt-1">
            <button
              type="button"
              onClick={add}
              disabled={rows.length >= MAX_FILTERS}
              className="btn-secondary flex items-center gap-1 text-sm"
            >
              <Plus className="h-4 w-4" /> Add filter
            </button>
            <button
              type="button"
              onClick={apply}
              className="btn-primary text-sm"
            >
              Apply filters
            </button>
            <button
              type="button"
              onClick={clear}
              className="text-sm text-gray-500 underline hover:text-gray-700"
            >
              Clear all
            </button>
            <span className="ml-auto text-xs text-gray-400">
              Up to {MAX_FILTERS} filters, combined with AND
            </span>
          </div>
        </div>
      )}
    </div>
  );
}
