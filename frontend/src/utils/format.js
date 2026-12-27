// Compact number formatting for stat cards, axes and tooltips.
export function fmtNum(v) {
    if (v === null || v === undefined || (typeof v === 'number' && Number.isNaN(v))) return '—';
    if (typeof v !== 'number') return String(v);
    const a = Math.abs(v);
    if (a >= 1e9) return `${(v / 1e9).toFixed(2)}B`;
    if (a >= 1e6) return `${(v / 1e6).toFixed(2)}M`;
    if (a >= 1e4) return `${(v / 1e3).toFixed(1)}k`;
    if (Number.isInteger(v)) return v.toLocaleString('en-US');
    if (a >= 100) return v.toFixed(1);
    if (a >= 1) return v.toFixed(2);
    if (a === 0) return '0';
    return Number(v.toPrecision(3)).toString();
}

export function fmtP(p) {
    if (p === null || p === undefined || Number.isNaN(p)) return '—';
    return p < 0.001 ? '<0.001' : p.toFixed(3);
}