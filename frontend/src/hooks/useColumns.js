import { useCallback, useEffect, useState } from 'react';
import { datasetAPI, profileAPI } from '../api/api';

const NUMERIC_DTYPE = /^(u?int|float|number|decimal)/i;
const DATE_NAME = /(^|_)(date|time|datetime|timestamp|dt|day|month|year|created|updated)($|_)/i;

const names = (list) => (list ?? []).map((x) => (typeof x === 'string' ? x : x?.column ?? x?.name)).filter(Boolean);

/**
 * Columns of the WORKING dataset (so columns created or removed by cleaning and
 * transforms are reflected), split into numeric / categorical / datetime.
 * Dates are saved as text in the working CSV, so datetime columns come from the
 * profile when it has been run, then from dtype, then from the column name.
 */
export default function useColumns(sessionId) {
    const [state, setState] = useState({ all: [], numeric: [], categorical: [], datetime: [], dtypes: {}, loading: false, error: null });

    const load = useCallback(async () => {
        if (!sessionId) return;
        setState((s) => ({ ...s, loading: true, error: null }));
        try {
            const info = await datasetAPI.info(sessionId);
            const all = info?.column_names ?? [];
            const dtypes = info?.column_dtypes ?? {};

            let profile = null;
            try { profile = (await profileAPI.getResult(sessionId))?.profile ?? null; } catch { /* profiling has not been run yet */ }

            const numeric = all.filter((c) => NUMERIC_DTYPE.test(String(dtypes[c] ?? '')));
            const numericSet = new Set(numeric);
            const profileDates = new Set(names(profile?.datetime_columns));
            const datetime = all.filter((c) =>
                profileDates.has(c) || /^datetime/i.test(String(dtypes[c] ?? '')) || (!numericSet.has(c) && DATE_NAME.test(c)),
            );
            const lowCardNumeric = numeric.filter((c) => (profile?.cardinality?.[c]?.unique_count ?? Infinity) <= 10);
            const categorical = all.filter((c) => (!numericSet.has(c) && !profileDates.has(c)) || lowCardNumeric.includes(c));

            setState({ all, numeric, categorical, datetime, dtypes, loading: false, error: null });
        } catch (err) {
            setState((s) => ({ ...s, loading: false, error: err?.error ?? 'Could not load the dataset columns.' }));
        }
    }, [sessionId]);

    useEffect(() => { load(); }, [load]);
    return { ...state, refresh: load };
}