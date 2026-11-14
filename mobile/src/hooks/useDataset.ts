/**
 * useDataset - the data wiring every collection page shares:
 * fetch-on-mount, memoized transform, and loading/error/retry state.
 *
 * `transform` runs once per dataset arrival (sort/dedupe/aggregate), so it
 * MUST be a stable reference — define it at module scope in the page file,
 * never inline in the component.
 */

import { useCallback, useEffect, useMemo } from 'react';

import { useData, type DataKey } from '../context/DataContext';

const EMPTY: any[] = [];

export interface DatasetResult<T> {
  /** Transformed rows; a stable empty array until the dataset arrives. */
  data: T[];
  loading: boolean;
  error?: string;
  /** Force-refetches, bypassing caches — wire to the error box's retry button. */
  retry: () => void;
}

export function useDataset<T>(key: DataKey, transform?: (rows: any[]) => T[]): DatasetResult<T> {
  const { datasets, fetchData } = useData();
  const state = datasets[key];

  useEffect(() => {
    fetchData(key);
  }, [fetchData, key]);

  const data = useMemo<T[]>(() => {
    if (!state?.data || state.data.length === 0) return EMPTY as T[];
    return transform ? transform(state.data) : (state.data as T[]);
  }, [state?.data, transform]);

  const retry = useCallback(() => {
    fetchData(key, { force: true });
  }, [fetchData, key]);

  return {
    data,
    loading: !state || state.loading,
    error: state?.error,
    retry,
  };
}
