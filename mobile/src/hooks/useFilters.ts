/**
 * useFilters - owns a page's filter state and computes the filtered rows
 * SYNCHRONOUSLY in render, replacing the old lift-via-effect pattern
 * (FilteringPanel calling onFiltersChange from a useEffect) that gave every
 * page an extra render and a "No X found" flash whenever data arrived.
 *
 * Usage:
 *   const { filtered, panelProps } = useFilters(rows, CONFIGS);
 *   <FilteringPanel {...panelProps} />
 */

import { useMemo, useState } from 'react';

import {
  applyFilters,
  getDefaultFilterState,
  type FilterFieldConfig,
  type FilterState,
} from '../utils/filterUtils';

export interface FilterPanelProps<T> {
  data: T[];
  configs: FilterFieldConfig[];
  filters: FilterState;
  onFiltersStateChange: React.Dispatch<React.SetStateAction<FilterState>>;
}

export interface UseFiltersResult<T> {
  /** Rows passing the active filters; identical reference to `data` when none are active. */
  filtered: T[];
  /** Current filter selections, for consumers that need them (e.g. charts). */
  filters: FilterState;
  /** Spread into <FilteringPanel {...panelProps} />. */
  panelProps: FilterPanelProps<T>;
}

export function useFilters<T extends Record<string, any>>(
  data: T[],
  configs: FilterFieldConfig[],
): UseFiltersResult<T> {
  const [filters, setFilters] = useState<FilterState>(() => getDefaultFilterState(configs));

  const filtered = useMemo(() => applyFilters(data, configs, filters) as T[], [data, configs, filters]);

  const panelProps = useMemo<FilterPanelProps<T>>(
    () => ({ data, configs, filters, onFiltersStateChange: setFilters }),
    [data, configs, filters],
  );

  return { filtered, filters, panelProps };
}
