/**
 * Reusable, page-agnostic filtering logic. No React/UI dependencies —
 * mirrors website/src/utils/filterUtils.js's role, trimmed to the filter
 * types mobile pages actually need (multiselect, daterange).
 */

export type FilterType = 'multiselect' | 'daterange';

export interface FilterFieldConfig {
  key: string;
  label: string;
  type: FilterType;
  /** Data field to read the value from. */
  field: string;
  /** Static option list — skips auto-deriving options from data. */
  staticOptions?: string[];
  /** Sort order for auto-derived options. Defaults to 'alpha'. */
  sortType?: 'alpha' | 'numericDesc';
}

export type DateRangeValue = { startDate: Date | null; endDate: Date | null };
export type FilterValue = string[] | DateRangeValue;
export type FilterState = Record<string, FilterValue>;

export const getDefaultFilterState = (configs: FilterFieldConfig[]): FilterState => {
  const state: FilterState = {};
  configs.forEach((config) => {
    state[config.key] = config.type === 'daterange' ? { startDate: null, endDate: null } : [];
  });
  return state;
};

const isBlank = (value: unknown): boolean =>
  value === null || value === undefined || String(value).trim() === '' || value === 'Unknown';

export const getFilterOptions = (data: any[], config: FilterFieldConfig): string[] => {
  if (config.staticOptions) return config.staticOptions;

  const unique = new Set<string>();
  data.forEach((item) => {
    const value = item[config.field];
    const values = Array.isArray(value) ? value : [value];
    values.forEach((v) => {
      if (!isBlank(v)) unique.add(String(v));
    });
  });

  const values = Array.from(unique);
  if (config.sortType === 'numericDesc') {
    values.sort((a, b) => Number(b) - Number(a));
  } else {
    values.sort();
  }
  return values;
};

// "YYYY-MM-DD" day key in the device's local calendar — pipeline date strings
// compare against these lexicographically, no Date construction per row.
export const toLocalDateKey = (d: Date): string => {
  const m = String(d.getMonth() + 1).padStart(2, '0');
  const day = String(d.getDate()).padStart(2, '0');
  return `${d.getFullYear()}-${m}-${day}`;
};

const DATE_KEY_RE = /^\d{4}-\d{2}-\d{2}/;

export const getDateFieldBounds = (data: any[], config: FilterFieldConfig): { min: Date; max: Date } | null => {
  let minKey: string | null = null;
  let maxKey: string | null = null;
  data.forEach((item) => {
    const raw = item[config.field];
    if (!raw) return;
    const key = String(raw).slice(0, 10);
    if (!DATE_KEY_RE.test(key)) return;
    if (!minKey || key < minKey) minKey = key;
    if (!maxKey || key > maxKey) maxKey = key;
  });
  if (!minKey || !maxKey) return null;
  return { min: new Date(`${minKey}T00:00:00`), max: new Date(`${maxKey}T00:00:00`) };
};

// A filter config compiled against its current value: multiselect arrays become
// Sets (O(1) membership), date bounds become "YYYY-MM-DD" keys compared as
// strings, and inactive filters are dropped entirely.
interface ActiveFilter {
  field: string;
  type: FilterType;
  selected?: Set<string>;
  startKey?: string | null;
  endKey?: string | null;
}

const compileActiveFilters = (configs: FilterFieldConfig[], filters: FilterState): ActiveFilter[] => {
  const active: ActiveFilter[] = [];
  for (const config of configs) {
    const value = filters[config.key];
    if (config.type === 'multiselect') {
      const selected = value as string[];
      if (selected && selected.length > 0) {
        active.push({ field: config.field, type: 'multiselect', selected: new Set(selected) });
      }
    } else if (config.type === 'daterange') {
      const { startDate, endDate } = (value as DateRangeValue) ?? {};
      if (startDate || endDate) {
        active.push({
          field: config.field,
          type: 'daterange',
          startKey: startDate ? toLocalDateKey(startDate) : null,
          endKey: endDate ? toLocalDateKey(endDate) : null,
        });
      }
    }
  }
  return active;
};

const itemMatchesActive = (item: any, filter: ActiveFilter): boolean => {
  if (filter.type === 'multiselect') {
    const itemValue = item[filter.field];
    if (Array.isArray(itemValue)) {
      return itemValue.some((v) => filter.selected!.has(String(v)));
    }
    return filter.selected!.has(String(itemValue));
  }

  // daterange — compared on the whole day, so the end date is inclusive.
  const raw = item[filter.field];
  if (!raw) return false;
  const key = String(raw).slice(0, 10);
  if (!DATE_KEY_RE.test(key)) return false;
  if (filter.startKey && key < filter.startKey) return false;
  if (filter.endKey && key > filter.endKey) return false;
  return true;
};

export const applyFilters = (
  data: any[],
  configs: FilterFieldConfig[],
  filters: FilterState,
): any[] => {
  const active = compileActiveFilters(configs, filters);
  // Identity when nothing is active, so downstream memos keyed on the
  // filtered array don't recompute.
  if (active.length === 0) return data;
  return data.filter((item) => active.every((filter) => itemMatchesActive(item, filter)));
};

export const countActiveFilters = (configs: FilterFieldConfig[], filters: FilterState): number =>
  configs.reduce((count, config) => {
    const value = filters[config.key];
    if (config.type === 'multiselect') {
      return (value as string[])?.length > 0 ? count + 1 : count;
    }
    const { startDate, endDate } = (value as DateRangeValue) ?? {};
    return startDate || endDate ? count + 1 : count;
  }, 0);
