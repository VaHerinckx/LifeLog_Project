// Small aggregation helpers for Stats tab KPI cards, mirroring the semantics
// of the website's src/utils/computationUtils.js (used by its KpiCard).

type Getter<T> = keyof T | ((item: T) => unknown);

const getValue = <T,>(item: T, field: Getter<T>): unknown =>
  typeof field === 'function' ? field(item) : item[field];

export const count = <T,>(data: T[]): number => data.length;

export const countDistinct = <T,>(data: T[], field: Getter<T>): number => {
  const set = new Set<unknown>();
  for (const item of data) {
    const value = getValue(item, field);
    if (value !== undefined && value !== null && value !== '') set.add(value);
  }
  return set.size;
};

export const sum = <T,>(data: T[], field: Getter<T>, decimals = 0, filter?: (item: T) => boolean): number => {
  const rows = filter ? data.filter(filter) : data;
  let total = 0;
  for (const item of rows) {
    total += Number(getValue(item, field)) || 0;
  }
  return Number(total.toFixed(decimals));
};

interface AverageOptions<T> {
  decimals?: number;
  filter?: (item: T) => boolean;
}

export const average = <T,>(data: T[], field: Getter<T>, options: AverageOptions<T> = {}): number => {
  const { decimals = 1, filter } = options;
  const rows = filter ? data.filter(filter) : data;
  if (rows.length === 0) return 0;
  const total = rows.reduce((acc, item) => acc + (Number(getValue(item, field)) || 0), 0);
  return Number((total / rows.length).toFixed(decimals));
};

export const mode = <T,>(data: T[], field: Getter<T>): string => {
  const counts = new Map<string, number>();
  for (const item of data) {
    const value = getValue(item, field);
    if (value === undefined || value === null || value === '') continue;
    const key = String(value);
    counts.set(key, (counts.get(key) ?? 0) + 1);
  }
  let best = '';
  let bestCount = 0;
  for (const [key, n] of counts) {
    if (n > bestCount) {
      best = key;
      bestCount = n;
    }
  }
  return best;
};

const parseClockTimeToMinutes = (value: string): number | null => {
  const match = /^(\d{1,2}):(\d{2})/.exec(value.trim());
  if (!match) return null;
  const hours = Number(match[1]);
  const minutes = Number(match[2]);
  if (Number.isNaN(hours) || Number.isNaN(minutes)) return null;
  return hours * 60 + minutes;
};

/**
 * Circular mean of clock-time strings (e.g. bedtimes that cross midnight).
 * Naively averaging minutes-since-midnight breaks when values straddle
 * midnight (23:30 and 00:15 should average to ~23:52, not ~11:52) — shift
 * any time before noon into the next "day" before averaging, then wrap back.
 */
export const averageClockTime = <T,>(data: T[], field: Getter<T>): string | null => {
  const minutesList: number[] = [];
  for (const item of data) {
    const raw = getValue(item, field);
    if (typeof raw !== 'string' || !raw) continue;
    const minutes = parseClockTimeToMinutes(raw);
    if (minutes === null) continue;
    minutesList.push(minutes < 12 * 60 ? minutes + 1440 : minutes);
  }
  if (minutesList.length === 0) return null;
  const avg = minutesList.reduce((acc, m) => acc + m, 0) / minutesList.length;
  const wrapped = Math.round(avg) % 1440;
  const hours = Math.floor(wrapped / 60);
  const minutes = wrapped % 60;
  return `${String(hours).padStart(2, '0')}:${String(minutes).padStart(2, '0')}`;
};
