/**
 * Chart data helpers shared across pages' analysis views.
 */

export type Granularity = 'day' | 'month' | 'year';
export type Aggregation = 'sum' | 'average' | 'count_distinct';

export interface MetricOption {
  value: string;
  label: string;
  aggregation: Aggregation;
  /** Value field to sum/average, or the id field to count distinct values of. */
  field: string;
  decimals?: number;
  suffix?: string;
  /** Rows failing this are excluded entirely for this metric (e.g. "expenses only"). */
  filter?: (row: any) => boolean;
}

export interface ChartPoint {
  /** Sort/bucket key, e.g. "2025-03" for month */
  sortKey: string;
  /** Display label, e.g. "Mar 2025" */
  label: string;
  value: number;
  [key: string]: string | number;
}

export interface RankPoint {
  label: string;
  value: number;
}

export interface DimensionOption {
  value: string;
  label: string;
  field: string;
  /** Splits a delimited string field (e.g. comma-separated cast) into multiple groups per row. */
  delimiter?: string;
}

const pad = (n: number) => String(n).padStart(2, '0');

const startOf = (date: Date, granularity: Granularity): Date => {
  switch (granularity) {
    case 'day':
      return new Date(date.getFullYear(), date.getMonth(), date.getDate());
    case 'month':
      return new Date(date.getFullYear(), date.getMonth(), 1);
    case 'year':
      return new Date(date.getFullYear(), 0, 1);
  }
};

const advance = (date: Date, granularity: Granularity): Date => {
  const next = new Date(date);
  if (granularity === 'day') next.setDate(next.getDate() + 1);
  else if (granularity === 'month') next.setMonth(next.getMonth() + 1);
  else next.setFullYear(next.getFullYear() + 1);
  return next;
};

const keyOf = (date: Date, granularity: Granularity): string => {
  if (granularity === 'day') return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`;
  if (granularity === 'month') return `${date.getFullYear()}-${pad(date.getMonth() + 1)}`;
  return `${date.getFullYear()}`;
};

const labelOf = (date: Date, granularity: Granularity): string => {
  if (granularity === 'day') return date.toLocaleDateString('default', { day: 'numeric', month: 'short' });
  if (granularity === 'month') return date.toLocaleDateString('default', { month: 'short', year: 'numeric' });
  return `${date.getFullYear()}`;
};

// All of this app's pipeline-generated date columns are ISO-prefixed
// ("YYYY-MM-DD" or "YYYY-MM-DD HH:MM:SS"). Bucketing large datasets (e.g.
// Music's scrobble history, tens of thousands of rows) by constructing a
// `Date` per row is a real cost on a mobile JS thread — a cheap prefix slice
// produces the identical bucket key without it. Non-ISO strings fall back to
// real Date parsing so correctness never depends on this shape holding.
const ISO_PREFIX = /^(\d{4})-(\d{2})-(\d{2})/;

const fastBucketKey = (raw: string, granularity: Granularity): string | null => {
  const match = ISO_PREFIX.exec(raw);
  if (!match) return null;
  const [, year, month, day] = match;
  if (granularity === 'year') return year;
  if (granularity === 'month') return `${year}-${month}`;
  return `${year}-${month}-${day}`;
};

const keyToDate = (key: string, granularity: Granularity): Date => {
  if (granularity === 'year') return new Date(Number(key), 0, 1);
  const parts = key.split('-').map(Number);
  if (granularity === 'month') return new Date(parts[0], parts[1] - 1, 1);
  return new Date(parts[0], parts[1] - 1, parts[2]);
};

/**
 * Buckets rows by day/month/year, aggregating a metric field, and fills any
 * gap periods between the earliest and latest date with a zero value so the
 * series is continuous.
 */
export function groupByPeriod(
  rows: any[],
  { dateField, granularity, metric }: { dateField: string; granularity: Granularity; metric: MetricOption },
): ChartPoint[] {
  const sums = new Map<string, number>();
  const counts = new Map<string, number>();
  const distinct = new Map<string, Set<string>>();
  let minKey: string | null = null;
  let maxKey: string | null = null;

  for (const row of rows) {
    if (metric.filter && !metric.filter(row)) continue;

    const raw = row[dateField];
    if (!raw) continue;
    const rawStr = String(raw);

    let key = fastBucketKey(rawStr, granularity);
    if (key === null) {
      const date = new Date(rawStr);
      if (Number.isNaN(date.getTime())) continue;
      key = keyOf(startOf(date, granularity), granularity);
    }

    if (metric.aggregation === 'count_distinct') {
      const idValue = row[metric.field];
      if (idValue === undefined || idValue === null || idValue === '') continue;
      if (!distinct.has(key)) distinct.set(key, new Set());
      distinct.get(key)!.add(String(idValue));
    } else {
      const raw = row[metric.field];
      // Number('') === 0 and Number(null) === 0, so blank/untracked cells must
      // be excluded explicitly — otherwise a metric that only started being
      // tracked partway through the dataset shows misleading zero-value bars
      // (and an inflated date range) for the years before it existed.
      if (raw === undefined || raw === null || raw === '') continue;
      const value = Number(raw);
      if (Number.isNaN(value)) continue;
      sums.set(key, (sums.get(key) ?? 0) + value);
      counts.set(key, (counts.get(key) ?? 0) + 1);
    }

    if (minKey === null || key < minKey) minKey = key;
    if (maxKey === null || key > maxKey) maxKey = key;
  }

  if (minKey === null || maxKey === null) return [];

  const points: ChartPoint[] = [];
  let cursor = keyToDate(minKey, granularity);
  const end = keyToDate(maxKey, granularity);

  while (cursor <= end) {
    const key = keyOf(cursor, granularity);
    let value = 0;
    if (metric.aggregation === 'count_distinct') {
      value = distinct.get(key)?.size ?? 0;
    } else if (metric.aggregation === 'sum') {
      value = sums.get(key) ?? 0;
    } else {
      const count = counts.get(key) ?? 0;
      value = count > 0 ? (sums.get(key) ?? 0) / count : 0;
    }
    points.push({ sortKey: key, label: labelOf(cursor, granularity), value });
    cursor = advance(cursor, granularity);
  }

  return points;
}

/**
 * Groups rows by a categorical field, aggregates a metric per group, and
 * returns the top N groups sorted descending by value.
 */
export function groupByDimension(
  rows: any[],
  {
    dimensionField,
    metric,
    topN = 10,
    delimiter,
  }: { dimensionField: string; metric: MetricOption; topN?: number; delimiter?: string },
): RankPoint[] {
  const sums = new Map<string, number>();
  const counts = new Map<string, number>();
  const distinct = new Map<string, Set<string>>();

  // A row can contribute to multiple groups at once — an array-valued field
  // (e.g. a movie's genres) or a delimited string (e.g. comma-separated cast)
  // each expand into one key per entry, mirroring the website's TopChart.
  const keysForRow = (row: any): string[] => {
    const raw = row[dimensionField];
    if (raw === undefined || raw === null) return [];
    const values = Array.isArray(raw)
      ? raw
      : delimiter && typeof raw === 'string'
        ? raw.split(delimiter)
        : [raw];
    return values
      .map((v) => String(v).trim())
      .filter((v) => v !== '' && v !== 'Unknown');
  };

  for (const row of rows) {
    if (metric.filter && !metric.filter(row)) continue;

    const keys = keysForRow(row);
    if (keys.length === 0) continue;

    for (const key of keys) {
      if (metric.aggregation === 'count_distinct') {
        const idValue = row[metric.field];
        if (idValue === undefined || idValue === null || idValue === '') continue;
        if (!distinct.has(key)) distinct.set(key, new Set());
        distinct.get(key)!.add(String(idValue));
      } else {
        const raw = row[metric.field];
        if (raw === undefined || raw === null || raw === '') continue;
        const value = Number(raw);
        if (Number.isNaN(value)) continue;
        sums.set(key, (sums.get(key) ?? 0) + value);
        counts.set(key, (counts.get(key) ?? 0) + 1);
      }
    }
  }

  const keys = new Set([...sums.keys(), ...distinct.keys()]);
  const points: RankPoint[] = [];

  for (const key of keys) {
    let value: number;
    if (metric.aggregation === 'count_distinct') {
      value = distinct.get(key)?.size ?? 0;
    } else if (metric.aggregation === 'sum') {
      value = sums.get(key) ?? 0;
    } else {
      const count = counts.get(key) ?? 0;
      value = count > 0 ? (sums.get(key) ?? 0) / count : 0;
    }
    points.push({ label: key, value });
  }

  points.sort((a, b) => b.value - a.value);
  return points.slice(0, topN);
}
