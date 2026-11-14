export type DateLike = string | number | Date | null | undefined;

// Module-level formatters: toLocaleDateString builds a new Intl formatter on
// every call, which is slow on Hermes — cards call formatDate per row.
const DATE_FORMATTER = new Intl.DateTimeFormat(undefined, { day: 'numeric', month: 'short', year: 'numeric' });
const UTC_DATE_FORMATTER = new Intl.DateTimeFormat(undefined, {
  day: 'numeric',
  month: 'short',
  year: 'numeric',
  timeZone: 'UTC',
});

/**
 * Parses pipeline values into a Date. "YYYY-MM-DD HH:MM:SS" (no timezone
 * marker, written by Python's `datetime.now()`) is normalized to the
 * ISO 'T' form so Hermes parses it reliably, as local wall-clock time.
 */
export const parseTimestamp = (value: DateLike): Date | null => {
  if (!value) return null;
  const d =
    value instanceof Date ? value : new Date(typeof value === 'string' ? value.replace(' ', 'T') : value);
  return Number.isNaN(d.getTime()) ? null : d;
};

export const formatDate = (value: DateLike): string => {
  if (!value) return '';
  if (typeof value === 'string') {
    // Show the calendar date exactly as written: new Date("YYYY-MM-DD") parses
    // as UTC midnight, so formatting it in the device timezone would display
    // one day early anywhere west of UTC.
    const match = value.match(/^\d{4}-\d{2}-\d{2}/);
    if (match) return UTC_DATE_FORMATTER.format(new Date(`${match[0]}T00:00:00Z`));
  }
  const d = parseTimestamp(value);
  return d ? DATE_FORMATTER.format(d) : '';
};

export const formatNumber = (value: number, decimals = 0): string =>
  value.toLocaleString(undefined, {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });

export const formatCompactNumber = (value: number, decimals = 1): string => {
  const abs = Math.abs(value);
  if (abs >= 1_000_000) return `${(value / 1_000_000).toFixed(decimals)}M`;
  if (abs >= 10_000) return `${(value / 1_000).toFixed(decimals)}K`;
  return formatNumber(value, 0);
};

export const formatRelativeTime = (value: DateLike): string => {
  const d = parseTimestamp(value);
  if (!d) return '';

  const diffMs = Date.now() - d.getTime();
  const minutes = Math.floor(diffMs / 60_000);
  if (minutes < 1) return 'just now';
  if (minutes < 60) return `${minutes}m ago`;
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return `${hours}h ago`;
  const days = Math.floor(hours / 24);
  if (days === 1) return 'yesterday';
  if (days < 7) return `${days} days ago`;
  return formatDate(d);
};

export const formatRuntime = (minutes?: number | string | null): string | null => {
  const n = typeof minutes === 'string' ? parseFloat(minutes) : minutes;
  if (!n || Number.isNaN(n)) return null;
  const hours = Math.floor(n / 60);
  const mins = Math.round(n % 60);
  if (hours === 0) return `${mins}m`;
  if (mins === 0) return `${hours}h`;
  return `${hours}h ${mins}m`;
};
