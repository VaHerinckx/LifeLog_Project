/**
 * Date-field sorting for dataset rows.
 *
 * Pipeline timestamps are ISO-ordered strings ("YYYY-MM-DD" or
 * "YYYY-MM-DD HH:MM:SS"), so plain string comparison gives chronological
 * order without constructing a Date per comparison (2·n·log n parses on
 * the old comparators — hundreds of thousands for music).
 */

/** Returns a new array sorted newest-first by `field`; missing values sort last. */
export const sortByDateDesc = <T extends Record<string, any>>(rows: T[], field: keyof T & string): T[] =>
  [...rows].sort((a, b) => {
    const va = a[field] ? String(a[field]) : '';
    const vb = b[field] ? String(b[field]) : '';
    if (vb < va) return -1;
    if (vb > va) return 1;
    return 0;
  });
