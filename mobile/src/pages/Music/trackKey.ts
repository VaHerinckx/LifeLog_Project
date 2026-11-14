/**
 * Canonical artist+track key, shared by the Tracks tab's aggregation and the
 * Charts tab's scrobble filtering. One definition on purpose: the charts tab
 * used to build the key without the 'Unknown' fallbacks, so scrobbles with a
 * missing artist or track name never matched and silently vanished from charts.
 */
export const trackKey = (artist?: string, track?: string): string =>
  `${artist ?? 'Unknown'}|||${track ?? 'Unknown'}`;
