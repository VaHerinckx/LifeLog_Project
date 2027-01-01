/**
 * Decides when a cached dataset is out of date, using the small tracking file
 * the pipeline uploads after every run.
 */

import type { DataKey } from '../context/DataContext';
import { parseTimestamp } from './format';

/** Pipeline topic (`source_name` in the tracking file) that produces each dataset. */
const KEY_TO_TOPIC: Partial<Record<DataKey, string>> = {
  reading_books: 'topic_reading',
  reading_sessions: 'topic_reading',
  music: 'topic_music',
  movies: 'topic_movies',
  trakt: 'topic_shows',
  shows: 'topic_shows',
  podcasts: 'topic_podcasts',
  health_daily: 'topic_health',
  health_hourly: 'topic_health',
  nutrition: 'topic_nutrition',
  finances: 'topic_finance',
};

/** Last successful run per topic, in epoch ms. */
export type TopicRuns = Record<string, number>;

export function topicRunsFromTracking(rows: any[]): TopicRuns {
  const runs: TopicRuns = {};
  for (const row of rows) {
    const time = parseTimestamp(row?.last_successful_run)?.getTime();
    if (row?.source_name && time) runs[row.source_name] = time;
  }
  return runs;
}

/**
 * True when the pipeline updated the topic after `sourceAt`, the moment the
 * backend pulled this copy from Drive. Comparing with that moment, not with
 * when the phone downloaded it, matters: the backend can hand out a copy that
 * is several minutes old, which must not count as fresh.
 */
export function isOutdated(key: DataKey, sourceAt: number | undefined, runs: TopicRuns): boolean {
  const topic = KEY_TO_TOPIC[key];
  const lastRun = topic ? runs[topic] : undefined;
  return lastRun !== undefined && lastRun > (sourceAt ?? 0);
}
