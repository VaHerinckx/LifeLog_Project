import React, { useMemo } from 'react';

import ChartsScrollView from '../../../components/charts/ChartsScrollView';
import RankingChartCard from '../../../components/charts/RankingChartCard';
import TimeSeriesChartCard from '../../../components/charts/TimeSeriesChartCard';
import { type DimensionOption, type MetricOption } from '../../../utils/chartData';
import { toLocalDateKey, type DateRangeValue } from '../../../utils/filterUtils';
import { trackKey } from '../trackKey';

export interface Scrobble {
  toggle_id?: string | number;
  timestamp?: string;
  artist_name?: string;
  track_name?: string;
  album_name?: string;
  simplified_genre?: string;
  listening_minutes?: number;
  listening_year?: string | number;
}

interface MusicChartsTabProps {
  /** All raw scrobbles (unaggregated) — chart metrics need per-play granularity. */
  scrobbles: Scrobble[];
  /** Track keys (artist|||track) that survived the Tracks tab's active filters. */
  trackKeys: Set<string>;
  /**
   * The date/year filter selections, applied here per-scrobble: the Tracks tab
   * matches them against a track's lastPlayed/years (a track-level question),
   * which alone would keep ALL of a matching track's plays — including those
   * outside the selected period.
   */
  dateRange?: DateRangeValue;
  years?: string[];
}

// Ported from the website's TimeSeriesBarChart metricOptions on MusicPage.jsx,
// plus a Tracks metric (natural addition, same aggregation family).
const METRIC_OPTIONS: MetricOption[] = [
  { value: 'plays', label: 'Plays', aggregation: 'count_distinct', field: 'toggle_id', decimals: 0 },
  { value: 'artists', label: 'Artists', aggregation: 'count_distinct', field: 'artist_name', decimals: 0 },
  { value: 'tracks', label: 'Tracks', aggregation: 'count_distinct', field: 'track_name', decimals: 0 },
  { value: 'listening_time', label: 'Listening Time (min)', aggregation: 'sum', field: 'listening_minutes', decimals: 0 },
];

// Ported from the website's TopChart dimensionOptions/metricOptions on MusicPage.jsx
// (artwork/focus-mode/top-N control/sort-toggle skipped — see mobile/CLAUDE.md).
const DIMENSION_OPTIONS: DimensionOption[] = [
  { value: 'track', label: 'Track', field: 'track_name' },
  { value: 'artist', label: 'Artist', field: 'artist_name' },
  { value: 'album', label: 'Album', field: 'album_name' },
  { value: 'genre', label: 'Genre', field: 'simplified_genre' },
];

const RANK_METRIC_OPTIONS: MetricOption[] = [
  { value: 'listening_time', label: 'Listening Time', aggregation: 'sum', field: 'listening_minutes', suffix: ' min', decimals: 0 },
  { value: 'plays', label: 'Plays', aggregation: 'count_distinct', field: 'toggle_id', suffix: ' plays', decimals: 0 },
];

const MusicChartsTab: React.FC<MusicChartsTabProps> = ({ scrobbles, trackKeys, dateRange, years }) => {
  const filteredScrobbles = useMemo(() => {
    const startKey = dateRange?.startDate ? toLocalDateKey(dateRange.startDate) : null;
    const endKey = dateRange?.endDate ? toLocalDateKey(dateRange.endDate) : null;
    const yearSet = years && years.length > 0 ? new Set(years) : null;

    return scrobbles.filter((s) => {
      if (!trackKeys.has(trackKey(s.artist_name, s.track_name))) return false;
      if (yearSet && !yearSet.has(String(s.listening_year))) return false;
      if (startKey || endKey) {
        if (!s.timestamp) return false;
        const dayKey = String(s.timestamp).slice(0, 10);
        if (startKey && dayKey < startKey) return false;
        if (endKey && dayKey > endKey) return false;
      }
      return true;
    });
  }, [scrobbles, trackKeys, dateRange, years]);

  return (
    <ChartsScrollView>
      <TimeSeriesChartCard
        title="Listening Activity"
        data={filteredScrobbles}
        dateField="timestamp"
        metricOptions={METRIC_OPTIONS}
        defaultMetric="plays"
      />
      <RankingChartCard
        title="Top Music Analysis"
        data={filteredScrobbles}
        dimensionOptions={DIMENSION_OPTIONS}
        metricOptions={RANK_METRIC_OPTIONS}
        defaultDimension="genre"
        defaultMetric="listening_time"
      />
    </ChartsScrollView>
  );
};

export default MusicChartsTab;
