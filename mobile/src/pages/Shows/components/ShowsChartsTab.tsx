import React from 'react';

import ChartsScrollView from '../../../components/charts/ChartsScrollView';
import RankingChartCard from '../../../components/charts/RankingChartCard';
import TimeSeriesChartCard from '../../../components/charts/TimeSeriesChartCard';
import { type DimensionOption, type MetricOption } from '../../../utils/chartData';

import type { Episode } from './EpisodeCard';

interface ShowsChartsTabProps {
  /** Already-filtered episodes from the Shows tab. */
  episodes: Episode[];
}

// Ported from the website's TimeSeriesBarChart/TopChart configs on ShowsPage.jsx.
const METRIC_OPTIONS: MetricOption[] = [
  { value: 'episodes', label: 'Episodes Watched', aggregation: 'count_distinct', field: 'watch_id', decimals: 0 },
  { value: 'runtime', label: 'Runtime (h)', aggregation: 'sum', field: 'episode_runtime_hours', decimals: 1 },
];

const DIMENSION_OPTIONS: DimensionOption[] = [
  { value: 'show_title', label: 'Show', field: 'show_title' },
  { value: 'show_year', label: 'Release Year', field: 'show_year' },
  { value: 'episode_cast', label: 'Actor', field: 'episode_cast', delimiter: ',' },
  { value: 'episode_director', label: 'Director', field: 'episode_director', delimiter: ',' },
  { value: 'episode_writer', label: 'Writer', field: 'episode_writer', delimiter: ',' },
];

const RANK_METRIC_OPTIONS: MetricOption[] = [
  { value: 'watch_id', label: 'Episodes', aggregation: 'count_distinct', field: 'watch_id', suffix: ' episodes', decimals: 0 },
  { value: 'episode_runtime_hours', label: 'Runtime', aggregation: 'sum', field: 'episode_runtime_hours', suffix: ' hours', decimals: 1 },
  { value: 'episode_rating', label: 'Rating', aggregation: 'average', field: 'episode_rating', suffix: '★', decimals: 1 },
];

const ShowsChartsTab: React.FC<ShowsChartsTabProps> = ({ episodes }) => (
  <ChartsScrollView>
    <TimeSeriesChartCard
      title="Shows Watch Activity"
      data={episodes}
      dateField="watched_at"
      metricOptions={METRIC_OPTIONS}
      defaultMetric="episodes"
    />
    <RankingChartCard
      title="Top Shows Analysis"
      data={episodes}
      dimensionOptions={DIMENSION_OPTIONS}
      metricOptions={RANK_METRIC_OPTIONS}
      defaultDimension="show_title"
      defaultMetric="watch_id"
    />
  </ChartsScrollView>
);

export default ShowsChartsTab;
