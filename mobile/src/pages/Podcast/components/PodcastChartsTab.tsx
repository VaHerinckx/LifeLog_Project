import React from 'react';

import ChartsScrollView from '../../../components/charts/ChartsScrollView';
import RankingChartCard from '../../../components/charts/RankingChartCard';
import TimeSeriesChartCard from '../../../components/charts/TimeSeriesChartCard';
import { type DimensionOption, type MetricOption } from '../../../utils/chartData';

import type { Episode } from './EpisodeCard';

interface PodcastChartsTabProps {
  /** Already-filtered episodes from the Podcasts tab. */
  episodes: Episode[];
}

// Ported from the website's TimeSeriesBarChart/TopChart configs on PodcastPage.jsx.
const METRIC_OPTIONS: MetricOption[] = [
  { value: 'podcast_count', label: 'Podcasts', aggregation: 'count_distinct', field: 'podcast_id', decimals: 0 },
  { value: 'episode_count', label: 'Episodes', aggregation: 'count_distinct', field: 'episode_uuid', decimals: 0 },
  { value: 'listening_time', label: 'Hours', aggregation: 'sum', field: 'listened_hours', decimals: 1 },
  { value: 'avg_completion', label: 'Avg Completion', aggregation: 'average', field: 'completion_percent', decimals: 1 },
];

const DIMENSION_OPTIONS: DimensionOption[] = [
  { value: 'podcast_name', label: 'Podcast', field: 'podcast_name' },
  { value: 'genre', label: 'Genre', field: 'genre' },
  { value: 'artist', label: 'Host', field: 'artist' },
  { value: 'language', label: 'Language', field: 'language' },
];

const RANK_METRIC_OPTIONS: MetricOption[] = [
  { value: 'listened_hours', label: 'Hours', aggregation: 'sum', field: 'listened_hours', suffix: ' hours', decimals: 0 },
  { value: 'episodes', label: 'Episodes', aggregation: 'count_distinct', field: 'episode_uuid', suffix: ' episodes', decimals: 0 },
];

const PodcastChartsTab: React.FC<PodcastChartsTabProps> = ({ episodes }) => (
  <ChartsScrollView>
    <TimeSeriesChartCard
      title="Podcast Listening Activity"
      data={episodes}
      dateField="listened_date"
      metricOptions={METRIC_OPTIONS}
      defaultMetric="podcast_count"
    />
    <RankingChartCard
      title="Top Podcast Analysis"
      data={episodes}
      dimensionOptions={DIMENSION_OPTIONS}
      metricOptions={RANK_METRIC_OPTIONS}
      defaultDimension="podcast_name"
      defaultMetric="listened_hours"
    />
  </ChartsScrollView>
);

export default PodcastChartsTab;
