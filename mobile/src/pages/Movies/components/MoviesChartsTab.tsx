import React from 'react';

import ChartsScrollView from '../../../components/charts/ChartsScrollView';
import RankingChartCard from '../../../components/charts/RankingChartCard';
import TimeSeriesChartCard from '../../../components/charts/TimeSeriesChartCard';
import { type DimensionOption, type MetricOption } from '../../../utils/chartData';

import type { Movie } from './MovieCard';

interface MoviesChartsTabProps {
  /** Already-filtered movies from the Movies tab. */
  movies: Movie[];
}

const METRIC_OPTIONS: MetricOption[] = [
  { value: 'movies', label: 'Movies', aggregation: 'count_distinct', field: 'movie_id', decimals: 0 },
  { value: 'runtime', label: 'Runtime (h)', aggregation: 'sum', field: 'runtime_hour', decimals: 1 },
  { value: 'rating', label: 'Rating', aggregation: 'average', field: 'rating', decimals: 1, suffix: '★' },
];

// Ported from the website's TopChart dimensionOptions/metricOptions on MoviesPage.jsx
// (artwork/focus-mode/top-N control/sort-toggle skipped — see mobile/CLAUDE.md).
// "genre" uses the deduped `genres` array (one row already covers all a movie's
// genres, unlike the website's one-row-per-genre raw data) and "cast" splits the
// comma-joined string — groupByDimension expands both into one group per entry.
const DIMENSION_OPTIONS: DimensionOption[] = [
  { value: 'genre', label: 'Genre', field: 'genres' },
  { value: 'release_year', label: 'Release Year', field: 'year' },
  { value: 'original_language', label: 'Language', field: 'original_language' },
  { value: 'name', label: 'Movie', field: 'name' },
  { value: 'director', label: 'Director', field: 'director' },
  { value: 'cast', label: 'Cast', field: 'cast', delimiter: ',' },
];

const RANK_METRIC_OPTIONS: MetricOption[] = [
  { value: 'movies', label: 'Movies', aggregation: 'count_distinct', field: 'movie_id', suffix: ' movies', decimals: 0 },
  { value: 'runtime', label: 'Runtime', aggregation: 'sum', field: 'runtime_hour', suffix: ' hours', decimals: 0 },
  { value: 'avg_rating', label: 'Avg Rating', aggregation: 'average', field: 'rating', suffix: '★', decimals: 1 },
];

const MoviesChartsTab: React.FC<MoviesChartsTabProps> = ({ movies }) => (
  <ChartsScrollView>
    <TimeSeriesChartCard
      title="Watch Activity"
      data={movies}
      dateField="date"
      metricOptions={METRIC_OPTIONS}
      defaultMetric="movies"
    />
    <RankingChartCard
      title="Top Movies Analysis"
      data={movies}
      dimensionOptions={DIMENSION_OPTIONS}
      metricOptions={RANK_METRIC_OPTIONS}
      defaultDimension="genre"
      defaultMetric="movies"
    />
  </ChartsScrollView>
);

export default MoviesChartsTab;
