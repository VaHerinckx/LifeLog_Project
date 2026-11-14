import React, { useMemo } from 'react';

import StatsGrid from '../../../components/common/StatsGrid';
import StatsScrollView from '../../../components/common/StatsScrollView';
import { average, countDistinct, sum } from '../../../utils/statsCompute';
import type { Movie } from './MovieCard';

const MoviesStatsTab: React.FC<{ movies: Movie[] }> = ({ movies }) => {
  const stats = useMemo(
    () => [
      { key: 'movies', icon: 'film' as const, value: movies.length.toString(), label: 'Movies Watched' },
      {
        key: 'rating',
        icon: 'star' as const,
        value: average(movies, 'rating', { decimals: 1 }).toString(),
        label: 'Average Rating',
      },
      {
        key: 'runtime_avg',
        icon: 'time-outline' as const,
        value: `${average(movies, 'runtime', { decimals: 0 })} min`,
        label: 'Avg. Runtime',
      },
      {
        key: 'runtime_total',
        icon: 'time-outline' as const,
        value: `${sum(movies, 'runtime_hour', 1)} h`,
        label: 'Total Runtime',
      },
      {
        key: 'directors',
        icon: 'person-outline' as const,
        value: countDistinct(movies, 'director').toString(),
        label: 'Directors',
      },
    ],
    [movies],
  );

  return (
    <StatsScrollView>
      <StatsGrid stats={stats} />
    </StatsScrollView>
  );
};

export default MoviesStatsTab;
