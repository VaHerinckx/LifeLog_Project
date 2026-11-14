import React, { useMemo } from 'react';

import StatsGrid from '../../../components/common/StatsGrid';
import StatsScrollView from '../../../components/common/StatsScrollView';
import { countDistinct, sum } from '../../../utils/statsCompute';
import type { Episode } from './EpisodeCard';

const ShowsStatsTab: React.FC<{ episodes: Episode[] }> = ({ episodes }) => {
  const stats = useMemo(
    () => [
      { key: 'episodes', icon: 'tv' as const, value: episodes.length.toString(), label: 'Episodes Watched' },
      {
        key: 'shows',
        icon: 'tv-outline' as const,
        value: countDistinct(episodes, 'show_title').toString(),
        label: 'Unique Shows',
      },
      {
        key: 'seasons',
        icon: 'albums-outline' as const,
        value: countDistinct(episodes, 'season_show_id').toString(),
        label: 'Seasons Watched',
      },
      {
        key: 'runtime',
        icon: 'time-outline' as const,
        value: `${sum(episodes, 'episode_runtime_hours', 0)} h`,
        label: 'Runtime',
      },
    ],
    [episodes],
  );

  return (
    <StatsScrollView>
      <StatsGrid stats={stats} />
    </StatsScrollView>
  );
};

export default ShowsStatsTab;
