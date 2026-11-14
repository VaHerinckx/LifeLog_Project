import React, { useMemo } from 'react';

import StatsGrid from '../../../components/common/StatsGrid';
import StatsScrollView from '../../../components/common/StatsScrollView';
import { average, countDistinct, sum } from '../../../utils/statsCompute';
import type { Episode } from './EpisodeCard';

const isRecurring = (e: Episode) => Number(e.is_recurring_podcast) === 1;
const isNewRecurring = (e: Episode) => Number(e.is_new_recurring_podcast) === 1;

const PodcastStatsTab: React.FC<{ episodes: Episode[] }> = ({ episodes }) => {
  const stats = useMemo(
    () => [
      {
        key: 'podcasts',
        icon: 'mic' as const,
        value: countDistinct(episodes, 'podcast_id').toString(),
        label: 'Podcasts',
      },
      { key: 'episodes', icon: 'headset-outline' as const, value: episodes.length.toString(), label: 'Episodes' },
      {
        key: 'hours',
        icon: 'time-outline' as const,
        value: `${sum(episodes, 'listened_hours', 0)} h`,
        label: 'Hours Listened',
      },
      {
        key: 'completion',
        icon: 'checkmark-circle-outline' as const,
        value: `${average(episodes, 'completion_percent', { decimals: 0 })}%`,
        label: 'Avg Completion',
      },
      {
        key: 'recurring',
        icon: 'repeat' as const,
        value: countDistinct(episodes.filter(isRecurring), 'podcast_id').toString(),
        label: 'Recurring Podcasts',
      },
      {
        key: 'new_recurring',
        icon: 'sparkles-outline' as const,
        value: countDistinct(episodes.filter(isNewRecurring), 'podcast_id').toString(),
        label: 'New Recurring Podcasts',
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

export default PodcastStatsTab;
