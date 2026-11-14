import React, { useMemo } from 'react';

import StatsGrid from '../../../components/common/StatsGrid';
import StatsScrollView from '../../../components/common/StatsScrollView';
import { average, countDistinct, sum } from '../../../utils/statsCompute';
import type { Track } from './MusicCard';

const MusicStatsTab: React.FC<{ tracks: Track[] }> = ({ tracks }) => {
  const stats = useMemo(
    () => [
      {
        key: 'toggles',
        icon: 'musical-notes' as const,
        value: sum(tracks, 'playCount').toLocaleString(),
        label: 'Total Toggles',
      },
      {
        key: 'artists',
        icon: 'person-outline' as const,
        value: countDistinct(tracks, 'artist_name').toString(),
        label: 'Unique Artists',
      },
      {
        key: 'tracks',
        icon: 'musical-notes-outline' as const,
        value: tracks.length.toString(),
        label: 'Unique Tracks',
      },
      {
        key: 'hours',
        icon: 'time-outline' as const,
        value: sum(tracks, (t) => t.totalListeningMinutes / 60, 0).toLocaleString(),
        label: 'Total Hours',
      },
      {
        key: 'completion',
        icon: 'trending-up-outline' as const,
        value: `${average(tracks, 'avgCompletion', { decimals: 0 })}%`,
        label: 'Avg. Completion',
      },
      {
        key: 'genres',
        icon: 'pricetag-outline' as const,
        value: countDistinct(tracks, 'simplified_genre').toString(),
        label: 'Unique Genres',
      },
    ],
    [tracks],
  );

  return (
    <StatsScrollView>
      <StatsGrid stats={stats} />
    </StatsScrollView>
  );
};

export default MusicStatsTab;
