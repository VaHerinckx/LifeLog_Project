import React, { useMemo } from 'react';

import StatsGrid from '../../../components/common/StatsGrid';
import StatsScrollView from '../../../components/common/StatsScrollView';
import { average, averageClockTime } from '../../../utils/statsCompute';
import { formatRuntime } from '../../../utils/format';
import type { HealthDay } from './HealthCard';

const HealthStatsTab: React.FC<{ days: HealthDay[] }> = ({ days }) => {
  const stats = useMemo(() => {
    const avgSleepStart = averageClockTime(days, 'sleep_start_time');
    return [
      { key: 'days', icon: 'calendar-outline' as const, value: String(days.length), label: 'Days Tracked' },
      {
        key: 'steps',
        icon: 'walk-outline' as const,
        value: average(days, 'total_steps', { decimals: 0, filter: (d) => Number(d.total_steps) > 0 }).toLocaleString(),
        label: 'Avg. Daily Steps',
      },
      {
        key: 'energy',
        icon: 'flame-outline' as const,
        value: average(days, 'total_active_energy_kcal', {
          decimals: 0,
          filter: (d) => Number(d.total_active_energy_kcal) > 0,
        }).toLocaleString(),
        label: 'Avg. Active Energy (kcal)',
      },
      {
        key: 'sleep',
        icon: 'moon-outline' as const,
        value:
          formatRuntime(
            average(days, 'total_sleep_minutes', { decimals: 0, filter: (d) => Number(d.total_sleep_minutes) > 0 }),
          ) ?? '–',
        label: 'Avg. Sleep',
      },
      {
        key: 'sleep_start',
        icon: 'moon-outline' as const,
        value: avgSleepStart ?? '–',
        label: 'Avg. Sleep Start',
      },
      {
        key: 'overall',
        icon: 'heart-outline' as const,
        value: average(days, 'overall_evaluation', { decimals: 1, filter: (d) => Number(d.overall_evaluation) > 0 }).toString(),
        label: 'Avg. Overall Feeling',
      },
      {
        key: 'sleep_quality',
        icon: 'moon-outline' as const,
        value: average(days, 'sleep_quality', { decimals: 1, filter: (d) => Number(d.sleep_quality) > 0 }).toString(),
        label: 'Avg. Sleep Quality',
      },
      {
        key: 'fitness',
        icon: 'pulse-outline' as const,
        value: average(days, 'fitness_feeling', { decimals: 1, filter: (d) => Number(d.fitness_feeling) > 0 }).toString(),
        label: 'Avg. Fitness Feeling',
      },
    ];
  }, [days]);

  return (
    <StatsScrollView>
      <StatsGrid stats={stats} />
    </StatsScrollView>
  );
};

export default HealthStatsTab;
