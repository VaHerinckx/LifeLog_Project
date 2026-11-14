import React, { useMemo } from 'react';

import ChartsScrollView from '../../../components/charts/ChartsScrollView';
import RankingChartCard from '../../../components/charts/RankingChartCard';
import TimeSeriesChartCard from '../../../components/charts/TimeSeriesChartCard';
import { useData } from '../../../context/DataContext';
import { type DimensionOption, type MetricOption } from '../../../utils/chartData';

import type { HealthDay } from './HealthCard';

interface HealthHourly {
  date?: string;
  place_name?: string;
  time_period?: string;
  hour?: number | string;
  steps?: number;
  segment_duration_hours?: number;
  active_energy_kcal?: number;
  screen_time_minutes?: number;
  screen_time_minutes_before_sleep?: number;
  avg_heart_rate?: number;
  sleep_minutes?: number;
  distance_meters?: number;
  phone_pickups?: number;
}

interface HealthChartsTabProps {
  /** Already-filtered daily rows from the Daily Logs tab. */
  days: HealthDay[];
}

// The first 10 are ported from the website's TimeSeriesBarChart metricOptions
// on HealthPage.jsx (field-for-field). The rest add further health_daily
// fields the website charts elsewhere (heatmap/top/proportion) or doesn't
// chart at all, so mobile's single bar chart has broader coverage.
const METRIC_OPTIONS: MetricOption[] = [
  { value: 'steps', label: 'Daily Steps', aggregation: 'average', field: 'total_steps', decimals: 0 },
  { value: 'sleep', label: 'Sleep Duration (min)', aggregation: 'average', field: 'total_sleep_minutes', decimals: 0 },
  { value: 'sleep_quality', label: 'Sleep Quality', aggregation: 'average', field: 'sleep_quality', decimals: 1 },
  { value: 'rest_feeling', label: 'Rest Feeling', aggregation: 'average', field: 'sleep_rest_feeling', decimals: 1 },
  { value: 'stress', label: 'Stress Level', aggregation: 'average', field: 'daily_stress_avg', decimals: 0 },
  { value: 'screentime', label: 'Screen Time (min)', aggregation: 'average', field: 'total_screen_time_minutes', decimals: 0 },
  {
    value: 'screentime_before_sleep',
    label: 'Screen Time before sleep (min)',
    aggregation: 'average',
    field: 'total_screen_time_minutes_before_sleep',
    decimals: 0,
  },
  { value: 'energy', label: 'Active Energy (kcal)', aggregation: 'average', field: 'total_active_energy_kcal', decimals: 0 },
  { value: 'fitness', label: 'Fitness Feeling', aggregation: 'average', field: 'fitness_feeling', decimals: 1 },
  { value: 'evaluation', label: 'Day Score', aggregation: 'average', field: 'overall_evaluation', decimals: 1 },

  // Additional activity/energy metrics
  { value: 'distance', label: 'Distance (m)', aggregation: 'average', field: 'total_apple_distance_meters', decimals: 0 },
  { value: 'flights', label: 'Flights Climbed', aggregation: 'average', field: 'total_flights_climbed', decimals: 0 },
  {
    value: 'resting_energy',
    label: 'Resting Energy (kcal)',
    aggregation: 'average',
    field: 'total_resting_energy_kcal',
    decimals: 0,
  },
  { value: 'pickups', label: 'Phone Pickups', aggregation: 'average', field: 'total_phone_pickups', decimals: 0 },

  // Sleep stage breakdown
  { value: 'deep_sleep', label: 'Deep Sleep (min)', aggregation: 'average', field: 'total_deep_sleep_minutes', decimals: 0 },
  { value: 'rem_sleep', label: 'REM Sleep (min)', aggregation: 'average', field: 'total_rem_sleep_minutes', decimals: 0 },
  { value: 'core_sleep', label: 'Core Sleep (min)', aggregation: 'average', field: 'total_core_sleep_minutes', decimals: 0 },
  { value: 'awake', label: 'Awake Time (min)', aggregation: 'average', field: 'total_awake_minutes', decimals: 0 },
  { value: 'dreams', label: 'Dreams', aggregation: 'average', field: 'dreams', decimals: 1 },

  // Sleep vitals
  { value: 'sleep_hr', label: 'Sleep Heart Rate (bpm)', aggregation: 'average', field: 'sleep_avg_hr', decimals: 0 },
  { value: 'sleep_spo2', label: 'Blood Oxygen (%)', aggregation: 'average', field: 'sleep_avg_spo2', decimals: 1 },
  {
    value: 'sleep_respiration',
    label: 'Sleep Respiration (br/min)',
    aggregation: 'average',
    field: 'sleep_avg_respiration',
    decimals: 1,
  },

  // Stress breakdown
  { value: 'stress_max', label: 'Max Stress', aggregation: 'average', field: 'daily_stress_max', decimals: 0 },
  {
    value: 'stress_high_min',
    label: 'High Stress (min)',
    aggregation: 'average',
    field: 'daily_stress_minutes_high',
    decimals: 0,
  },
  {
    value: 'stress_medium_min',
    label: 'Medium Stress (min)',
    aggregation: 'average',
    field: 'daily_stress_minutes_medium',
    decimals: 0,
  },

  // Training
  {
    value: 'training_load',
    label: 'Training Load (weekly)',
    aggregation: 'average',
    field: 'training_load_weekly',
    decimals: 0,
  },
];

// Ported from the website's TopChart dimensionOptions/metricOptions on HealthPage.jsx
// (top-N control/sort-toggle skipped — see mobile/CLAUDE.md). The website ranks
// these from health_hourly, not health_daily, so this tab fetches it directly.
const DIMENSION_OPTIONS: DimensionOption[] = [
  { value: 'place_name', label: 'Place', field: 'place_name' },
  { value: 'time_period', label: 'Time of Day', field: 'time_period' },
  { value: 'hour', label: 'Hour', field: 'hour' },
];

const RANK_METRIC_OPTIONS: MetricOption[] = [
  { value: 'steps', label: 'Steps', aggregation: 'sum', field: 'steps', decimals: 0 },
  { value: 'duration', label: 'Duration (hours)', aggregation: 'sum', field: 'segment_duration_hours', decimals: 0 },
  { value: 'active_energy', label: 'Active Energy (kcal)', aggregation: 'sum', field: 'active_energy_kcal', decimals: 0 },
  { value: 'screen_time', label: 'Screen Time (min)', aggregation: 'sum', field: 'screen_time_minutes', decimals: 0 },
  {
    value: 'screentime_before_sleep',
    label: 'Screen Time before sleep (min)',
    aggregation: 'sum',
    field: 'screen_time_minutes_before_sleep',
    decimals: 0,
  },
  { value: 'heart_rate', label: 'Avg Heart Rate (bpm)', aggregation: 'average', field: 'avg_heart_rate', decimals: 0 },
  { value: 'sleep', label: 'Sleep (min)', aggregation: 'sum', field: 'sleep_minutes', decimals: 0 },
  { value: 'distance', label: 'Distance (m)', aggregation: 'sum', field: 'distance_meters', decimals: 0 },
  { value: 'pickups', label: 'Phone Pickups', aggregation: 'sum', field: 'phone_pickups', decimals: 0 },
  { value: 'visits', label: 'Days visited', aggregation: 'count_distinct', field: 'date', decimals: 0 },
];

const HealthChartsTab: React.FC<HealthChartsTabProps> = ({ days }) => {
  // HealthPage (always mounted first) fetches 'health_hourly'; this tab only
  // reads the raw hourly rows back out of the context.
  const { datasets } = useData();
  const hourlyState = datasets.health_hourly;

  const allowedDates = useMemo(() => new Set(days.map((d) => String(d.date))), [days]);

  const hourlyRows = useMemo(() => {
    const all = (hourlyState?.data as HealthHourly[]) ?? [];
    return all.filter((row) => allowedDates.has(String(row.date)));
  }, [hourlyState?.data, allowedDates]);

  return (
    <ChartsScrollView>
      <TimeSeriesChartCard
        title="Health Metrics by Period"
        data={days}
        dateField="date"
        metricOptions={METRIC_OPTIONS}
        defaultMetric="steps"
      />
      <RankingChartCard
        title="Top Health Analysis"
        data={hourlyRows}
        dimensionOptions={DIMENSION_OPTIONS}
        metricOptions={RANK_METRIC_OPTIONS}
        defaultDimension="place_name"
        defaultMetric="steps"
      />
    </ChartsScrollView>
  );
};

export default HealthChartsTab;
