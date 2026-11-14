import React, { useCallback, useMemo } from 'react';

import CollectionPage from '../../components/common/CollectionPage';
import { type ViewMode } from '../../components/common/ContentGrid';
import { useDataset } from '../../hooks/useDataset';
import { useFilters } from '../../hooks/useFilters';
import type { FilterFieldConfig } from '../../utils/filterUtils';
import { sortByDateDesc } from '../../utils/sort';

import HealthCard, { type HealthDay } from './components/HealthCard';
import HealthChartsTab from './components/HealthChartsTab';
import HealthDetails from './components/HealthDetails';
import HealthStatsTab from './components/HealthStatsTab';

interface RawHourlyRow {
  date?: string;
  country?: string;
  city?: string;
  place_name?: string;
}

// Mirrors the website's 7 Health filters exactly (Filter type/label/field);
// Country/City/Place live on health_hourly on the website (multi-source
// FilteringPanel) — here they're merged onto each daily row as arrays
// (see mergeHourlyIntoDaily) since mobile's FilteringPanel is single-source.
const HEALTH_FILTER_CONFIGS: FilterFieldConfig[] = [
  { key: 'date', label: 'Date', type: 'daterange', field: 'date' },
  { key: 'health_year', label: 'Year', type: 'multiselect', field: 'health_year', sortType: 'numericDesc' },
  { key: 'sleep_quality_text', label: 'Sleep Quality', type: 'multiselect', field: 'sleep_quality_text' },
  {
    key: 'overall_evaluation',
    label: 'Overall Evaluation',
    type: 'multiselect',
    field: 'overall_evaluation',
    sortType: 'numericDesc',
  },
  { key: 'countries', label: 'Country', type: 'multiselect', field: 'countries' },
  { key: 'cities', label: 'City', type: 'multiselect', field: 'cities' },
  { key: 'places', label: 'Place', type: 'multiselect', field: 'places' },
];

// health_hourly has one row per hour-segment; group by date and collect the
// distinct countries/cities/places visited that day onto each daily row.
const mergeHourlyIntoDaily = (dailyRows: HealthDay[], hourlyRows: RawHourlyRow[]): HealthDay[] => {
  const byDate = new Map<string, { countries: Set<string>; cities: Set<string>; places: Set<string> }>();

  for (const row of hourlyRows) {
    const date = String(row.date ?? '');
    if (!date) continue;
    if (!byDate.has(date)) byDate.set(date, { countries: new Set(), cities: new Set(), places: new Set() });
    const entry = byDate.get(date)!;
    if (row.country) entry.countries.add(row.country);
    if (row.city) entry.cities.add(row.city);
    if (row.place_name) entry.places.add(row.place_name);
  }

  return dailyRows.map((day) => {
    const entry = byDate.get(String(day.date ?? ''));
    return {
      ...day,
      countries: entry ? Array.from(entry.countries) : [],
      cities: entry ? Array.from(entry.cities) : [],
      places: entry ? Array.from(entry.places) : [],
    };
  });
};

const dayKey = (item: HealthDay, i: number) => String(item.date ?? i);

const renderHealthCard = (day: HealthDay, mode: ViewMode, onPress: (day: HealthDay) => void) => (
  <HealthCard day={day} viewMode={mode} onPress={onPress} />
);

const renderHealthDetails = (day: HealthDay | null, onClose: () => void) => (
  <HealthDetails day={day} onClose={onClose} />
);

const renderStatsTab = (days: HealthDay[]) => <HealthStatsTab days={days} />;
const renderChartsTab = (days: HealthDay[]) => <HealthChartsTab days={days} />;

const HealthPage: React.FC = () => {
  const daily = useDataset<HealthDay>('health_daily');
  const hourly = useDataset<RawHourlyRow>('health_hourly');

  // Wait for both datasets before rendering: the merge then runs once instead
  // of once-per-arrival, and the Country/City/Place filters are populated from
  // the start rather than appearing after a visible reshuffle.
  const loading = daily.loading || hourly.loading;
  const error = daily.error ?? hourly.error;

  const retry = useCallback(() => {
    if (daily.error) daily.retry();
    if (hourly.error) hourly.retry();
  }, [daily.error, daily.retry, hourly.error, hourly.retry]);

  const days = useMemo<HealthDay[]>(() => {
    if (loading || error) return [];
    return sortByDateDesc(mergeHourlyIntoDaily(daily.data, hourly.data), 'date');
  }, [daily.data, hourly.data, loading, error]);

  const { filtered, panelProps } = useFilters(days, HEALTH_FILTER_CONFIGS);

  return (
    <CollectionPage
      contentTab={{ value: 'logs', label: 'Logs', icon: 'calendar-outline' }}
      itemNoun="days"
      loadingCategory="HealthTab"
      loadingLabel="Loading health data…"
      loading={loading}
      error={error}
      onRetry={retry}
      items={days}
      filtered={filtered}
      panelProps={panelProps}
      keyExtractor={dayKey}
      renderCard={renderHealthCard}
      renderDetails={renderHealthDetails}
      renderStatsTab={renderStatsTab}
      renderChartsTab={renderChartsTab}
    />
  );
};

export default HealthPage;
