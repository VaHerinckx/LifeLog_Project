import React, { useMemo, useState } from 'react';
import { StyleSheet, Text, View } from 'react-native';

import Dropdown from '../common/Dropdown';
import SegmentedToggle from '../common/SegmentedToggle';
import { colors, fontSize, fontWeight, radius, spacing } from '../../theme/theme';
import { type Granularity, type MetricOption, groupByPeriod } from '../../utils/chartData';
import { formatNumber } from '../../utils/format';
import BarChart from './BarChart';

const PERIOD_OPTIONS: { value: Granularity; label: string }[] = [
  { value: 'day', label: 'Day' },
  { value: 'month', label: 'Month' },
  { value: 'year', label: 'Year' },
];

interface TimeSeriesChartCardProps {
  title: string;
  data: any[];
  dateField: string;
  metricOptions: MetricOption[];
  defaultMetric?: string;
  defaultGranularity?: Granularity;
}

/**
 * Self-contained "chart card": title, period toggle, metric dropdown, and the
 * bar chart itself, with all card/control styling baked in. Every page's
 * Charts tab should render this rather than re-assembling the same layout —
 * see mobile/CLAUDE.md's "chart cards" convention.
 */
const TimeSeriesChartCard: React.FC<TimeSeriesChartCardProps> = ({
  title,
  data,
  dateField,
  metricOptions,
  defaultMetric,
  defaultGranularity = 'month',
}) => {
  const [granularity, setGranularity] = useState<Granularity>(defaultGranularity);
  const [metricValue, setMetricValue] = useState(defaultMetric ?? metricOptions[0]?.value);

  const metric = metricOptions.find((m) => m.value === metricValue) ?? metricOptions[0];

  const chartData = useMemo(
    () => groupByPeriod(data, { dateField, granularity, metric }),
    [data, dateField, granularity, metric],
  );

  return (
    <View style={styles.card}>
      <Text style={styles.cardTitle}>{title}</Text>
      <SegmentedToggle options={PERIOD_OPTIONS} value={granularity} onChange={setGranularity} variant="light" />
      <Dropdown
        options={metricOptions.map(({ value, label }) => ({ value, label }))}
        value={metricValue}
        onChange={setMetricValue}
        variant="light"
      />
      <BarChart
        data={chartData}
        barColor={colors.accent}
        yLabelFormatter={(v) => `${formatNumber(v, metric.decimals ?? 0)}${metric.suffix ?? ''}`}
      />
    </View>
  );
};

const styles = StyleSheet.create({
  card: {
    backgroundColor: colors.primaryDark,
    borderRadius: radius.md,
    padding: spacing.md,
    gap: spacing.sm,
  },
  cardTitle: {
    color: colors.white,
    fontSize: fontSize.base,
    fontWeight: fontWeight.semibold,
  },
});

export default TimeSeriesChartCard;
