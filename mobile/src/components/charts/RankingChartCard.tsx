import React, { useMemo, useState } from 'react';
import { StyleSheet, Text, View } from 'react-native';

import Dropdown from '../common/Dropdown';
import { colors, fontSize, fontWeight, radius, spacing } from '../../theme/theme';
import { type DimensionOption, type MetricOption, groupByDimension } from '../../utils/chartData';
import { formatNumber } from '../../utils/format';
import TopChart from './TopChart';

interface RankingChartCardProps {
  title: string;
  data: any[];
  dimensionOptions: DimensionOption[];
  metricOptions: MetricOption[];
  defaultDimension?: string;
  defaultMetric?: string;
  topN?: number;
}

/**
 * Self-contained "chart card": title, dimension + metric dropdowns, and the
 * ranking bar chart itself, with all card/control styling baked in. Every
 * page's Charts tab should render this rather than re-assembling the same
 * layout — see mobile/CLAUDE.md's "chart cards" convention.
 */
const RankingChartCard: React.FC<RankingChartCardProps> = ({
  title,
  data,
  dimensionOptions,
  metricOptions,
  defaultDimension,
  defaultMetric,
  topN = 10,
}) => {
  const [dimensionValue, setDimensionValue] = useState(defaultDimension ?? dimensionOptions[0]?.value);
  const [metricValue, setMetricValue] = useState(defaultMetric ?? metricOptions[0]?.value);

  const dimension = dimensionOptions.find((d) => d.value === dimensionValue) ?? dimensionOptions[0];
  const metric = metricOptions.find((m) => m.value === metricValue) ?? metricOptions[0];

  const rankedItems = useMemo(
    () =>
      groupByDimension(data, {
        dimensionField: dimension.field,
        metric,
        topN,
        delimiter: dimension.delimiter,
      }),
    [data, dimension, metric, topN],
  );

  return (
    <View style={styles.card}>
      <Text style={styles.cardTitle}>{title}</Text>
      <View style={styles.controlsRow}>
        <View style={styles.controlItem}>
          <Dropdown
            options={dimensionOptions.map(({ value, label }) => ({ value, label }))}
            value={dimensionValue}
            onChange={setDimensionValue}
            variant="light"
          />
        </View>
        <View style={styles.controlItem}>
          <Dropdown
            options={metricOptions.map(({ value, label }) => ({ value, label }))}
            value={metricValue}
            onChange={setMetricValue}
            variant="light"
          />
        </View>
      </View>
      <TopChart
        data={rankedItems}
        valueFormatter={(v) => `${formatNumber(v, metric.decimals ?? 0)}${metric.suffix ?? ''}`}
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
  controlsRow: {
    flexDirection: 'row',
    gap: spacing.xs,
  },
  controlItem: {
    flex: 1,
  },
});

export default RankingChartCard;
