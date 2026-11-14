import React from 'react';
import { StyleSheet, Text, View } from 'react-native';

import { colors, fontSize, fontWeight, radius, spacing } from '../../theme/theme';
import type { RankPoint } from '../../utils/chartData';

interface TopChartProps {
  data: RankPoint[];
  barColor?: string;
  emptyLabel?: string;
  valueFormatter?: (value: number) => string;
}

const TopChart: React.FC<TopChartProps> = ({
  data,
  barColor = colors.accent,
  emptyLabel = 'No data yet.',
  valueFormatter,
}) => {
  if (data.length === 0) {
    return (
      <View style={styles.empty}>
        <Text style={styles.emptyText}>{emptyLabel}</Text>
      </View>
    );
  }

  const maxValue = Math.max(...data.map((item) => item.value), 0);

  return (
    <View style={styles.container}>
      {data.map((item) => {
        const widthPct = maxValue > 0 ? (item.value / maxValue) * 100 : 0;
        return (
          <View key={item.label} style={styles.row}>
            <Text style={styles.label} numberOfLines={1}>
              {item.label}
            </Text>
            <View style={styles.track}>
              <View style={[styles.bar, { width: `${widthPct}%`, backgroundColor: barColor }]} />
            </View>
            <Text style={styles.value} numberOfLines={1}>
              {valueFormatter ? valueFormatter(item.value) : String(item.value)}
            </Text>
          </View>
        );
      })}
    </View>
  );
};

const styles = StyleSheet.create({
  container: {
    gap: spacing.sm,
  },
  row: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: spacing.xs,
  },
  label: {
    width: 90,
    color: colors.grayLight,
    fontSize: fontSize.xs,
    fontWeight: fontWeight.medium,
  },
  track: {
    flex: 1,
    height: 14,
    borderRadius: radius.sm,
    backgroundColor: colors.primaryDark,
    overflow: 'hidden',
  },
  bar: {
    height: '100%',
    borderRadius: radius.sm,
  },
  value: {
    width: 60,
    textAlign: 'right',
    color: colors.white,
    fontSize: fontSize.xs,
    fontWeight: fontWeight.semibold,
  },
  empty: {
    alignItems: 'center',
    justifyContent: 'center',
    paddingVertical: spacing.lg,
  },
  emptyText: {
    color: colors.grayMedium,
    fontSize: fontSize.sm,
  },
});

export default TopChart;
