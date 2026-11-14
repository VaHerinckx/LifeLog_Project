import React from 'react';
import { StyleSheet, View } from 'react-native';

import { spacing } from '../../theme/theme';
import StatCard, { type StatCardData } from './StatCard';

const StatsGrid: React.FC<{ stats: StatCardData[] }> = ({ stats }) => (
  <View style={styles.grid}>
    {stats.map((stat) => (
      <StatCard key={stat.key} stat={stat} />
    ))}
  </View>
);

const styles = StyleSheet.create({
  grid: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: spacing.sm,
    padding: spacing.md,
  },
});

export default StatsGrid;
