import { Ionicons } from '@expo/vector-icons';
import React from 'react';
import { StyleSheet, Text, View } from 'react-native';

import { colors, fontSize, fontWeight, radius, spacing } from '../../theme/theme';

export interface StatCardData {
  key: string;
  icon: keyof typeof Ionicons.glyphMap;
  value: string;
  label: string;
}

const StatCard: React.FC<{ stat: StatCardData }> = ({ stat }) => (
  <View style={styles.card}>
    <Ionicons name={stat.icon} size={20} color={colors.accent} />
    <Text style={styles.value} numberOfLines={1} adjustsFontSizeToFit>
      {stat.value}
    </Text>
    <Text style={styles.label} numberOfLines={2}>
      {stat.label}
    </Text>
  </View>
);

const styles = StyleSheet.create({
  card: {
    flexBasis: '48%',
    flexGrow: 1,
    minWidth: 0,
    backgroundColor: colors.primaryDark,
    borderRadius: radius.md,
    padding: spacing.md,
    gap: spacing.xxs,
    alignItems: 'center',
  },
  value: {
    color: colors.white,
    fontSize: fontSize.xxl,
    fontWeight: fontWeight.bold,
  },
  label: {
    color: colors.grayMedium,
    fontSize: fontSize.xs,
    fontWeight: fontWeight.medium,
    textAlign: 'center',
  },
});

export default StatCard;
