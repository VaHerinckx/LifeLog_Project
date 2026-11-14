import { Ionicons } from '@expo/vector-icons';
import React from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';

import type { Category } from '../../../navigation/categories';
import { colors, fontSize, fontWeight, radius, spacing } from '../../../theme/theme';
import { formatRelativeTime } from '../../../utils/format';

interface CategoryCardProps {
  category: Category;
  lastRefresh: string | undefined;
  trackingLoading: boolean;
  onPress: () => void;
}

const CategoryCard: React.FC<CategoryCardProps> = ({ category, lastRefresh, trackingLoading, onPress }) => (
  <Pressable
    style={({ pressed }) => [styles.card, { borderLeftColor: category.color, opacity: pressed ? 0.7 : 1 }]}
    onPress={onPress}
  >
    <View style={styles.titleRow}>
      <Text style={[styles.title, { color: category.color }]}>{category.label}</Text>
      <Ionicons name={category.icon} size={fontSize.lg} color={category.color} style={styles.titleIcon} />
    </View>
    {category.description && <Text style={styles.description}>{category.description}</Text>}

    <View style={styles.footer}>
      {trackingLoading ? (
        <Text style={styles.footerText}>Checking for updates…</Text>
      ) : lastRefresh ? (
        <>
          <Ionicons name="time-outline" size={12} color={colors.grayMedium} />
          <Text style={styles.footerText}>Updated {formatRelativeTime(lastRefresh)}</Text>
        </>
      ) : null}
    </View>
  </Pressable>
);

const styles = StyleSheet.create({
  card: {
    flexBasis: '47%',
    flexGrow: 1,
    backgroundColor: colors.primaryDark,
    borderRadius: radius.md,
    padding: spacing.lg,
    borderLeftWidth: 4,
    gap: spacing.xxs,
  },
  titleRow: {
    flexDirection: 'row',
    alignItems: 'center',
  },
  title: {
    fontSize: fontSize.lg,
    fontWeight: fontWeight.semibold,
  },
  titleIcon: {
    marginLeft: spacing.xs,
  },
  description: {
    color: colors.grayMedium,
    fontSize: fontSize.xs,
  },
  footer: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: spacing.xxs,
    marginTop: spacing.sm,
    minHeight: fontSize.xs + 2,
  },
  footerText: {
    color: colors.grayMedium,
    fontSize: fontSize.xs,
  },
});

export default CategoryCard;
