import { StyleSheet } from 'react-native';

import { colors, fontSize, fontWeight, spacing } from '../theme/theme';

/**
 * Shared styles for the content-list pages (Reading/Health/Music/Finance/Movies/
 * Nutrition): the filter row above the list, and the "N of M items" count text
 * in the list toolbar. One definition so a spacing/color tweak applies everywhere.
 */
export const pageListStyles = StyleSheet.create({
  filterRow: {
    paddingHorizontal: spacing.md,
    paddingBottom: spacing.sm,
  },
  countText: {
    color: colors.grayMedium,
    fontSize: fontSize.xs,
    fontWeight: fontWeight.medium,
  },
});
