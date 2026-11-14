import React from 'react';
import { ScrollView, StyleSheet } from 'react-native';

import { spacing } from '../../theme/theme';

/** Standard scrollable container for a page's Charts tab — one or more chart cards, stacked. */
const ChartsScrollView: React.FC<{ children: React.ReactNode }> = ({ children }) => (
  <ScrollView contentContainerStyle={styles.container}>{children}</ScrollView>
);

const styles = StyleSheet.create({
  container: {
    padding: spacing.md,
    paddingBottom: spacing.xxl,
    gap: spacing.sm,
  },
});

export default ChartsScrollView;
