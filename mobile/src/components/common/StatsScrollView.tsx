import React from 'react';
import { ScrollView, StyleSheet } from 'react-native';

import { spacing } from '../../theme/theme';

/** Standard scrollable container for a page's Stats tab — mirrors ChartsScrollView. */
const StatsScrollView: React.FC<{ children: React.ReactNode }> = ({ children }) => (
  <ScrollView contentContainerStyle={styles.container}>{children}</ScrollView>
);

const styles = StyleSheet.create({
  container: {
    paddingBottom: spacing.xxl,
  },
});

export default StatsScrollView;
