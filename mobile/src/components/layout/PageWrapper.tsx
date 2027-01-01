import React, { useState } from 'react';
import { RefreshControl, ScrollView, StyleSheet, View } from 'react-native';
import { SafeAreaView, useSafeAreaInsets } from 'react-native-safe-area-context';

import { colors, navHeight, spacing } from '../../theme/theme';

interface PageWrapperProps {
  children: React.ReactNode;
  scroll?: boolean;
  // Docked at the bottom of the screen, clear of the home-indicator safe
  // area — used for each page's own content/stats/charts section tabs.
  bottomBar?: React.ReactNode;
  // Enables pull-to-refresh (scrolling pages only).
  onRefresh?: () => Promise<void>;
}

const PageWrapper: React.FC<PageWrapperProps> = ({ children, scroll = true, bottomBar, onRefresh }) => {
  const insets = useSafeAreaInsets();
  const [refreshing, setRefreshing] = useState(false);

  const handleRefresh = async () => {
    setRefreshing(true);
    try {
      await onRefresh?.();
    } finally {
      setRefreshing(false);
    }
  };

  return (
    // No 'top' edge: every screen using this wrapper already sits under a
    // native stack header, which already accounts for the safe area — adding
    // it here too doubles the gap between the header and page content.
    <SafeAreaView style={styles.safe} edges={[]}>
      {scroll ? (
        <ScrollView
          contentContainerStyle={styles.scrollContent}
          refreshControl={
            onRefresh && (
              <RefreshControl refreshing={refreshing} onRefresh={handleRefresh} tintColor={colors.white} />
            )
          }
        >
          <View style={styles.inner}>{children}</View>
        </ScrollView>
      ) : (
        <View style={styles.fill}>{children}</View>
      )}
      {bottomBar && (
        <View style={[styles.bottomBar, { paddingBottom: Math.max(insets.bottom, spacing.xs) }]}>
          {bottomBar}
        </View>
      )}
    </SafeAreaView>
  );
};

const styles = StyleSheet.create({
  safe: {
    flex: 1,
    backgroundColor: colors.backgroundDark,
  },
  scrollContent: {
    padding: spacing.md,
    paddingBottom: spacing.xxl,
  },
  inner: {
    gap: spacing.md,
  },
  fill: {
    flex: 1,
  },
  bottomBar: {
    minHeight: navHeight,
    justifyContent: 'center',
    backgroundColor: colors.backgroundDark,
    borderTopWidth: 1,
    borderTopColor: colors.primaryDark,
    paddingHorizontal: spacing.md,
    paddingTop: spacing.xs,
  },
});

export default PageWrapper;
