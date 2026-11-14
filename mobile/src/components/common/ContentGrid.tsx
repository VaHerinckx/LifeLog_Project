import { Ionicons } from '@expo/vector-icons';
import React, { useCallback, useMemo } from 'react';
import { FlatList, Pressable, StyleSheet, Text, View } from 'react-native';

import { colors, fontSize, radius, spacing } from '../../theme/theme';

// Module scope: an inline `() => <View/>` would be a NEW component type each
// render, unmounting and remounting every separator.
const ItemSeparator: React.FC = () => <View style={{ height: spacing.sm }} />;

export type ViewMode = 'grid' | 'list';

interface ContentGridProps<T> {
  items: T[];
  viewMode: ViewMode;
  onViewModeChange: (mode: ViewMode) => void;
  keyExtractor: (item: T, index: number) => string;
  renderItem: (item: T, viewMode: ViewMode) => React.ReactElement;
  emptyLabel?: string;
  numColumns?: number;
  ListHeaderComponent?: React.ReactElement;
  toolbarLeft?: React.ReactNode;
}

function ContentGrid<T>({
  items,
  viewMode,
  onViewModeChange,
  keyExtractor,
  renderItem,
  emptyLabel = 'No items to show.',
  numColumns = 2,
  ListHeaderComponent,
  toolbarLeft,
}: ContentGridProps<T>) {
  // Stable per (renderItem, viewMode) so FlatList rows aren't all re-rendered
  // when unrelated parent state changes.
  const renderRow = useCallback(
    ({ item }: { item: T }) => renderItem(item, viewMode),
    [renderItem, viewMode],
  );

  const emptyComponent = useMemo(
    () => (
      <View style={styles.empty}>
        <Text style={styles.emptyText}>{emptyLabel}</Text>
      </View>
    ),
    [emptyLabel],
  );

  return (
    <View style={styles.container}>
      <View style={styles.toolbar}>
        <View style={styles.toolbarLeft}>{toolbarLeft}</View>
        <View style={styles.toggleRow}>
          <Pressable
            onPress={() => onViewModeChange('grid')}
            style={[styles.toggleBtn, viewMode === 'grid' && styles.toggleBtnActive]}
            hitSlop={6}
          >
            <Ionicons
              name="grid"
              size={14}
              color={viewMode === 'grid' ? colors.white : colors.grayMedium}
            />
          </Pressable>
          <Pressable
            onPress={() => onViewModeChange('list')}
            style={[styles.toggleBtn, viewMode === 'list' && styles.toggleBtnActive]}
            hitSlop={6}
          >
            <Ionicons
              name="list"
              size={16}
              color={viewMode === 'list' ? colors.white : colors.grayMedium}
            />
          </Pressable>
        </View>
      </View>

      <FlatList
        key={viewMode}
        data={items}
        keyExtractor={keyExtractor}
        numColumns={viewMode === 'grid' ? numColumns : 1}
        columnWrapperStyle={viewMode === 'grid' ? styles.gridRow : undefined}
        contentContainerStyle={styles.list}
        ItemSeparatorComponent={ItemSeparator}
        renderItem={renderRow}
        ListHeaderComponent={ListHeaderComponent}
        ListEmptyComponent={emptyComponent}
        initialNumToRender={12}
        windowSize={7}
        removeClippedSubviews
      />
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
  },
  toolbar: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: spacing.md,
    paddingBottom: spacing.xs,
  },
  toolbarLeft: {
    flex: 1,
  },
  toggleRow: {
    flexDirection: 'row',
    gap: 4,
  },
  toggleBtn: {
    width: 26,
    height: 26,
    borderRadius: radius.sm,
    backgroundColor: colors.primaryDark,
    justifyContent: 'center',
    alignItems: 'center',
  },
  toggleBtnActive: {
    backgroundColor: colors.accent,
  },
  list: {
    paddingHorizontal: spacing.md,
    paddingBottom: spacing.xxl,
  },
  gridRow: {
    gap: spacing.sm,
  },
  empty: {
    padding: spacing.xl,
    alignItems: 'center',
  },
  emptyText: {
    color: colors.grayMedium,
    fontSize: fontSize.sm,
  },
});

export default ContentGrid;
