import { Ionicons } from '@expo/vector-icons';
import React, { useCallback, useMemo, useState } from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';

import type { FilterPanelProps } from '../../hooks/useFilters';
import { colors, fontSize, fontWeight, radius, spacing } from '../../theme/theme';
import {
  countActiveFilters,
  getDateFieldBounds,
  getDefaultFilterState,
  getFilterOptions,
  type DateRangeValue,
  type FilterState,
} from '../../utils/filterUtils';

import DateRangeFilter from './DateRangeFilter';
import FilterChipGroup from './FilterChipGroup';
import FilterModal from './FilterModal';

/**
 * Presentational filter trigger + modal. Filter state lives in useFilters
 * (hooks/useFilters.ts), which computes the filtered rows synchronously —
 * pages spread its `panelProps` here.
 */
function FilteringPanel<T extends Record<string, any>>({
  data,
  configs,
  filters,
  onFiltersStateChange,
}: FilterPanelProps<T>) {
  const [modalVisible, setModalVisible] = useState(false);
  // Latched on first open: option lists and date bounds scan the whole
  // dataset (every artist/track/album for music), so don't pay that cost on
  // data load — only once the modal is actually used.
  const [optionsNeeded, setOptionsNeeded] = useState(false);

  const activeCount = useMemo(() => countActiveFilters(configs, filters), [configs, filters]);

  const optionsByKey = useMemo(() => {
    const map: Record<string, string[]> = {};
    if (!optionsNeeded) return map;
    configs.forEach((config) => {
      if (config.type !== 'daterange') {
        map[config.key] = getFilterOptions(data, config);
      }
    });
    return map;
  }, [optionsNeeded, data, configs]);

  const dateBoundsByKey = useMemo(() => {
    const map: Record<string, { min: Date; max: Date } | null> = {};
    if (!optionsNeeded) return map;
    configs.forEach((config) => {
      if (config.type === 'daterange') {
        map[config.key] = getDateFieldBounds(data, config);
      }
    });
    return map;
  }, [optionsNeeded, data, configs]);

  const openModal = useCallback(() => {
    setOptionsNeeded(true);
    setModalVisible(true);
  }, []);

  const closeModal = useCallback(() => setModalVisible(false), []);

  const setFilterValue = useCallback(
    (key: string, value: FilterState[string]) =>
      onFiltersStateChange((prev) => ({ ...prev, [key]: value })),
    [onFiltersStateChange],
  );

  const clearAll = useCallback(() => {
    // No state change when nothing is active — keeps the filtered array's
    // identity and skips a pointless re-filter.
    onFiltersStateChange((prev) =>
      countActiveFilters(configs, prev) === 0 ? prev : getDefaultFilterState(configs),
    );
  }, [configs, onFiltersStateChange]);

  return (
    <>
      <Pressable
        style={[styles.trigger, activeCount > 0 && styles.triggerActive]}
        onPress={openModal}
      >
        <Ionicons
          name="filter-outline"
          size={14}
          color={activeCount > 0 ? colors.white : colors.grayMedium}
        />
        <Text style={[styles.triggerText, activeCount > 0 && styles.triggerTextActive]}>Filters</Text>
        {activeCount > 0 && (
          <View style={styles.badge}>
            <Text style={styles.badgeText}>{activeCount}</Text>
          </View>
        )}
      </Pressable>

      <FilterModal visible={modalVisible} onClose={closeModal} onClear={clearAll}>
        {configs.map((config) => {
          if (config.type === 'daterange') {
            return (
              <DateRangeFilter
                key={config.key}
                label={config.label}
                value={filters[config.key] as DateRangeValue}
                onChange={(value) => setFilterValue(config.key, value)}
                minDate={dateBoundsByKey[config.key]?.min ?? null}
                maxDate={dateBoundsByKey[config.key]?.max ?? null}
              />
            );
          }

          return (
            <FilterChipGroup
              key={config.key}
              label={config.label}
              options={optionsByKey[config.key] ?? []}
              value={filters[config.key] as string[]}
              onChange={(value) => setFilterValue(config.key, value)}
            />
          );
        })}
      </FilterModal>
    </>
  );
}

const styles = StyleSheet.create({
  trigger: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 4,
    paddingHorizontal: spacing.sm,
    paddingVertical: 6,
    borderRadius: radius.pill,
    backgroundColor: colors.primaryDark,
    alignSelf: 'flex-start',
  },
  triggerActive: {
    backgroundColor: colors.accent,
  },
  triggerText: {
    color: colors.grayMedium,
    fontSize: fontSize.xs,
    fontWeight: fontWeight.semibold,
  },
  triggerTextActive: {
    color: colors.white,
  },
  badge: {
    backgroundColor: colors.white,
    borderRadius: radius.pill,
    minWidth: 16,
    height: 16,
    paddingHorizontal: 4,
    alignItems: 'center',
    justifyContent: 'center',
  },
  badgeText: {
    color: colors.accent,
    fontSize: 10,
    fontWeight: fontWeight.bold,
  },
});

export default FilteringPanel;
