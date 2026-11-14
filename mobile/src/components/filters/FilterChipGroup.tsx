import React, { useMemo, useState } from 'react';
import { Pressable, StyleSheet, Text, TextInput, View } from 'react-native';

import { colors, fontSize, fontWeight, radius, spacing } from '../../theme/theme';

interface FilterChipGroupProps {
  label: string;
  options: string[];
  value: string[];
  onChange: (value: string[]) => void;
}

const SEARCH_THRESHOLD = 20;
const COLLAPSE_THRESHOLD = 20;

const FilterChipGroup: React.FC<FilterChipGroupProps> = ({ label, options, value, onChange }) => {
  const [search, setSearch] = useState('');
  const [expanded, setExpanded] = useState(false);

  const toggle = (option: string) => {
    onChange(value.includes(option) ? value.filter((v) => v !== option) : [...value, option]);
  };

  const showSearch = options.length > SEARCH_THRESHOLD;
  const isSearching = showSearch && search.trim().length > 0;

  const matchingOptions = useMemo(() => {
    if (!isSearching) return options;
    const query = search.trim().toLowerCase();
    return options.filter((option) => option.toLowerCase().includes(query));
  }, [options, isSearching, search]);

  // Collapse long lists by default so a filter you don't plan to use doesn't
  // force a lot of scrolling before you reach the ones below it. Active
  // search results are never collapsed — you're already narrowing down.
  const shouldCollapse = matchingOptions.length > COLLAPSE_THRESHOLD && !expanded && !isSearching;
  const displayedOptions = shouldCollapse ? matchingOptions.slice(0, COLLAPSE_THRESHOLD) : matchingOptions;
  const hiddenCount = matchingOptions.length - displayedOptions.length;

  if (options.length === 0) return null;

  return (
    <View style={styles.section}>
      <Text style={styles.label}>{label}</Text>

      {showSearch && (
        <TextInput
          value={search}
          onChangeText={setSearch}
          placeholder={`Search ${label.toLowerCase()}…`}
          placeholderTextColor={colors.grayMedium}
          style={styles.searchInput}
          autoCapitalize="none"
          autoCorrect={false}
          clearButtonMode="while-editing"
        />
      )}

      <View style={styles.chipRow}>
        {displayedOptions.map((option) => {
          const active = value.includes(option);
          return (
            <Pressable
              key={option}
              onPress={() => toggle(option)}
              style={[styles.chip, active && styles.chipActive]}
            >
              <Text style={[styles.chipText, active && styles.chipTextActive]}>{option}</Text>
            </Pressable>
          );
        })}
        {matchingOptions.length === 0 && <Text style={styles.noResults}>No matches.</Text>}
      </View>

      {hiddenCount > 0 && (
        <Pressable onPress={() => setExpanded(true)}>
          <Text style={styles.expandText}>Show {hiddenCount} more…</Text>
        </Pressable>
      )}
      {expanded && matchingOptions.length > COLLAPSE_THRESHOLD && (
        <Pressable onPress={() => setExpanded(false)}>
          <Text style={styles.expandText}>Show less</Text>
        </Pressable>
      )}
    </View>
  );
};

const styles = StyleSheet.create({
  section: {
    gap: spacing.xs,
  },
  label: {
    color: colors.white,
    fontSize: fontSize.sm,
    fontWeight: fontWeight.semibold,
  },
  searchInput: {
    backgroundColor: colors.primaryDark,
    borderRadius: radius.sm,
    paddingHorizontal: spacing.sm,
    paddingVertical: 8,
    color: colors.white,
    fontSize: fontSize.sm,
  },
  chipRow: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: spacing.xs,
  },
  chip: {
    paddingHorizontal: spacing.sm,
    paddingVertical: 6,
    borderRadius: radius.pill,
    backgroundColor: colors.grayLight,
  },
  chipActive: {
    backgroundColor: colors.accent,
  },
  chipText: {
    color: colors.backgroundDark,
    fontSize: fontSize.xs,
    fontWeight: fontWeight.medium,
  },
  chipTextActive: {
    color: colors.white,
  },
  noResults: {
    color: colors.grayMedium,
    fontSize: fontSize.xs,
  },
  expandText: {
    color: colors.accent,
    fontSize: fontSize.xs,
    fontWeight: fontWeight.semibold,
  },
});

export default FilterChipGroup;
