import { Ionicons } from '@expo/vector-icons';
import React from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';

import { colors, fontSize, fontWeight, radius, spacing } from '../../theme/theme';

export interface SegmentedToggleOption<T extends string> {
  value: T;
  label: string;
  icon?: keyof typeof Ionicons.glyphMap;
}

interface SegmentedToggleProps<T extends string> {
  options: SegmentedToggleOption<T>[];
  value: T;
  onChange: (value: T) => void;
  /** 'light' gives the track a whitish background — used to make controls stand out against a dark card. */
  variant?: 'dark' | 'light';
}

function SegmentedToggle<T extends string>({ options, value, onChange, variant = 'dark' }: SegmentedToggleProps<T>) {
  const isLight = variant === 'light';

  return (
    <View style={[styles.track, isLight && styles.trackLight]}>
      {options.map((option) => {
        const active = option.value === value;
        return (
          <Pressable
            key={option.value}
            onPress={() => onChange(option.value)}
            style={[styles.segment, isLight && styles.segmentLight, active && styles.segmentActive]}
          >
            {option.icon && (
              <Ionicons
                name={option.icon}
                size={14}
                color={active ? colors.white : isLight ? colors.primary : colors.grayMedium}
              />
            )}
            <Text style={[styles.label, isLight && styles.labelLight, active && styles.labelActive]}>
              {option.label}
            </Text>
          </Pressable>
        );
      })}
    </View>
  );
}

const styles = StyleSheet.create({
  track: {
    flexDirection: 'row',
    backgroundColor: colors.primaryDark,
    borderRadius: radius.pill,
    padding: 3,
    gap: 3,
  },
  segment: {
    flex: 1,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 6,
    paddingVertical: spacing.xs,
    borderRadius: radius.pill,
  },
  segmentActive: {
    backgroundColor: colors.accent,
  },
  trackLight: {
    backgroundColor: colors.primaryLight,
    borderRadius: radius.sm,
  },
  segmentLight: {
    borderRadius: radius.sm,
  },
  label: {
    color: colors.grayMedium,
    fontSize: fontSize.sm,
    fontWeight: fontWeight.semibold,
  },
  labelLight: {
    color: colors.primary,
  },
  labelActive: {
    color: colors.white,
  },
});

export default SegmentedToggle;
