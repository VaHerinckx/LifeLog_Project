import DateTimePicker, { type DateTimePickerEvent } from '@react-native-community/datetimepicker';
import React, { useState } from 'react';
import { Platform, Pressable, StyleSheet, Text, View } from 'react-native';

import { colors, fontSize, fontWeight, radius, spacing } from '../../theme/theme';
import { formatDate } from '../../utils/format';
import type { DateRangeValue } from '../../utils/filterUtils';

interface DateRangeFilterProps {
  label: string;
  value: DateRangeValue;
  onChange: (value: DateRangeValue) => void;
  minDate: Date | null;
  maxDate: Date | null;
}

type ActivePicker = 'start' | 'end' | null;

const pickerDisplay = Platform.select({ ios: 'inline' as const, default: 'default' as const });

// minDate/maxDate come from the loaded dataset and can flip from null to real
// values (or shift) while a picker is already open — e.g. if the user taps
// From/To before the data fetch resolves. Native iOS crashes the whole app
// if the picker's value ever falls outside its own minimumDate/maximumDate,
// so every value shown to the picker must be clamped into the current bounds.
const clampDate = (date: Date, min: Date | null, max: Date | null): Date => {
  if (min && date < min) return min;
  if (max && date > max) return max;
  return date;
};

const DateRangeFilter: React.FC<DateRangeFilterProps> = ({ label, value, onChange, minDate, maxDate }) => {
  const [activePicker, setActivePicker] = useState<ActivePicker>(null);
  const hasSelection = Boolean(value.startDate || value.endDate);

  const startMax = value.endDate ?? maxDate ?? null;
  const endMin = value.startDate ?? minDate ?? null;
  const startValue = clampDate(value.startDate ?? minDate ?? new Date(), minDate, startMax);
  const endValue = clampDate(value.endDate ?? maxDate ?? new Date(), endMin, maxDate);

  const handleChange = (which: 'start' | 'end') => (event: DateTimePickerEvent, date?: Date) => {
    // Android's picker is a native dialog that dismisses itself on every
    // change; iOS's inline calendar stays mounted and fires onChange while
    // scrubbing the month/year wheel, so closing on every change there would
    // dismiss the picker before the user finishes picking a day.
    if (Platform.OS !== 'ios') setActivePicker(null);
    if (event.type === 'dismissed' || !date) return;
    onChange(which === 'start' ? { ...value, startDate: date } : { ...value, endDate: date });
  };

  return (
    <View style={styles.section}>
      <Text style={styles.label}>{label}</Text>
      <View style={styles.row}>
        <Pressable style={styles.bound} onPress={() => setActivePicker('start')}>
          <Text style={styles.boundLabel}>From</Text>
          <Text style={styles.boundValue}>{formatDate(startValue)}</Text>
        </Pressable>
        <Pressable style={styles.bound} onPress={() => setActivePicker('end')}>
          <Text style={styles.boundLabel}>To</Text>
          <Text style={styles.boundValue}>{formatDate(endValue)}</Text>
        </Pressable>
        <Pressable
          style={styles.clearBtn}
          disabled={!hasSelection}
          onPress={() => onChange({ startDate: null, endDate: null })}
        >
          <Text style={[styles.clearText, hasSelection && styles.clearTextActive]}>Clear</Text>
        </Pressable>
      </View>

      {activePicker === 'start' && (
        <View style={Platform.OS === 'ios' && styles.pickerContainer}>
          <DateTimePicker
            value={startValue}
            mode="date"
            display={pickerDisplay}
            minimumDate={minDate ?? undefined}
            maximumDate={startMax ?? undefined}
            onChange={handleChange('start')}
            themeVariant="light"
            accentColor={colors.accent}
          />
          {Platform.OS === 'ios' && (
            <Pressable style={styles.closeBtn} onPress={() => setActivePicker(null)}>
              <Text style={styles.closeText}>Close</Text>
            </Pressable>
          )}
        </View>
      )}
      {activePicker === 'end' && (
        <View style={Platform.OS === 'ios' && styles.pickerContainer}>
          <DateTimePicker
            value={endValue}
            mode="date"
            display={pickerDisplay}
            minimumDate={endMin ?? undefined}
            maximumDate={maxDate ?? undefined}
            onChange={handleChange('end')}
            themeVariant="light"
            accentColor={colors.accent}
          />
          {Platform.OS === 'ios' && (
            <Pressable style={styles.closeBtn} onPress={() => setActivePicker(null)}>
              <Text style={styles.closeText}>Close</Text>
            </Pressable>
          )}
        </View>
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
  row: {
    flexDirection: 'row',
    gap: spacing.xs,
    alignItems: 'center',
  },
  bound: {
    flex: 1,
    backgroundColor: colors.grayLight,
    borderRadius: radius.sm,
    paddingHorizontal: spacing.sm,
    paddingVertical: spacing.xs,
  },
  boundLabel: {
    color: colors.backgroundDark,
    fontSize: 10,
  },
  boundValue: {
    color: colors.backgroundDark,
    fontSize: fontSize.sm,
    fontWeight: fontWeight.medium,
  },
  clearBtn: {
    paddingHorizontal: spacing.xs,
    paddingVertical: spacing.xs,
  },
  clearText: {
    color: colors.grayMedium,
    fontSize: fontSize.xs,
    fontWeight: fontWeight.semibold,
  },
  clearTextActive: {
    color: colors.accent,
  },
  pickerContainer: {
    backgroundColor: colors.grayLight,
    borderRadius: radius.md,
    padding: spacing.xs,
    marginTop: spacing.xs,
    overflow: 'hidden',
  },
  closeBtn: {
    alignSelf: 'flex-end',
    paddingHorizontal: spacing.sm,
    paddingVertical: spacing.xs,
  },
  closeText: {
    color: colors.accent,
    fontSize: fontSize.sm,
    fontWeight: fontWeight.semibold,
  },
});

export default DateRangeFilter;
