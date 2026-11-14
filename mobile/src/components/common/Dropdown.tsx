import { Ionicons } from '@expo/vector-icons';
import React, { useState } from 'react';
import { FlatList, Modal, Pressable, StyleSheet, Text, View } from 'react-native';

import { colors, fontSize, fontWeight, radius, spacing } from '../../theme/theme';

export interface DropdownOption<T extends string> {
  value: T;
  label: string;
}

interface DropdownProps<T extends string> {
  options: DropdownOption<T>[];
  value: T;
  onChange: (value: T) => void;
  /** 'light' gives the trigger a whitish background — used to make controls stand out against a dark card. */
  variant?: 'dark' | 'light';
}

function Dropdown<T extends string>({ options, value, onChange, variant = 'dark' }: DropdownProps<T>) {
  const [open, setOpen] = useState(false);
  const selected = options.find((o) => o.value === value);
  const isLight = variant === 'light';

  return (
    <>
      <Pressable style={[styles.trigger, isLight && styles.triggerLight]} onPress={() => setOpen(true)}>
        <Text style={[styles.triggerText, isLight && styles.triggerTextLight]} numberOfLines={1}>
          {selected?.label ?? 'Select…'}
        </Text>
        <Ionicons name="chevron-down" size={16} color={isLight ? colors.primary : colors.grayMedium} />
      </Pressable>

      <Modal visible={open} transparent animationType="fade" onRequestClose={() => setOpen(false)}>
        <Pressable style={styles.overlay} onPress={() => setOpen(false)}>
          <Pressable style={styles.sheet} onPress={(e) => e.stopPropagation()}>
            <FlatList
              data={options}
              keyExtractor={(item) => item.value}
              style={styles.list}
              renderItem={({ item }) => {
                const active = item.value === value;
                return (
                  <Pressable
                    style={[styles.option, active && styles.optionActive]}
                    onPress={() => {
                      onChange(item.value);
                      setOpen(false);
                    }}
                  >
                    <Text style={[styles.optionText, active && styles.optionTextActive]}>
                      {item.label}
                    </Text>
                    {active && <Ionicons name="checkmark" size={18} color={colors.accent} />}
                  </Pressable>
                );
              }}
            />
          </Pressable>
        </Pressable>
      </Modal>
    </>
  );
}

const styles = StyleSheet.create({
  trigger: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: spacing.xs,
    paddingHorizontal: spacing.sm,
    paddingVertical: spacing.xs,
    borderRadius: radius.sm,
    backgroundColor: colors.primaryDark,
  },
  triggerLight: {
    backgroundColor: colors.primaryLight,
  },
  triggerText: {
    flex: 1,
    color: colors.white,
    fontSize: fontSize.sm,
    fontWeight: fontWeight.medium,
  },
  triggerTextLight: {
    color: colors.primary,
  },
  overlay: {
    flex: 1,
    backgroundColor: 'rgba(0, 0, 0, 0.5)',
    justifyContent: 'center',
    padding: spacing.xl,
  },
  sheet: {
    backgroundColor: colors.backgroundDark,
    borderRadius: radius.md,
    maxHeight: '70%',
    borderWidth: 1,
    borderColor: colors.primaryDark,
  },
  list: {
    flexGrow: 0,
  },
  option: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.sm,
    borderBottomWidth: StyleSheet.hairlineWidth,
    borderBottomColor: colors.primaryDark,
  },
  optionActive: {
    backgroundColor: colors.primaryDark,
  },
  optionText: {
    color: colors.grayLight,
    fontSize: fontSize.sm,
  },
  optionTextActive: {
    color: colors.white,
    fontWeight: fontWeight.semibold,
  },
});

export default Dropdown;
