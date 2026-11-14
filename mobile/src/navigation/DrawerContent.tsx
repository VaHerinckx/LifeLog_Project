import { Ionicons } from '@expo/vector-icons';
import { DrawerContentScrollView, type DrawerContentComponentProps } from '@react-navigation/drawer';
import React from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';

import { colors, fontSize, fontWeight, radius, spacing } from '../theme/theme';

import { CATEGORIES } from './categories';

const DrawerContent: React.FC<DrawerContentComponentProps> = ({ navigation, state }) => {
  const activeRoute = state.routeNames[state.index];
  const insets = useSafeAreaInsets();

  return (
    <DrawerContentScrollView
      style={styles.container}
      // The default top inset padding lives on this same key, so a flat
      // value here would clip under the status bar clock — add to it
      // instead of replacing it, plus a little extra so it doesn't hug it.
      contentContainerStyle={[styles.content, { paddingTop: insets.top + spacing.lg }]}
    >
      <Text style={styles.title}>LifeLog</Text>

      {CATEGORIES.map((cat) => {
        const active = cat.screen === activeRoute;
        return (
          <Pressable
            key={cat.screen}
            onPress={() => navigation.navigate(cat.screen)}
            style={({ pressed }) => [
              styles.row,
              active && styles.rowActive,
              pressed && styles.rowPressed,
            ]}
          >
            <View style={[styles.iconDot, { backgroundColor: cat.color }]}>
              <Ionicons name={cat.icon} size={16} color={colors.white} />
            </View>
            <Text style={[styles.label, active && styles.labelActive]}>{cat.label}</Text>
          </Pressable>
        );
      })}
    </DrawerContentScrollView>
  );
};

const styles = StyleSheet.create({
  container: {
    backgroundColor: colors.backgroundDark,
  },
  content: {
    paddingHorizontal: spacing.sm,
  },
  title: {
    color: colors.white,
    fontSize: fontSize.xxl,
    fontWeight: fontWeight.bold,
    paddingHorizontal: spacing.sm,
    marginBottom: spacing.lg,
  },
  row: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: spacing.sm,
    paddingVertical: spacing.sm,
    paddingHorizontal: spacing.sm,
    borderRadius: radius.md,
  },
  rowActive: {
    backgroundColor: colors.primaryDark,
  },
  rowPressed: {
    opacity: 0.7,
  },
  iconDot: {
    width: 32,
    height: 32,
    borderRadius: radius.md,
    alignItems: 'center',
    justifyContent: 'center',
  },
  label: {
    color: colors.grayMedium,
    fontSize: fontSize.base,
    fontWeight: fontWeight.semibold,
  },
  labelActive: {
    color: colors.white,
  },
});

export default DrawerContent;
