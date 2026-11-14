import { Ionicons } from '@expo/vector-icons';
import { DrawerActions } from '@react-navigation/native';
import type { NativeStackHeaderProps } from '@react-navigation/native-stack';
import React from 'react';
import { Pressable, StyleSheet } from 'react-native';

import { colors, iconSize, spacing } from '../../theme/theme';

const HeaderMenuButton: React.FC<Pick<NativeStackHeaderProps, 'navigation'>> = ({ navigation }) => (
  <Pressable
    onPress={() => navigation.getParent()?.dispatch(DrawerActions.toggleDrawer())}
    hitSlop={spacing.sm}
    style={styles.button}
  >
    <Ionicons name="menu" size={iconSize.md} color={colors.white} />
  </Pressable>
);

const styles = StyleSheet.create({
  button: {
    paddingHorizontal: spacing.xs,
  },
});

export default HeaderMenuButton;
