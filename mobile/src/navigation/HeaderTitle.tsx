import { Ionicons } from '@expo/vector-icons';
import React from 'react';
import { StyleSheet, Text, View } from 'react-native';

import { fontSize, fontWeight, spacing } from '../theme/theme';

interface HeaderTitleProps {
  label: string;
  color: string;
  icon?: keyof typeof Ionicons.glyphMap;
}

// A native-stack string title can't carry an icon, so pages that need one
// (icon placed after the label, not before) render this instead.
const HeaderTitle: React.FC<HeaderTitleProps> = ({ label, color, icon }) => (
  <View style={styles.row}>
    <Text style={[styles.label, { color }]}>{label}</Text>
    {icon && <Ionicons name={icon} size={fontSize.lg} color={color} style={styles.icon} />}
  </View>
);

const styles = StyleSheet.create({
  row: {
    flexDirection: 'row',
    alignItems: 'center',
  },
  label: {
    fontSize: fontSize.xl,
    fontWeight: fontWeight.semibold,
  },
  icon: {
    marginLeft: spacing.xs,
  },
});

export default HeaderTitle;
