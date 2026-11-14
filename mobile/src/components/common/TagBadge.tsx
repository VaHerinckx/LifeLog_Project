import React from 'react';
import { StyleSheet, Text, TextStyle, View, ViewStyle } from 'react-native';

import { colors, fontSize, fontWeight, radius, spacing } from '../../theme/theme';

type TagVariant = 'default' | 'highlight' | 'muted';

interface TagBadgeProps {
  label: string;
  variant?: TagVariant;
  size?: 'sm' | 'md';
  style?: ViewStyle;
  textStyle?: TextStyle;
}

const variantStyles: Record<TagVariant, { bg: string; fg: string }> = {
  default: { bg: colors.primary, fg: colors.white },
  highlight: { bg: colors.rating, fg: colors.backgroundDark },
  muted: { bg: colors.primaryDark, fg: colors.grayLight },
};

const TagBadge: React.FC<TagBadgeProps> = ({
  label,
  variant = 'default',
  size = 'sm',
  style,
  textStyle,
}) => {
  const v = variantStyles[variant];
  const paddingH = size === 'sm' ? spacing.xs : spacing.sm;
  const paddingV = size === 'sm' ? 2 : 4;
  const font = size === 'sm' ? 10 : fontSize.xs;

  return (
    <View
      style={[
        styles.badge,
        { backgroundColor: v.bg, paddingHorizontal: paddingH, paddingVertical: paddingV },
        style,
      ]}
    >
      <Text
        style={[styles.text, { color: v.fg, fontSize: font }, textStyle]}
        numberOfLines={1}
      >
        {label}
      </Text>
    </View>
  );
};

const styles = StyleSheet.create({
  badge: {
    borderRadius: radius.sm,
    alignSelf: 'flex-start',
  },
  text: {
    fontWeight: fontWeight.medium,
  },
});

export default TagBadge;
