import { Ionicons } from '@expo/vector-icons';
import React from 'react';
import { StyleSheet, View } from 'react-native';

import { colors } from '../../theme/theme';

interface StarRatingProps {
  rating: number;
  size?: number;
  max?: number;
}

const StarRating: React.FC<StarRatingProps> = ({ rating, size = 14, max = 5 }) => {
  const clamped = Math.max(0, Math.min(max, Number(rating) || 0));
  const full = Math.floor(clamped);
  const hasHalf = clamped - full >= 0.5;
  const empty = max - full - (hasHalf ? 1 : 0);

  return (
    <View style={styles.row}>
      {Array.from({ length: full }).map((_, i) => (
        <Ionicons key={`f-${i}`} name="star" size={size} color={colors.rating} />
      ))}
      {hasHalf && <Ionicons name="star-half" size={size} color={colors.rating} />}
      {Array.from({ length: empty }).map((_, i) => (
        <Ionicons key={`e-${i}`} name="star-outline" size={size} color={colors.grayMedium} />
      ))}
    </View>
  );
};

const styles = StyleSheet.create({
  row: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 2,
  },
});

export default StarRating;
