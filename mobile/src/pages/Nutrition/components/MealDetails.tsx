import { Ionicons } from '@expo/vector-icons';
import React from 'react';
import { StyleSheet, Text, View } from 'react-native';

import StarRating from '../../../components/common/StarRating';
import TagBadge from '../../../components/common/TagBadge';
import { colors, fontSize, fontWeight, radius, spacing } from '../../../theme/theme';
import DetailsModal from '../../../components/common/DetailsModal';
import { formatDate } from '../../../utils/format';

import type { Meal } from './MealCard';

interface MealDetailsProps {
  meal: Meal | null;
  onClose: () => void;
}

const MealDetails: React.FC<MealDetailsProps> = ({ meal, onClose }) => {
  if (!meal) return null;

  const rating = Number(meal.meal_assessment) || 0;

  return (
    <DetailsModal title="Meal details" onClose={onClose} contentContainerStyle={styles.scroll}>
      <Text style={styles.title}>{meal.meal ?? 'Meal'}</Text>

      <View style={styles.metaBlock}>
        {meal.date ? (
          <View style={styles.metaLine}>
            <Ionicons name="calendar-outline" size={16} color={colors.primaryLight} />
            <Text style={styles.metaText}>
              {formatDate(meal.date)}{meal.weekday ? ` · ${meal.weekday}` : ''}
            </Text>
          </View>
        ) : null}
        {meal.time ? (
          <View style={styles.metaLine}>
            <Ionicons name="time-outline" size={16} color={colors.primaryLight} />
            <Text style={styles.metaText}>{meal.time}</Text>
          </View>
        ) : null}
        {meal.places ? (
          <View style={styles.metaLine}>
            <Ionicons name="location-outline" size={16} color={colors.primaryLight} />
            <Text style={styles.metaText}>{meal.places}</Text>
          </View>
        ) : null}
      </View>

      <View style={styles.tagRow}>
        {meal.origin && <TagBadge label={meal.origin} size="md" />}
        {meal.usda_meal_score ? (
          <TagBadge label={`Score ${Math.round(meal.usda_meal_score)}`} variant="muted" size="md" />
        ) : null}
      </View>

      {rating > 0 && (
        <View style={styles.ratingsBlock}>
          <View style={styles.ratingLine}>
            <Text style={styles.ratingLabel}>Taste</Text>
            <View style={styles.ratingValueRow}>
              <StarRating rating={rating} size={16} />
              <Text style={styles.ratingValue}>{rating.toFixed(1)}</Text>
            </View>
          </View>
        </View>
      )}

      {meal.meal_assessment_text ? (
        <View style={styles.noteBlock}>
          <Text style={styles.noteHeading}>Notes</Text>
          <Text style={styles.noteText}>{meal.meal_assessment_text}</Text>
        </View>
      ) : null}

      {meal.foods && meal.foods.length > 0 ? (
        <View style={styles.listBlock}>
          <Text style={styles.listHeading}>Food</Text>
          <View style={styles.tagRow}>
            {meal.foods.map((food) => (
              <TagBadge key={food} label={food} />
            ))}
          </View>
        </View>
      ) : null}

      {meal.drinks && meal.drinks.length > 0 ? (
        <View style={styles.listBlock}>
          <Text style={styles.listHeading}>Drinks</Text>
          <View style={styles.tagRow}>
            {meal.drinks.map((drink) => (
              <TagBadge key={drink} label={drink} variant="muted" />
            ))}
          </View>
        </View>
      ) : null}
    </DetailsModal>
  );
};

const styles = StyleSheet.create({
  scroll: {
    padding: spacing.lg,
    paddingBottom: spacing.xxl,
    gap: spacing.md,
  },
  title: {
    color: colors.white,
    fontSize: fontSize.xxl,
    fontWeight: fontWeight.bold,
  },
  metaBlock: {
    backgroundColor: colors.primaryDark,
    padding: spacing.md,
    borderRadius: radius.md,
    gap: spacing.xs,
  },
  metaLine: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: spacing.xs,
  },
  metaText: {
    color: colors.white,
    fontSize: fontSize.sm,
  },
  tagRow: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 6,
  },
  ratingsBlock: {
    backgroundColor: colors.primaryDark,
    padding: spacing.md,
    borderRadius: radius.md,
    gap: spacing.sm,
  },
  ratingLine: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
  },
  ratingLabel: {
    color: colors.grayMedium,
    fontSize: fontSize.sm,
    fontWeight: fontWeight.medium,
  },
  ratingValueRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: spacing.xs,
  },
  ratingValue: {
    color: colors.white,
    fontSize: fontSize.base,
    fontWeight: fontWeight.semibold,
  },
  noteBlock: {
    backgroundColor: colors.primaryDark,
    padding: spacing.md,
    borderRadius: radius.md,
    gap: spacing.xs,
  },
  noteHeading: {
    color: colors.white,
    fontSize: fontSize.base,
    fontWeight: fontWeight.semibold,
  },
  noteText: {
    color: colors.grayLight,
    fontSize: fontSize.sm,
    lineHeight: fontSize.sm * 1.5,
  },
  listBlock: {
    gap: spacing.xs,
  },
  listHeading: {
    color: colors.white,
    fontSize: fontSize.base,
    fontWeight: fontWeight.semibold,
  },
});

export default MealDetails;
