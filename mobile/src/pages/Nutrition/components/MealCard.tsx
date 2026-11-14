import { Ionicons } from '@expo/vector-icons';
import React from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';

import StarRating from '../../../components/common/StarRating';
import TagBadge from '../../../components/common/TagBadge';
import { colors, fontSize, fontWeight, radius, spacing } from '../../../theme/theme';
import { formatDate } from '../../../utils/format';

export interface Meal {
  meal_id?: string | number;
  date?: string | Date | null;
  weekday?: string;
  time?: string;
  meal?: string;
  food_list?: string;
  drinks_list?: string;
  foods?: string[];
  drinks?: string[];
  food_categories?: string[];
  drink_categories?: string[];
  usda_meal_score?: number;
  meal_assessment?: number;
  meal_assessment_text?: string;
  places?: string;
  origin?: string;
  nutrition_year?: string | number;
}

interface MealCardProps {
  meal: Meal;
  viewMode: 'grid' | 'list';
  onPress: (meal: Meal) => void;
}

const MEAL_ICONS: Record<string, keyof typeof Ionicons.glyphMap> = {
  Breakfast: 'sunny-outline',
  'Morning snack': 'cafe-outline',
  Lunch: 'restaurant-outline',
  'Afternoon snack': 'cafe-outline',
  Dinner: 'restaurant-outline',
  'Night snack': 'moon-outline',
};

const getMealIcon = (meal?: string): keyof typeof Ionicons.glyphMap =>
  MEAL_ICONS[meal ?? ''] ?? 'nutrition-outline';

const getPreviewText = (meal: Meal): string =>
  [meal.food_list, meal.drinks_list].filter(Boolean).join(' | ') || 'No items logged';

const MealCard: React.FC<MealCardProps> = ({ meal, viewMode, onPress }) => {
  const rating = Number(meal.meal_assessment) || 0;
  const preview = getPreviewText(meal);

  if (viewMode === 'list') {
    return (
      <Pressable
        style={({ pressed }) => [styles.listCard, pressed && styles.pressed]}
        onPress={() => onPress(meal)}
      >
        <View style={styles.iconWrap}>
          <Ionicons name={getMealIcon(meal.meal)} size={22} color={colors.primaryLight} />
        </View>

        <View style={styles.listInfo}>
          <View style={styles.titleRow}>
            <Text style={styles.title}>{meal.meal ?? 'Meal'}</Text>
            {meal.weekday ? <Text style={styles.weekday}>{meal.weekday}</Text> : null}
          </View>

          <Text style={styles.preview} numberOfLines={2}>{preview}</Text>

          <View style={styles.metaRow}>
            {rating > 0 && (
              <View style={styles.ratingRow}>
                <StarRating rating={rating} size={12} />
              </View>
            )}
            {meal.usda_meal_score ? (
              <TagBadge label={`Score ${Math.round(meal.usda_meal_score)}`} variant="muted" />
            ) : null}
            {meal.time ? <Text style={styles.metaText}>{meal.time}</Text> : null}
          </View>

          <View style={styles.tagRow}>
            {meal.places ? <TagBadge label={meal.places} /> : null}
            {meal.origin ? <TagBadge label={meal.origin} variant="muted" /> : null}
          </View>
        </View>
      </Pressable>
    );
  }

  return (
    <Pressable
      style={({ pressed }) => [styles.gridCard, pressed && styles.pressed]}
      onPress={() => onPress(meal)}
    >
      <View style={styles.gridIconWrap}>
        <Ionicons name={getMealIcon(meal.meal)} size={32} color={colors.primaryLight} />
      </View>

      <View style={styles.gridInfo}>
        <Text style={styles.title}>{meal.meal ?? 'Meal'}</Text>
        <Text style={styles.preview} numberOfLines={2}>{preview}</Text>

        {rating > 0 && (
          <View style={styles.ratingRow}>
            <StarRating rating={rating} size={12} />
          </View>
        )}

        {meal.date ? <Text style={styles.watchedOn}>{formatDate(meal.date)}</Text> : null}
      </View>
    </Pressable>
  );
};

const styles = StyleSheet.create({
  gridCard: {
    flex: 1,
    backgroundColor: colors.primaryDark,
    borderRadius: radius.md,
    overflow: 'hidden',
  },
  gridIconWrap: {
    width: '100%',
    aspectRatio: 2 / 1.2,
    backgroundColor: colors.primary,
    justifyContent: 'center',
    alignItems: 'center',
  },
  gridInfo: {
    padding: spacing.sm,
    gap: 4,
  },
  listCard: {
    flexDirection: 'row',
    backgroundColor: colors.primaryDark,
    borderRadius: radius.md,
    overflow: 'hidden',
    padding: spacing.sm,
    gap: spacing.sm,
  },
  iconWrap: {
    width: 56,
    height: 56,
    borderRadius: radius.sm,
    backgroundColor: colors.primary,
    justifyContent: 'center',
    alignItems: 'center',
  },
  listInfo: {
    flex: 1,
    gap: 4,
  },
  titleRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: spacing.xs,
  },
  title: {
    color: colors.white,
    fontSize: fontSize.sm,
    fontWeight: fontWeight.semibold,
  },
  weekday: {
    color: colors.grayMedium,
    fontSize: fontSize.xs,
  },
  preview: {
    color: colors.primaryLight,
    fontSize: fontSize.xs,
  },
  metaRow: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    alignItems: 'center',
    gap: spacing.xs,
    marginTop: 2,
  },
  ratingRow: {
    flexDirection: 'row',
    alignItems: 'center',
  },
  metaText: {
    color: colors.grayMedium,
    fontSize: fontSize.xs,
  },
  tagRow: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 4,
    marginTop: 4,
  },
  watchedOn: {
    color: colors.grayMedium,
    fontSize: 10,
    marginTop: 2,
  },
  pressed: {
    opacity: 0.75,
  },
});

// Memoized: FlatList rows re-render only when their own item/viewMode/onPress change.
export default React.memo(MealCard);
