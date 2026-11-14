import React, { useMemo } from 'react';

import StatsGrid from '../../../components/common/StatsGrid';
import StatsScrollView from '../../../components/common/StatsScrollView';
import { average, sum } from '../../../utils/statsCompute';
import type { Meal } from './MealCard';

const NutritionStatsTab: React.FC<{ meals: Meal[] }> = ({ meals }) => {
  const stats = useMemo(
    () => [
      { key: 'meals', icon: 'restaurant' as const, value: meals.length.toString(), label: 'Total Meals' },
      {
        key: 'food_items',
        icon: 'restaurant-outline' as const,
        value: sum(meals, (m) => m.foods?.length ?? 0).toString(),
        label: 'Food Items Logged',
      },
      {
        key: 'drink_items',
        icon: 'restaurant-outline' as const,
        value: sum(meals, (m) => m.drinks?.length ?? 0).toString(),
        label: 'Drink Items Logged',
      },
      {
        key: 'meal_score',
        icon: 'pricetag-outline' as const,
        value: average(meals, 'usda_meal_score', { decimals: 2 }).toString(),
        label: 'Avg. Meal Score',
      },
      {
        key: 'meal_taste',
        icon: 'heart-outline' as const,
        value: average(meals, 'meal_assessment', { decimals: 1 }).toString(),
        label: 'Avg. Meal Taste',
      },
    ],
    [meals],
  );

  return (
    <StatsScrollView>
      <StatsGrid stats={stats} />
    </StatsScrollView>
  );
};

export default NutritionStatsTab;
