import React, { useMemo } from 'react';

import ChartsScrollView from '../../../components/charts/ChartsScrollView';
import RankingChartCard from '../../../components/charts/RankingChartCard';
import TimeSeriesChartCard from '../../../components/charts/TimeSeriesChartCard';
import { useData } from '../../../context/DataContext';
import { type DimensionOption, type MetricOption } from '../../../utils/chartData';

import type { Meal } from './MealCard';

interface NutritionItem {
  meal_id?: string | number;
  date?: string;
  food_list?: string;
  food_category?: string;
  food?: string;
  drink_category?: string;
  drink?: string;
  food_quantity?: number;
  drink_quantity?: number;
  usda_meal_score?: number;
  meal_assessment?: number;
  places?: string;
  origin?: string;
}

interface NutritionChartsTabProps {
  /** Already-filtered meals from the Meals tab. */
  meals: Meal[];
}

const METRIC_OPTIONS: MetricOption[] = [
  { value: 'meals', label: 'Meals', aggregation: 'count_distinct', field: 'meal_id', decimals: 0 },
  { value: 'score', label: 'Meal Score', aggregation: 'average', field: 'usda_meal_score', decimals: 0 },
  { value: 'taste', label: 'Taste', aggregation: 'average', field: 'meal_assessment', decimals: 1, suffix: '★' },
];

// Ported from the website's TopChart dimensionOptions/metricOptions on NutritionPage.jsx
// (artwork/focus-mode/top-N control/sort-toggle skipped — see mobile/CLAUDE.md). The
// website ranks these from item-level nutrition rows (one row per food/drink item),
// not the meal-grouped rows the Meals tab uses, so this tab fetches them directly.
const DIMENSION_OPTIONS: DimensionOption[] = [
  { value: 'food_list', label: 'Meal', field: 'food_list' },
  { value: 'food_category', label: 'Food Category', field: 'food_category' },
  { value: 'food', label: 'Food', field: 'food' },
  { value: 'drink_category', label: 'Drink Category', field: 'drink_category' },
  { value: 'drink', label: 'Drink', field: 'drink' },
  { value: 'places', label: 'Location', field: 'places' },
  { value: 'origin', label: 'Origin', field: 'origin' },
];

const RANK_METRIC_OPTIONS: MetricOption[] = [
  { value: 'occurences', label: 'Occurences', aggregation: 'count_distinct', field: 'meal_id', suffix: ' times', decimals: 0 },
  { value: 'food_quantity', label: 'Food Quantity', aggregation: 'sum', field: 'food_quantity', suffix: ' times', decimals: 0 },
  { value: 'drink_quantity', label: 'Drink Quantity', aggregation: 'sum', field: 'drink_quantity', suffix: ' times', decimals: 0 },
  { value: 'meal_score', label: 'Meal Score', aggregation: 'average', field: 'usda_meal_score', decimals: 1 },
  { value: 'meal_taste', label: 'Meal Taste', aggregation: 'average', field: 'meal_assessment', decimals: 1 },
];

const NutritionChartsTab: React.FC<NutritionChartsTabProps> = ({ meals }) => {
  // NutritionPage (always mounted first) fetches 'nutrition'; this tab only
  // reads the raw item-level rows back out of the context.
  const { datasets } = useData();
  const state = datasets.nutrition;

  const allowedMealIds = useMemo(() => new Set(meals.map((m) => String(m.meal_id))), [meals]);

  const items = useMemo(() => {
    const all = (state?.data as NutritionItem[]) ?? [];
    return all.filter((item) => allowedMealIds.has(String(item.meal_id)));
  }, [state?.data, allowedMealIds]);

  return (
    <ChartsScrollView>
      <TimeSeriesChartCard
        title="Eating Activity"
        data={meals}
        dateField="date"
        metricOptions={METRIC_OPTIONS}
        defaultMetric="meals"
      />
      <RankingChartCard
        title="Top Food Analysis"
        data={items}
        dimensionOptions={DIMENSION_OPTIONS}
        metricOptions={RANK_METRIC_OPTIONS}
        defaultDimension="food"
        defaultMetric="occurences"
      />
    </ChartsScrollView>
  );
};

export default NutritionChartsTab;
