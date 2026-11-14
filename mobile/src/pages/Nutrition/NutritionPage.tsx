import React from 'react';

import CollectionPage from '../../components/common/CollectionPage';
import { type ViewMode } from '../../components/common/ContentGrid';
import { useDataset } from '../../hooks/useDataset';
import { useFilters } from '../../hooks/useFilters';
import type { FilterFieldConfig } from '../../utils/filterUtils';
import { sortByDateDesc } from '../../utils/sort';

import MealCard, { type Meal } from './components/MealCard';
import MealDetails from './components/MealDetails';
import NutritionChartsTab from './components/NutritionChartsTab';
import NutritionStatsTab from './components/NutritionStatsTab';

interface RawNutritionRow {
  meal_id?: string | number;
  date?: string;
  weekday?: string;
  time?: string;
  meal?: string;
  food?: string;
  food_category?: string;
  drink?: string;
  drink_category?: string;
  food_list?: string;
  drinks_list?: string;
  usda_meal_score?: number | string;
  meal_assessment?: number | string;
  meal_assessment_text?: string;
  places?: string;
  origin?: string;
  nutrition_year?: string | number;
}

const NUTRITION_FILTER_CONFIGS: FilterFieldConfig[] = [
  { key: 'meal_date', label: 'Meal Date', type: 'daterange', field: 'date' },
  { key: 'nutrition_year', label: 'Meal Year', type: 'multiselect', field: 'nutrition_year', sortType: 'numericDesc' },
  { key: 'meal', label: 'Meal Type', type: 'multiselect', field: 'meal' },
  { key: 'places', label: 'Location', type: 'multiselect', field: 'places' },
  { key: 'origin', label: 'Origin', type: 'multiselect', field: 'origin' },
  { key: 'food_categories', label: 'Food Category', type: 'multiselect', field: 'food_categories' },
  { key: 'foods', label: 'Food', type: 'multiselect', field: 'foods' },
  { key: 'drink_categories', label: 'Drink Category', type: 'multiselect', field: 'drink_categories' },
  { key: 'drinks', label: 'Drink', type: 'multiselect', field: 'drinks' },
];

// The CSV has one row per (meal, food-or-drink item). Group by meal_id,
// collecting distinct foods/drinks into arrays for the meal-level card/filters.
const transformMeals = (rows: any[]): Meal[] => {
  const byId = new Map<string, Meal>();

  for (const row of rows as RawNutritionRow[]) {
    const id = String(row.meal_id ?? '');
    if (!id) continue;

    let meal = byId.get(id);
    if (!meal) {
      meal = {
        meal_id: row.meal_id,
        date: row.date,
        weekday: row.weekday,
        time: row.time,
        meal: row.meal,
        food_list: row.food_list,
        drinks_list: row.drinks_list,
        usda_meal_score: Number(row.usda_meal_score) || undefined,
        meal_assessment: Number(row.meal_assessment) || undefined,
        meal_assessment_text: row.meal_assessment_text,
        places: row.places,
        origin: row.origin,
        nutrition_year: row.nutrition_year,
        foods: [],
        drinks: [],
        food_categories: [],
        drink_categories: [],
      };
      byId.set(id, meal);
    }

    if (row.food && !meal.foods!.includes(row.food)) meal.foods!.push(row.food);
    if (row.drink && !meal.drinks!.includes(row.drink)) meal.drinks!.push(row.drink);
    if (row.food_category && !meal.food_categories!.includes(row.food_category)) {
      meal.food_categories!.push(row.food_category);
    }
    if (row.drink_category && !meal.drink_categories!.includes(row.drink_category)) {
      meal.drink_categories!.push(row.drink_category);
    }
  }

  return sortByDateDesc(Array.from(byId.values()), 'date');
};

const mealKey = (item: Meal, i: number) => String(item.meal_id ?? i);

const renderMealCard = (meal: Meal, mode: ViewMode, onPress: (meal: Meal) => void) => (
  <MealCard meal={meal} viewMode={mode} onPress={onPress} />
);

const renderMealDetails = (meal: Meal | null, onClose: () => void) => (
  <MealDetails meal={meal} onClose={onClose} />
);

const renderStatsTab = (meals: Meal[]) => <NutritionStatsTab meals={meals} />;
const renderChartsTab = (meals: Meal[]) => <NutritionChartsTab meals={meals} />;

const NutritionPage: React.FC = () => {
  const { data: meals, loading, error, retry } = useDataset<Meal>('nutrition', transformMeals);
  const { filtered, panelProps } = useFilters(meals, NUTRITION_FILTER_CONFIGS);

  return (
    <CollectionPage
      contentTab={{ value: 'meals', label: 'Meals', icon: 'restaurant' }}
      itemNoun="meals"
      loadingCategory="NutritionTab"
      loadingLabel="Loading meals…"
      loading={loading}
      error={error}
      onRetry={retry}
      items={meals}
      filtered={filtered}
      panelProps={panelProps}
      keyExtractor={mealKey}
      renderCard={renderMealCard}
      renderDetails={renderMealDetails}
      renderStatsTab={renderStatsTab}
      renderChartsTab={renderChartsTab}
    />
  );
};

export default NutritionPage;
