import type { Ionicons } from '@expo/vector-icons';

export type RootDrawerParamList = {
  HomeTab: undefined;
  ReadingTab: undefined;
  MusicTab: undefined;
  MoviesTab: undefined;
  NutritionTab: undefined;
  PodcastTab: undefined;
  ShowsTab: undefined;
  HealthTab: undefined;
  FinanceTab: undefined;
};

export interface Category {
  label: string;
  screen: keyof RootDrawerParamList;
  icon: keyof typeof Ionicons.glyphMap;
  color: string;
  // Shown under the title on the Homepage category card.
  description?: string;
  // `source_name` this category maps to in the tracking dataset (see
  // pipeline's `record_successful_run`) — omitted for Home, which isn't a
  // pipeline-tracked data source.
  trackingKey?: string;
}

// Single source of truth for every top-level section — the drawer content and
// the Homepage card grid both render from this list. Adding a new page (e.g.
// Podcasts, TV Shows) is: add an entry here + register a Drawer.Screen.
export const CATEGORIES: Category[] = [
  { label: 'Home', screen: 'HomeTab', icon: 'home', color: '#FB4B4E' },
  {
    label: 'Reading',
    screen: 'ReadingTab',
    icon: 'book',
    color: '#6D62C4',
    description: 'Books & reading sessions',
    trackingKey: 'topic_reading',
  },
  {
    label: 'Music',
    screen: 'MusicTab',
    icon: 'musical-notes',
    color: '#3B82F6',
    description: 'Listening history & artists',
    trackingKey: 'topic_music',
  },
  {
    label: 'Movies',
    screen: 'MoviesTab',
    icon: 'film',
    color: '#F97316',
    description: 'Watched films & ratings',
    trackingKey: 'topic_movies',
  },
  {
    label: 'Nutrition',
    screen: 'NutritionTab',
    icon: 'restaurant',
    color: '#EAC435',
    description: 'Meals & food tracking',
    trackingKey: 'topic_nutrition',
  },
  {
    label: 'Podcasts',
    screen: 'PodcastTab',
    icon: 'mic',
    color: '#EC4899',
    description: 'Episodes & listening habits',
    trackingKey: 'topic_podcasts',
  },
  {
    label: 'TV Shows',
    screen: 'ShowsTab',
    icon: 'tv',
    color: '#0EA5E9',
    description: 'Watched episodes & seasons',
    trackingKey: 'topic_shows',
  },
  {
    label: 'Health',
    screen: 'HealthTab',
    icon: 'pulse',
    color: '#10B981',
    description: 'Steps, sleep & activity',
    trackingKey: 'topic_health',
  },
  {
    label: 'Finance',
    screen: 'FinanceTab',
    icon: 'cash',
    color: '#14B8A6',
    description: 'Spending & transactions',
    trackingKey: 'topic_finance',
  },
];
