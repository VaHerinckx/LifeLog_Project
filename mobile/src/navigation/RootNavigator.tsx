/**
 * Root navigation - side drawer mirroring the website's hamburger menu.
 * Each drawer item holds its own stack for detail screens; the bottom of
 * the screen is reserved for each page's own in-page section tabs.
 */

import type { Ionicons } from '@expo/vector-icons';
import { createDrawerNavigator } from '@react-navigation/drawer';
import { NavigationContainer } from '@react-navigation/native';
import { createNativeStackNavigator } from '@react-navigation/native-stack';
import React from 'react';

import HeaderMenuButton from '../components/layout/HeaderMenuButton';
import FinancePage from '../pages/Finance/FinancePage';
import HealthPage from '../pages/Health/HealthPage';
import Homepage from '../pages/Home/Homepage';
import MoviesPage from '../pages/Movies/MoviesPage';
import MusicPage from '../pages/Music/MusicPage';
import NutritionPage from '../pages/Nutrition/NutritionPage';
import PodcastPage from '../pages/Podcast/PodcastPage';
import ReadingPage from '../pages/Reading/ReadingPage';
import ShowsPage from '../pages/Shows/ShowsPage';
import { colors } from '../theme/theme';

import { CATEGORIES, type RootDrawerParamList } from './categories';
import DrawerContent from './DrawerContent';
import HeaderTitle from './HeaderTitle';

export type { RootDrawerParamList } from './categories';

const Drawer = createDrawerNavigator<RootDrawerParamList>();

const PAGE_COMPONENTS: Record<keyof RootDrawerParamList, React.ComponentType> = {
  HomeTab: Homepage,
  ReadingTab: ReadingPage,
  MusicTab: MusicPage,
  MoviesTab: MoviesPage,
  NutritionTab: NutritionPage,
  PodcastTab: PodcastPage,
  ShowsTab: ShowsPage,
  HealthTab: HealthPage,
  FinanceTab: FinancePage,
};

// Each drawer item is a stack so we can push detail screens later. The
// header title is tinted per category with its icon after the label (Home
// keeps its plain wordmark, no icon) so pages read as visually distinct
// instead of identical white-on-dark text everywhere.
const makeStackScreen = (
  Component: React.ComponentType,
  routeName: string,
  displayLabel: string,
  titleColor: string,
  icon: keyof typeof Ionicons.glyphMap | undefined,
) => {
  const Stack = createNativeStackNavigator();
  const StackNav: React.FC = () => (
    <Stack.Navigator
      screenOptions={({ navigation }) => ({
        headerStyle: { backgroundColor: colors.backgroundDark },
        headerTintColor: colors.white,
        headerTitle: () => <HeaderTitle label={displayLabel} color={titleColor} icon={icon} />,
        headerLeft: () => <HeaderMenuButton navigation={navigation} />,
      })}
    >
      <Stack.Screen name={routeName} component={Component} options={{ title: displayLabel }} />
    </Stack.Navigator>
  );
  return StackNav;
};

// Built once at module scope (not per-render) so each stack keeps a stable
// component identity — otherwise React Navigation would remount every screen
// whenever RootNavigator itself re-renders.
const DRAWER_SCREENS = CATEGORIES.map((cat) => {
  const isHome = cat.screen === 'HomeTab';
  const displayLabel = isHome ? 'LifeLog' : cat.label;
  return {
    name: cat.screen,
    title: cat.label,
    component: makeStackScreen(PAGE_COMPONENTS[cat.screen], cat.label, displayLabel, cat.color, isHome ? undefined : cat.icon),
  };
});

const RootNavigator: React.FC = () => (
  <NavigationContainer>
    <Drawer.Navigator
      drawerContent={(props) => <DrawerContent {...props} />}
      screenOptions={{
        headerShown: false,
        drawerType: 'front',
        // Visited screens stay mounted (fast tab-back) but stop re-rendering
        // while hidden — without this, every dataset fetch re-rendered every
        // previously visited page twice (all consume the one DataContext).
        freezeOnBlur: true,
        // Sized to hug the longest row label ("Nutrition") plus its icon and
        // paddings, not a fraction of the screen — see DrawerContent's row
        // layout (icon 32 + gap + label + row/container padding).
        drawerStyle: { backgroundColor: colors.backgroundDark, width: 220 },
        overlayColor: 'rgba(0, 0, 0, 0.5)',
        // Off, not just narrowed — a whole-screen open gesture would fight
        // with SwipeableTabs' horizontal swipe-to-switch-tab on every page.
        // The header's hamburger button (HeaderMenuButton) is still how the
        // drawer opens.
        swipeEnabled: false,
      }}
    >
      {DRAWER_SCREENS.map((screen) => (
        <Drawer.Screen key={screen.name} name={screen.name} component={screen.component} options={{ title: screen.title }} />
      ))}
    </Drawer.Navigator>
  </NavigationContainer>
);

export default RootNavigator;
