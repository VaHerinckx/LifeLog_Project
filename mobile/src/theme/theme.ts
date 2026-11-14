/**
 * Design tokens ported from website/src/styles/tokens/*.css
 * Keep this file in sync with the website's design system.
 */

export const colors = {
  // Primary purple palette
  primary: '#3423A6',
  primaryDark: '#2A1C85',
  primaryLight: '#D8DCFF',
  primaryPurple: '#6D62C4',

  // Accent red
  accent: '#FB4B4E',
  accentDark: '#DC2626',

  // Backgrounds
  backgroundDark: '#171738',
  backgroundDarker: '#210F04',

  // Neutrals
  white: '#ffffff',
  grayLight: '#cccccc',
  grayMedium: '#9CA3AF',
  grayDark: '#555555',

  // Status
  success: '#10B981',
  warning: '#F59E0B',
  error: '#EF4444',
  info: '#3B82F6',

  // Special
  rating: '#EAC435',

  // Timeline chart palette
  timeline: ['#3B82F6', '#14B8A6', '#F97316', '#A78BFA', '#10B981'],
} as const;

// 8px base scale (px values instead of rem for React Native)
export const spacing = {
  xxs: 1,
  xs: 8,
  sm: 12,
  md: 16,
  lg: 24,
  xl: 32,
  xxl: 48,
  xxxl: 64,
} as const;

export const iconSize = {
  xs: 16,
  sm: 20,
  md: 24,
  lg: 32,
  xl: 48,
  xxl: 80,
} as const;

export const fontSize = {
  xs: 12,
  sm: 14,
  base: 16,
  lg: 18,
  xl: 20,
  xxl: 24,
  xxxl: 32,
  display: 40,
} as const;

export const fontWeight = {
  normal: '400' as const,
  medium: '500' as const,
  semibold: '600' as const,
  bold: '700' as const,
};

export const lineHeight = {
  tight: 1.25,
  normal: 1.5,
  relaxed: 1.75,
} as const;

export const radius = {
  sm: 6,
  md: 10,
  lg: 16,
  pill: 999,
} as const;

export const navHeight = 64;

export type ThemeColor = keyof typeof colors;
