import Constants from 'expo-constants';

/**
 * Google Drive file IDs and backend URL configuration.
 *
 * Populate the env vars in mobile/.env (loaded via Expo's `extra` field
 * or react-native-dotenv). For quick start, values can be hard-coded below.
 */

// In local dev, derive the backend host from the address Expo Metro is
// already reachable at (Constants.expoConfig.hostUri, e.g. "192.168.0.79:8081").
// The phone got that IP by connecting to Metro, so it's guaranteed reachable —
// this self-heals when the Mac's LAN IP changes on DHCP renewal, instead of
// relying on a hardcoded EXPO_PUBLIC_API_BASE going stale.
const getLanApiBase = (): string | null => {
  const host = Constants.expoConfig?.hostUri?.split(':')[0];
  return host ? `http://${host}:3001` : null;
};

// Backend URL - explicit EXPO_PUBLIC_API_BASE wins (set this for a deployed
// Render backend); otherwise fall back to the auto-detected LAN address.
export const API_BASE =
  process.env.EXPO_PUBLIC_API_BASE ?? getLanApiBase() ?? 'https://YOUR-RENDER-APP.onrender.com';

// Optional HTTP Basic auth (username:password) matching your Express server.
export const API_AUTH = {
  username: process.env.EXPO_PUBLIC_API_USER ?? '',
  password: process.env.EXPO_PUBLIC_API_PASS ?? '',
};

export const DRIVE_FILES = {
  READING_BOOKS: process.env.EXPO_PUBLIC_READING_BOOKS_FILE_ID ?? '',
  READING_SESSIONS: process.env.EXPO_PUBLIC_READING_SESSIONS_FILE_ID ?? '',
  MUSIC: process.env.EXPO_PUBLIC_MUSIC_FILE_ID ?? '',
  MOVIES: process.env.EXPO_PUBLIC_MOVIES_FILE_ID ?? '',
  TRAKT: process.env.EXPO_PUBLIC_TRAKT_FILE_ID ?? '',
  PODCASTS: process.env.EXPO_PUBLIC_PODCASTS_FILE_ID ?? '',
  SHOWS: process.env.EXPO_PUBLIC_SHOWS_FILE_ID ?? '',
  HEALTH_DAILY: process.env.EXPO_PUBLIC_HEALTH_DAILY_FILE_ID ?? '',
  HEALTH_HOURLY: process.env.EXPO_PUBLIC_HEALTH_HOURLY_FILE_ID ?? '',
  NUTRITION: process.env.EXPO_PUBLIC_NUTRITION_FILE_ID ?? '',
  FINANCES: process.env.EXPO_PUBLIC_FINANCES_FILE_ID ?? '',
  TRACKING: process.env.EXPO_PUBLIC_TRACKING_FILE_ID ?? '',
} as const;

// No cache-buster: the backend serves revalidatable responses (ETag + 304),
// and the app keeps its own disk cache — see csvLoader.ts.
export const getDriveDownloadUrl = (fileId: string): string =>
  `${API_BASE}/api/google-drive/${fileId}`;

export type DriveFileKey = keyof typeof DRIVE_FILES;
