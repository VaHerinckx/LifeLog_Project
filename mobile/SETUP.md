# LifeLog Mobile - Setup

React Native / Expo mobile app for personal use. Runs via **Expo Go** on your iPhone — no App Store or Xcode signing required.

## Prerequisites

- Node.js 20+ (installed via nvm: `nvm use 20`)
- Expo Go app installed on your iPhone (App Store, free)
- iPhone and Mac on the **same Wi-Fi network**

## First-time setup

```bash
cd mobile
cp .env.example .env
# fill in .env with values from your website/.env (Drive file IDs + backend creds)
npm install    # already run if you followed Phase 1
```

## Running

```bash
cd mobile
npm run start
```

Expo prints a QR code. Open your iPhone camera, scan it, and the app opens in Expo Go. Hot reload works over your Wi-Fi network.

## Environment variables

Because this is Expo, all client env vars must be prefixed `EXPO_PUBLIC_`.
See `.env.example` for the full list.

- `EXPO_PUBLIC_API_BASE` — only set this to point at a deployed backend URL (Render). For local dev, leave it unset — `config.ts` auto-detects your Mac's current LAN IP from the Expo/Metro connection, so it keeps working even if the IP changes.
- `EXPO_PUBLIC_API_USER` / `EXPO_PUBLIC_API_PASS` — HTTP Basic auth matching the Express server
- `EXPO_PUBLIC_*_FILE_ID` — Google Drive file IDs (same values as website/.env, minus the `VITE_` prefix)

## Project structure

```
mobile/
├── App.tsx                 # entry: SafeAreaProvider > DataProvider > RootNavigator
├── src/
│   ├── config/config.ts    # env-driven backend URL + Drive file IDs
│   ├── context/            # DataContext (lazy CSV cache)
│   ├── navigation/         # RootNavigator - bottom tabs
│   ├── theme/theme.ts      # design tokens ported from website/src/styles
│   ├── components/
│   │   ├── common/         # LoadingSpinner, etc.
│   │   ├── layout/         # PageWrapper, PageHeader
│   │   ├── filters/        # (to add: FilteringPanel)
│   │   └── cards/          # (to add: content cards)
│   ├── pages/              # 5 screens: Home, Reading, Music, Movies, Health
│   └── utils/csvLoader.ts  # axios + Papa Parse
```

## Current status - Phase 1 done

- [x] Expo SDK 57 + React 19 + TypeScript scaffold
- [x] Bottom-tab navigation with 5 tabs
- [x] Data layer (DataContext + CSV loader) parallel to website's
- [x] Design tokens ported to `theme.ts`
- [x] Homepage with category cards + navigation
- [x] Reading page wired end-to-end (FlatList of books)
- [ ] Music, Movies, Health — currently stubs, follow ReadingPage.tsx pattern
- [ ] Filters, KPI cards, charts

## Next: wiring a real page

Follow `src/pages/Reading/ReadingPage.tsx` as the pattern:
1. Call `useData()` and `fetchData('<key>')` on mount
2. Handle `loading` / `error` states
3. Render with `FlatList` for large lists (built-in virtualization)

Data keys available: `reading_books`, `reading_sessions`, `music`, `movies`, `trakt`, `health_daily`, `health_hourly`.
