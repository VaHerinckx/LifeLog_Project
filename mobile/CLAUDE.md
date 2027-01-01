# CLAUDE.md - Mobile App

React Native / Expo mobile companion to the LifeLog website. Personal use only, no App Store.

**Not Expo Go anymore.** The app uses native modules (Skia, Reanimated, Gesture Handler — for `victory-native` charts) that Expo Go doesn't ship with. Development now requires a custom **dev client**, built once via `npx expo run:ios --device` (needs Xcode + a cable-connected iPhone the first time, and again whenever a free-Apple-ID signing cert expires after 7 days). After that first install, day-to-day iteration is the same fast-refresh-over-Wi-Fi workflow as Expo Go — just opening the dev-client app icon instead.

**Install modes, pick based on intent:**
- **`npm run ios` (Debug, default)** — for active feature development. The JS bundle is *not* embedded; the app fetches it live from Metro (`npm run dev:all`) every launch. Gives fast refresh, but the app is unusable (shows "no development server found") whenever Metro/the Mac isn't reachable — including after a full force-quit.
- **`npm run ipa` + AltStore (daily/personal use, recommended)** — builds an **unsigned Release IPA** (`scripts/make-ipa.sh`, JS bundle embedded, no cert needed) that you install through **AltStore**, which signs it with the free Apple ID. The win over `ios:release`: **AltStore background-refreshes the 7-day signature automatically** whenever the phone and the Mac (running AltServer) share Wi-Fi — no weekly cable reinstall, no Xcode, the app just keeps working. Reinstall via AltStore only when the code changes. Free-ID limits: max 3 sideloaded apps (AltStore + LifeLog + optionally the dev client), 10 App IDs/week.
- **`npm run ios:release`** — direct cable install of the embedded-bundle build; still works, but the signature dies after 7 days with no auto-refresh, so prefer the AltStore route above.
- **Weekly reinstall** — `mobile/scripts/reinstall.command`, started from the control panel's "Phone app" tab, which also shows the end date. It passes `-allowProvisioningUpdates`; `ios:release` does not once the project has a team, so it may not renew an expired signature.

One-time AltStore setup: install AltServer on the Mac (altstore.io), use its menu-bar icon → Install AltStore to the cable-connected iPhone once, then install `LifeLog.ipa` from AltStore (share the file to the phone, open with AltStore). Keep AltServer running on the Mac; refreshes happen in the background over Wi-Fi.

## Key facts

- Expo SDK 54, React 19.1, React Native 0.81, TypeScript strict
- Side-drawer navigation (react-navigation v7) — hamburger button in each page's header opens the drawer; each page's own content/stats/charts tabs are docked at the bottom of the screen via `PageWrapper`'s `bottomBar` prop, not in the nav tree
- Data layer mirrors website: fetches pipe-delimited CSVs from the same Express backend
- **Data caching (stale-while-revalidate)**: raw CSVs are cached on disk (`expo-file-system`, see `csvLoader.ts`); `DataContext.fetchData` serves the cached copy instantly, then revalidates against the backend's ETag in the background when older than 6h. The backend itself gzips responses and keeps a 15-min disk cache of Drive downloads (`website/server.js`). Never add cache-busting query params — they defeat all of this.
- **Page pattern**: every data page is `useDataset` (fetch + transform) + `useFilters` (synchronous filtering) + `<CollectionPage>` (shared shell: filter row, content/stats/charts tabs, grid, details modal). See `ReadingPage.tsx` for the template; render props must be module-scope functions.
- Design tokens ported 1:1 from `website/src/styles/tokens/*.css` to `src/theme/theme.ts`
- App connects to backend over LAN; `config.ts` auto-detects the Mac's IP from Metro's own connection (`Constants.expoConfig.hostUri`), so no manual IP config is needed for local dev. `EXPO_PUBLIC_API_BASE` in `.env` is only for overriding to a deployed Render backend. Mac must be on same Wi-Fi as phone.

## Conventions

- **Reuse before rewriting**: whenever adding a feature, first check if the equivalent exists in `../website/src/` (utils, filter logic, data shapes)
- **One component, many pages — never per-page copies.** If a UI pattern (layout, styling, state logic) will be used on more than one page, build it once as a shared component that takes data/config as props, and have every page call it. Do NOT hand-roll the same JSX+StyleSheet in each page's own file "just for this page" — that's the same bug fix or design tweak done N times later. Concretely:
  - `src/components/charts/TimeSeriesChartCard.tsx` / `RankingChartCard.tsx` — a full chart "card" (title + controls + chart, styled and stateful) for a page's Charts tab. A page passes `data`/`dimensionOptions`/`metricOptions`; it never assembles the card's JSX itself. Adding a chart type to a new page means one card element with new data, not new layout code.
  - `src/components/charts/ChartsScrollView.tsx` — the scrollable wrapper every Charts tab uses.
  - `src/components/common/ErrorRetryBox.tsx` — the "Failed to load" + retry button box every page's error state uses.
  - `src/styles/pageListStyles.ts` — the filter-row and list-count-text styles shared by every content-list page.
  - Before writing a `StyleSheet` for a card/box/control that looks like something already on another page, grep for the existing pattern first — duplicating it is the inefficiency to avoid, not a shortcut.
- All env vars **must** be prefixed `EXPO_PUBLIC_` to be visible in the app
- Backend URL and Drive file IDs live in `src/config/config.ts`
- Never import `expo/vector-icons` glyphs by string that isn't in `Ionicons.glyphMap` — TypeScript will catch it

## Running

The app needs BOTH the website's Express backend (port 3001) AND the Expo Metro bundler running, opened in the **dev client** (not Expo Go — see above):

```bash
cd mobile
npm run dev:all   # starts backend + Metro concurrently, then open in the dev-client app
```

Or run them separately:
```bash
npm run backend   # website Express server on :3001 (mobile fetches data from here)
npm run start     # Expo Metro bundler on :8081
```

First-time / cert-expiry dev client install:
```bash
npx expo run:ios --device   # needs Xcode + cable-connected iPhone
```

## Common tasks

- **Add a new page**: create `src/pages/<Name>/<Name>Page.tsx`, add an entry to `src/navigation/categories.ts` (`CATEGORIES` + `RootDrawerParamList`), then register it in `PAGE_COMPONENTS` in `RootNavigator.tsx`. The drawer content and Homepage grid pick it up automatically — no separate registration needed there.
- **Add a new data source**: add file-id key to `config.ts` DRIVE_FILES + `DataContext` KEY_TO_FILE
- **Add a chart card to a page's Charts tab**: use the existing `TimeSeriesChartCard` / `RankingChartCard` (`src/components/charts/`) — pass `data` + `dimensionOptions`/`metricOptions` ported from the equivalent website page's chart config; do not write new card/control layout code (see the reusability rule above).
- **Add a wholly new chart type** (not just a new page using an existing card): use `victory-native` (`CartesianChart` + `Bar`/`Line`/`Area`, Skia-based). See `src/components/charts/BarChart.tsx` for the pattern — `matchFont` for axis label fonts (no bundled font asset needed), `axisOptions.tickCount` to auto-thin x-axis labels (the library downsamples ticks itself for categorical/string x data — don't hand-roll label-thinning math). Requires the dev client, not Expo Go (see top of this file). Skip complex chart types (treemap, bar race, heatmap) for v1.
