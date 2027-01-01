import { StatusBar } from 'expo-status-bar';
import React, { useEffect, useState } from 'react';
import { AppState, InteractionManager } from 'react-native';
import { GestureHandlerRootView } from 'react-native-gesture-handler';
import { SafeAreaProvider } from 'react-native-safe-area-context';

import AppSplash from './src/components/common/AppSplash';
import { DataProvider, useData, type DataKey } from './src/context/DataContext';
import RootNavigator from './src/navigation/RootNavigator';

// Light datasets warmed in the background after launch, so their pages open
// instantly. Deliberately excludes the heavy ones (music, health_hourly) —
// those load on demand.
const PREFETCH_KEYS: DataKey[] = ['reading_books', 'finances', 'movies'];

/** Uses the 2s splash hold to start loading data instead of idling. */
const PrefetchOnLaunch: React.FC = () => {
  const { fetchData, refresh } = useData();

  useEffect(() => {
    // Homepage data first — it's the screen behind the splash.
    refresh();
    const task = InteractionManager.runAfterInteractions(() => {
      PREFETCH_KEYS.forEach((key) => fetchData(key));
    });
    return () => task.cancel();
  }, [fetchData, refresh]);

  // Returning to the app: pick up whatever the pipeline uploaded meanwhile.
  // Only after a real 'background' — iOS also reports 'inactive' → 'active'
  // when the notification or control centre is pulled down.
  useEffect(() => {
    let wasInBackground = false;
    const subscription = AppState.addEventListener('change', (state) => {
      if (state === 'background') {
        wasInBackground = true;
      } else if (state === 'active' && wasInBackground) {
        wasInBackground = false;
        refresh();
      }
    });
    return () => subscription.remove();
  }, [refresh]);

  return null;
};

export default function App() {
  const [showSplash, setShowSplash] = useState(true);

  return (
    <GestureHandlerRootView style={{ flex: 1 }}>
      <SafeAreaProvider>
        <DataProvider>
          <PrefetchOnLaunch />
          <RootNavigator />
          <StatusBar style="light" />
          {showSplash && <AppSplash onFinish={() => setShowSplash(false)} />}
        </DataProvider>
      </SafeAreaProvider>
    </GestureHandlerRootView>
  );
}
