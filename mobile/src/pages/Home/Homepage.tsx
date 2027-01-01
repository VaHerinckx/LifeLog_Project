import { useNavigation } from '@react-navigation/native';
import type { DrawerNavigationProp } from '@react-navigation/drawer';
import React, { useEffect, useMemo } from 'react';
import { StyleSheet, View } from 'react-native';

import PageHeader from '../../components/layout/PageHeader';
import PageWrapper from '../../components/layout/PageWrapper';
import { useData } from '../../context/DataContext';
import { CATEGORIES, type RootDrawerParamList } from '../../navigation/categories';
import { spacing } from '../../theme/theme';

import CategoryCard from './components/CategoryCard';

type NavProp = DrawerNavigationProp<RootDrawerParamList>;

interface TrackingRow {
  source_name?: string;
  last_successful_run?: string;
  latest_data_date?: string;
}

// Home itself isn't a card in its own grid.
const LINKED_CATEGORIES = CATEGORIES.filter((cat) => cat.screen !== 'HomeTab');

const TODAY_FORMATTER = new Intl.DateTimeFormat(undefined, {
  weekday: 'long',
  day: 'numeric',
  month: 'long',
  year: 'numeric',
});

const Homepage: React.FC = () => {
  // Per render, not module scope — a module-scope date freezes at app launch
  // and goes stale once the app stays open past midnight.
  const todayLabel = TODAY_FORMATTER.format(new Date());
  const navigation = useNavigation<NavProp>();
  const { datasets, fetchData, refresh } = useData();
  const trackingState = datasets.tracking;

  useEffect(() => {
    fetchData('tracking');
  }, [fetchData]);

  const lastRefreshByKey = useMemo(() => {
    const map = new Map<string, string>();
    for (const row of (trackingState?.data as TrackingRow[] | undefined) ?? []) {
      if (!row.source_name) continue;
      const value = row.last_successful_run || row.latest_data_date;
      if (value) map.set(row.source_name, value);
    }
    return map;
  }, [trackingState?.data]);

  return (
    <PageWrapper onRefresh={refresh}>
      <PageHeader title="LifeLog" description={todayLabel} />
      <View style={styles.grid}>
        {LINKED_CATEGORIES.map((cat) => (
          <CategoryCard
            key={cat.screen}
            category={cat}
            lastRefresh={cat.trackingKey ? lastRefreshByKey.get(cat.trackingKey) : undefined}
            trackingLoading={!!trackingState?.loading}
            onPress={() => navigation.navigate(cat.screen)}
          />
        ))}
      </View>
    </PageWrapper>
  );
};

const styles = StyleSheet.create({
  grid: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: spacing.md,
  },
});

export default Homepage;
