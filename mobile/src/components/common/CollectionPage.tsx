/**
 * CollectionPage - the shared shell of every data page (Reading, Music,
 * Movies, Podcasts, Shows, Health, Nutrition, Finance): filter row +
 * swipeable content/stats/charts tabs + content grid + count text + details
 * modal. Pages supply data via useDataset/useFilters and render props; they
 * never assemble this layout themselves (see mobile/CLAUDE.md's reuse rule).
 *
 * The render props (renderCard etc.) should be module-scope functions in the
 * page file so list rows stay referentially stable.
 */

import type { Ionicons } from '@expo/vector-icons';
import React, { useCallback, useMemo, useState } from 'react';
import { Text, View } from 'react-native';

import type { FilterPanelProps } from '../../hooks/useFilters';
import type { RootDrawerParamList } from '../../navigation/categories';
import FilteringPanel from '../filters/FilteringPanel';
import PageWrapper from '../layout/PageWrapper';
import { pageListStyles } from '../../styles/pageListStyles';

import ContentGrid, { type ViewMode } from './ContentGrid';
import ErrorRetryBox from './ErrorRetryBox';
import LoadingSpinner from './LoadingSpinner';
import SegmentedToggle from './SegmentedToggle';
import SwipeableTabs from './SwipeableTabs';

export interface CollectionPageProps<T> {
  /** Content tab's bottom-bar entry; 'stats' and 'charts' tabs are appended automatically. */
  contentTab: { value: string; label: string; icon: keyof typeof Ionicons.glyphMap };
  /** Plural noun for count text and empty label: "books", "tracks", ... */
  itemNoun: string;
  /** LoadingSpinner category (nav category name, e.g. "ReadingTab"). */
  loadingCategory: Exclude<keyof RootDrawerParamList, 'HomeTab'>;
  loadingLabel: string;
  loading: boolean;
  error?: string;
  onRetry: () => void;
  /** Full transformed dataset (for the "N of M" count). */
  items: T[];
  /** Rows passing the active filters (from useFilters). */
  filtered: T[];
  panelProps: FilterPanelProps<T>;
  defaultViewMode?: ViewMode;
  keyExtractor: (item: T, index: number) => string;
  renderCard: (item: T, mode: ViewMode, onPress: (item: T) => void) => React.ReactElement;
  renderDetails: (item: T | null, onClose: () => void) => React.ReactNode;
  renderStatsTab: (filtered: T[]) => React.ReactNode;
  renderChartsTab: (filtered: T[]) => React.ReactNode;
}

function CollectionPage<T extends Record<string, any>>({
  contentTab,
  itemNoun,
  loadingCategory,
  loadingLabel,
  loading,
  error,
  onRetry,
  items,
  filtered,
  panelProps,
  defaultViewMode = 'grid',
  keyExtractor,
  renderCard,
  renderDetails,
  renderStatsTab,
  renderChartsTab,
}: CollectionPageProps<T>) {
  const [tab, setTab] = useState<string>(contentTab.value);
  const [viewMode, setViewMode] = useState<ViewMode>(defaultViewMode);
  const [selected, setSelected] = useState<T | null>(null);

  const tabValues = useMemo(() => [contentTab.value, 'stats', 'charts'], [contentTab.value]);

  const toggleOptions = useMemo(
    () => [
      { value: contentTab.value, label: contentTab.label, icon: contentTab.icon },
      { value: 'stats', label: 'Stats', icon: 'stats-chart-outline' as const },
      { value: 'charts', label: 'Charts', icon: 'bar-chart' as const },
    ],
    [contentTab.value, contentTab.label, contentTab.icon],
  );

  const openDetails = useCallback((item: T) => setSelected(item), []);
  const closeDetails = useCallback(() => setSelected(null), []);

  const renderItem = useCallback(
    (item: T, mode: ViewMode) => renderCard(item, mode, openDetails),
    [renderCard, openDetails],
  );

  const renderContentTab = () => {
    if (loading) {
      return <LoadingSpinner category={loadingCategory} label={loadingLabel} />;
    }

    if (error) {
      return <ErrorRetryBox message={error} onRetry={onRetry} />;
    }

    return (
      <>
        <ContentGrid
          items={filtered}
          viewMode={viewMode}
          onViewModeChange={setViewMode}
          keyExtractor={keyExtractor}
          renderItem={renderItem}
          emptyLabel={`No ${itemNoun} found.`}
          toolbarLeft={
            <Text style={pageListStyles.countText}>
              {filtered.length === items.length
                ? `${items.length} ${itemNoun}`
                : `${filtered.length} of ${items.length} ${itemNoun}`}
            </Text>
          }
        />

        {renderDetails(selected, closeDetails)}
      </>
    );
  };

  return (
    <PageWrapper
      scroll={false}
      bottomBar={<SegmentedToggle options={toggleOptions} value={tab} onChange={setTab} />}
    >
      <View style={pageListStyles.filterRow}>
        <FilteringPanel {...panelProps} />
      </View>

      <SwipeableTabs values={tabValues} value={tab} onChange={setTab}>
        {tab === contentTab.value
          ? renderContentTab()
          : tab === 'stats'
            ? renderStatsTab(filtered)
            : renderChartsTab(filtered)}
      </SwipeableTabs>
    </PageWrapper>
  );
}

export default CollectionPage;
