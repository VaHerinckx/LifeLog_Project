import React from 'react';

import CollectionPage from '../../components/common/CollectionPage';
import { type ViewMode } from '../../components/common/ContentGrid';
import { useDataset } from '../../hooks/useDataset';
import { useFilters } from '../../hooks/useFilters';
import type { FilterFieldConfig } from '../../utils/filterUtils';
import { sortByDateDesc } from '../../utils/sort';

import EpisodeCard, { type Episode } from './components/EpisodeCard';
import EpisodeDetails from './components/EpisodeDetails';
import ShowsChartsTab from './components/ShowsChartsTab';
import ShowsStatsTab from './components/ShowsStatsTab';

const SHOWS_FILTER_CONFIGS: FilterFieldConfig[] = [
  { key: 'watch_date', label: 'Watch Date', type: 'daterange', field: 'watched_at' },
  { key: 'watch_year', label: 'Watch Year', type: 'multiselect', field: 'watch_year', sortType: 'numericDesc' },
  { key: 'show_title', label: 'Show Title', type: 'multiselect', field: 'show_title' },
  { key: 'show_rating', label: 'Show Rating', type: 'multiselect', field: 'show_rating', sortType: 'numericDesc' },
  { key: 'season_rating', label: 'Season Rating', type: 'multiselect', field: 'season_rating', sortType: 'numericDesc' },
  { key: 'episode_rating', label: 'Episode Rating', type: 'multiselect', field: 'episode_rating', sortType: 'numericDesc' },
];

const transformEpisodes = (rows: any[]): Episode[] => sortByDateDesc(rows as Episode[], 'watched_at');

const episodeKey = (item: Episode, i: number) => String(item.watch_id ?? i);

const renderEpisodeCard = (episode: Episode, mode: ViewMode, onPress: (episode: Episode) => void) => (
  <EpisodeCard episode={episode} viewMode={mode} onPress={onPress} />
);

const renderEpisodeDetails = (episode: Episode | null, onClose: () => void) => (
  <EpisodeDetails episode={episode} onClose={onClose} />
);

const renderStatsTab = (episodes: Episode[]) => <ShowsStatsTab episodes={episodes} />;
const renderChartsTab = (episodes: Episode[]) => <ShowsChartsTab episodes={episodes} />;

const ShowsPage: React.FC = () => {
  const { data: episodes, loading, error, retry } = useDataset<Episode>('shows', transformEpisodes);
  const { filtered, panelProps } = useFilters(episodes, SHOWS_FILTER_CONFIGS);

  return (
    <CollectionPage
      contentTab={{ value: 'episodes', label: 'Episodes', icon: 'tv' }}
      itemNoun="episodes"
      loadingCategory="ShowsTab"
      loadingLabel="Loading episodes…"
      loading={loading}
      error={error}
      onRetry={retry}
      items={episodes}
      filtered={filtered}
      panelProps={panelProps}
      keyExtractor={episodeKey}
      renderCard={renderEpisodeCard}
      renderDetails={renderEpisodeDetails}
      renderStatsTab={renderStatsTab}
      renderChartsTab={renderChartsTab}
    />
  );
};

export default ShowsPage;
