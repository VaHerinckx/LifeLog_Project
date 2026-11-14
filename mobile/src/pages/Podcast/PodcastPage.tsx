import React from 'react';

import CollectionPage from '../../components/common/CollectionPage';
import { type ViewMode } from '../../components/common/ContentGrid';
import { useDataset } from '../../hooks/useDataset';
import { useFilters } from '../../hooks/useFilters';
import type { FilterFieldConfig } from '../../utils/filterUtils';
import { sortByDateDesc } from '../../utils/sort';

import EpisodeCard, { type Episode } from './components/EpisodeCard';
import EpisodeDetails from './components/EpisodeDetails';
import PodcastChartsTab from './components/PodcastChartsTab';
import PodcastStatsTab from './components/PodcastStatsTab';

const PODCAST_FILTER_CONFIGS: FilterFieldConfig[] = [
  { key: 'listened_date', label: 'Listened Date', type: 'daterange', field: 'listened_date' },
  { key: 'listened_year', label: 'Listened Year', type: 'multiselect', field: 'listened_year', sortType: 'numericDesc' },
  { key: 'podcast_name', label: 'Podcast', type: 'multiselect', field: 'podcast_name' },
  { key: 'artist', label: 'Host', type: 'multiselect', field: 'artist' },
  { key: 'genre', label: 'Genre', type: 'multiselect', field: 'genre' },
  { key: 'language', label: 'Language', type: 'multiselect', field: 'language' },
  {
    key: 'is_recurring_podcast_label',
    label: 'Recurring Podcast',
    type: 'multiselect',
    field: 'is_recurring_podcast_label',
    staticOptions: ['Yes', 'No'],
  },
];

// Boolean columns arrive as 0/1 numbers from the CSV's dynamic typing — derive
// Yes/No labels so FilteringPanel's multiselect (string-based) can match them,
// same intent as the website's DataContext type-conversion for podcasts.
const transformEpisodes = (rows: any[]): Episode[] =>
  sortByDateDesc(
    (rows as Episode[]).map((e) => ({
      ...e,
      is_recurring_podcast_label: Number(e.is_recurring_podcast) === 1 ? 'Yes' : 'No',
      is_new_recurring_podcast_label: Number(e.is_new_recurring_podcast) === 1 ? 'Yes' : 'No',
    })),
    'listened_date',
  );

const episodeKey = (item: Episode, i: number) => String(item.episode_uuid ?? i);

const renderEpisodeCard = (episode: Episode, mode: ViewMode, onPress: (episode: Episode) => void) => (
  <EpisodeCard episode={episode} viewMode={mode} onPress={onPress} />
);

const renderEpisodeDetails = (episode: Episode | null, onClose: () => void) => (
  <EpisodeDetails episode={episode} onClose={onClose} />
);

const renderStatsTab = (episodes: Episode[]) => <PodcastStatsTab episodes={episodes} />;
const renderChartsTab = (episodes: Episode[]) => <PodcastChartsTab episodes={episodes} />;

const PodcastPage: React.FC = () => {
  const { data: episodes, loading, error, retry } = useDataset<Episode>('podcasts', transformEpisodes);
  const { filtered, panelProps } = useFilters(episodes, PODCAST_FILTER_CONFIGS);

  return (
    <CollectionPage
      contentTab={{ value: 'episodes', label: 'Episodes', icon: 'headset' }}
      itemNoun="episodes"
      loadingCategory="PodcastTab"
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

export default PodcastPage;
