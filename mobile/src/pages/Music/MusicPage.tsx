import React, { useMemo } from 'react';

import CollectionPage from '../../components/common/CollectionPage';
import { type ViewMode } from '../../components/common/ContentGrid';
import { useDataset } from '../../hooks/useDataset';
import { useFilters } from '../../hooks/useFilters';
import type { DateRangeValue, FilterFieldConfig } from '../../utils/filterUtils';
import { sortByDateDesc } from '../../utils/sort';

import MusicCard, { type Track } from './components/MusicCard';
import MusicChartsTab, { type Scrobble } from './components/MusicChartsTab';
import MusicDetails from './components/MusicDetails';
import MusicStatsTab from './components/MusicStatsTab';
import { trackKey } from './trackKey';

export interface RawScrobble extends Scrobble {
  album_name?: string;
  album_artwork_url?: string;
  artist_artwork_url?: string;
  simplified_genre?: string;
  track_duration?: number;
  album_release_date?: string;
  artist_popularity?: number;
  track_popularity?: number;
  followers?: number;
  completion?: number | string;
  listening_year?: string | number;
}

// The raw dataset is one row per individual scrobble (play event) — this app's
// largest dataset by far, so unlike Reading/Movies/Nutrition/Health, rendering
// content cards 1:1 with rows isn't practical (nor useful — the same track
// would repeat once per play). Aggregate into one card per unique
// artist+track, in a single O(n) pass, mirroring Movies' dedupeAndAnnotate.
const aggregateScrobbles = (rows: RawScrobble[]): Track[] => {
  interface Accumulator {
    track: Track;
    completionSum: number;
    completionCount: number;
    years: Set<string>;
  }

  const byKey = new Map<string, Accumulator>();

  for (const row of rows) {
    const key = trackKey(row.artist_name, row.track_name);
    let entry = byKey.get(key);

    if (!entry) {
      entry = {
        track: {
          key,
          track_name: row.track_name,
          artist_name: row.artist_name,
          album_name: row.album_name,
          album_artwork_url: row.album_artwork_url,
          artist_artwork_url: row.artist_artwork_url,
          simplified_genre: row.simplified_genre,
          track_duration: row.track_duration,
          album_release_date: row.album_release_date,
          artist_popularity: row.artist_popularity,
          track_popularity: row.track_popularity,
          followers: row.followers,
          playCount: 0,
          totalListeningMinutes: 0,
          avgCompletion: 0,
          firstPlayed: row.timestamp,
          lastPlayed: row.timestamp,
          years: [],
        },
        completionSum: 0,
        completionCount: 0,
        years: new Set(),
      };
      byKey.set(key, entry);
    }

    entry.track.playCount += 1;
    entry.track.totalListeningMinutes += Number(row.listening_minutes) || 0;

    if (row.completion !== undefined && row.completion !== null && row.completion !== '') {
      entry.completionSum += Number(row.completion) || 0;
      entry.completionCount += 1;
    }

    if (row.timestamp) {
      if (!entry.track.firstPlayed || row.timestamp < entry.track.firstPlayed) entry.track.firstPlayed = row.timestamp;
      if (!entry.track.lastPlayed || row.timestamp > entry.track.lastPlayed) entry.track.lastPlayed = row.timestamp;
    }
    if (row.listening_year) entry.years.add(String(row.listening_year));
  }

  const tracks = Array.from(byKey.values()).map((entry) => ({
    ...entry.track,
    avgCompletion: entry.completionCount > 0 ? entry.completionSum / entry.completionCount : 0,
    years: Array.from(entry.years),
  }));

  return sortByDateDesc(tracks, 'lastPlayed');
};

const MUSIC_FILTER_CONFIGS: FilterFieldConfig[] = [
  { key: 'listening_date', label: 'Listening Date', type: 'daterange', field: 'lastPlayed' },
  { key: 'years', label: 'Listening Year', type: 'multiselect', field: 'years', sortType: 'numericDesc' },
  { key: 'simplified_genre', label: 'Genre', type: 'multiselect', field: 'simplified_genre' },
  { key: 'artist_name', label: 'Artist', type: 'multiselect', field: 'artist_name' },
  { key: 'track_name', label: 'Track', type: 'multiselect', field: 'track_name' },
  { key: 'album_name', label: 'Album', type: 'multiselect', field: 'album_name' },
];

const cardKey = (item: Track, i: number) => item.key ?? String(i);

const renderMusicCard = (track: Track, mode: ViewMode, onPress: (track: Track) => void) => (
  <MusicCard track={track} viewMode={mode} onPress={onPress} />
);

const renderMusicDetails = (track: Track | null, onClose: () => void) => (
  <MusicDetails track={track} onClose={onClose} />
);

const renderStatsTab = (tracks: Track[]) => <MusicStatsTab tracks={tracks} />;

const MusicPage: React.FC = () => {
  // Charts need per-play granularity, so keep the raw scrobbles and derive
  // the aggregated tracks from them (instead of a useDataset transform).
  const { data: scrobbles, loading, error, retry } = useDataset<RawScrobble>('music');

  const tracks = useMemo<Track[]>(
    () => (scrobbles.length === 0 ? [] : aggregateScrobbles(scrobbles)),
    [scrobbles],
  );

  const { filtered, filters, panelProps } = useFilters(tracks, MUSIC_FILTER_CONFIGS);

  const filteredTrackKeys = useMemo(() => new Set(filtered.map((t) => t.key)), [filtered]);

  return (
    <CollectionPage
      contentTab={{ value: 'tracks', label: 'Tracks', icon: 'musical-notes' }}
      itemNoun="tracks"
      loadingCategory="MusicTab"
      loadingLabel="Loading music…"
      loading={loading}
      error={error}
      onRetry={retry}
      items={tracks}
      filtered={filtered}
      panelProps={panelProps}
      keyExtractor={cardKey}
      renderCard={renderMusicCard}
      renderDetails={renderMusicDetails}
      renderStatsTab={renderStatsTab}
      renderChartsTab={() => (
        <MusicChartsTab
          scrobbles={scrobbles}
          trackKeys={filteredTrackKeys}
          dateRange={filters.listening_date as DateRangeValue}
          years={filters.years as string[]}
        />
      )}
    />
  );
};

export default MusicPage;
