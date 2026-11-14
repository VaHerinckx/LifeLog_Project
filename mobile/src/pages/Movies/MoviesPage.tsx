import React from 'react';

import CollectionPage from '../../components/common/CollectionPage';
import { type ViewMode } from '../../components/common/ContentGrid';
import { useDataset } from '../../hooks/useDataset';
import { useFilters } from '../../hooks/useFilters';
import type { FilterFieldConfig } from '../../utils/filterUtils';
import { sortByDateDesc } from '../../utils/sort';

import MovieCard, { type Movie } from './components/MovieCard';
import MovieDetails from './components/MovieDetails';
import MoviesChartsTab from './components/MoviesChartsTab';
import MoviesStatsTab from './components/MoviesStatsTab';

interface RawMovieRow extends Omit<Movie, 'genres' | 'isRewatch'> {
  genre?: string;
}

const MOVIES_FILTER_CONFIGS: FilterFieldConfig[] = [
  { key: 'watch_date', label: 'Watch Date', type: 'daterange', field: 'date' },
  { key: 'watch_year', label: 'Watch Year', type: 'multiselect', field: 'watch_year', sortType: 'numericDesc' },
  { key: 'year', label: 'Release Year', type: 'multiselect', field: 'year', sortType: 'numericDesc' },
  { key: 'genres', label: 'Genre', type: 'multiselect', field: 'genres' },
  { key: 'director', label: 'Director', type: 'multiselect', field: 'director' },
  { key: 'original_language', label: 'Language', type: 'multiselect', field: 'original_language' },
  { key: 'rating', label: 'Rating', type: 'multiselect', field: 'rating', sortType: 'numericDesc' },
];

// The CSV has one row per (movie, genre). Dedupe by movie_id and collect genres,
// sort newest-first, then flag rewatches by (name, year) in CHRONOLOGICAL order
// (walking the sorted list from the oldest end) — flagging in raw CSV order
// mislabels which viewing was the rewatch whenever the file isn't oldest-first.
const transformMovies = (rows: any[]): Movie[] => {
  const byId = new Map<string, Movie>();

  for (const row of rows as RawMovieRow[]) {
    const id = String(row.movie_id ?? '');
    if (!id) continue;
    const existing = byId.get(id);
    if (existing) {
      if (row.genre && !existing.genres!.includes(row.genre)) {
        existing.genres!.push(row.genre);
      }
    } else {
      byId.set(id, {
        ...row,
        genres: row.genre ? [row.genre] : [],
        isRewatch: false,
      });
    }
  }

  const sorted = sortByDateDesc(Array.from(byId.values()), 'date');

  const seen = new Set<string>();
  for (let i = sorted.length - 1; i >= 0; i--) {
    const movie = sorted[i];
    const key = `${movie.name}-${movie.year}`;
    movie.isRewatch = seen.has(key);
    seen.add(key);
  }

  return sorted;
};

const movieKey = (item: Movie, i: number) => String(item.movie_id ?? i);

const renderMovieCard = (movie: Movie, mode: ViewMode, onPress: (movie: Movie) => void) => (
  <MovieCard movie={movie} viewMode={mode} onPress={onPress} />
);

const renderMovieDetails = (movie: Movie | null, onClose: () => void) => (
  <MovieDetails movie={movie} onClose={onClose} />
);

const renderStatsTab = (movies: Movie[]) => <MoviesStatsTab movies={movies} />;
const renderChartsTab = (movies: Movie[]) => <MoviesChartsTab movies={movies} />;

const MoviesPage: React.FC = () => {
  const { data: movies, loading, error, retry } = useDataset<Movie>('movies', transformMovies);
  const { filtered, panelProps } = useFilters(movies, MOVIES_FILTER_CONFIGS);

  return (
    <CollectionPage
      contentTab={{ value: 'movies', label: 'Movies', icon: 'film' }}
      itemNoun="movies"
      loadingCategory="MoviesTab"
      loadingLabel="Loading movies…"
      loading={loading}
      error={error}
      onRetry={retry}
      items={movies}
      filtered={filtered}
      panelProps={panelProps}
      keyExtractor={movieKey}
      renderCard={renderMovieCard}
      renderDetails={renderMovieDetails}
      renderStatsTab={renderStatsTab}
      renderChartsTab={renderChartsTab}
    />
  );
};

export default MoviesPage;
