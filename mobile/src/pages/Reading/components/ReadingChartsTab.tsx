import React, { useEffect, useMemo } from 'react';

import ChartsScrollView from '../../../components/charts/ChartsScrollView';
import RankingChartCard from '../../../components/charts/RankingChartCard';
import TimeSeriesChartCard from '../../../components/charts/TimeSeriesChartCard';
import ErrorRetryBox from '../../../components/common/ErrorRetryBox';
import LoadingSpinner from '../../../components/common/LoadingSpinner';
import { useData } from '../../../context/DataContext';
import { type DimensionOption, type MetricOption } from '../../../utils/chartData';

interface ReadingSession {
  book_id?: number | string;
  timestamp?: string;
  page_split?: number;
  my_rating?: number;
}

interface Book {
  book_id?: number | string;
  author?: string;
  genre?: string;
  title?: string;
  reading_format?: string;
  number_of_pages?: number;
  pages_per_day?: number;
  reading_duration_final?: number;
  my_rating?: number;
}

// Ported from the website's TimeSeriesBarChart metricOptions on ReadingPage.jsx.
const METRIC_OPTIONS: MetricOption[] = [
  { value: 'books', label: 'Books', aggregation: 'count_distinct', field: 'book_id', decimals: 0 },
  { value: 'pages', label: 'Pages', aggregation: 'sum', field: 'page_split', decimals: 0 },
  { value: 'pages_per_session', label: 'Pages/Session', aggregation: 'average', field: 'page_split', decimals: 0 },
  { value: 'rating', label: 'Rating', aggregation: 'average', field: 'my_rating', decimals: 1, suffix: '★' },
];

// Ported from the website's TopChart dimensionOptions/metricOptions on ReadingPage.jsx
// (artwork/focus-mode/top-N control/sort-toggle skipped — see mobile/CLAUDE.md).
const DIMENSION_OPTIONS: DimensionOption[] = [
  { value: 'author', label: 'Author', field: 'author' },
  { value: 'genre', label: 'Genre', field: 'genre' },
  { value: 'title', label: 'Book', field: 'title' },
  { value: 'format', label: 'Format', field: 'reading_format' },
];

const RANK_METRIC_OPTIONS: MetricOption[] = [
  { value: 'pages', label: 'Total Pages', aggregation: 'sum', field: 'number_of_pages', decimals: 0 },
  { value: 'books', label: 'Total Books', aggregation: 'count_distinct', field: 'book_id', decimals: 0 },
  { value: 'pages_per_day', label: 'Avg Pages/Day', aggregation: 'average', field: 'pages_per_day', decimals: 0 },
  { value: 'completion_time', label: 'Completion Time', aggregation: 'sum', field: 'reading_duration_final', decimals: 0, suffix: ' days' },
  { value: 'rating', label: 'Avg Rating', aggregation: 'average', field: 'my_rating', decimals: 1, suffix: '★' },
];

interface ReadingChartsTabProps {
  /** Book ids to include, bridged from the Books tab's active filters. Undefined = no filtering. */
  bookIds?: Set<string>;
}

const ReadingChartsTab: React.FC<ReadingChartsTabProps> = ({ bookIds }) => {
  const { datasets, fetchData } = useData();
  const state = datasets.reading_sessions;
  const booksState = datasets.reading_books;

  useEffect(() => {
    fetchData('reading_sessions');
    fetchData('reading_books');
  }, [fetchData]);

  const sessions = useMemo(() => {
    const all = (state?.data as ReadingSession[]) ?? [];
    if (!bookIds) return all;
    return all.filter((session) => bookIds.has(String(session.book_id)));
  }, [state?.data, bookIds]);

  const books = useMemo(() => {
    const all = (booksState?.data as Book[]) ?? [];
    if (!bookIds) return all;
    return all.filter((book) => bookIds.has(String(book.book_id)));
  }, [booksState?.data, bookIds]);

  if (!state || state.loading || !booksState || booksState.loading) {
    return <LoadingSpinner category="ReadingTab" label="Loading reading activity…" />;
  }

  if (state.error || booksState.error) {
    return (
      <ErrorRetryBox
        message={state.error || booksState.error}
        onRetry={() => {
          fetchData('reading_sessions', { force: true });
          fetchData('reading_books', { force: true });
        }}
      />
    );
  }

  return (
    <ChartsScrollView>
      <TimeSeriesChartCard
        title="Reading Activity"
        data={sessions}
        dateField="timestamp"
        metricOptions={METRIC_OPTIONS}
        defaultMetric="pages"
      />
      <RankingChartCard
        title="Top Books"
        data={books}
        dimensionOptions={DIMENSION_OPTIONS}
        metricOptions={RANK_METRIC_OPTIONS}
        defaultDimension="author"
        defaultMetric="pages"
      />
    </ChartsScrollView>
  );
};

export default ReadingChartsTab;
