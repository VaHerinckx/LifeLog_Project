import React, { useMemo } from 'react';

import CollectionPage from '../../components/common/CollectionPage';
import { type ViewMode } from '../../components/common/ContentGrid';
import { useDataset } from '../../hooks/useDataset';
import { useFilters } from '../../hooks/useFilters';
import type { FilterFieldConfig } from '../../utils/filterUtils';
import { sortByDateDesc } from '../../utils/sort';

import BookCard, { type Book } from './components/BookCard';
import BookDetails from './components/BookDetails';
import ReadingChartsTab from './components/ReadingChartsTab';
import ReadingStatsTab from './components/ReadingStatsTab';

const READING_FILTER_CONFIGS: FilterFieldConfig[] = [
  { key: 'reading_date', label: 'Reading Date', type: 'daterange', field: 'timestamp' },
  { key: 'reading_year', label: 'Year', type: 'multiselect', field: 'reading_year', sortType: 'numericDesc' },
  {
    key: 'fiction_yn',
    label: 'Type',
    type: 'multiselect',
    field: 'fiction_yn',
    staticOptions: ['Fiction', 'Non-Fiction'],
  },
  { key: 'reading_format', label: 'Format', type: 'multiselect', field: 'reading_format' },
  { key: 'genre', label: 'Genre', type: 'multiselect', field: 'genre' },
  { key: 'author', label: 'Author', type: 'multiselect', field: 'author' },
  { key: 'my_rating', label: 'Rating', type: 'multiselect', field: 'my_rating', sortType: 'numericDesc' },
];

// Module scope so useDataset/CollectionPage memos stay stable.
const transformBooks = (rows: any[]): Book[] => sortByDateDesc(rows as Book[], 'timestamp');

const bookKey = (item: Book, i: number) => String(item.book_id ?? i);

const renderBookCard = (book: Book, mode: ViewMode, onPress: (book: Book) => void) => (
  <BookCard book={book} viewMode={mode} onPress={onPress} />
);

const renderBookDetails = (book: Book | null, onClose: () => void) => (
  <BookDetails book={book} onClose={onClose} />
);

const renderStatsTab = (books: Book[]) => <ReadingStatsTab books={books} />;

const ReadingPage: React.FC = () => {
  const { data: books, loading, error, retry } = useDataset<Book>('reading_books', transformBooks);
  const { filtered, panelProps } = useFilters(books, READING_FILTER_CONFIGS);

  const filteredBookIds = useMemo(() => new Set(filtered.map((book) => String(book.book_id))), [filtered]);

  return (
    <CollectionPage
      contentTab={{ value: 'books', label: 'Books', icon: 'book' }}
      itemNoun="books"
      loadingCategory="ReadingTab"
      loadingLabel="Loading books…"
      loading={loading}
      error={error}
      onRetry={retry}
      items={books}
      filtered={filtered}
      panelProps={panelProps}
      keyExtractor={bookKey}
      renderCard={renderBookCard}
      renderDetails={renderBookDetails}
      renderStatsTab={renderStatsTab}
      renderChartsTab={() => <ReadingChartsTab bookIds={filteredBookIds} />}
    />
  );
};

export default ReadingPage;
