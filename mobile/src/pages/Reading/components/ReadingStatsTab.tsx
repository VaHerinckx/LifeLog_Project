import React, { useMemo } from 'react';

import StatsGrid from '../../../components/common/StatsGrid';
import StatsScrollView from '../../../components/common/StatsScrollView';
import { average, sum } from '../../../utils/statsCompute';
import type { Book } from './BookCard';

const ReadingStatsTab: React.FC<{ books: Book[] }> = ({ books }) => {
  const stats = useMemo(
    () => [
      { key: 'books', icon: 'book' as const, value: String(books.length), label: 'Books Read' },
      {
        key: 'pages',
        icon: 'document-text-outline' as const,
        value: sum(books, 'number_of_pages').toLocaleString(),
        label: 'Total Pages',
      },
      {
        key: 'rating',
        icon: 'star' as const,
        value: average(books, 'my_rating', { decimals: 1, filter: (b) => Number(b.my_rating) > 0 }).toString(),
        label: 'Average Rating',
      },
      {
        key: 'pages_per_day',
        icon: 'time-outline' as const,
        value: average(books, 'pages_per_day', { decimals: 0, filter: (b) => Number(b.pages_per_day) > 0 }).toString(),
        label: 'Avg. Pages / Day',
      },
    ],
    [books],
  );

  return (
    <StatsScrollView>
      <StatsGrid stats={stats} />
    </StatsScrollView>
  );
};

export default ReadingStatsTab;
