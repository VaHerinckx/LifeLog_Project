import React, { useMemo } from 'react';

import StatsGrid from '../../../components/common/StatsGrid';
import StatsScrollView from '../../../components/common/StatsScrollView';
import { formatCompactNumber } from '../../../utils/format';
import { average, mode, sum } from '../../../utils/statsCompute';
import type { Transaction } from './TransactionCard';

const FinanceStatsTab: React.FC<{ transactions: Transaction[] }> = ({ transactions }) => {
  const stats = useMemo(
    () => [
      {
        key: 'count',
        icon: 'document-text-outline' as const,
        value: transactions.length.toString(),
        label: 'Total Transactions',
      },
      {
        key: 'income',
        icon: 'trending-up-outline' as const,
        value: `${formatCompactNumber(sum(transactions, 'movement', 0, (t) => t.transaction_type === 'income'))} €`,
        label: 'Total Income',
      },
      {
        key: 'expenses',
        icon: 'cash-outline' as const,
        value: `${formatCompactNumber(sum(transactions, 'movement', 0, (t) => t.transaction_type === 'expense'))} €`,
        label: 'Total Expenses',
      },
      {
        key: 'net',
        icon: 'trending-up-outline' as const,
        value: `${formatCompactNumber(sum(transactions, 'movement'))} €`,
        label: 'Net Balance',
      },
      {
        key: 'avg_transaction',
        icon: 'cash-outline' as const,
        value: `${average(transactions, 'corrected_eur', { decimals: 0, filter: (t) => t.transaction_type === 'expense' })} €`,
        label: 'Average Transaction',
      },
      {
        key: 'top_category',
        icon: 'pricetag-outline' as const,
        value: mode(transactions, 'category') || '–',
        label: 'Most Frequent Category',
      },
      {
        key: 'top_counterparty',
        icon: 'bag-outline' as const,
        value: mode(transactions, 'note') || '–',
        label: 'Most Frequent Counterparty',
      },
    ],
    [transactions],
  );

  return (
    <StatsScrollView>
      <StatsGrid stats={stats} />
    </StatsScrollView>
  );
};

export default FinanceStatsTab;
