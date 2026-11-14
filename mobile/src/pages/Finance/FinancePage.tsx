import React from 'react';

import CollectionPage from '../../components/common/CollectionPage';
import { type ViewMode } from '../../components/common/ContentGrid';
import { useDataset } from '../../hooks/useDataset';
import { useFilters } from '../../hooks/useFilters';
import type { FilterFieldConfig } from '../../utils/filterUtils';
import { sortByDateDesc } from '../../utils/sort';

import FinanceChartsTab from './components/FinanceChartsTab';
import FinanceStatsTab from './components/FinanceStatsTab';
import TransactionCard, { type Transaction } from './components/TransactionCard';
import TransactionDetails from './components/TransactionDetails';

const FINANCE_FILTER_CONFIGS: FilterFieldConfig[] = [
  { key: 'transaction_date', label: 'Transaction Date', type: 'daterange', field: 'date' },
  { key: 'transaction_year', label: 'Transaction Year', type: 'multiselect', field: 'transaction_year', sortType: 'numericDesc' },
  { key: 'category', label: 'Category', type: 'multiselect', field: 'category' },
  { key: 'subcategory', label: 'Subcategory', type: 'multiselect', field: 'subcategory' },
  { key: 'note', label: 'Counterparty', type: 'multiselect', field: 'note' },
  { key: 'accounts', label: 'Accounts', type: 'multiselect', field: 'accounts' },
  { key: 'transaction_type', label: 'Transaction Type', type: 'multiselect', field: 'transaction_type' },
];

const transformTransactions = (rows: any[]): Transaction[] => sortByDateDesc(rows as Transaction[], 'date');

const transactionKey = (item: Transaction, i: number) => String(item.transaction_id ?? i);

const renderTransactionCard = (
  transaction: Transaction,
  mode: ViewMode,
  onPress: (transaction: Transaction) => void,
) => <TransactionCard transaction={transaction} viewMode={mode} onPress={onPress} />;

const renderTransactionDetails = (transaction: Transaction | null, onClose: () => void) => (
  <TransactionDetails transaction={transaction} onClose={onClose} />
);

const renderStatsTab = (transactions: Transaction[]) => <FinanceStatsTab transactions={transactions} />;
const renderChartsTab = (transactions: Transaction[]) => <FinanceChartsTab transactions={transactions} />;

const FinancePage: React.FC = () => {
  const { data: transactions, loading, error, retry } = useDataset<Transaction>('finances', transformTransactions);
  const { filtered, panelProps } = useFilters(transactions, FINANCE_FILTER_CONFIGS);

  return (
    <CollectionPage
      contentTab={{ value: 'transactions', label: 'Transactions', icon: 'cash' }}
      itemNoun="transactions"
      loadingCategory="FinanceTab"
      loadingLabel="Loading transactions…"
      loading={loading}
      error={error}
      onRetry={retry}
      items={transactions}
      filtered={filtered}
      panelProps={panelProps}
      defaultViewMode="list"
      keyExtractor={transactionKey}
      renderCard={renderTransactionCard}
      renderDetails={renderTransactionDetails}
      renderStatsTab={renderStatsTab}
      renderChartsTab={renderChartsTab}
    />
  );
};

export default FinancePage;
