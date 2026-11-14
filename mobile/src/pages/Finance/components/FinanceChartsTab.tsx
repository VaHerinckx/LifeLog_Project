import React from 'react';

import ChartsScrollView from '../../../components/charts/ChartsScrollView';
import RankingChartCard from '../../../components/charts/RankingChartCard';
import TimeSeriesChartCard from '../../../components/charts/TimeSeriesChartCard';
import { type DimensionOption, type MetricOption } from '../../../utils/chartData';

import type { Transaction } from './TransactionCard';

interface FinanceChartsTabProps {
  /** Already-filtered transactions from the Transactions tab. */
  transactions: Transaction[];
}

// Ported from the website's TimeSeriesBarChart metricOptions on FinancePage.jsx.
// "Cumulative Balance" is skipped — it needs a running total across periods,
// a different computation from groupByPeriod's per-bucket aggregation.
const METRIC_OPTIONS: MetricOption[] = [
  {
    value: 'expenses',
    label: 'Total Expenses',
    aggregation: 'sum',
    field: 'corrected_eur',
    decimals: 0,
    suffix: '€',
    filter: (row) => row.transaction_type === 'expense',
  },
  {
    value: 'incomes',
    label: 'Total Incomes',
    aggregation: 'sum',
    field: 'corrected_eur',
    decimals: 0,
    suffix: '€',
    filter: (row) => row.transaction_type === 'income' && row.note !== 'Initial capital',
  },
  { value: 'average_amount', label: 'Average Amount', aggregation: 'average', field: 'corrected_eur', decimals: 0, suffix: '€' },
  { value: 'balance', label: 'Balance', aggregation: 'sum', field: 'movement', decimals: 0, suffix: '€' },
  { value: 'transactions', label: 'Total Transactions', aggregation: 'count_distinct', field: 'transaction_id', decimals: 0 },
];

// Ported from the website's TopChart dimensionOptions/metricOptions on FinancePage.jsx
// (top-N control/sort-toggle skipped — see mobile/CLAUDE.md).
const DIMENSION_OPTIONS: DimensionOption[] = [
  { value: 'category', label: 'Category', field: 'category' },
  { value: 'subcategory', label: 'Subcategory', field: 'subcategory' },
  { value: 'counterparty', label: 'Counterparty', field: 'note' },
  { value: 'accounts', label: 'Accounts', field: 'accounts' },
];

const RANK_METRIC_OPTIONS: MetricOption[] = [
  {
    value: 'total_expenses',
    label: 'Total Expenses',
    aggregation: 'sum',
    field: 'corrected_eur',
    decimals: 0,
    suffix: '€',
    filter: (row) => row.transaction_type === 'expense',
  },
  {
    value: 'total_incomes',
    label: 'Total Incomes',
    aggregation: 'sum',
    field: 'corrected_eur',
    decimals: 0,
    suffix: '€',
    filter: (row) => row.transaction_type === 'income' && row.note !== 'Initial capital',
  },
  { value: 'transactions', label: 'Total Transactions', aggregation: 'count_distinct', field: 'transaction_id', decimals: 0 },
];

const FinanceChartsTab: React.FC<FinanceChartsTabProps> = ({ transactions }) => (
  <ChartsScrollView>
    <TimeSeriesChartCard
      title="Finances Over Time"
      data={transactions}
      dateField="date"
      metricOptions={METRIC_OPTIONS}
      defaultMetric="expenses"
    />
    <RankingChartCard
      title="Top Finance Analysis"
      data={transactions}
      dimensionOptions={DIMENSION_OPTIONS}
      metricOptions={RANK_METRIC_OPTIONS}
      defaultDimension="category"
      defaultMetric="total_expenses"
    />
  </ChartsScrollView>
);

export default FinanceChartsTab;
