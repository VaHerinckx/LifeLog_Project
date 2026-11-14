import React from 'react';
import { StyleSheet, Text, View } from 'react-native';

import { colors, fontSize, fontWeight, radius, spacing } from '../../../theme/theme';
import DetailsModal, { StatLine } from '../../../components/common/DetailsModal';
import { formatDate, formatNumber } from '../../../utils/format';

import type { Transaction } from './TransactionCard';

interface TransactionDetailsProps {
  transaction: Transaction | null;
  onClose: () => void;
}

const TYPE_EMOJI: Record<string, string> = {
  expense: '💸',
  income: '💰',
  incoming_transfer: '🔄',
  outgoing_transfer: '🔄',
};

const formatSigned = (value?: number): string => {
  const n = Number(value) || 0;
  return `${n >= 0 ? '+' : ''}${formatNumber(n, 2)} €`;
};

const TransactionDetails: React.FC<TransactionDetailsProps> = ({ transaction, onClose }) => {
  if (!transaction) return null;

  const movement = Number(transaction.movement) || 0;
  const amountColor = movement >= 0 ? colors.success : colors.error;
  const isForeignCurrency = transaction.currency && transaction.currency !== 'EUR';

  return (
    <DetailsModal title="Transaction details" onClose={onClose} contentContainerStyle={styles.scroll}>
      <Text style={styles.emoji}>{TYPE_EMOJI[transaction.transaction_type ?? ''] ?? '💳'}</Text>
      <Text style={styles.title}>{transaction.category ?? transaction.transaction_type ?? 'Transaction'}</Text>
      {transaction.subcategory ? <Text style={styles.subtitle}>{transaction.subcategory}</Text> : null}
      <Text style={[styles.amount, { color: amountColor }]}>{formatSigned(movement)}</Text>

      <View style={styles.metaBlock}>
        {transaction.date ? (
          <StatLine icon="calendar-outline" label="Date" value={formatDate(transaction.date)} />
        ) : null}
        {transaction.accounts ? (
          <StatLine icon="business-outline" label="Account" value={transaction.accounts} />
        ) : null}
        {transaction.note ? <StatLine icon="receipt-outline" label="Counterparty" value={transaction.note} /> : null}
        {transaction.transaction_type ? (
          <StatLine icon="swap-horizontal-outline" label="Type" value={transaction.transaction_type} />
        ) : null}
      </View>

      {transaction.description ? (
        <View style={styles.noteBlock}>
          <Text style={styles.noteHeading}>Description</Text>
          <Text style={styles.noteText}>{transaction.description}</Text>
        </View>
      ) : null}

      {isForeignCurrency ? (
        <View style={styles.metaBlock}>
          <StatLine
            icon="cash-outline"
            label="Original amount"
            value={`${formatNumber(Number(transaction.amount) || 0, 2)} ${transaction.currency}`}
          />
          <StatLine icon="cash-outline" label="EUR equivalent" value={formatSigned(transaction.corrected_eur)} />
        </View>
      ) : null}
    </DetailsModal>
  );
};

const styles = StyleSheet.create({
  scroll: {
    padding: spacing.lg,
    paddingBottom: spacing.xxl,
    gap: spacing.md,
    alignItems: 'center',
  },
  emoji: {
    fontSize: 48,
  },
  title: {
    color: colors.white,
    fontSize: fontSize.xxl,
    fontWeight: fontWeight.bold,
    textAlign: 'center',
  },
  subtitle: {
    color: colors.primaryLight,
    fontSize: fontSize.base,
    fontWeight: fontWeight.medium,
  },
  amount: {
    fontSize: fontSize.xxxl,
    fontWeight: fontWeight.bold,
  },
  metaBlock: {
    width: '100%',
    backgroundColor: colors.primaryDark,
    padding: spacing.md,
    borderRadius: radius.md,
    gap: spacing.sm,
  },
  noteBlock: {
    width: '100%',
    backgroundColor: colors.primaryDark,
    padding: spacing.md,
    borderRadius: radius.md,
    gap: spacing.xs,
  },
  noteHeading: {
    color: colors.white,
    fontSize: fontSize.base,
    fontWeight: fontWeight.semibold,
  },
  noteText: {
    color: colors.grayLight,
    fontSize: fontSize.sm,
    lineHeight: fontSize.sm * 1.5,
  },
});

export default TransactionDetails;
