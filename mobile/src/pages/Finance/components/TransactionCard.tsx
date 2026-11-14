import React from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';

import TagBadge from '../../../components/common/TagBadge';
import { colors, fontSize, fontWeight, radius, spacing } from '../../../theme/theme';
import { formatDate, formatNumber } from '../../../utils/format';

export interface Transaction {
  transaction_id?: string | number;
  date?: string | Date | null;
  accounts?: string;
  category?: string;
  subcategory?: string;
  note?: string;
  description?: string;
  amount?: number;
  currency?: string;
  corrected_eur?: number;
  transaction_type?: string;
  movement?: number;
  transaction_year?: string | number;
}

interface TransactionCardProps {
  transaction: Transaction;
  viewMode: 'grid' | 'list';
  onPress: (transaction: Transaction) => void;
}

const TYPE_EMOJI: Record<string, string> = {
  expense: '💸',
  income: '💰',
  incoming_transfer: '🔄',
  outgoing_transfer: '🔄',
};

const getEmoji = (type?: string): string => TYPE_EMOJI[type ?? ''] ?? '💳';

const formatSigned = (value?: number): string => {
  const n = Number(value) || 0;
  return `${n >= 0 ? '+' : ''}${formatNumber(n, 2)} €`;
};

const TransactionCard: React.FC<TransactionCardProps> = ({ transaction, viewMode, onPress }) => {
  const movement = Number(transaction.movement) || 0;
  const amountColor = movement >= 0 ? colors.success : colors.error;
  const isForeignCurrency = transaction.currency && transaction.currency !== 'EUR';

  if (viewMode === 'list') {
    return (
      <Pressable
        style={({ pressed }) => [styles.listCard, pressed && styles.pressed]}
        onPress={() => onPress(transaction)}
      >
        <View style={styles.emojiWrap}>
          <Text style={styles.emoji}>{getEmoji(transaction.transaction_type)}</Text>
        </View>

        <View style={styles.listInfo}>
          <View style={styles.titleRow}>
            <Text style={styles.title} numberOfLines={1}>
              {transaction.category ?? transaction.transaction_type ?? 'Transaction'}
            </Text>
            <Text style={[styles.amount, { color: amountColor }]}>{formatSigned(movement)}</Text>
          </View>

          {transaction.subcategory ? (
            <Text style={styles.subcategory} numberOfLines={1}>{transaction.subcategory}</Text>
          ) : null}

          <View style={styles.metaRow}>
            {transaction.date ? <Text style={styles.metaText}>{formatDate(transaction.date)}</Text> : null}
            {transaction.accounts ? <Text style={styles.metaText}>{transaction.accounts}</Text> : null}
            {isForeignCurrency ? <TagBadge label={transaction.currency!} variant="muted" /> : null}
          </View>

          {transaction.note ? (
            <Text style={styles.note} numberOfLines={1}>{transaction.note}</Text>
          ) : null}
        </View>
      </Pressable>
    );
  }

  return (
    <Pressable
      style={({ pressed }) => [styles.gridCard, pressed && styles.pressed]}
      onPress={() => onPress(transaction)}
    >
      <View style={styles.gridHeader}>
        <Text style={styles.gridEmoji}>{getEmoji(transaction.transaction_type)}</Text>
        <Text style={[styles.amount, { color: amountColor }]}>{formatSigned(movement)}</Text>
      </View>

      <View style={styles.gridInfo}>
        <Text style={styles.title} numberOfLines={1}>
          {transaction.category ?? transaction.transaction_type ?? 'Transaction'}
        </Text>
        {transaction.subcategory ? (
          <Text style={styles.subcategory} numberOfLines={1}>{transaction.subcategory}</Text>
        ) : null}
        {transaction.note ? <Text style={styles.note} numberOfLines={1}>{transaction.note}</Text> : null}
        {transaction.date ? <Text style={styles.metaText}>{formatDate(transaction.date)}</Text> : null}
      </View>
    </Pressable>
  );
};

const styles = StyleSheet.create({
  gridCard: {
    flex: 1,
    backgroundColor: colors.primaryDark,
    borderRadius: radius.md,
    padding: spacing.sm,
    gap: spacing.xs,
  },
  gridHeader: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
  },
  gridEmoji: {
    fontSize: 22,
  },
  gridInfo: {
    gap: 2,
  },
  listCard: {
    flexDirection: 'row',
    backgroundColor: colors.primaryDark,
    borderRadius: radius.md,
    overflow: 'hidden',
    padding: spacing.sm,
    gap: spacing.sm,
  },
  emojiWrap: {
    width: 44,
    height: 44,
    borderRadius: radius.sm,
    backgroundColor: colors.primary,
    justifyContent: 'center',
    alignItems: 'center',
  },
  emoji: {
    fontSize: 20,
  },
  listInfo: {
    flex: 1,
    gap: 2,
  },
  titleRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: spacing.xs,
  },
  title: {
    flex: 1,
    color: colors.white,
    fontSize: fontSize.sm,
    fontWeight: fontWeight.semibold,
  },
  subcategory: {
    color: colors.primaryLight,
    fontSize: fontSize.xs,
  },
  amount: {
    fontSize: fontSize.sm,
    fontWeight: fontWeight.bold,
  },
  metaRow: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    alignItems: 'center',
    gap: spacing.xs,
    marginTop: 2,
  },
  metaText: {
    color: colors.grayMedium,
    fontSize: fontSize.xs,
  },
  note: {
    color: colors.grayMedium,
    fontSize: fontSize.xs,
    marginTop: 2,
  },
  pressed: {
    opacity: 0.75,
  },
});

// Memoized: FlatList rows re-render only when their own item/viewMode/onPress change.
export default React.memo(TransactionCard);
