import React from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';

import { colors, fontSize, fontWeight, radius, spacing } from '../../theme/theme';

interface ErrorRetryBoxProps {
  message?: string;
  onRetry: () => void;
}

/** Standard "Failed to load" box with a retry button, used by every page's error state. */
const ErrorRetryBox: React.FC<ErrorRetryBoxProps> = ({ message, onRetry }) => (
  <View style={styles.errorBox}>
    <Text style={styles.errorLabel}>Failed to load</Text>
    <Text style={styles.errorMsg}>{message}</Text>
    <Pressable style={styles.retryBtn} onPress={onRetry}>
      <Text style={styles.retryText}>Retry</Text>
    </Pressable>
  </View>
);

const styles = StyleSheet.create({
  errorBox: {
    backgroundColor: colors.primaryDark,
    padding: spacing.lg,
    borderRadius: radius.md,
    gap: spacing.sm,
    margin: spacing.md,
  },
  errorLabel: {
    color: colors.error,
    fontSize: fontSize.lg,
    fontWeight: fontWeight.bold,
  },
  errorMsg: {
    color: colors.white,
    fontSize: fontSize.sm,
  },
  retryBtn: {
    backgroundColor: colors.accent,
    padding: spacing.sm,
    borderRadius: radius.sm,
    alignItems: 'center',
    marginTop: spacing.sm,
  },
  retryText: {
    color: colors.white,
    fontWeight: fontWeight.semibold,
  },
});

export default ErrorRetryBox;
