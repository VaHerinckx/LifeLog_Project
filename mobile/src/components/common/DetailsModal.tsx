import { Ionicons } from '@expo/vector-icons';
import React from 'react';
import {
  Modal,
  Pressable,
  SafeAreaView,
  ScrollView,
  StyleProp,
  StyleSheet,
  Text,
  View,
  ViewStyle,
} from 'react-native';

import { colors, fontSize, fontWeight, spacing } from '../../theme/theme';

interface DetailsModalProps {
  /** Header label, e.g. "Book details". */
  title: string;
  onClose: () => void;
  /** The page's own scroll-content layout (padding/gap/alignment). */
  contentContainerStyle?: StyleProp<ViewStyle>;
  children: React.ReactNode;
}

/**
 * Shared page-sheet shell for every item-details modal: header + close button
 * + scrollable body. Pages render it only when an item is selected and supply
 * the body as children (see mobile/CLAUDE.md's reuse rule).
 */
const DetailsModal: React.FC<DetailsModalProps> = ({ title, onClose, contentContainerStyle, children }) => (
  <Modal visible animationType="slide" presentationStyle="pageSheet" onRequestClose={onClose}>
    <SafeAreaView style={styles.safe}>
      <View style={styles.header}>
        <Text style={styles.headerTitle} numberOfLines={1}>{title}</Text>
        <Pressable style={styles.closeBtn} onPress={onClose} hitSlop={12}>
          <Ionicons name="close" size={26} color={colors.white} />
        </Pressable>
      </View>

      <ScrollView contentContainerStyle={contentContainerStyle}>{children}</ScrollView>
    </SafeAreaView>
  </Modal>
);

interface StatLineProps {
  icon: keyof typeof Ionicons.glyphMap;
  label: string;
  value: string;
}

/** Icon + label + value row used inside details modals' meta blocks. */
export const StatLine: React.FC<StatLineProps> = ({ icon, label, value }) => (
  <View style={styles.statLine}>
    <Ionicons name={icon} size={16} color={colors.primaryLight} />
    <Text style={styles.statLabel}>{label}</Text>
    <Text style={styles.statValue}>{value}</Text>
  </View>
);

const styles = StyleSheet.create({
  safe: {
    flex: 1,
    backgroundColor: colors.backgroundDark,
  },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.sm,
    borderBottomWidth: 1,
    borderBottomColor: colors.primaryDark,
  },
  headerTitle: {
    color: colors.white,
    fontSize: fontSize.lg,
    fontWeight: fontWeight.semibold,
  },
  closeBtn: {
    padding: spacing.xxs,
  },
  statLine: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: spacing.xs,
  },
  statLabel: {
    flex: 1,
    color: colors.grayMedium,
    fontSize: fontSize.sm,
  },
  statValue: {
    color: colors.white,
    fontSize: fontSize.sm,
    fontWeight: fontWeight.semibold,
  },
});

export default DetailsModal;
