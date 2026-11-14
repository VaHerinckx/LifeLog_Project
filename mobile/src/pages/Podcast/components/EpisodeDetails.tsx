import { Ionicons } from '@expo/vector-icons';
import React from 'react';
import { Linking, Pressable, StyleSheet, Text, View } from 'react-native';

import CoverImage from '../../../components/common/CoverImage';
import TagBadge from '../../../components/common/TagBadge';
import { colors, fontSize, fontWeight, radius, spacing } from '../../../theme/theme';
import DetailsModal from '../../../components/common/DetailsModal';
import { formatDate } from '../../../utils/format';

import type { Episode } from './EpisodeCard';

interface EpisodeDetailsProps {
  episode: Episode | null;
  onClose: () => void;
}

const formatDuration = (seconds?: number): string | null => {
  if (!seconds) return null;
  return `${Math.floor(seconds / 60)} min`;
};

const openLink = (url: string) => {
  Linking.openURL(url).catch(() => undefined);
};

const EpisodeDetails: React.FC<EpisodeDetailsProps> = ({ episode, onClose }) => {
  if (!episode) return null;

  const duration = formatDuration(episode.duration_seconds);
  const listenedDuration = formatDuration(episode.listened_seconds);
  const completion = Math.round(episode.completion_percent ?? 0);
  const isNew = Number(episode.is_new_podcast) === 1;
  const isRecurring = Number(episode.is_recurring_podcast) === 1;

  return (
    <DetailsModal title="Episode details" onClose={onClose} contentContainerStyle={styles.scroll}>
      <CoverImage
        uri={episode.artwork_url}
        fallbackIcon="mic"
        fallbackIconSize={80}
        resizeMode="cover"
        style={styles.artwork}
      />

      <Text style={styles.title}>{episode.episode_title ?? 'Untitled'}</Text>
      <Text style={styles.podcastName}>{episode.podcast_name}</Text>
      {episode.artist ? <Text style={styles.artist}>by {episode.artist}</Text> : null}

      <View style={styles.tagRow}>
        {episode.genre ? <TagBadge label={episode.genre} size="md" /> : null}
        {episode.language ? <TagBadge label={episode.language} size="md" /> : null}
        {isNew ? <TagBadge label="New Podcast" size="md" variant="highlight" /> : null}
        {isRecurring ? <TagBadge label="Recurring" size="md" variant="highlight" /> : null}
      </View>

      <View style={styles.metaBlock}>
        {episode.published_date ? (
          <View style={styles.metaLine}>
            <Ionicons name="calendar-outline" size={16} color={colors.primaryLight} />
            <Text style={styles.metaText}>Published {formatDate(episode.published_date)}</Text>
          </View>
        ) : null}
        {episode.listened_date ? (
          <View style={styles.metaLine}>
            <Ionicons name="headset-outline" size={16} color={colors.primaryLight} />
            <Text style={styles.metaText}>Listened {formatDate(episode.listened_date)}</Text>
          </View>
        ) : null}
        {duration ? (
          <View style={styles.metaLine}>
            <Ionicons name="time-outline" size={16} color={colors.primaryLight} />
            <Text style={styles.metaText}>
              Duration {duration}
              {listenedDuration ? ` (listened ${listenedDuration}, ${completion}% complete)` : ''}
            </Text>
          </View>
        ) : null}
      </View>

      <View style={styles.section}>
        <View style={styles.progressBar}>
          <View style={[styles.progressFill, { width: `${Math.min(100, Math.max(0, completion))}%` }]} />
        </View>
        <Text style={styles.completionText}>{completion}% complete</Text>
      </View>

      {episode.episode_url ? (
        <View style={styles.section}>
          <Text style={styles.sectionHeading}>Links</Text>
          <Pressable style={styles.linkBtn} onPress={() => openLink(episode.episode_url!)}>
            <Ionicons name="open-outline" size={14} color={colors.white} />
            <Text style={styles.linkText}>Episode Link</Text>
          </Pressable>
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
  },
  artwork: {
    width: '100%',
    height: 280,
    borderRadius: radius.md,
    backgroundColor: colors.primaryDark,
  },
  title: {
    color: colors.white,
    fontSize: fontSize.xxl,
    fontWeight: fontWeight.bold,
    lineHeight: fontSize.xxl * 1.2,
  },
  podcastName: {
    color: colors.primaryLight,
    fontSize: fontSize.lg,
    fontWeight: fontWeight.medium,
  },
  artist: {
    color: colors.grayMedium,
    fontSize: fontSize.sm,
    fontStyle: 'italic',
  },
  tagRow: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 6,
  },
  metaBlock: {
    backgroundColor: colors.primaryDark,
    padding: spacing.md,
    borderRadius: radius.md,
    gap: spacing.xs,
  },
  metaLine: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: spacing.xs,
  },
  metaText: {
    color: colors.white,
    fontSize: fontSize.sm,
    flexShrink: 1,
  },
  section: {
    backgroundColor: colors.primaryDark,
    padding: spacing.md,
    borderRadius: radius.md,
    gap: spacing.xs,
  },
  sectionHeading: {
    color: colors.white,
    fontSize: fontSize.lg,
    fontWeight: fontWeight.semibold,
    marginBottom: spacing.xs,
  },
  progressBar: {
    height: 8,
    borderRadius: radius.sm,
    backgroundColor: colors.primary,
    overflow: 'hidden',
  },
  progressFill: {
    height: '100%',
    backgroundColor: colors.accent,
  },
  completionText: {
    color: colors.grayLight,
    fontSize: fontSize.sm,
  },
  linkBtn: {
    flexDirection: 'row',
    alignItems: 'center',
    alignSelf: 'flex-start',
    gap: 4,
    backgroundColor: colors.primary,
    paddingHorizontal: spacing.sm,
    paddingVertical: 6,
    borderRadius: radius.sm,
  },
  linkText: {
    color: colors.white,
    fontSize: fontSize.xs,
    fontWeight: fontWeight.medium,
  },
});

export default EpisodeDetails;
