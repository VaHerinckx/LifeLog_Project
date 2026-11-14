import { Ionicons } from '@expo/vector-icons';
import React from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';

import CoverImage from '../../../components/common/CoverImage';
import TagBadge from '../../../components/common/TagBadge';
import { colors, fontSize, fontWeight, radius, spacing } from '../../../theme/theme';
import { formatDate } from '../../../utils/format';

export interface Episode {
  episode_uuid?: string;
  episode_title?: string;
  podcast_id?: string;
  podcast_name?: string;
  artist?: string;
  artwork_url?: string;
  duration_seconds?: number;
  listened_seconds?: number;
  listened_minutes?: number;
  listened_hours?: number;
  completion_percent?: number;
  published_date?: string | Date | null;
  listened_date?: string | Date | null;
  language?: string;
  genre?: string;
  episode_url?: string;
  is_new_podcast?: number;
  is_recurring_podcast?: number;
  is_new_recurring_podcast?: number;
  is_recurring_podcast_label?: string;
  is_new_recurring_podcast_label?: string;
}

interface EpisodeCardProps {
  episode: Episode;
  viewMode: 'grid' | 'list';
  onPress: (episode: Episode) => void;
}

const formatDuration = (seconds?: number): string | null => {
  if (!seconds) return null;
  return `${Math.floor(seconds / 60)} min`;
};

const EpisodeCard: React.FC<EpisodeCardProps> = ({ episode, viewMode, onPress }) => {
  const duration = formatDuration(episode.duration_seconds);
  const completion = Math.round(episode.completion_percent ?? 0);
  const isNew = Number(episode.is_new_podcast) === 1;
  const isRecurring = Number(episode.is_recurring_podcast) === 1;

  if (viewMode === 'list') {
    return (
      <Pressable
        style={({ pressed }) => [styles.listCard, pressed && styles.pressed]}
        onPress={() => onPress(episode)}
      >
        <CoverImage
          uri={episode.artwork_url}
          fallbackIcon="mic"
          fallbackIconSize={28}
          resizeMode="cover"
          style={styles.listCover}
        />

        <View style={styles.listInfo}>
          <Text style={styles.title} numberOfLines={2}>{episode.episode_title ?? 'Untitled'}</Text>
          <Text style={styles.podcastName} numberOfLines={1}>{episode.podcast_name}</Text>

          <View style={styles.metaBadges}>
            {episode.listened_date ? (
              <View style={styles.metaItem}>
                <Ionicons name="headset-outline" size={11} color={colors.grayMedium} />
                <Text style={styles.metaText}>{formatDate(episode.listened_date)}</Text>
              </View>
            ) : null}
            {duration ? (
              <View style={styles.metaItem}>
                <Ionicons name="time-outline" size={11} color={colors.grayMedium} />
                <Text style={styles.metaText}>{duration}</Text>
              </View>
            ) : null}
          </View>

          <View style={styles.tagRow}>
            {episode.language ? <TagBadge label={episode.language} variant="muted" /> : null}
            {isNew ? <TagBadge label="New Podcast" variant="highlight" /> : null}
            {isRecurring ? <TagBadge label="Recurring" /> : null}
          </View>
        </View>
      </Pressable>
    );
  }

  return (
    <Pressable
      style={({ pressed }) => [styles.gridCard, pressed && styles.pressed]}
      onPress={() => onPress(episode)}
    >
      <CoverImage
        uri={episode.artwork_url}
        fallbackIcon="mic"
        fallbackIconSize={40}
        resizeMode="cover"
        style={styles.gridCover}
      />

      <View style={styles.gridInfo}>
        <Text style={styles.title} numberOfLines={2}>{episode.episode_title ?? 'Untitled'}</Text>
        <Text style={styles.podcastName} numberOfLines={1}>{episode.podcast_name}</Text>

        <View style={styles.metaBadges}>
          {episode.listened_date ? (
            <Text style={styles.metaText}>{formatDate(episode.listened_date)}</Text>
          ) : null}
          {duration ? (
            <View style={styles.metaItem}>
              <Ionicons name="time-outline" size={11} color={colors.grayMedium} />
              <Text style={styles.metaText}>{duration}</Text>
            </View>
          ) : null}
        </View>

        <View style={styles.progressBar}>
          <View style={[styles.progressFill, { width: `${Math.min(100, Math.max(0, completion))}%` }]} />
        </View>
        <Text style={styles.completionText}>{completion}% complete</Text>
      </View>
    </Pressable>
  );
};

const styles = StyleSheet.create({
  gridCard: {
    flex: 1,
    backgroundColor: colors.primaryDark,
    borderRadius: radius.md,
    overflow: 'hidden',
  },
  gridCover: {
    width: '100%',
    aspectRatio: 1,
  },
  gridInfo: {
    padding: spacing.sm,
    gap: 4,
  },
  listCard: {
    flexDirection: 'row',
    backgroundColor: colors.primaryDark,
    borderRadius: radius.md,
    overflow: 'hidden',
    padding: spacing.sm,
    gap: spacing.sm,
  },
  listCover: {
    width: 70,
    height: 70,
    borderRadius: radius.sm,
  },
  listInfo: {
    flex: 1,
    gap: 4,
  },
  title: {
    color: colors.white,
    fontSize: fontSize.sm,
    fontWeight: fontWeight.semibold,
    lineHeight: fontSize.sm * 1.25,
  },
  podcastName: {
    color: colors.primaryLight,
    fontSize: fontSize.xs,
  },
  metaBadges: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    alignItems: 'center',
    gap: spacing.xs,
    marginTop: 2,
  },
  metaItem: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 3,
  },
  metaText: {
    color: colors.grayMedium,
    fontSize: fontSize.xs,
  },
  tagRow: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 4,
    marginTop: 4,
  },
  progressBar: {
    height: 4,
    borderRadius: radius.sm,
    backgroundColor: colors.primary,
    overflow: 'hidden',
    marginTop: 4,
  },
  progressFill: {
    height: '100%',
    backgroundColor: colors.accent,
  },
  completionText: {
    color: colors.grayMedium,
    fontSize: 10,
    marginTop: 2,
  },
  pressed: {
    opacity: 0.75,
  },
});

// Memoized: FlatList rows re-render only when their own item/viewMode/onPress change.
export default React.memo(EpisodeCard);
