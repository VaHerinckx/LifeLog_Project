import React from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';

import CoverImage from '../../../components/common/CoverImage';
import StarRating from '../../../components/common/StarRating';
import TagBadge from '../../../components/common/TagBadge';
import { colors, fontSize, fontWeight, radius, spacing } from '../../../theme/theme';
import { formatDate } from '../../../utils/format';

export interface Episode {
  watch_id?: string;
  watched_at?: string | Date | null;
  show_title?: string;
  show_year?: number | string;
  show_trakt_id?: string;
  show_imdb_id?: string;
  show_rating?: number;
  season?: number | string;
  season_show_id?: string;
  season_poster_url?: string;
  season_rating?: number;
  episode_number?: number | string;
  episode_title?: string;
  episode_overview?: string;
  episode_air_date?: string | Date | null;
  episode_still_url?: string;
  episode_runtime?: number;
  episode_runtime_hours?: number;
  episode_rating?: number;
  episode_vote_average?: number | string;
  episode_vote_count?: number | string;
  episode_cast?: string;
  episode_director?: string;
  episode_writer?: string;
  episode_guest_stars?: string;
  episode_imdb_id?: string;
  episode_trakt_id?: string;
  progress?: number | string;
}

interface EpisodeCardProps {
  episode: Episode;
  viewMode: 'grid' | 'list';
  onPress: (episode: Episode) => void;
}

const formatEpisodeCode = (season?: number | string, episodeNum?: number | string): string =>
  `S${String(season ?? 0).padStart(2, '0')}E${String(episodeNum ?? 0).padStart(2, '0')}`;

const EpisodeCard: React.FC<EpisodeCardProps> = ({ episode, viewMode, onPress }) => {
  const episodeCode = formatEpisodeCode(episode.season, episode.episode_number);
  const rating = Number(episode.episode_rating) / 2 || 0;
  const progress = episode.progress ? Math.round(Number(episode.progress)) : null;

  if (viewMode === 'list') {
    return (
      <Pressable
        style={({ pressed }) => [styles.listCard, pressed && styles.pressed]}
        onPress={() => onPress(episode)}
      >
        <CoverImage
          uri={episode.season_poster_url}
          fallbackIcon="tv"
          fallbackIconSize={28}
          resizeMode="cover"
          style={styles.listCover}
        />

        <View style={styles.listInfo}>
          <Text style={styles.title} numberOfLines={2}>{episode.episode_title ?? 'Untitled'}</Text>
          <Text style={styles.showTitle} numberOfLines={1}>{episode.show_title}</Text>

          <View style={styles.metaBadges}>
            <Text style={styles.codeBadge}>{episodeCode}</Text>
            {episode.show_year ? <Text style={styles.metaText}>{episode.show_year}</Text> : null}
            {progress !== null ? <TagBadge label={`${progress}%`} variant="muted" /> : null}
          </View>

          {rating > 0 && (
            <View style={styles.ratingRow}>
              <StarRating rating={rating} size={12} />
              <Text style={styles.ratingValue}>{rating.toFixed(1)}</Text>
            </View>
          )}

          {episode.watched_at ? <Text style={styles.metaText}>{formatDate(episode.watched_at)}</Text> : null}
        </View>
      </Pressable>
    );
  }

  return (
    <Pressable
      style={({ pressed }) => [styles.gridCard, pressed && styles.pressed]}
      onPress={() => onPress(episode)}
    >
      <View style={styles.posterWrap}>
        <CoverImage
          uri={episode.season_poster_url}
          fallbackIcon="tv"
          fallbackIconSize={40}
          resizeMode="cover"
          style={styles.gridCover}
        />
        {progress !== null && (
          <View style={styles.progressOverlay}>
            <Text style={styles.progressText}>{progress}%</Text>
          </View>
        )}
      </View>

      <View style={styles.gridInfo}>
        <Text style={styles.title} numberOfLines={2}>{episode.episode_title ?? 'Untitled'}</Text>
        <Text style={styles.showTitle} numberOfLines={1}>{episode.show_title}</Text>

        <View style={styles.metaBadges}>
          <Text style={styles.codeBadge}>{episodeCode}</Text>
          {episode.show_year ? <Text style={styles.metaText}>{episode.show_year}</Text> : null}
        </View>

        {rating > 0 && (
          <View style={styles.ratingRow}>
            <StarRating rating={rating} size={12} />
            <Text style={styles.ratingValue}>{rating.toFixed(1)}</Text>
          </View>
        )}

        {episode.watched_at ? (
          <Text style={styles.watchedOn}>Watched {formatDate(episode.watched_at)}</Text>
        ) : null}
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
  posterWrap: {
    position: 'relative',
  },
  gridCover: {
    width: '100%',
    aspectRatio: 2 / 3,
  },
  progressOverlay: {
    position: 'absolute',
    top: spacing.xs,
    right: spacing.xs,
    backgroundColor: colors.accent,
    borderRadius: radius.sm,
    paddingHorizontal: 6,
    paddingVertical: 2,
  },
  progressText: {
    color: colors.white,
    fontSize: 10,
    fontWeight: fontWeight.semibold,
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
    height: 105,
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
  showTitle: {
    color: colors.primaryLight,
    fontSize: fontSize.xs,
  },
  metaBadges: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    alignItems: 'center',
    gap: spacing.xs,
  },
  codeBadge: {
    color: colors.primaryLight,
    fontSize: fontSize.xs,
    fontWeight: fontWeight.semibold,
  },
  metaText: {
    color: colors.grayMedium,
    fontSize: fontSize.xs,
  },
  ratingRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 4,
    marginTop: 2,
  },
  ratingValue: {
    color: colors.white,
    fontSize: fontSize.xs,
    fontWeight: fontWeight.semibold,
  },
  watchedOn: {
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
