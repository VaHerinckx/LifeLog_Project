import { Ionicons } from '@expo/vector-icons';
import React from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';

import CoverImage from '../../../components/common/CoverImage';
import StarRating from '../../../components/common/StarRating';
import TagBadge from '../../../components/common/TagBadge';
import { colors, fontSize, fontWeight, radius, spacing } from '../../../theme/theme';
import { formatDate, formatRuntime } from '../../../utils/format';

export interface Movie {
  movie_id?: number | string;
  name?: string;
  year?: number | string;
  poster_url?: string;
  backdrop_path?: string;
  rating?: number;
  genre?: string;
  genres?: string[];
  director?: string;
  cast?: string;
  writer?: string;
  runtime?: number;
  runtime_hour?: number;
  certification?: string;
  original_title?: string;
  tagline?: string;
  overview?: string;
  vote_average?: number;
  vote_count?: number;
  original_language?: string;
  imdb_id?: string;
  tmdb_id?: number | string;
  letterboxd_uri?: string;
  keywords?: string;
  date?: string | Date | null;
  isRewatch?: boolean;
}

interface MovieCardProps {
  movie: Movie;
  viewMode: 'grid' | 'list';
  onPress: (movie: Movie) => void;
}

const getGenres = (movie: Movie): string[] => {
  if (movie.genres && movie.genres.length) return movie.genres;
  if (!movie.genre) return [];
  return movie.genre.split(',').map((g) => g.trim()).filter(Boolean);
};

const MovieCard: React.FC<MovieCardProps> = ({ movie, viewMode, onPress }) => {
  const rating = Number(movie.rating) || 0;
  const runtime = formatRuntime(movie.runtime);
  const genres = getGenres(movie);
  const displayGenres = genres.slice(0, 2);
  const extraGenres = genres.length - displayGenres.length;

  if (viewMode === 'list') {
    return (
      <Pressable
        style={({ pressed }) => [styles.listCard, pressed && styles.pressed]}
        onPress={() => onPress(movie)}
      >
        <CoverImage
          uri={movie.poster_url}
          fallbackIcon="film"
          fallbackIconSize={28}
          resizeMode="cover"
          style={styles.listCover}
        />

        <View style={styles.listInfo}>
          <View style={styles.titleRow}>
            <Text style={styles.title} numberOfLines={2}>{movie.name ?? 'Untitled'}</Text>
            {movie.isRewatch && (
              <Ionicons name="refresh" size={14} color={colors.rating} />
            )}
          </View>

          <View style={styles.metaBadges}>
            {movie.year ? <Text style={styles.yearBadge}>{movie.year}</Text> : null}
            {runtime ? (
              <View style={styles.metaItem}>
                <Ionicons name="time-outline" size={11} color={colors.grayMedium} />
                <Text style={styles.metaText}>{runtime}</Text>
              </View>
            ) : null}
            {movie.certification && movie.certification !== 'Unknown' ? (
              <TagBadge label={movie.certification} variant="muted" />
            ) : null}
          </View>

          {movie.director && movie.director !== 'Unknown' ? (
            <Text style={styles.director} numberOfLines={1}>Dir: {movie.director}</Text>
          ) : null}

          <View style={styles.ratingDateRow}>
            {rating > 0 && (
              <View style={styles.ratingRow}>
                <StarRating rating={rating} size={12} />
                <Text style={styles.ratingValue}>{rating.toFixed(1)}</Text>
              </View>
            )}
            {movie.date ? <Text style={styles.metaText}>{formatDate(movie.date)}</Text> : null}
          </View>

          <View style={styles.tagRow}>
            {displayGenres.map((g) => (
              <TagBadge key={g} label={g} />
            ))}
            {extraGenres > 0 && <TagBadge label={`+${extraGenres}`} variant="muted" />}
          </View>
        </View>
      </Pressable>
    );
  }

  return (
    <Pressable
      style={({ pressed }) => [styles.gridCard, pressed && styles.pressed]}
      onPress={() => onPress(movie)}
    >
      <View style={styles.posterWrap}>
        <CoverImage
          uri={movie.poster_url}
          fallbackIcon="film"
          fallbackIconSize={40}
          resizeMode="cover"
          style={styles.gridCover}
        />
        {movie.isRewatch && (
          <View style={styles.rewatchOverlay}>
            <Ionicons name="refresh" size={12} color={colors.backgroundDark} />
            <Text style={styles.rewatchText}>Rewatch</Text>
          </View>
        )}
      </View>

      <View style={styles.gridInfo}>
        <Text style={styles.title} numberOfLines={2}>{movie.name ?? 'Untitled'}</Text>

        <View style={styles.metaBadges}>
          {movie.year ? <Text style={styles.yearBadge}>{movie.year}</Text> : null}
          {runtime ? (
            <View style={styles.metaItem}>
              <Ionicons name="time-outline" size={11} color={colors.grayMedium} />
              <Text style={styles.metaText}>{runtime}</Text>
            </View>
          ) : null}
        </View>

        {rating > 0 && (
          <View style={styles.ratingRow}>
            <StarRating rating={rating} size={12} />
            <Text style={styles.ratingValue}>{rating.toFixed(1)}</Text>
          </View>
        )}

        {displayGenres.length > 0 && (
          <View style={styles.tagRow}>
            {displayGenres.map((g) => (
              <TagBadge key={g} label={g} />
            ))}
            {extraGenres > 0 && <TagBadge label={`+${extraGenres}`} variant="muted" />}
          </View>
        )}

        {movie.date ? (
          <Text style={styles.watchedOn}>Watched {formatDate(movie.date)}</Text>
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
  rewatchOverlay: {
    position: 'absolute',
    top: spacing.xs,
    right: spacing.xs,
    flexDirection: 'row',
    alignItems: 'center',
    gap: 3,
    backgroundColor: colors.rating,
    borderRadius: radius.sm,
    paddingHorizontal: 6,
    paddingVertical: 2,
  },
  rewatchText: {
    color: colors.backgroundDark,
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
  titleRow: {
    flexDirection: 'row',
    alignItems: 'flex-start',
    gap: spacing.xs,
  },
  title: {
    flex: 1,
    color: colors.white,
    fontSize: fontSize.sm,
    fontWeight: fontWeight.semibold,
    lineHeight: fontSize.sm * 1.25,
  },
  metaBadges: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    alignItems: 'center',
    gap: spacing.xs,
  },
  yearBadge: {
    color: colors.primaryLight,
    fontSize: fontSize.xs,
    fontWeight: fontWeight.semibold,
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
  director: {
    color: colors.primaryLight,
    fontSize: fontSize.xs,
    fontStyle: 'italic',
  },
  ratingDateRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: spacing.xs,
    marginTop: 2,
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
  tagRow: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 4,
    marginTop: 4,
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
export default React.memo(MovieCard);
