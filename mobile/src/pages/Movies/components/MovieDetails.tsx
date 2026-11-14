import { Ionicons } from '@expo/vector-icons';
import React from 'react';
import { Linking, Pressable, StyleSheet, Text, View } from 'react-native';

import CoverImage from '../../../components/common/CoverImage';
import StarRating from '../../../components/common/StarRating';
import TagBadge from '../../../components/common/TagBadge';
import { colors, fontSize, fontWeight, radius, spacing } from '../../../theme/theme';
import DetailsModal from '../../../components/common/DetailsModal';
import { formatDate, formatRuntime } from '../../../utils/format';

import type { Movie } from './MovieCard';

interface MovieDetailsProps {
  movie: Movie | null;
  onClose: () => void;
}

const getGenres = (movie: Movie): string[] => {
  if (movie.genres && movie.genres.length) return movie.genres;
  if (!movie.genre) return [];
  return movie.genre.split(',').map((g) => g.trim()).filter(Boolean);
};

const openLink = (url: string) => {
  Linking.openURL(url).catch(() => undefined);
};

const MovieDetails: React.FC<MovieDetailsProps> = ({ movie, onClose }) => {
  if (!movie) return null;

  const myRating = Number(movie.rating) || 0;
  const tmdbRating = Number(movie.vote_average) || 0;
  const runtime = formatRuntime(movie.runtime);
  const genres = getGenres(movie);
  const castArray =
    movie.cast && movie.cast !== 'Unknown'
      ? movie.cast.split(',').map((c) => c.trim()).filter(Boolean).slice(0, 8)
      : [];

  const links = [
    movie.letterboxd_uri && { label: 'Letterboxd', url: movie.letterboxd_uri },
    movie.imdb_id &&
      movie.imdb_id !== 'Unknown' && {
        label: 'IMDb',
        url: `https://www.imdb.com/title/${movie.imdb_id}`,
      },
    movie.tmdb_id && {
      label: 'TMDB',
      url: `https://www.themoviedb.org/movie/${movie.tmdb_id}`,
    },
  ].filter(Boolean) as { label: string; url: string }[];

  return (
    <DetailsModal title="Movie details" onClose={onClose} contentContainerStyle={styles.scroll}>
      <CoverImage
        uri={movie.poster_url}
        fallbackIcon="film"
        fallbackIconSize={80}
        style={styles.poster}
      />

      <Text style={styles.title}>{movie.name ?? 'Untitled'}</Text>
      {movie.original_title &&
      movie.original_title !== movie.name &&
      movie.original_title !== 'Unknown' ? (
        <Text style={styles.originalTitle}>{movie.original_title}</Text>
      ) : null}
      {movie.year ? <Text style={styles.year}>{movie.year}</Text> : null}

      <View style={styles.tagRow}>
        {runtime ? <TagBadge label={runtime} size="md" /> : null}
        {movie.certification && movie.certification !== 'Unknown' ? (
          <TagBadge label={movie.certification} size="md" variant="highlight" />
        ) : null}
        {movie.original_language && movie.original_language !== 'Unknown' ? (
          <TagBadge label={movie.original_language.toUpperCase()} size="md" />
        ) : null}
        {movie.isRewatch ? (
          <TagBadge label="Rewatch" size="md" variant="highlight" />
        ) : null}
      </View>

      {movie.tagline && movie.tagline !== 'None' && movie.tagline !== 'Unknown' ? (
        <Text style={styles.tagline}>"{movie.tagline}"</Text>
      ) : null}

      <View style={styles.metaBlock}>
        {movie.date ? (
          <View style={styles.metaLine}>
            <Ionicons name="calendar-outline" size={16} color={colors.primaryLight} />
            <Text style={styles.metaText}>Watched {formatDate(movie.date)}</Text>
          </View>
        ) : null}
        {movie.year ? (
          <View style={styles.metaLine}>
            <Ionicons name="film-outline" size={16} color={colors.primaryLight} />
            <Text style={styles.metaText}>Released {movie.year}</Text>
          </View>
        ) : null}
      </View>

      {movie.overview && movie.overview !== 'Unknown' ? (
        <View style={styles.section}>
          <Text style={styles.sectionHeading}>Overview</Text>
          <Text style={styles.paragraph}>{movie.overview}</Text>
        </View>
      ) : null}

      {(myRating > 0 || tmdbRating > 0) && (
        <View style={styles.ratingsBlock}>
          {myRating > 0 && (
            <View style={styles.ratingLine}>
              <Text style={styles.ratingLabel}>My rating</Text>
              <View style={styles.ratingValueRow}>
                <StarRating rating={myRating} size={16} />
                <Text style={styles.ratingValue}>{myRating.toFixed(1)}</Text>
              </View>
            </View>
          )}
          {tmdbRating > 0 && (
            <View style={styles.ratingLine}>
              <Text style={styles.ratingLabel}>TMDB</Text>
              <View style={styles.ratingValueRow}>
                <StarRating rating={tmdbRating / 2} size={16} />
                <Text style={styles.ratingValue}>{tmdbRating.toFixed(1)}/10</Text>
              </View>
            </View>
          )}
        </View>
      )}

      {(movie.director || movie.writer || castArray.length > 0) && (
        <View style={styles.section}>
          <Text style={styles.sectionHeading}>Cast & Crew</Text>
          {movie.director && movie.director !== 'Unknown' ? (
            <View style={styles.creditRow}>
              <Text style={styles.creditLabel}>Director</Text>
              <Text style={styles.creditValue}>{movie.director}</Text>
            </View>
          ) : null}
          {movie.writer && movie.writer !== 'Unknown' ? (
            <View style={styles.creditRow}>
              <Text style={styles.creditLabel}>Writer</Text>
              <Text style={styles.creditValue}>{movie.writer}</Text>
            </View>
          ) : null}
          {castArray.length > 0 && (
            <View style={styles.creditRow}>
              <Text style={styles.creditLabel}>Cast</Text>
              <Text style={styles.creditValue}>{castArray.join(', ')}</Text>
            </View>
          )}
        </View>
      )}

      {genres.length > 0 && (
        <View style={styles.section}>
          <Text style={styles.sectionHeading}>Genres</Text>
          <View style={styles.tagRow}>
            {genres.map((g) => (
              <TagBadge key={g} label={g} size="md" />
            ))}
          </View>
        </View>
      )}

      {links.length > 0 && (
        <View style={styles.section}>
          <Text style={styles.sectionHeading}>Links</Text>
          <View style={styles.linksRow}>
            {links.map((l) => (
              <Pressable
                key={l.label}
                style={styles.linkBtn}
                onPress={() => openLink(l.url)}
              >
                <Ionicons name="open-outline" size={14} color={colors.white} />
                <Text style={styles.linkText}>{l.label}</Text>
              </Pressable>
            ))}
          </View>
        </View>
      )}
    </DetailsModal>
  );
};

const styles = StyleSheet.create({
  scroll: {
    padding: spacing.lg,
    paddingBottom: spacing.xxl,
    gap: spacing.md,
  },
  poster: {
    width: '100%',
    height: 320,
    borderRadius: radius.md,
    padding: spacing.sm,
    backgroundColor: colors.primaryDark,
  },
  title: {
    color: colors.white,
    fontSize: fontSize.xxl,
    fontWeight: fontWeight.bold,
    lineHeight: fontSize.xxl * 1.2,
  },
  originalTitle: {
    color: colors.grayMedium,
    fontSize: fontSize.base,
    fontStyle: 'italic',
  },
  year: {
    color: colors.primaryLight,
    fontSize: fontSize.lg,
    fontWeight: fontWeight.medium,
  },
  tagRow: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 6,
  },
  tagline: {
    color: colors.grayLight,
    fontSize: fontSize.sm,
    fontStyle: 'italic',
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
  paragraph: {
    color: colors.grayLight,
    fontSize: fontSize.sm,
    lineHeight: fontSize.sm * 1.6,
  },
  ratingsBlock: {
    backgroundColor: colors.primaryDark,
    padding: spacing.md,
    borderRadius: radius.md,
    gap: spacing.sm,
  },
  ratingLine: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
  },
  ratingLabel: {
    color: colors.grayMedium,
    fontSize: fontSize.sm,
    fontWeight: fontWeight.medium,
  },
  ratingValueRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: spacing.xs,
  },
  ratingValue: {
    color: colors.white,
    fontSize: fontSize.base,
    fontWeight: fontWeight.semibold,
  },
  creditRow: {
    flexDirection: 'row',
    gap: spacing.sm,
    marginBottom: 4,
  },
  creditLabel: {
    color: colors.grayMedium,
    fontSize: fontSize.sm,
    fontWeight: fontWeight.medium,
    width: 68,
  },
  creditValue: {
    flex: 1,
    color: colors.white,
    fontSize: fontSize.sm,
  },
  linksRow: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: spacing.xs,
  },
  linkBtn: {
    flexDirection: 'row',
    alignItems: 'center',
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

export default MovieDetails;
