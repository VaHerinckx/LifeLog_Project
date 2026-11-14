import { Ionicons } from '@expo/vector-icons';
import React from 'react';
import { Linking, Pressable, StyleSheet, Text, View } from 'react-native';

import CoverImage from '../../../components/common/CoverImage';
import StarRating from '../../../components/common/StarRating';
import TagBadge from '../../../components/common/TagBadge';
import { colors, fontSize, fontWeight, radius, spacing } from '../../../theme/theme';
import DetailsModal from '../../../components/common/DetailsModal';
import { formatDate, formatRuntime } from '../../../utils/format';

import type { Episode } from './EpisodeCard';

interface EpisodeDetailsProps {
  episode: Episode | null;
  onClose: () => void;
}

const formatEpisodeCode = (season?: number | string, episodeNum?: number | string): string =>
  `S${String(season ?? 0).padStart(2, '0')}E${String(episodeNum ?? 0).padStart(2, '0')}`;

const splitCredits = (value?: string): string[] =>
  value ? value.split(',').map((c) => c.trim()).filter(Boolean) : [];

const openLink = (url: string) => {
  Linking.openURL(url).catch(() => undefined);
};

const EpisodeDetails: React.FC<EpisodeDetailsProps> = ({ episode, onClose }) => {
  if (!episode) return null;

  const episodeCode = formatEpisodeCode(episode.season, episode.episode_number);
  const runtime = formatRuntime(episode.episode_runtime);
  const episodeRating = Number(episode.episode_rating) / 2 || 0;
  const seasonRating = Number(episode.season_rating) / 2 || 0;
  const showRating = Number(episode.show_rating) / 2 || 0;
  const tmdbRating = parseFloat(String(episode.episode_vote_average ?? '')) || 0;
  const castArray = splitCredits(episode.episode_cast).slice(0, 10);
  const guestStarsArray = splitCredits(episode.episode_guest_stars).slice(0, 8);

  const links = [
    episode.show_imdb_id && { label: 'Show on IMDb', url: `https://www.imdb.com/title/${episode.show_imdb_id}` },
    episode.episode_imdb_id && { label: 'Episode on IMDb', url: `https://www.imdb.com/title/${episode.episode_imdb_id}` },
    episode.show_trakt_id && { label: 'Show on Trakt', url: `https://trakt.tv/shows/${episode.show_trakt_id}` },
    episode.episode_trakt_id &&
      episode.show_trakt_id && {
        label: 'Episode on Trakt',
        url: `https://trakt.tv/shows/${episode.show_trakt_id}/seasons/${episode.season}/episodes/${episode.episode_number}`,
      },
    episode.show_trakt_id && { label: 'Show on TMDB', url: `https://www.themoviedb.org/tv/${episode.show_trakt_id}` },
  ].filter(Boolean) as { label: string; url: string }[];

  return (
    <DetailsModal title="Episode details" onClose={onClose} contentContainerStyle={styles.scroll}>
      <CoverImage
        uri={episode.season_poster_url}
        fallbackIcon="tv"
        fallbackIconSize={80}
        resizeMode="cover"
        style={styles.poster}
      />

      <Text style={styles.title}>{episode.episode_title ?? 'Untitled'}</Text>
      <Text style={styles.showTitle}>{episode.show_title}</Text>

      <View style={styles.tagRow}>
        <TagBadge label={episodeCode} size="md" />
        {runtime ? <TagBadge label={runtime} size="md" /> : null}
        {episode.episode_air_date ? <TagBadge label={formatDate(episode.episode_air_date)} size="md" /> : null}
      </View>

      {episode.episode_overview ? (
        <View style={styles.section}>
          <Text style={styles.sectionHeading}>Overview</Text>
          <Text style={styles.paragraph}>{episode.episode_overview}</Text>
        </View>
      ) : null}

      {(episodeRating > 0 || seasonRating > 0 || showRating > 0 || tmdbRating > 0) && (
        <View style={styles.section}>
          <Text style={styles.sectionHeading}>Ratings</Text>
          {episodeRating > 0 && (
            <View style={styles.ratingLine}>
              <Text style={styles.ratingLabel}>Episode</Text>
              <View style={styles.ratingValueRow}>
                <StarRating rating={episodeRating} size={16} />
                <Text style={styles.ratingValue}>{episodeRating.toFixed(1)}</Text>
              </View>
            </View>
          )}
          {seasonRating > 0 && (
            <View style={styles.ratingLine}>
              <Text style={styles.ratingLabel}>Season</Text>
              <View style={styles.ratingValueRow}>
                <StarRating rating={seasonRating} size={16} />
                <Text style={styles.ratingValue}>{seasonRating.toFixed(1)}</Text>
              </View>
            </View>
          )}
          {showRating > 0 && (
            <View style={styles.ratingLine}>
              <Text style={styles.ratingLabel}>Show</Text>
              <View style={styles.ratingValueRow}>
                <StarRating rating={showRating} size={16} />
                <Text style={styles.ratingValue}>{showRating.toFixed(1)}</Text>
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

      {(episode.episode_director || episode.episode_writer || castArray.length > 0 || guestStarsArray.length > 0) && (
        <View style={styles.section}>
          <Text style={styles.sectionHeading}>Cast & Crew</Text>
          {episode.episode_director ? (
            <View style={styles.creditRow}>
              <Text style={styles.creditLabel}>Director</Text>
              <Text style={styles.creditValue}>{episode.episode_director}</Text>
            </View>
          ) : null}
          {episode.episode_writer ? (
            <View style={styles.creditRow}>
              <Text style={styles.creditLabel}>Writer</Text>
              <Text style={styles.creditValue}>{episode.episode_writer}</Text>
            </View>
          ) : null}
          {castArray.length > 0 && (
            <View style={styles.creditRow}>
              <Text style={styles.creditLabel}>Cast</Text>
              <Text style={styles.creditValue}>{castArray.join(', ')}</Text>
            </View>
          )}
          {guestStarsArray.length > 0 && (
            <View style={styles.creditRow}>
              <Text style={styles.creditLabel}>Guests</Text>
              <Text style={styles.creditValue}>{guestStarsArray.join(', ')}</Text>
            </View>
          )}
        </View>
      )}

      <View style={styles.section}>
        <Text style={styles.sectionHeading}>Watch Details</Text>
        {episode.watched_at ? (
          <View style={styles.metaLine}>
            <Ionicons name="calendar-outline" size={16} color={colors.primaryLight} />
            <Text style={styles.metaText}>Watched {formatDate(episode.watched_at)}</Text>
          </View>
        ) : null}
        {episode.progress ? (
          <View style={styles.metaLine}>
            <Ionicons name="play-circle-outline" size={16} color={colors.primaryLight} />
            <Text style={styles.metaText}>Progress {Math.round(Number(episode.progress))}%</Text>
          </View>
        ) : null}
      </View>

      {links.length > 0 && (
        <View style={styles.section}>
          <Text style={styles.sectionHeading}>Links</Text>
          <View style={styles.linksRow}>
            {links.map((l) => (
              <Pressable key={l.label} style={styles.linkBtn} onPress={() => openLink(l.url)}>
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
    backgroundColor: colors.primaryDark,
  },
  title: {
    color: colors.white,
    fontSize: fontSize.xxl,
    fontWeight: fontWeight.bold,
    lineHeight: fontSize.xxl * 1.2,
  },
  showTitle: {
    color: colors.primaryLight,
    fontSize: fontSize.lg,
    fontWeight: fontWeight.medium,
  },
  tagRow: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 6,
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
  metaLine: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: spacing.xs,
  },
  metaText: {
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

export default EpisodeDetails;
