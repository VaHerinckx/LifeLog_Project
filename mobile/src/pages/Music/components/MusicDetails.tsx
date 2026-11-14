import React from 'react';
import { StyleSheet, Text, View } from 'react-native';

import CoverImage from '../../../components/common/CoverImage';
import TagBadge from '../../../components/common/TagBadge';
import { colors, fontSize, fontWeight, radius, spacing } from '../../../theme/theme';
import DetailsModal, { StatLine } from '../../../components/common/DetailsModal';
import { formatDate, formatNumber, formatRuntime } from '../../../utils/format';

import type { Track } from './MusicCard';

interface MusicDetailsProps {
  track: Track | null;
  onClose: () => void;
}

const MusicDetails: React.FC<MusicDetailsProps> = ({ track, onClose }) => {
  if (!track) return null;

  const artwork = track.album_artwork_url || track.artist_artwork_url;

  return (
    <DetailsModal title="Track details" onClose={onClose} contentContainerStyle={styles.scroll}>
      <CoverImage
        uri={artwork}
        fallbackIcon="musical-notes"
        fallbackIconSize={80}
        resizeMode="cover"
        style={styles.cover}
      />

      <Text style={styles.title}>{track.track_name ?? 'Untitled'}</Text>
      <Text style={styles.artist}>{track.artist_name ?? 'Unknown artist'}</Text>

      <View style={styles.tagRow}>
        {track.simplified_genre && <TagBadge label={track.simplified_genre} size="md" />}
        {track.album_name && <TagBadge label={track.album_name} variant="muted" size="md" />}
      </View>

      <View style={styles.metaBlock}>
        <StatLine icon="repeat-outline" label="Plays" value={String(track.playCount)} />
        <StatLine
          icon="time-outline"
          label="Total listening time"
          value={formatRuntime(track.totalListeningMinutes) ?? '—'}
        />
        {track.avgCompletion > 0 ? (
          <StatLine icon="checkmark-circle-outline" label="Avg completion" value={`${Math.round(track.avgCompletion * 100)}%`} />
        ) : null}
        {track.track_duration ? (
          <StatLine icon="disc-outline" label="Track length" value={formatRuntime(track.track_duration / 60) ?? '—'} />
        ) : null}
      </View>

      <View style={styles.metaBlock}>
        {track.firstPlayed ? (
          <StatLine icon="calendar-outline" label="First played" value={formatDate(track.firstPlayed)} />
        ) : null}
        {track.lastPlayed ? (
          <StatLine icon="calendar-outline" label="Last played" value={formatDate(track.lastPlayed)} />
        ) : null}
      </View>

      {(track.artist_popularity || track.track_popularity || track.followers) ? (
        <View style={styles.metaBlock}>
          {track.track_popularity ? (
            <StatLine icon="trending-up-outline" label="Track popularity" value={String(track.track_popularity)} />
          ) : null}
          {track.artist_popularity ? (
            <StatLine icon="trending-up-outline" label="Artist popularity" value={String(track.artist_popularity)} />
          ) : null}
          {track.followers ? (
            <StatLine icon="person-outline" label="Artist followers" value={formatNumber(track.followers)} />
          ) : null}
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
  cover: {
    width: '100%',
    height: 260,
    borderRadius: radius.md,
    backgroundColor: colors.primaryDark,
  },
  title: {
    color: colors.white,
    fontSize: fontSize.xxl,
    fontWeight: fontWeight.bold,
  },
  artist: {
    color: colors.primaryLight,
    fontSize: fontSize.base,
    fontWeight: fontWeight.medium,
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
    gap: spacing.sm,
  },
});

export default MusicDetails;
