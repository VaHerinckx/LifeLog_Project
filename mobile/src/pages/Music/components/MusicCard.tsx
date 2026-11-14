import { Ionicons } from '@expo/vector-icons';
import React from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';

import CoverImage from '../../../components/common/CoverImage';
import TagBadge from '../../../components/common/TagBadge';
import { colors, fontSize, fontWeight, radius, spacing } from '../../../theme/theme';
import { formatDate } from '../../../utils/format';

// One row per unique artist+track — aggregated from many individual scrobbles.
// See MusicPage's aggregateScrobbles for how this is built from the raw data.
export interface Track {
  key: string;
  track_name?: string;
  artist_name?: string;
  album_name?: string;
  album_artwork_url?: string;
  artist_artwork_url?: string;
  simplified_genre?: string;
  track_duration?: number;
  album_release_date?: string;
  artist_popularity?: number;
  track_popularity?: number;
  followers?: number;
  playCount: number;
  totalListeningMinutes: number;
  avgCompletion: number;
  firstPlayed?: string;
  lastPlayed?: string;
  years: string[];
}

interface MusicCardProps {
  track: Track;
  viewMode: 'grid' | 'list';
  onPress: (track: Track) => void;
}

const MusicCard: React.FC<MusicCardProps> = ({ track, viewMode, onPress }) => {
  const artwork = track.album_artwork_url || track.artist_artwork_url;

  if (viewMode === 'list') {
    return (
      <Pressable
        style={({ pressed }) => [styles.listCard, pressed && styles.pressed]}
        onPress={() => onPress(track)}
      >
        <CoverImage
          uri={artwork}
          fallbackIcon="musical-notes"
          fallbackIconSize={24}
          resizeMode="cover"
          style={styles.listCover}
        />

        <View style={styles.listInfo}>
          <Text style={styles.title} numberOfLines={1}>{track.track_name ?? 'Untitled'}</Text>
          <Text style={styles.artist} numberOfLines={1}>{track.artist_name ?? 'Unknown'}</Text>

          <View style={styles.metaRow}>
            <View style={styles.metaItem}>
              <Ionicons name="repeat-outline" size={12} color={colors.grayMedium} />
              <Text style={styles.metaText}>{track.playCount} plays</Text>
            </View>
            {track.lastPlayed ? (
              <Text style={styles.metaText}>{formatDate(track.lastPlayed)}</Text>
            ) : null}
          </View>

          {track.simplified_genre ? (
            <View style={styles.tagRow}>
              <TagBadge label={track.simplified_genre} />
            </View>
          ) : null}
        </View>
      </Pressable>
    );
  }

  return (
    <Pressable
      style={({ pressed }) => [styles.gridCard, pressed && styles.pressed]}
      onPress={() => onPress(track)}
    >
      <CoverImage
        uri={artwork}
        fallbackIcon="musical-notes"
        fallbackIconSize={36}
        resizeMode="cover"
        style={styles.gridCover}
      />

      <View style={styles.gridInfo}>
        <Text style={styles.title} numberOfLines={1}>{track.track_name ?? 'Untitled'}</Text>
        <Text style={styles.artist} numberOfLines={1}>{track.artist_name ?? 'Unknown'}</Text>

        <View style={styles.metaRow}>
          <Ionicons name="repeat-outline" size={11} color={colors.grayMedium} />
          <Text style={styles.metaText}>{track.playCount} plays</Text>
        </View>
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
    width: 56,
    height: 56,
    borderRadius: radius.sm,
  },
  listInfo: {
    flex: 1,
    gap: 4,
    justifyContent: 'center',
  },
  title: {
    color: colors.white,
    fontSize: fontSize.sm,
    fontWeight: fontWeight.semibold,
  },
  artist: {
    color: colors.primaryLight,
    fontSize: fontSize.xs,
    fontWeight: fontWeight.medium,
  },
  metaRow: {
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
  pressed: {
    opacity: 0.75,
  },
});

// Memoized: FlatList rows re-render only when their own item/viewMode/onPress change.
export default React.memo(MusicCard);
