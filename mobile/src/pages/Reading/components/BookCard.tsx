import { Ionicons } from '@expo/vector-icons';
import React from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';

import CoverImage from '../../../components/common/CoverImage';
import StarRating from '../../../components/common/StarRating';
import TagBadge from '../../../components/common/TagBadge';
import { colors, fontSize, fontWeight, radius, spacing } from '../../../theme/theme';
import { formatDate } from '../../../utils/format';

export interface Book {
  book_id?: number | string;
  title?: string;
  author?: string;
  cover_url?: string;
  my_rating?: number;
  average_rating?: number;
  original_publication_year?: number | string;
  fiction_yn?: string;
  genre?: string;
  number_of_pages?: number;
  timestamp?: string | Date | null;
  reading_duration_final?: number;
  reading_format?: string;
  synopsis?: string;
  author_photo_url?: string;
  pages_per_day?: number;
}

interface BookCardProps {
  book: Book;
  viewMode: 'grid' | 'list';
  onPress: (book: Book) => void;
}

const BookCard: React.FC<BookCardProps> = ({ book, viewMode, onPress }) => {
  const rating = Number(book.my_rating) || 0;
  const isFiction = book.fiction_yn === 'Fiction';

  if (viewMode === 'list') {
    return (
      <Pressable
        style={({ pressed }) => [styles.listCard, pressed && styles.pressed]}
        onPress={() => onPress(book)}
      >
        <CoverImage
          uri={book.cover_url}
          fallbackIcon="book"
          fallbackIconSize={28}
          resizeMode="cover"
          style={styles.listCover}
        />

        <View style={styles.listInfo}>
          <Text style={styles.title} numberOfLines={2}>{book.title ?? 'Untitled'}</Text>
          <Text style={styles.author} numberOfLines={1}>by {book.author ?? 'Unknown'}</Text>

          {rating > 0 && (
            <View style={styles.ratingRow}>
              <StarRating rating={rating} size={13} />
              <Text style={styles.ratingValue}>{rating.toFixed(1)}</Text>
            </View>
          )}

          <View style={styles.metaRow}>
            {book.number_of_pages ? (
              <View style={styles.metaItem}>
                <Ionicons name="book-outline" size={12} color={colors.grayMedium} />
                <Text style={styles.metaText}>{book.number_of_pages}p</Text>
              </View>
            ) : null}
            {book.reading_duration_final ? (
              <View style={styles.metaItem}>
                <Ionicons name="time-outline" size={12} color={colors.grayMedium} />
                <Text style={styles.metaText}>{book.reading_duration_final}d</Text>
              </View>
            ) : null}
            {book.timestamp ? (
              <Text style={styles.metaText}>{formatDate(book.timestamp)}</Text>
            ) : null}
          </View>

          <View style={styles.tagRow}>
            {book.fiction_yn && (
              <TagBadge label={book.fiction_yn} variant={isFiction ? 'highlight' : 'default'} />
            )}
            {book.genre && book.genre !== 'Unknown' && <TagBadge label={book.genre} />}
          </View>
        </View>
      </Pressable>
    );
  }

  return (
    <Pressable
      style={({ pressed }) => [styles.gridCard, pressed && styles.pressed]}
      onPress={() => onPress(book)}
    >
      <CoverImage
        uri={book.cover_url}
        fallbackIcon="book"
        fallbackIconSize={40}
        style={styles.gridCover}
      />

      <View style={styles.gridInfo}>
        <Text style={styles.title} numberOfLines={2}>{book.title ?? 'Untitled'}</Text>
        <Text style={styles.author} numberOfLines={1}>by {book.author ?? 'Unknown'}</Text>

        {rating > 0 && (
          <View style={styles.ratingRow}>
            <StarRating rating={rating} size={12} />
            <Text style={styles.ratingValue}>{rating.toFixed(1)}</Text>
          </View>
        )}

        {book.fiction_yn && (
          <View style={styles.tagRow}>
            <TagBadge label={book.fiction_yn} variant={isFiction ? 'highlight' : 'default'} />
          </View>
        )}

        {book.timestamp ? (
          <Text style={styles.readOn}>Read {formatDate(book.timestamp)}</Text>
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
  gridCover: {
    width: '100%',
    aspectRatio: 2 / 3,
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
  author: {
    color: colors.primaryLight,
    fontSize: fontSize.xs,
    fontWeight: fontWeight.medium,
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
  metaRow: {
    flexDirection: 'row',
    flexWrap: 'wrap',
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
  readOn: {
    color: colors.grayMedium,
    fontSize: 10,
    marginTop: 2,
  },
  pressed: {
    opacity: 0.75,
  },
});

// Memoized: FlatList rows re-render only when their own item/viewMode/onPress change.
export default React.memo(BookCard);
