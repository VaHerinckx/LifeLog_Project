import { Ionicons } from '@expo/vector-icons';
import React from 'react';
import { Image, StyleSheet, Text, View } from 'react-native';

import CoverImage from '../../../components/common/CoverImage';
import StarRating from '../../../components/common/StarRating';
import TagBadge from '../../../components/common/TagBadge';
import { colors, fontSize, fontWeight, radius, spacing } from '../../../theme/theme';
import DetailsModal from '../../../components/common/DetailsModal';
import { formatDate } from '../../../utils/format';

import type { Book } from './BookCard';

interface BookDetailsProps {
  book: Book | null;
  onClose: () => void;
}

const BookDetails: React.FC<BookDetailsProps> = ({ book, onClose }) => {
  if (!book) return null;

  const myRating = Number(book.my_rating) || 0;
  const avgRating = Number(book.average_rating) || 0;
  const isFiction = book.fiction_yn === 'Fiction';

  return (
    <DetailsModal title="Book details" onClose={onClose} contentContainerStyle={styles.scroll}>
      <CoverImage
        uri={book.cover_url}
        fallbackIcon="book"
        fallbackIconSize={80}
        style={styles.cover}
      />

      <Text style={styles.title}>{book.title ?? 'Untitled'}</Text>

      <View style={styles.authorRow}>
        {book.author_photo_url ? (
          <Image source={{ uri: book.author_photo_url }} style={styles.authorPhoto} />
        ) : (
          <View style={styles.authorPhotoPlaceholder}>
            <Ionicons name="person" size={18} color={colors.white} />
          </View>
        )}
        <Text style={styles.author}>by {book.author ?? 'Unknown'}</Text>
      </View>

      <View style={styles.tagRow}>
        {book.fiction_yn && (
          <TagBadge
            label={book.fiction_yn}
            variant={isFiction ? 'highlight' : 'default'}
            size="md"
          />
        )}
        {book.genre && book.genre !== 'Unknown' && (
          <TagBadge label={book.genre} size="md" />
        )}
        {book.reading_format && <TagBadge label={book.reading_format} size="md" />}
      </View>

      <View style={styles.metaBlock}>
        {book.original_publication_year ? (
          <View style={styles.metaLine}>
            <Ionicons name="calendar-outline" size={16} color={colors.primaryLight} />
            <Text style={styles.metaText}>Published {book.original_publication_year}</Text>
          </View>
        ) : null}
        {book.number_of_pages ? (
          <View style={styles.metaLine}>
            <Ionicons name="book-outline" size={16} color={colors.primaryLight} />
            <Text style={styles.metaText}>{book.number_of_pages.toLocaleString()} pages</Text>
          </View>
        ) : null}
        {book.reading_duration_final ? (
          <View style={styles.metaLine}>
            <Ionicons name="time-outline" size={16} color={colors.primaryLight} />
            <Text style={styles.metaText}>Read in {book.reading_duration_final} days</Text>
          </View>
        ) : null}
        {book.timestamp ? (
          <View style={styles.metaLine}>
            <Ionicons name="checkmark-circle-outline" size={16} color={colors.primaryLight} />
            <Text style={styles.metaText}>Finished {formatDate(book.timestamp)}</Text>
          </View>
        ) : null}
      </View>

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
        {avgRating > 0 && (
          <View style={styles.ratingLine}>
            <Text style={styles.ratingLabel}>Community</Text>
            <View style={styles.ratingValueRow}>
              <StarRating rating={avgRating} size={16} />
              <Text style={styles.ratingValue}>{avgRating.toFixed(2)}</Text>
            </View>
          </View>
        )}
      </View>

      {book.synopsis ? (
        <View style={styles.synopsisBlock}>
          <Text style={styles.synopsisHeading}>Synopsis</Text>
          <Text style={styles.synopsisText}>{book.synopsis}</Text>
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
    padding: spacing.sm,
    backgroundColor: colors.primaryDark,
  },
  title: {
    color: colors.white,
    fontSize: fontSize.xxl,
    fontWeight: fontWeight.bold,
    lineHeight: fontSize.xxl * 1.2,
  },
  authorRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: spacing.sm,
  },
  authorPhoto: {
    width: 36,
    height: 36,
    borderRadius: 18,
  },
  authorPhotoPlaceholder: {
    width: 36,
    height: 36,
    borderRadius: 18,
    backgroundColor: colors.primary,
    justifyContent: 'center',
    alignItems: 'center',
  },
  author: {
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
  synopsisBlock: {
    backgroundColor: colors.primaryDark,
    padding: spacing.md,
    borderRadius: radius.md,
    gap: spacing.xs,
  },
  synopsisHeading: {
    color: colors.white,
    fontSize: fontSize.lg,
    fontWeight: fontWeight.semibold,
  },
  synopsisText: {
    color: colors.grayLight,
    fontSize: fontSize.sm,
    lineHeight: fontSize.sm * 1.6,
  },
});

export default BookDetails;
