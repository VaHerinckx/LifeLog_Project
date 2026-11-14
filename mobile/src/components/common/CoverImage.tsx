import { Ionicons } from '@expo/vector-icons';
import { Image } from 'expo-image';
import React, { useEffect, useState } from 'react';
import { ImageResizeMode, StyleSheet, View, ViewStyle } from 'react-native';

import { colors } from '../../theme/theme';

interface CoverImageProps {
  uri?: string | null;
  fallbackIcon?: keyof typeof Ionicons.glyphMap;
  fallbackIconSize?: number;
  resizeMode?: ImageResizeMode;
  style?: ViewStyle;
}

/**
 * Cover artwork with icon fallback. expo-image, not RN Image: downloads are
 * cached on disk (covers don't re-fetch when FlatList recycles rows or tabs
 * remount) and decoding is downsampled to the rendered size.
 */
const CoverImage: React.FC<CoverImageProps> = ({
  uri,
  fallbackIcon = 'image-outline',
  fallbackIconSize = 40,
  resizeMode = 'contain',
  style,
}) => {
  const [failed, setFailed] = useState(false);
  // iOS blocks plain http:// image loads by default (App Transport Security).
  // Older scraped cover URLs predate some hosts' switch to https-only —
  // upgrading here is safe since https is a no-op for URLs that already use it.
  const secureUri = uri?.replace(/^http:\/\//, 'https://');

  // A recycled/updated row gets a fresh chance instead of inheriting a stale failure.
  useEffect(() => {
    setFailed(false);
  }, [secureUri]);

  const showPlaceholder = !secureUri || failed;

  return (
    <View style={[styles.container, style]}>
      {showPlaceholder ? (
        <Ionicons name={fallbackIcon} size={fallbackIconSize} color={colors.primaryLight} />
      ) : (
        <Image
          source={{ uri: secureUri }}
          style={styles.image}
          contentFit={resizeMode === 'cover' ? 'cover' : 'contain'}
          cachePolicy="memory-disk"
          transition={150}
          onError={() => setFailed(true)}
        />
      )}
    </View>
  );
};

const styles = StyleSheet.create({
  container: {
    backgroundColor: colors.primary,
    justifyContent: 'center',
    alignItems: 'center',
    overflow: 'hidden',
  },
  image: {
    width: '100%',
    height: '100%',
  },
});

export default CoverImage;
