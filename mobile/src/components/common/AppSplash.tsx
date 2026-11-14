import React, { useEffect, useRef } from 'react';
import { Animated, Dimensions, Image, StyleSheet } from 'react-native';

import { colors } from '../../theme/theme';

interface AppSplashProps {
  onFinish: () => void;
}

const LOGO_SIZE = Math.round(Dimensions.get('window').width * 0.55);
const HOLD_MS = 2000;
const EXIT_MS = 500;

/** Full-screen branded splash shown once on cold app launch — see AppSplash usage in App.tsx. */
const AppSplash: React.FC<AppSplashProps> = ({ onFinish }) => {
  const containerOpacity = useRef(new Animated.Value(1)).current;

  useEffect(() => {
    const timer = setTimeout(() => {
      Animated.timing(containerOpacity, {
        toValue: 0,
        duration: EXIT_MS,
        useNativeDriver: true,
      }).start(onFinish);
    }, HOLD_MS);

    return () => clearTimeout(timer);
  }, [containerOpacity, onFinish]);

  return (
    <Animated.View
      style={[styles.container, { opacity: containerOpacity }]}
      pointerEvents="none"
    >
      <Image source={require('../../../assets/icon.png')} style={styles.logo} resizeMode="contain" />
    </Animated.View>
  );
};

const styles = StyleSheet.create({
  container: {
    ...StyleSheet.absoluteFillObject,
    backgroundColor: colors.backgroundDark,
    alignItems: 'center',
    justifyContent: 'center',
    zIndex: 999,
  },
  logo: {
    width: LOGO_SIZE,
    height: LOGO_SIZE,
    borderRadius: LOGO_SIZE * 0.22,
  },
});

export default AppSplash;
