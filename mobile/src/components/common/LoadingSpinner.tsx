import { Ionicons } from '@expo/vector-icons';
import React, { useEffect, useRef } from 'react';
import { Animated, Easing, StyleSheet, View } from 'react-native';

import { CATEGORIES, type RootDrawerParamList } from '../../navigation/categories';
import { colors, fontSize, fontWeight, radius, spacing } from '../../theme/theme';

type DataCategory = Exclude<keyof RootDrawerParamList, 'HomeTab'>;

interface LoadingSpinnerProps {
  category: DataCategory;
  label?: string;
}

// The 8 non-Home categories double as the "solar system" orbit icons — same
// fixed set every time, split into two rings of 4, mirroring the website's
// LoadingSpinner (website/src/components/ui/common/LoadingSpinner).
const ORBIT_CATEGORIES = CATEGORIES.filter((cat) => cat.screen !== 'HomeTab');
const INNER_ORBIT = ORBIT_CATEGORIES.slice(0, 4);
const OUTER_ORBIT = ORBIT_CATEGORIES.slice(4, 8);

const OUTER_RING = 200;
const INNER_RING = 130;
const ICON_SIZE = 36;
const CENTER_SIZE = 64;

// N / E / S / W absolute offsets for a ring of the given diameter — RN has
// no calc(), so these are precomputed instead of expressed as CSS would.
const ringPositions = (ringSize: number) => {
  const half = ICON_SIZE / 2;
  const mid = ringSize / 2 - half;
  return [
    { top: -half, left: mid }, // N
    { top: mid, right: -half }, // E
    { bottom: -half, left: mid }, // S
    { top: mid, left: -half }, // W
  ];
};

const INNER_POSITIONS = ringPositions(INNER_RING);
const OUTER_POSITIONS = ringPositions(OUTER_RING);

const LoadingSpinner: React.FC<LoadingSpinnerProps> = ({ category, label = 'Loading…' }) => {
  const centerCategory = CATEGORIES.find((cat) => cat.screen === category) ?? CATEGORIES[0];

  const containerOpacity = useRef(new Animated.Value(0)).current;
  const innerRotation = useRef(new Animated.Value(0)).current;
  const outerRotation = useRef(new Animated.Value(0)).current;
  const labelOpacity = useRef(new Animated.Value(0.5)).current;

  useEffect(() => {
    Animated.timing(containerOpacity, {
      toValue: 1,
      duration: 250,
      useNativeDriver: true,
    }).start();

    const innerLoop = Animated.loop(
      Animated.timing(innerRotation, {
        toValue: 1,
        duration: 8000,
        easing: Easing.linear,
        useNativeDriver: true,
      }),
    );
    const outerLoop = Animated.loop(
      Animated.timing(outerRotation, {
        toValue: 1,
        duration: 12000,
        easing: Easing.linear,
        useNativeDriver: true,
      }),
    );
    const labelLoop = Animated.loop(
      Animated.sequence([
        Animated.timing(labelOpacity, {
          toValue: 1,
          duration: 1000,
          easing: Easing.inOut(Easing.ease),
          useNativeDriver: true,
        }),
        Animated.timing(labelOpacity, {
          toValue: 0.5,
          duration: 1000,
          easing: Easing.inOut(Easing.ease),
          useNativeDriver: true,
        }),
      ]),
    );

    innerLoop.start();
    outerLoop.start();
    labelLoop.start();

    return () => {
      innerLoop.stop();
      outerLoop.stop();
      labelLoop.stop();
    };
  }, [containerOpacity, innerRotation, labelOpacity, outerRotation]);

  const innerSpin = innerRotation.interpolate({ inputRange: [0, 1], outputRange: ['0deg', '360deg'] });
  const outerSpin = outerRotation.interpolate({ inputRange: [0, 1], outputRange: ['360deg', '0deg'] });

  return (
    <Animated.View style={[styles.container, { opacity: containerOpacity }]}>
      <View style={styles.solarSystem}>
        <Animated.View style={[styles.ring, { width: OUTER_RING, height: OUTER_RING, transform: [{ rotate: outerSpin }] }]}>
          {OUTER_ORBIT.map((cat, i) => (
            <View key={cat.screen} style={[styles.orbitIcon, { backgroundColor: colors.primaryDark }, OUTER_POSITIONS[i]]}>
              <Ionicons name={cat.icon} size={20} color={cat.color} />
            </View>
          ))}
        </Animated.View>

        <Animated.View style={[styles.ring, { width: INNER_RING, height: INNER_RING, transform: [{ rotate: innerSpin }] }]}>
          {INNER_ORBIT.map((cat, i) => (
            <View key={cat.screen} style={[styles.orbitIcon, { backgroundColor: colors.primaryDark }, INNER_POSITIONS[i]]}>
              <Ionicons name={cat.icon} size={20} color={cat.color} />
            </View>
          ))}
        </Animated.View>

        <View
          style={[
            styles.centerIcon,
            { backgroundColor: colors.primaryDark, shadowColor: centerCategory.color },
          ]}
        >
          <Ionicons name={centerCategory.icon} size={32} color={centerCategory.color} />
        </View>
      </View>

      <View style={styles.messageBlock}>
        <Animated.Text style={[styles.label, { opacity: labelOpacity }]}>{label}</Animated.Text>
      </View>
    </Animated.View>
  );
};

const styles = StyleSheet.create({
  container: {
    flex: 1,
    alignItems: 'center',
    justifyContent: 'center',
    padding: spacing.xl,
    gap: spacing.lg,
  },
  solarSystem: {
    width: OUTER_RING,
    height: OUTER_RING,
    alignItems: 'center',
    justifyContent: 'center',
  },
  ring: {
    position: 'absolute',
  },
  orbitIcon: {
    position: 'absolute',
    width: ICON_SIZE,
    height: ICON_SIZE,
    borderRadius: radius.pill,
    alignItems: 'center',
    justifyContent: 'center',
  },
  centerIcon: {
    position: 'absolute',
    width: CENTER_SIZE,
    height: CENTER_SIZE,
    borderRadius: radius.pill,
    alignItems: 'center',
    justifyContent: 'center',
    shadowOpacity: 0.6,
    shadowRadius: 12,
    shadowOffset: { width: 0, height: 0 },
    elevation: 8,
  },
  messageBlock: {
    alignItems: 'center',
    gap: spacing.xxs,
  },
  label: {
    color: colors.white,
    fontSize: fontSize.lg,
    fontWeight: fontWeight.medium,
    textAlign: 'center',
  },
});

export default LoadingSpinner;
