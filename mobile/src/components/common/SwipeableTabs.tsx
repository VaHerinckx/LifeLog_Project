import React, { useEffect, useMemo, useRef } from 'react';
import { Dimensions, StyleSheet } from 'react-native';
import { Gesture, GestureDetector } from 'react-native-gesture-handler';
import Animated, {
  Extrapolation,
  interpolate,
  useAnimatedStyle,
  useSharedValue,
  withTiming,
} from 'react-native-reanimated';
// Reanimated 4 deprecates runOnJS in favor of scheduleOnRN.
import { scheduleOnRN } from 'react-native-worklets';

interface SwipeableTabsProps<T extends string> {
  /** Tab values in on-screen order — swiping moves one step through this list. */
  values: readonly T[];
  value: T;
  onChange: (value: T) => void;
  children: React.ReactNode;
}

const SWIPE_THRESHOLD = 60;
const RESISTANCE = 0.35; // rubber-band factor past the first/last tab
const SCREEN_WIDTH = Dimensions.get('window').width;
const ANIM_MS = 180;

/**
 * Wraps a page's tab content so a horizontal swipe moves to the next/previous
 * tab (matching the page's SegmentedToggle bottom bar order): content follows
 * the drag live, then either slides fully off and the new tab slides in from
 * that same edge, or springs back if the swipe didn't clear the threshold.
 * Tapping SegmentedToggle directly plays the same slide-in, so both ways of
 * changing tabs feel consistent. Used by every page with a bottom
 * SegmentedToggle — see mobile/CLAUDE.md's reuse rule.
 *
 * activeOffsetX/failOffsetY let a vertical drag fall straight through to a
 * nested ScrollView/FlatList instead of being captured here.
 */
function SwipeableTabs<T extends string>({ values, value, onChange, children }: SwipeableTabsProps<T>) {
  const translateX = useSharedValue(0);
  const prevValue = useRef(value);

  useEffect(() => {
    if (prevValue.current === value) return;
    const prevIndex = values.indexOf(prevValue.current);
    const nextIndex = values.indexOf(value);
    prevValue.current = value;

    // The entering tab must come from the edge OPPOSITE the one the old
    // content just exited through (next tab in from the right, previous tab
    // in from the left) — always jump there first, whether translateX is
    // already off-screen from a swipe exit or still at 0 from a
    // SegmentedToggle tap, then slide to 0. Jump + animate in the same tick
    // means no visible frame at the jumped position.
    translateX.value = nextIndex > prevIndex ? SCREEN_WIDTH : -SCREEN_WIDTH;
    translateX.value = withTiming(0, { duration: ANIM_MS });
  }, [value, values, translateX]);

  // Rebuilding Gesture.Pan() every render re-attaches the native gesture;
  // memoize on what the worklets actually close over.
  const pan = useMemo(
    () =>
      Gesture.Pan()
        .activeOffsetX([-20, 20])
        .failOffsetY([-15, 15])
        .onUpdate((e) => {
          const index = values.indexOf(value);
          const atStart = index === 0 && e.translationX > 0;
          const atEnd = index === values.length - 1 && e.translationX < 0;
          translateX.value = atStart || atEnd ? e.translationX * RESISTANCE : e.translationX;
        })
        .onEnd((e) => {
          const index = values.indexOf(value);
          if (e.translationX <= -SWIPE_THRESHOLD && index < values.length - 1) {
            // Wait for the exit slide to finish before swapping content, so the
            // new tab mounts already off-screen instead of popping in mid-slide.
            translateX.value = withTiming(-SCREEN_WIDTH, { duration: ANIM_MS }, (finished) => {
              if (finished) scheduleOnRN(onChange, values[index + 1]);
            });
          } else if (e.translationX >= SWIPE_THRESHOLD && index > 0) {
            translateX.value = withTiming(SCREEN_WIDTH, { duration: ANIM_MS }, (finished) => {
              if (finished) scheduleOnRN(onChange, values[index - 1]);
            });
          } else {
            translateX.value = withTiming(0, { duration: ANIM_MS });
          }
        }),
    [values, value, onChange, translateX],
  );

  const animatedStyle = useAnimatedStyle(() => ({
    transform: [{ translateX: translateX.value }],
    opacity: interpolate(Math.abs(translateX.value), [0, SCREEN_WIDTH], [1, 0.4], Extrapolation.CLAMP),
  }));

  return (
    <GestureDetector gesture={pan}>
      <Animated.View style={[styles.fill, animatedStyle]}>{children}</Animated.View>
    </GestureDetector>
  );
}

const styles = StyleSheet.create({
  fill: {
    flex: 1,
  },
});

export default SwipeableTabs;
