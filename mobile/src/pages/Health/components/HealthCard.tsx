import { Ionicons } from '@expo/vector-icons';
import React from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';

import StarRating from '../../../components/common/StarRating';
import { colors, fontSize, fontWeight, radius, spacing } from '../../../theme/theme';
import { formatDate, formatRuntime } from '../../../utils/format';

export interface HealthDay {
  date?: string | Date | null;
  sleep_quality?: number;
  sleep_quality_text?: string;
  dreams?: number;
  dream_description?: string;
  sleep_rest_feeling?: number;
  fitness_feeling?: number;
  overall_evaluation?: number;
  notes_summary?: string;
  sleep_start_time?: string;
  wake_up_time?: string;
  total_steps?: number;
  total_apple_distance_meters?: number;
  total_flights_climbed?: number;
  total_active_energy_kcal?: number;
  total_resting_energy_kcal?: number;
  total_sleep_minutes?: number;
  total_deep_sleep_minutes?: number;
  total_rem_sleep_minutes?: number;
  total_core_sleep_minutes?: number;
  total_awake_minutes?: number;
  total_screen_time_minutes?: number;
  total_phone_pickups?: number;
  total_screen_time_minutes_before_sleep?: number;
  daily_stress_avg?: number;
  daily_stress_max?: number;
  daily_stress_minutes_high?: number;
  daily_stress_minutes_medium?: number;
  sleep_avg_hr?: number;
  sleep_avg_spo2?: number;
  sleep_avg_respiration?: number;
  training_load_weekly?: number;
  health_year?: string | number;
  // Merged in from health_hourly for filtering (see HealthPage's mergeHourlyIntoDaily).
  countries?: string[];
  cities?: string[];
  places?: string[];
}

interface HealthCardProps {
  day: HealthDay;
  viewMode: 'grid' | 'list';
  onPress: (day: HealthDay) => void;
}

const EVALUATION_EMOJI: Record<number, string> = {
  1: '😞',
  2: '😕',
  3: '😐',
  4: '🙂',
  5: '😄',
};

const getEvaluationEmoji = (value?: number): string => {
  const rounded = Math.round(value ?? 0);
  return EVALUATION_EMOJI[rounded] ?? '💪';
};

const HealthCard: React.FC<HealthCardProps> = ({ day, viewMode, onPress }) => {
  const evaluation = Number(day.overall_evaluation) || 0;
  const hasSleepSchedule = Boolean(day.sleep_start_time && day.wake_up_time);
  const sleepDuration = formatRuntime(day.total_sleep_minutes);

  if (viewMode === 'list') {
    return (
      <Pressable
        style={({ pressed }) => [styles.listCard, pressed && styles.pressed]}
        onPress={() => onPress(day)}
      >
        <View style={styles.emojiWrap}>
          <Text style={styles.emoji}>{getEvaluationEmoji(evaluation)}</Text>
        </View>

        <View style={styles.listInfo}>
          <View style={styles.titleRow}>
            <Text style={styles.title}>{formatDate(day.date)}</Text>
            {evaluation > 0 && <StarRating rating={evaluation} size={12} />}
          </View>

          <View style={styles.metaRow}>
            <View style={styles.metaItem}>
              <Ionicons name="footsteps-outline" size={12} color={colors.grayMedium} />
              <Text style={styles.metaText}>
                {day.total_steps ? `${day.total_steps.toLocaleString()} steps` : 'No data'}
              </Text>
            </View>
            {sleepDuration ? (
              <View style={styles.metaItem}>
                <Ionicons name="bed-outline" size={12} color={colors.grayMedium} />
                <Text style={styles.metaText}>{sleepDuration}</Text>
              </View>
            ) : null}
            {hasSleepSchedule ? (
              <Text style={styles.metaText}>
                {day.sleep_start_time} – {day.wake_up_time}
              </Text>
            ) : null}
          </View>

          <View style={styles.iconRow}>
            {(day.dreams ?? 0) > 0 && (
              <Ionicons name="sparkles-outline" size={14} color={colors.primaryLight} />
            )}
            {day.notes_summary ? (
              <Ionicons name="document-text-outline" size={14} color={colors.primaryLight} />
            ) : null}
          </View>
        </View>
      </Pressable>
    );
  }

  return (
    <Pressable
      style={({ pressed }) => [styles.gridCard, pressed && styles.pressed]}
      onPress={() => onPress(day)}
    >
      <View style={styles.gridEmojiWrap}>
        <Text style={styles.gridEmoji}>{getEvaluationEmoji(evaluation)}</Text>
      </View>

      <View style={styles.gridInfo}>
        <Text style={styles.title}>{formatDate(day.date)}</Text>

        {evaluation > 0 && <StarRating rating={evaluation} size={12} />}

        <View style={styles.metaRow}>
          <View style={styles.metaItem}>
            <Ionicons name="footsteps-outline" size={12} color={colors.grayMedium} />
            <Text style={styles.metaText}>
              {day.total_steps ? `${day.total_steps.toLocaleString()}` : 'No data'}
            </Text>
          </View>
          {sleepDuration ? (
            <View style={styles.metaItem}>
              <Ionicons name="bed-outline" size={12} color={colors.grayMedium} />
              <Text style={styles.metaText}>{sleepDuration}</Text>
            </View>
          ) : null}
        </View>

        <View style={styles.iconRow}>
          {(day.dreams ?? 0) > 0 && (
            <Ionicons name="sparkles-outline" size={13} color={colors.primaryLight} />
          )}
          {day.notes_summary ? (
            <Ionicons name="document-text-outline" size={13} color={colors.primaryLight} />
          ) : null}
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
  gridEmojiWrap: {
    width: '100%',
    aspectRatio: 2 / 1.2,
    backgroundColor: colors.primary,
    justifyContent: 'center',
    alignItems: 'center',
  },
  gridEmoji: {
    fontSize: 36,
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
  emojiWrap: {
    width: 56,
    height: 56,
    borderRadius: radius.sm,
    backgroundColor: colors.primary,
    justifyContent: 'center',
    alignItems: 'center',
  },
  emoji: {
    fontSize: 26,
  },
  listInfo: {
    flex: 1,
    gap: 4,
  },
  titleRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: spacing.xs,
  },
  title: {
    color: colors.white,
    fontSize: fontSize.sm,
    fontWeight: fontWeight.semibold,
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
  iconRow: {
    flexDirection: 'row',
    gap: spacing.xs,
    marginTop: 4,
  },
  pressed: {
    opacity: 0.75,
  },
});

// Memoized: FlatList rows re-render only when their own item/viewMode/onPress change.
export default React.memo(HealthCard);
