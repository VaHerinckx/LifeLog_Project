import React from 'react';
import { StyleSheet, Text, View } from 'react-native';

import StarRating from '../../../components/common/StarRating';
import { colors, fontSize, fontWeight, radius, spacing } from '../../../theme/theme';
import DetailsModal, { StatLine } from '../../../components/common/DetailsModal';
import { formatDate, formatRuntime } from '../../../utils/format';

import type { HealthDay } from './HealthCard';

interface HealthDetailsProps {
  day: HealthDay | null;
  onClose: () => void;
}

interface RatingLineProps {
  label: string;
  value?: number;
}

const RatingLine: React.FC<RatingLineProps> = ({ label, value }) => {
  const rating = Number(value) || 0;
  if (rating <= 0) return null;
  return (
    <View style={styles.ratingLine}>
      <Text style={styles.ratingLabel}>{label}</Text>
      <View style={styles.ratingValueRow}>
        <StarRating rating={rating} size={16} />
        <Text style={styles.ratingValue}>{rating.toFixed(1)}</Text>
      </View>
    </View>
  );
};

const HealthDetails: React.FC<HealthDetailsProps> = ({ day, onClose }) => {
  if (!day) return null;

  const hasSleepSchedule = Boolean(day.sleep_start_time && day.wake_up_time);

  return (
    <DetailsModal title="Day details" onClose={onClose} contentContainerStyle={styles.scroll}>
      <Text style={styles.title}>{formatDate(day.date)}</Text>

      {hasSleepSchedule ? (
        <View style={styles.metaBlock}>
          <StatLine
            icon="bed-outline"
            label="Sleep schedule"
            value={`${day.sleep_start_time} – ${day.wake_up_time}`}
          />
        </View>
      ) : null}

      <View style={styles.ratingsBlock}>
        <RatingLine label="Overall feeling" value={day.overall_evaluation} />
        <RatingLine label="Sleep quality" value={day.sleep_quality} />
        <RatingLine label="Fitness feeling" value={day.fitness_feeling} />
        <RatingLine label="Rest feeling" value={day.sleep_rest_feeling} />
      </View>

      {(day.dream_description || day.notes_summary) ? (
        <View style={styles.noteBlock}>
          <Text style={styles.noteHeading}>Notes & Reflections</Text>
          {day.dream_description ? (
            <Text style={styles.noteText}>
              {day.dreams ? `Dreams (${day.dreams}): ` : 'Dreams: '}
              {day.dream_description}
            </Text>
          ) : null}
          {day.notes_summary ? <Text style={styles.noteText}>{day.notes_summary}</Text> : null}
        </View>
      ) : null}

      <View style={styles.section}>
        <Text style={styles.sectionHeading}>Activity</Text>
        <View style={styles.metaBlock}>
          <StatLine
            icon="footsteps-outline"
            label="Steps"
            value={day.total_steps ? day.total_steps.toLocaleString() : '—'}
          />
          {day.total_apple_distance_meters ? (
            <StatLine
              icon="walk-outline"
              label="Distance"
              value={`${(day.total_apple_distance_meters / 1000).toFixed(1)} km`}
            />
          ) : null}
          {day.total_flights_climbed ? (
            <StatLine icon="pulse-outline" label="Flights climbed" value={String(day.total_flights_climbed)} />
          ) : null}
          {day.total_active_energy_kcal ? (
            <StatLine
              icon="flame-outline"
              label="Active energy"
              value={`${Math.round(day.total_active_energy_kcal)} kcal`}
            />
          ) : null}
          {day.total_resting_energy_kcal ? (
            <StatLine
              icon="flame-outline"
              label="Resting energy"
              value={`${Math.round(day.total_resting_energy_kcal)} kcal`}
            />
          ) : null}
        </View>
      </View>

      <View style={styles.section}>
        <Text style={styles.sectionHeading}>Sleep</Text>
        <View style={styles.metaBlock}>
          <StatLine
            icon="bed-outline"
            label="Total sleep"
            value={formatRuntime(day.total_sleep_minutes) ?? '—'}
          />
          {day.total_deep_sleep_minutes ? (
            <StatLine icon="moon-outline" label="Deep sleep" value={formatRuntime(day.total_deep_sleep_minutes) ?? '—'} />
          ) : null}
          {day.total_rem_sleep_minutes ? (
            <StatLine icon="moon-outline" label="REM sleep" value={formatRuntime(day.total_rem_sleep_minutes) ?? '—'} />
          ) : null}
          {day.total_core_sleep_minutes ? (
            <StatLine icon="moon-outline" label="Core sleep" value={formatRuntime(day.total_core_sleep_minutes) ?? '—'} />
          ) : null}
          {day.total_awake_minutes ? (
            <StatLine icon="moon-outline" label="Time awake" value={formatRuntime(day.total_awake_minutes) ?? '—'} />
          ) : null}
        </View>
      </View>

      <View style={styles.section}>
        <Text style={styles.sectionHeading}>Screen Time</Text>
        <View style={styles.metaBlock}>
          <StatLine
            icon="phone-portrait-outline"
            label="Total screen time"
            value={formatRuntime(day.total_screen_time_minutes) ?? '—'}
          />
          {day.total_phone_pickups ? (
            <StatLine icon="phone-portrait-outline" label="Pickups" value={String(day.total_phone_pickups)} />
          ) : null}
          {day.total_screen_time_minutes_before_sleep ? (
            <StatLine
              icon="phone-portrait-outline"
              label="Before sleep"
              value={formatRuntime(day.total_screen_time_minutes_before_sleep) ?? '—'}
            />
          ) : null}
        </View>
      </View>
    </DetailsModal>
  );
};

const styles = StyleSheet.create({
  scroll: {
    padding: spacing.lg,
    paddingBottom: spacing.xxl,
    gap: spacing.md,
  },
  title: {
    color: colors.white,
    fontSize: fontSize.xxl,
    fontWeight: fontWeight.bold,
  },
  section: {
    gap: spacing.xs,
  },
  sectionHeading: {
    color: colors.white,
    fontSize: fontSize.base,
    fontWeight: fontWeight.semibold,
  },
  metaBlock: {
    backgroundColor: colors.primaryDark,
    padding: spacing.md,
    borderRadius: radius.md,
    gap: spacing.sm,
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
  noteBlock: {
    backgroundColor: colors.primaryDark,
    padding: spacing.md,
    borderRadius: radius.md,
    gap: spacing.xs,
  },
  noteHeading: {
    color: colors.white,
    fontSize: fontSize.base,
    fontWeight: fontWeight.semibold,
  },
  noteText: {
    color: colors.grayLight,
    fontSize: fontSize.sm,
    lineHeight: fontSize.sm * 1.5,
  },
});

export default HealthDetails;
