import { matchFont } from '@shopify/react-native-skia';
import React, { useState } from 'react';
import { Platform, StyleSheet, Text, View } from 'react-native';
import { runOnJS, useAnimatedReaction } from 'react-native-reanimated';
import { Bar, CartesianChart, useChartPressState } from 'victory-native';

import { colors, fontSize, fontWeight, spacing } from '../../theme/theme';

export interface BarChartDatum {
  label: string;
  value: number;
  [key: string]: string | number;
}

interface BarChartProps {
  data: BarChartDatum[];
  height?: number;
  barColor?: string;
  emptyLabel?: string;
  yLabelFormatter?: (value: number) => string;
}

const font = matchFont({
  fontFamily: Platform.select({ ios: 'Helvetica', android: 'sans-serif', default: 'System' }),
  fontSize: 11,
});

interface Selected {
  label: string;
  value: number;
}

const BarChart: React.FC<BarChartProps> = ({
  data,
  height = 220,
  barColor = colors.timeline[0],
  emptyLabel = 'No data yet.',
  yLabelFormatter,
}) => {
  const { state: pressState, isActive } = useChartPressState({ x: '', y: { value: 0 } });
  const [selected, setSelected] = useState<Selected | null>(null);

  useAnimatedReaction(
    () => ({
      active: pressState.isActive.value,
      label: pressState.x.value.value,
      value: pressState.y.value.value.value,
    }),
    (current, previous) => {
      if (
        current.active &&
        (current.label !== previous?.label || current.value !== previous?.value)
      ) {
        runOnJS(setSelected)({ label: String(current.label), value: Number(current.value) });
      }
    },
    [],
  );

  if (data.length === 0) {
    return (
      <View style={[styles.empty, { height }]}>
        <Text style={styles.emptyText}>{emptyLabel}</Text>
      </View>
    );
  }

  const formattedSelectedValue = selected
    ? yLabelFormatter
      ? yLabelFormatter(selected.value)
      : String(selected.value)
    : null;

  return (
    <View>
      <Text style={[styles.readout, isActive && styles.readoutActive]}>
        {selected ? `${selected.label} · ${formattedSelectedValue}` : 'Tap a bar to see its value'}
      </Text>

      <View style={{ height }}>
        <CartesianChart
          data={data}
          xKey="label"
          yKeys={['value']}
          domain={{ y: [0] }}
          domainPadding={{ left: 20, right: 20, top: 20 }}
          chartPressState={pressState}
          axisOptions={{
            font,
            labelColor: colors.grayMedium,
            lineColor: 'rgba(156, 163, 175, 0.2)',
            tickCount: { x: 5, y: 4 },
            formatYLabel: yLabelFormatter,
          }}
        >
          {({ points, chartBounds }) => (
            <Bar
              points={points.value}
              chartBounds={chartBounds}
              color={barColor}
              roundedCorners={{ topLeft: 4, topRight: 4 }}
              innerPadding={0.35}
            />
          )}
        </CartesianChart>
      </View>
    </View>
  );
};

const styles = StyleSheet.create({
  empty: {
    alignItems: 'center',
    justifyContent: 'center',
  },
  emptyText: {
    color: colors.grayMedium,
    fontSize: fontSize.sm,
  },
  readout: {
    color: colors.grayMedium,
    fontSize: fontSize.sm,
    fontWeight: fontWeight.semibold,
    marginBottom: spacing.xs,
  },
  readoutActive: {
    color: colors.white,
  },
});

export default BarChart;
