import * as echarts from 'echarts/core';
import { LineChart } from 'echarts/charts';
import {
  AriaComponent,
  GridComponent,
  MarkLineComponent,
  TooltipComponent,
} from 'echarts/components';
import { CanvasRenderer } from 'echarts/renderers';
import ReactEChartsCore from 'echarts-for-react/lib/core';

echarts.use([
  LineChart,
  AriaComponent,
  GridComponent,
  MarkLineComponent,
  TooltipComponent,
  CanvasRenderer,
]);

type RiskChartProps = { hours: number[]; scores: number[]; threshold?: number };

export default function RiskChart({ hours, scores, threshold }: RiskChartProps) {
  // Keep the threshold visible and expand in 20-point steps as new scores arrive.
  const peak = Math.max(threshold ?? 0, ...scores);
  const ceiling = Math.min(1, Math.max(1, Math.ceil(peak * 5.5)) / 5);
  return (
    <ReactEChartsCore
      echarts={echarts}
      style={{ height: 225, overflow: 'hidden' }}
      option={{
        animation: !window.matchMedia('(prefers-reduced-motion: reduce)').matches,
        animationDuration: 260,
        animationDurationUpdate: 180,
        aria: { enabled: true, decal: { show: false } },
        grid: { left: 55, right: 20, top: 24, bottom: 36 },
        tooltip: {
          trigger: 'axis',
          confine: true,
          valueFormatter: (n: number) => (n * 100).toFixed(2) + '%',
        },
        xAxis: {
          type: 'category',
          axisTick: { show: false },
          axisLine: { lineStyle: { color: '#c7dade' } },
          axisLabel: { color: '#516975' },
          data: hours.map((hour) => `H${hour}`),
        },
        yAxis: {
          type: 'value',
          min: 0,
          max: ceiling,
          splitNumber: 4,
          splitLine: { lineStyle: { color: '#e5eeef' } },
          axisLabel: { formatter: (value: number) => `${(value * 100).toFixed(0)}%` },
        },
        series: [
          {
            name: 'Early-warning score',
            type: 'line',
            data: scores,
            symbol: 'circle',
            symbolSize: 7,
            showSymbol: true,
            areaStyle: {
              color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
                { offset: 0, color: '#6bddc9' },
                { offset: 1, color: '#edfaf8' },
              ]),
            },
            connectNulls: false,
            lineStyle: { color: '#00776f', width: 3 },
            itemStyle: { color: '#006b68' },
            markLine: {
              symbol: 'none',
              label: {
                position: 'insideEndTop',
                formatter:
                  threshold === undefined ? '' : 'Threshold ' + (threshold * 100).toFixed(1) + '%',
              },
              data: threshold === undefined ? [] : [{ yAxis: threshold, name: 'Model threshold' }],
              lineStyle: { type: 'dashed', color: '#92400e' },
            },
          },
        ],
      }}
    />
  );
}
