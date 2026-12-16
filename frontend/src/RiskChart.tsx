import * as echarts from 'echarts/core';
import { LineChart } from 'echarts/charts';
import { AriaComponent, GridComponent, MarkLineComponent, TooltipComponent } from 'echarts/components';
import { CanvasRenderer } from 'echarts/renderers';
import ReactEChartsCore from 'echarts-for-react/lib/core';

echarts.use([LineChart, AriaComponent, GridComponent, MarkLineComponent, TooltipComponent, CanvasRenderer]);

type RiskChartProps = { hours: number[]; scores: number[]; threshold?: number };

export default function RiskChart({ hours, scores, threshold }: RiskChartProps) {
  return <ReactEChartsCore echarts={echarts} style={{ height: 270 }} option={{
    aria: { enabled: true, decal: { show: true } },
    grid: { left: 55, right: 20, top: 24, bottom: 36 },
    tooltip: { trigger: 'axis' },
    xAxis: { type: 'category', name: 'Released hour', data: hours.map(hour => `H${hour}`) },
    yAxis: { type: 'value', min: 0, max: 1, axisLabel: { formatter: (value: number) => `${(value * 100).toFixed(0)}%` } },
    series: [{
      name: 'Early-warning score', type: 'line', data: scores, showSymbol: true, connectNulls: false,
      lineStyle: { color: '#006b68' }, itemStyle: { color: '#006b68' },
      markLine: { data: threshold === undefined ? [] : [{ yAxis: threshold, name: 'Model threshold' }], lineStyle: { type: 'dashed', color: '#92400e' } },
    }],
  }} />;
}
