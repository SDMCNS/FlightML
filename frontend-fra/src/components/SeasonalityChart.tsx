import React, { useState } from 'react';
import { Calendar } from 'lucide-react';
import type { MonthlySeriesResponse } from '../types';

interface SeasonalityChartProps {
  data: MonthlySeriesResponse | null;
  scopeLabel: string;
}

type MetricKey = 'cost_saved_eur' | 'time_saved_hours_total' | 'crossings';

const SEASON_COLORS: Record<string, string> = {
  Winter: '#38bdf8',
  Spring: '#10b981',
  Summer: '#f59e0b',
  Autumn: '#a78bfa',
};

export const SeasonalityChart: React.FC<SeasonalityChartProps> = ({ data, scopeLabel }) => {
  const [metric, setMetric] = useState<MetricKey>('cost_saved_eur');

  const months = data?.months ?? [];
  const maxVal = Math.max(1, ...months.map((m) => m[metric]));

  const peakMonth = months.reduce((best, cur) => (cur[metric] > (best?.[metric] ?? -1) ? cur : best), months[0]);
  const troughMonth = months.reduce((best, cur) => (cur[metric] < (best?.[metric] ?? Infinity) ? cur : best), months[0]);

  function formatValue(val: number): string {
    if (metric === 'cost_saved_eur') return `€${(val / 1e6).toFixed(2)}M`;
    if (metric === 'time_saved_hours_total') return `${Math.round(val).toLocaleString()}h`;
    return `${(val / 1000).toFixed(0)}k`;
  }

  return (
    <div className="panel-card" style={{ flex: 1, minHeight: 0, overflow: 'auto' }}>
      <div className="panel-header">
        <div>
          <div className="panel-title">
            <Calendar size={16} color="#f59e0b" />
            12-Month Empirical Seasonality (202411–202510)
          </div>
          <div className="panel-subtitle">
            Scope: <b>{scopeLabel}</b> · Winter trough vs. Summer peak capacity impact
          </div>
        </div>
        <div className="pill-toggle">
          <button
            className={`pill-btn ${metric === 'cost_saved_eur' ? 'active' : ''}`}
            onClick={() => setMetric('cost_saved_eur')}
          >
            € Value
          </button>
          <button
            className={`pill-btn ${metric === 'time_saved_hours_total' ? 'active' : ''}`}
            onClick={() => setMetric('time_saved_hours_total')}
          >
            Time (hrs)
          </button>
          <button
            className={`pill-btn ${metric === 'crossings' ? 'active' : ''}`}
            onClick={() => setMetric('crossings')}
          >
            Crossings
          </button>
        </div>
      </div>

      {months.length > 0 ? (
        <>
          <div style={{ width: '100%', overflowX: 'auto' }}>
            <svg viewBox="0 0 680 185" style={{ width: '100%', height: 175 }}>
              {months.map((m, idx) => {
                const barWidth = 38;
                const gap = 16;
                const x = 22 + idx * (barWidth + gap);
                const maxH = 120;
                const h = Math.max(4, (m[metric] / maxVal) * maxH);
                const y = 144 - h;
                const fill = SEASON_COLORS[m.season] || '#3b82f6';
                return (
                  <g key={m.period}>
                    <title>
                      {`${m.month_label} (${m.season})\nCrossings: ${m.crossings.toLocaleString()}\nMean Detour: ${m.mean_detour_nm} NM\nTime Saved: ${m.time_saved_hours_total.toLocaleString()} hrs\nFuel Saved: ${m.fuel_saved_tonnes.toLocaleString()} t\nValue: €${(m.cost_saved_eur / 1e6).toFixed(2)}M`}
                    </title>
                    <rect x={x} y={y} width={barWidth} height={h} rx={5} fill={fill} opacity={0.88} />
                    <text
                      x={x + barWidth / 2}
                      y={y - 5}
                      textAnchor="middle"
                      fill="#1e293b"
                      fontSize="9.5"
                      fontWeight="600"
                    >
                      {formatValue(m[metric])}
                    </text>
                    <text x={x + barWidth / 2} y={162} textAnchor="middle" fill="#475569" fontSize="10">
                      {m.month_label.split(' ')[0]}
                    </text>
                    <text x={x + barWidth / 2} y={175} textAnchor="middle" fill="#64748b" fontSize="9">
                      {m.period.slice(2, 4)}
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>

          <div className="map-legend" style={{ justifyContent: 'space-between' }}>
            <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap' }}>
              {Object.entries(SEASON_COLORS).map(([season, col]) => (
                <span key={season}>
                  <span className="legend-dot" style={{ background: col }} />
                  {season}
                </span>
              ))}
            </div>
            {peakMonth && troughMonth && (
              <div>
                Peak: <b>{peakMonth.month_label}</b> ({formatValue(peakMonth[metric])}) · Trough:{' '}
                <b>{troughMonth.month_label}</b> ({formatValue(troughMonth[metric])})
              </div>
            )}
          </div>
        </>
      ) : (
        <div className="panel-subtitle">Loading monthly series...</div>
      )}
    </div>
  );
};
