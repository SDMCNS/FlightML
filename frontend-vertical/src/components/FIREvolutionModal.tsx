import React, { useEffect, useState } from 'react';
import { TrendingUp, X } from 'lucide-react';
import { fetchFirEvolution } from '../services/api';
import type { FIREvolutionResponse } from '../types';

interface FIREvolutionModalProps {
  firId: string | null;
  onClose: () => void;
}

type MetricKey = 'interruption_index' | 'cruise_cap_rate_pct' | 'total_level_offs';

export const FIREvolutionModal: React.FC<FIREvolutionModalProps> = ({ firId, onClose }) => {
  const [data, setData] = useState<FIREvolutionResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [metric, setMetric] = useState<MetricKey>('interruption_index');

  useEffect(() => {
    if (!firId) return;
    let cancelled = false;
    setLoading(true);
    setError(null);
    fetchFirEvolution(firId)
      .then((res) => {
        if (!cancelled) setData(res);
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof Error ? err.message : 'Failed to load FIR evolution');
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [firId]);

  if (!firId) return null;

  const series = data?.series ?? [];
  const values = series.map((s) =>
    metric === 'total_level_offs'
      ? s.climb_level_offs_sample + s.descent_level_offs_sample
      : s[metric]
  );
  const maxVal = Math.max(1, ...values);

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-shell" style={{ width: 'min(960px, 95vw)' }} onClick={(e) => e.stopPropagation()}>
        <div className="panel-header">
          <div>
            <div className="panel-title">
              <TrendingUp size={17} color="#1d4ed8" />
              {firId} — Multi-Month Vertical Scorecard Evolution
            </div>
            <div className="panel-subtitle">
              Track how CCO/CDO interruptions, cruise level-capping, and FL-band level-offs evolve across {series.length} months
            </div>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <div className="pill-toggle">
              <button
                className={`pill-btn ${metric === 'interruption_index' ? 'active' : ''}`}
                onClick={() => setMetric('interruption_index')}
              >
                Interruption Index
              </button>
              <button
                className={`pill-btn ${metric === 'cruise_cap_rate_pct' ? 'active' : ''}`}
                onClick={() => setMetric('cruise_cap_rate_pct')}
              >
                % Flights Capped
              </button>
              <button
                className={`pill-btn ${metric === 'total_level_offs' ? 'active' : ''}`}
                onClick={() => setMetric('total_level_offs')}
              >
                Level-Offs (&lt;FL245)
              </button>
            </div>
            <button className="pill-btn" onClick={onClose} aria-label="Close modal">
              <X size={18} />
            </button>
          </div>
        </div>

        {error && <div className="error-banner">{error}</div>}

        {loading ? (
          <div className="panel-subtitle" style={{ padding: 20 }}>
            Loading multi-month scorecard for {firId}...
          </div>
        ) : series.length > 0 ? (
          <>
            <div style={{ width: '100%', overflowX: 'auto' }}>
              <svg viewBox="0 0 700 190" style={{ width: '100%', height: 185 }}>
                {series.map((s, idx) => {
                  const val = values[idx];
                  const barW = Math.min(42, Math.floor(620 / Math.max(1, series.length)) - 8);
                  const step = 640 / Math.max(1, series.length);
                  const x = 30 + idx * step + (step - barW) / 2;
                  const maxH = 125;
                  const h = Math.max(4, (val / maxVal) * maxH);
                  const y = 152 - h;
                  const fill =
                    metric === 'interruption_index'
                      ? val >= 55
                        ? '#dc2626'
                        : val >= 30
                        ? '#d97706'
                        : '#059669'
                      : '#1d4ed8';
                  return (
                    <g key={s.period}>
                      <title>{`${s.period}: ${val.toFixed(1)}`}</title>
                      <rect x={x} y={y} width={barW} height={h} rx={4} fill={fill} opacity={0.85} />
                      <text x={x + barW / 2} y={y - 5} textAnchor="middle" fontSize="10" fontWeight="600" fill="#0f172a">
                        {metric === 'total_level_offs' ? Math.round(val) : val.toFixed(1)}
                      </text>
                      <text x={x + barW / 2} y={172} textAnchor="middle" fontSize="10" fill="#475569">
                        {s.period}
                      </text>
                    </g>
                  );
                })}
              </svg>
            </div>

            <div className="table-scroll" style={{ maxHeight: 240 }}>
              <table className="v-table">
                <thead>
                  <tr>
                    <th title="Monthly Eurocontrol archive cycle (YYYYMM).">Period</th>
                    <th title="Total ECAC-to-ECAC flights traversing this FIR.">Flights</th>
                    <th title="Composite CCO/CDO Interruption Index (0–100, lower is smoother).">Index</th>
                    <th title="Percentage of flights capped >=20 FL below aerodynamic optimum (lower is better).">% Capped</th>
                    <th title="Mean cruise level deficit (FL_opt − FL_flown).">Mean Cap FL</th>
                    <th title="Sampled climb level-offs (<FL245).">Climb LO</th>
                    <th title="Sampled descent level-offs (<FL245).">Descent LO</th>
                    <th title="Level-offs by altitude band: FL50-120 / FL120-180 / FL180-245.">FL Bands</th>
                  </tr>
                </thead>
                <tbody>
                  {series.map((s) => (
                    <tr key={s.period}>
                      <td><b>{s.period}</b></td>
                      <td>{s.flights_in_fir.toLocaleString()}</td>
                      <td>
                        <span className={`badge ${s.interruption_index >= 55 ? 'badge-bad' : s.interruption_index >= 30 ? 'badge-warn' : 'badge-good'}`}>
                          {s.interruption_index.toFixed(1)}
                        </span>
                      </td>
                      <td>{s.cruise_cap_rate_pct.toFixed(1)}%</td>
                      <td>-{s.avg_cruise_cap_fl.toFixed(1)} FL</td>
                      <td>{s.climb_level_offs_sample}</td>
                      <td>{s.descent_level_offs_sample}</td>
                      <td style={{ color: 'var(--text-muted)' }}>
                        {s.band_fl50_120} / {s.band_fl120_180} / {s.band_fl180_245}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        ) : null}
      </div>
    </div>
  );
};
