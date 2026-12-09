import React from 'react';
import { Activity, MapPin } from 'lucide-react';
import type { FlightVSDResponse, VSDPoint } from '../types';

interface VerticalProfileVSDProps {
  vsd: FlightVSDResponse | null;
  loading: boolean;
  onShowOnFirMap?: () => void;
}

export const VerticalProfileVSD: React.FC<VerticalProfileVSDProps> = ({ vsd, loading, onShowOnFirMap }) => {
  const planned = vsd?.curves?.planned ?? [];
  const actual = vsd?.curves?.actual ?? [];
  const ideal = vsd?.curves?.ideal ?? [];
  const events = vsd?.events ?? [];
  const s = vsd?.summary;

  const maxDist = Math.max(
    100,
    ...planned.map((p) => p.distance_nm),
    ...actual.map((p) => p.distance_nm),
    ...ideal.map((p) => p.distance_nm)
  );
  const maxFl = Math.max(
    410,
    ...planned.map((p) => p.flight_level),
    ...actual.map((p) => p.flight_level),
    ...ideal.map((p) => p.flight_level)
  );

  const W = 740;
  const H = 225;
  const padL = 44;
  const padR = 16;
  const padT = 14;
  const padB = 26;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const toX = (d: number) => padL + (d / maxDist) * plotW;
  const toY = (fl: number) => padT + plotH - (fl / maxFl) * plotH;

  function toPath(pts: VSDPoint[]): string {
    if (pts.length === 0) return '';
    return pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${toX(p.distance_nm).toFixed(1)},${toY(p.flight_level).toFixed(1)}`).join(' ');
  }

  return (
    <div className="panel-card" style={{ flex: 1.05, minHeight: 0 }}>
      <div className="panel-header">
        <div>
          <div className="panel-title">
            <Activity size={15} color="#7c3aed" />
            Vertical Situation Display (VSD) — Planned vs. Actual vs. Ideal
          </div>
          <div className="panel-subtitle">
            {s
              ? `${s.callsign} (${s.adep} → ${s.ades} · ${s.ac_type}) · Flown FL${s.flown_cruise_fl} vs Optimal FL${s.optimal_cruise_fl}`
              : 'Select a flight below to view its 3-curve altitude profile'}
          </div>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
          <div style={{ display: 'flex', gap: 10, fontSize: 11.5, color: 'var(--text-muted)' }}>
            <span><b style={{ color: '#2563eb' }}>---</b> Planned</span>
            <span><b style={{ color: '#7c3aed' }}>━━</b> Actual</span>
            <span><b style={{ color: '#059669' }}>━━</b> Ideal CCO/CDO</span>
            <span><b style={{ color: '#dc2626' }}>●</b> Level-Off</span>
          </div>
          {vsd && onShowOnFirMap && (
            <button
              className="pill-btn active"
              style={{ display: 'inline-flex', alignItems: 'center', gap: 5, padding: '4px 10px', fontSize: 11.5 }}
              onClick={onShowOnFirMap}
              title="Switch to the FIR Scorecard map and plot this flight's Actual vs. Ideal route and level-off points"
            >
              <MapPin size={13} />
              Show on FIR Map
            </button>
          )}
        </div>
      </div>

      {s && (
        <div className="cf-strip">
          <div className="cf-box">
            <div className="cf-label">Planned vs Actual Fuel</div>
            <div className="cf-val">{s.actual_fuel_kg.toLocaleString()} kg</div>
            <div className="cf-meta">Filed: {s.planned_fuel_kg.toLocaleString()} kg · Hold: {s.holding_actual_min} min</div>
          </div>
          <div className="cf-box highlight">
            <div className="cf-label">Ideal CCO/CDO Fuel &amp; Saving</div>
            <div className="cf-val" style={{ color: '#059669' }}>
              -{s.fuel_saved_kg.toLocaleString()} kg (€{s.fuel_cost_saved_eur.toFixed(0)})
            </div>
            <div className="cf-meta">
              Ideal: {s.ideal_fuel_kg.toLocaleString()} kg · -{s.co2_saved_kg.toLocaleString()} kg CO₂
            </div>
          </div>
          <div className="cf-box">
            <div className="cf-label">CCO / CDO Compliance</div>
            <div className="cf-val">
              {s.cco_score_pct}% / {s.cdo_score_pct}%
            </div>
            <div className="cf-meta">
              {s.weather_impacted ? 'Weather-impacted terminal hour' : 'Unconstrained / procedural'} · -{s.air_time_saved_min} min
            </div>
          </div>
        </div>
      )}

      <div style={{ flex: 1, minHeight: 0, display: 'flex', alignItems: 'center' }}>
        {loading ? (
          <div className="panel-subtitle" style={{ padding: 20 }}>Loading 3-curve VSD profile...</div>
        ) : actual.length > 0 ? (
          <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: '100%', maxHeight: 225 }}>
            {/* Grid & FL100 SID/STAR floor */}
            {[100, 200, 300, 400].map((fl) => (
              <g key={fl}>
                <line
                  x1={padL}
                  y1={toY(fl)}
                  x2={W - padR}
                  y2={toY(fl)}
                  stroke={fl === 100 ? '#94a3b8' : '#e2e8f0'}
                  strokeDasharray={fl === 100 ? '4 4' : undefined}
                />
                <text x={padL - 6} y={toY(fl) + 3} textAnchor="end" fontSize="9.5" fill="#64748b">
                  FL{fl}
                </text>
              </g>
            ))}
            <text x={padL + 6} y={toY(100) - 4} fontSize="9" fill="#475569">
              FL100 SID/STAR Floor (Preserved)
            </text>

            {/* Curves */}
            {planned.length > 1 && (
              <path d={toPath(planned)} fill="none" stroke="#2563eb" strokeWidth={1.8} strokeDasharray="5 4" opacity={0.8} />
            )}
            {actual.length > 1 && (
              <path d={toPath(actual)} fill="none" stroke="#7c3aed" strokeWidth={2.5} />
            )}
            {ideal.length > 1 && (
              <path d={toPath(ideal)} fill="none" stroke="#059669" strokeWidth={2.4} />
            )}

            {/* Level-off markers */}
            {events.map((ev, idx) => (
              <circle key={idx} cx={toX(ev.distance_nm)} cy={toY(ev.flight_level)} r={3.5} fill="#dc2626" stroke="#fff" strokeWidth={1}>
                <title>{`${ev.label} at FL${ev.flight_level} (${ev.distance_nm} NM)`}</title>
              </circle>
            ))}

            {/* X-axis */}
            <line x1={padL} y1={padT + plotH} x2={W - padR} y2={padT + plotH} stroke="#cbd5e1" />
            {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
              const d = Math.round(maxDist * frac);
              return (
                <text key={frac} x={toX(d)} y={H - 6} textAnchor="middle" fontSize="9.5" fill="#64748b">
                  {d} NM
                </text>
              );
            })}
          </svg>
        ) : (
          <div className="panel-subtitle" style={{ padding: 20 }}>No trajectory data available for this flight.</div>
        )}
      </div>
    </div>
  );
};
