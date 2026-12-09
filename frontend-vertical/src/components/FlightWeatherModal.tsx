import React, { useEffect, useState } from 'react';
import { CloudRain, Wind, X } from 'lucide-react';
import { fetchFlightWeather } from '../services/api';
import type { FlightWeatherResponse, MetarObservation, VerticalFlightRecord } from '../types';

interface FlightWeatherModalProps {
  flight: VerticalFlightRecord | null;
  onClose: () => void;
}

function catBadgeClass(cat: string | null): string {
  if (cat === 'IFR' || cat === 'LIFR') return 'badge-bad';
  if (cat === 'MVFR') return 'badge-warn';
  return 'badge-good';
}

const MetarCard: React.FC<{ title: string; icao: string; metar: MetarObservation | null }> = ({ title, icao, metar }) => (
  <div className="cf-box" style={{ background: '#ffffff' }}>
    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6, gap: 6, flexWrap: 'wrap' }}>
      <div className="cf-label">
        {title}: {icao}
      </div>
      <div style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
        {metar?.is_fallback_earlier && metar.stale_hours != null && (
          <span className="badge badge-warn" title="No METAR at exact flight timestamp; showing latest earlier observation from that day">
            Latest earlier ({metar.stale_hours}h old)
          </span>
        )}
        {metar?.flight_category && (
          <span className={`badge ${catBadgeClass(metar.flight_category)}`}>{metar.flight_category}</span>
        )}
      </div>
    </div>

    {metar ? (
      <div style={{ display: 'flex', flexDirection: 'column', gap: 5, fontSize: 12 }}>
        <div style={{ color: 'var(--text-muted)', fontSize: 11 }}>Observed: {metar.valid_time}</div>
        <div>
          <b>Wind:</b>{' '}
          {metar.wind_dir_deg != null ? `${metar.wind_dir_deg}°` : 'VRB'} at{' '}
          {metar.wind_speed_kts != null ? `${metar.wind_speed_kts} kts` : '—'}
          {metar.wind_gust_kts ? ` (gusts ${metar.wind_gust_kts} kts)` : ''}
        </div>
        <div>
          <b>Visibility:</b> {metar.visibility_sm != null ? `${metar.visibility_sm} SM` : '—'} ·{' '}
          <b>Ceiling:</b> {metar.ceiling_ft != null ? `${metar.ceiling_ft.toLocaleString()} ft` : 'Unlimited'}
        </div>
        <div>
          <b>Temp / Dewpoint:</b> {metar.temp_c ?? '—'}°C / {metar.dewpoint_c ?? '—'}°C
          {metar.weather_phenomena ? ` · Wx: ${metar.weather_phenomena}` : ''}
        </div>
        <div
          style={{
            marginTop: 4,
            padding: '6px 8px',
            background: 'var(--bg-input)',
            border: '1px solid var(--bg-border)',
            borderRadius: 6,
            fontFamily: 'monospace',
            fontSize: 11,
            color: '#0f172a',
            wordBreak: 'break-all',
          }}
        >
          {metar.raw_metar}
        </div>
      </div>
    ) : (
      <div className="panel-subtitle">No historical ASOS/METAR observation available for {icao} at this timestamp.</div>
    )}
  </div>
);

export const FlightWeatherModal: React.FC<FlightWeatherModalProps> = ({ flight, onClose }) => {
  const [data, setData] = useState<FlightWeatherResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!flight) return;
    let cancelled = false;
    setLoading(true);
    setError(null);
    fetchFlightWeather(flight.ectrl_id, flight.period)
      .then((res) => {
        if (!cancelled) setData(res);
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof Error ? err.message : 'Failed to load METAR weather');
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [flight]);

  if (!flight) return null;

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-shell" style={{ width: 'min(880px, 95vw)' }} onClick={(e) => e.stopPropagation()}>
        <div className="panel-header">
          <div>
            <div className="panel-title">
              <CloudRain size={17} color="#d97706" />
              ADEP / ADES Historical Weather — {flight.callsign} ({flight.adep} → {flight.ades})
            </div>
            <div className="panel-subtitle">
              Empirical ASOS/METAR observations closest to off-block and arrival times (Flight #{flight.ectrl_id})
            </div>
          </div>
          <button className="pill-btn" onClick={onClose} aria-label="Close weather modal">
            <X size={18} />
          </button>
        </div>

        {error && <div className="error-banner">{error}</div>}

        {loading ? (
          <div className="panel-subtitle" style={{ padding: 20 }}>
            Fetching historical METARs for {flight.adep} and {flight.ades}...
          </div>
        ) : data ? (
          <>
            <div className="cf-box" style={{ background: data.adverse_weather_detected || data.knock_on_weather_detected ? '#fef2f2' : '#f0fdf4' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
                <div style={{ fontWeight: 700, fontSize: 13 }}>
                  {data.adverse_weather_detected
                    ? 'Adverse Terminal Weather Detected at Time of Flight (IFR/LIFR or High Crosswinds)'
                    : data.knock_on_weather_detected
                    ? 'Earlier Adverse Weather Detected (Up to 6h Prior — Likely Knock-On Impact)'
                    : 'No Adverse METAR Flags in 6h Window (High Delay Clustering Hour)'}
                </div>
                <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                  Dep Delay: {data.dep_delay_min ?? 0} min · Arr Delay: {data.arr_delay_min ?? 0} min
                </div>
              </div>
              {data.weather_attribution_reasons.length > 0 && (
                <div style={{ marginTop: 4, fontSize: 12, color: '#b91c1c' }}>
                  {data.weather_attribution_reasons.join(' · ')}
                </div>
              )}
              {data.knock_on_reasons && data.knock_on_reasons.length > 0 && (
                <div style={{ marginTop: 4, fontSize: 12, color: '#b45309' }}>
                  <b>6h Lookback:</b> {data.knock_on_reasons.join(' · ')}
                </div>
              )}
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: 12 }}>
              <MetarCard title="Departure (ADEP)" icao={data.adep} metar={data.dep_metar} />
              <MetarCard title="Arrival (ADES)" icao={data.ades} metar={data.arr_metar} />
            </div>

            {((data.dep_history_6h && data.dep_history_6h.length > 0) ||
              (data.arr_history_6h && data.arr_history_6h.length > 0)) && (
              <div>
                <div className="control-label" style={{ marginBottom: 6 }}>
                  6-Hour Prior METAR Timeline (Knock-On Weather Check)
                </div>
                <div className="table-scroll" style={{ maxHeight: 170 }}>
                  <table className="v-table">
                    <thead>
                      <tr>
                        <th>Airport</th>
                        <th>Lead Time</th>
                        <th>Cat</th>
                        <th>Wind</th>
                        <th>Vis / Ceiling</th>
                        <th>Raw METAR</th>
                      </tr>
                    </thead>
                    <tbody>
                      {[
                        ...(data.dep_history_6h ?? []).map((h) => ({ ...h, airport: `${data.adep} (Dep)` })),
                        ...(data.arr_history_6h ?? []).map((h) => ({ ...h, airport: `${data.ades} (Arr)` })),
                      ].map((h, i) => (
                        <tr key={`${h.airport}-${h.valid_time}-${i}`}>
                          <td><b>{h.airport}</b></td>
                          <td>-{h.hours_before.toFixed(1)}h</td>
                          <td>
                            {h.flight_category ? (
                              <span className={`badge ${catBadgeClass(h.flight_category)}`}>{h.flight_category}</span>
                            ) : (
                              '—'
                            )}
                          </td>
                          <td>
                            {h.wind_dir_deg != null ? `${h.wind_dir_deg}°/` : ''}
                            {h.wind_speed_kts != null ? `${h.wind_speed_kts}kt` : '—'}
                            {h.wind_gust_kts ? ` G${h.wind_gust_kts}` : ''}
                          </td>
                          <td>
                            {h.visibility_sm ?? '—'} SM / {h.ceiling_ft != null ? `${h.ceiling_ft}ft` : 'Unl'}
                          </td>
                          <td style={{ fontFamily: 'monospace', fontSize: 10.5 }}>{h.raw_metar}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}

            {data.destination_runway_impact.length > 0 && (
              <div>
                <div className="control-label" style={{ marginBottom: 6, display: 'flex', alignItems: 'center', gap: 5 }}>
                  <Wind size={12} /> Destination Runway Wind Components ({data.ades})
                </div>
                <div className="table-scroll" style={{ maxHeight: 150 }}>
                  <table className="v-table">
                    <thead>
                      <tr>
                        <th>Runway</th>
                        <th>Headwind (kts)</th>
                        <th>Crosswind (kts)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {data.destination_runway_impact.slice(0, 6).map((rw) => (
                        <tr key={rw.runway_ident}>
                          <td><b>{rw.runway_ident}</b></td>
                          <td>{rw.headwind_kts.toFixed(1)} kts</td>
                          <td style={{ color: rw.crosswind_kts > 20 ? '#b91c1c' : undefined }}>
                            {rw.crosswind_kts.toFixed(1)} kts
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </>
        ) : null}
      </div>
    </div>
  );
};
