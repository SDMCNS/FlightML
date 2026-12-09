import React, { useState } from 'react';
import { CloudRain, Plane } from 'lucide-react';
import type { CityPairRecord, VerticalFlightRecord } from '../types';
import { FlightWeatherModal } from './FlightWeatherModal';

interface FlightDrilldownTableProps {
  cityPair: CityPairRecord | null;
  period: string;
  dateFilter: string;
  onDateFilterChange: (dt: string) => void;
  flights: VerticalFlightRecord[];
  selectedFlightId: number | null;
  onSelectFlight: (fl: VerticalFlightRecord) => void;
}

export const FlightDrilldownTable: React.FC<FlightDrilldownTableProps> = ({
  cityPair,
  period,
  dateFilter,
  onDateFilterChange,
  flights,
  selectedFlightId,
  onSelectFlight,
}) => {
  const [weatherFlight, setWeatherFlight] = useState<VerticalFlightRecord | null>(null);
  const ym = period.length === 6 ? `${period.slice(0, 4)}-${period.slice(4, 6)}` : '2025-09';

  return (
    <div className="panel-card" style={{ flex: 0.95, minHeight: 0 }}>
      <div className="panel-header">
        <div>
          <div className="panel-title">
            <Plane size={15} color="#059669" />
            Flights on {cityPair ? cityPair.city_pair : 'Selected City Pair'}
          </div>
          <div className="panel-subtitle">
            Ranked by pure vertical fuel saving potential — click any flight to plot its VSD
          </div>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          <input
            type="date"
            min={`${ym}-01`}
            max={`${ym}-31`}
            value={dateFilter}
            onChange={(e) => onDateFilterChange(e.target.value)}
            title="Filter flights on this city pair to a specific day"
            className="control-group control-input"
            style={{ padding: '4px 8px' }}
          />
          {dateFilter && (
            <button
              type="button"
              className="pill-btn"
              style={{ border: '1px solid var(--bg-border)', padding: '4px 8px', fontSize: 11 }}
              onClick={() => onDateFilterChange('')}
            >
              All Days
            </button>
          )}
        </div>
      </div>

      <div className="table-scroll">
        <table className="v-table">
          <thead>
            <tr>
              <th title="Synthetic identifier (ac_operator + last 4 digits of ectrl_id; raw DDR2 does not include ATC radio callsigns) and Eurocontrol flight ID.">
                Op / ID
              </th>
              <th title="Actual Off-Block Time (AOBT) in UTC from the empirical flight record.">
                AOBT (UTC)
              </th>
              <th title="ICAO aircraft type designator (e.g. A320, B738).">Type</th>
              <th title="Actual flown cruise Flight Level vs. ATC Digital Twin aerodynamic optimal Flight Level (FL_opt). Red delta shows capping.">
                Flown / Opt FL
              </th>
              <th title="Airborne holding stack duration (minutes) observed in the empirical radar track (eliminated in the Ideal profile).">
                Hold
              </th>
              <th title="Actual empirical fuel burn vs. Ideal CCO/CDO fuel burn (kg), preserving mandatory <FL100 SID/STAR sequencing.">
                Actual / Ideal Fuel
              </th>
              <th title="Net Jet-A fuel (kg) and direct fuel cost (€) saved on this single flight.">
                Saved
              </th>
              <th title="Two-stage attribution: Wx Confirmed (delay + adverse METAR), Delay (VFR) (benign METAR), or Procedural.">
                Conditions
              </th>
            </tr>
          </thead>
          <tbody>
            {flights.map((fl) => (
              <tr
                key={fl.ectrl_id}
                className={fl.ectrl_id === selectedFlightId ? 'selected-row' : ''}
                onClick={() => onSelectFlight(fl)}
              >
                <td>
                  <b>{fl.callsign}</b>
                  <div style={{ fontSize: 10.5, color: 'var(--text-muted)' }}>#{fl.ectrl_id}</div>
                </td>
                <td style={{ fontSize: 11, whiteSpace: 'nowrap' }}>
                  {fl.actual_off_block_time ? fl.actual_off_block_time.slice(0, 16) : '—'}
                </td>
                <td>{fl.ac_type}</td>
                <td>
                  FL{fl.flown_cruise_fl} / FL{fl.optimal_cruise_fl}
                  {fl.cruise_cap_fl > 0 && (
                    <span style={{ color: '#b91c1c', marginLeft: 4 }}>(-{fl.cruise_cap_fl})</span>
                  )}
                </td>
                <td>{fl.holding_min.toFixed(1)}m</td>
                <td>
                  {fl.actual_fuel_kg.toLocaleString()} / {fl.ideal_fuel_kg.toLocaleString()} kg
                </td>
                <td style={{ color: '#059669', fontWeight: 600 }}>
                  {fl.fuel_saved_kg.toLocaleString()} kg (€{fl.fuel_cost_saved_eur.toFixed(0)})
                </td>
                <td>
                  {fl.weather_status === 'confirmed_weather' ? (
                    <button
                      type="button"
                      className="badge badge-bad"
                      style={{ cursor: 'pointer', gap: 4 }}
                      title={`${fl.weather_note || 'Confirmed adverse METAR'} — Click to inspect ADEP/ADES weather`}
                      onClick={(e) => {
                        e.stopPropagation();
                        setWeatherFlight(fl);
                      }}
                    >
                      <CloudRain size={11} />
                      Wx Confirmed
                    </button>
                  ) : fl.weather_status === 'unconfirmed_delay' ? (
                    <button
                      type="button"
                      className="badge"
                      style={{ cursor: 'pointer', gap: 4, background: '#e0e7ff', color: '#3730a3', border: '1px solid #a5b4fc' }}
                      title={`${fl.weather_note || 'METAR is VFR/benign'} — Click to verify METARs`}
                      onClick={(e) => {
                        e.stopPropagation();
                        setWeatherFlight(fl);
                      }}
                    >
                      <CloudRain size={11} />
                      Delay (VFR)
                    </button>
                  ) : fl.weather_status === 'pending_metar' || fl.weather_impacted ? (
                    <button
                      type="button"
                      className="badge badge-warn"
                      style={{ cursor: 'pointer', gap: 4 }}
                      title={`${fl.weather_note || 'Suspected weather'} — Click to fetch live METAR`}
                      onClick={(e) => {
                        e.stopPropagation();
                        setWeatherFlight(fl);
                      }}
                    >
                      <CloudRain size={11} />
                      Suspected
                    </button>
                  ) : (
                    <span className="badge badge-good">Procedural</span>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <FlightWeatherModal flight={weatherFlight} onClose={() => setWeatherFlight(null)} />
    </div>
  );
};
