import React, { useEffect, useState } from 'react';
import { Plane, Search, X } from 'lucide-react';
import { fetchFlightDetail, fetchFlightsForDay } from '../services/api';
import type {
  BoundaryPairRecord,
  FlightCrossingRecord,
  FlightFRADetailResponse,
} from '../types';

interface FlightDrilldownModalProps {
  isOpen: boolean;
  onClose: () => void;
  selectedCountry: string;
  selectedFir: string;
  boundaries: BoundaryPairRecord[];
  initialPairId: string | null;
  realizationRate: number;
  cruiseTasKts: number;
}

export const FlightDrilldownModal: React.FC<FlightDrilldownModalProps> = ({
  isOpen,
  onClose,
  selectedCountry,
  selectedFir,
  boundaries,
  initialPairId,
  realizationRate,
  cruiseTasKts,
}) => {
  const [date, setDate] = useState('2025-10-01');
  const [pairId, setPairId] = useState<string>(initialPairId || 'ALL');
  const [adep, setAdep] = useState('');
  const [ades, setAdes] = useState('');
  const [fl305Only, setFl305Only] = useState(true);

  const [flights, setFlights] = useState<FlightCrossingRecord[]>([]);
  const [loadingList, setLoadingList] = useState(false);
  const [listError, setListError] = useState<string | null>(null);

  const [selectedFlight, setSelectedFlight] = useState<FlightCrossingRecord | null>(null);
  const [detail, setDetail] = useState<FlightFRADetailResponse | null>(null);
  const [loadingDetail, setLoadingDetail] = useState(false);

  useEffect(() => {
    if (isOpen) {
      setPairId(initialPairId || 'ALL');
    }
  }, [isOpen, initialPairId]);

  async function runSearch() {
    setLoadingList(true);
    setListError(null);
    setSelectedFlight(null);
    setDetail(null);
    try {
      const res = await fetchFlightsForDay({
        date,
        country: selectedCountry,
        fir: selectedFir,
        pairId,
        adep,
        ades,
        minFl: fl305Only ? 305 : 0,
        realizationRate,
        cruiseTasKts,
        limit: 80,
      });
      setFlights(res.flights);
      if (res.flights.length > 0) {
        selectFlightRow(res.flights[0]);
      }
    } catch (err) {
      setListError(err instanceof Error ? err.message : 'Failed to query flights');
      setFlights([]);
    } finally {
      setLoadingList(false);
    }
  }

  useEffect(() => {
    if (isOpen) {
      runSearch();
    }
  }, [isOpen, pairId]);

  async function selectFlightRow(row: FlightCrossingRecord) {
    setSelectedFlight(row);
    setLoadingDetail(true);
    try {
      const d = await fetchFlightDetail({
        period: row.period,
        ectrlId: row.ectrl_id,
        realizationRate,
        cruiseTasKts,
      });
      setDetail(d);
    } catch {
      setDetail(null);
    } finally {
      setLoadingDetail(false);
    }
  }

  if (!isOpen) return null;

  const scopeTitle =
    selectedFir !== 'ALL'
      ? `FIR ${selectedFir}`
      : selectedCountry !== 'ALL'
      ? selectedCountry
      : 'All ECAC Airspace';

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-shell" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div>
            <div className="panel-title">
              <Plane size={17} color="#06b6d4" />
              Flight &amp; Day Boundary Drilldown · {scopeTitle}
            </div>
            <div className="panel-subtitle">
              Inspect empirical flights crossing applicable FIR boundaries (CP1 FRA applies above FL305)
            </div>
          </div>
          <button className="pill-btn" onClick={onClose} aria-label="Close modal">
            <X size={18} />
          </button>
        </div>

        <div className="modal-filters">
          <div className="control-group">
            <span className="control-label">Day</span>
            <input
              type="date"
              min="2024-11-01"
              max="2025-10-31"
              value={date}
              onChange={(e) => setDate(e.target.value)}
              className="control-input"
            />
          </div>

          <div className="control-group" style={{ flex: 1, minWidth: 220 }}>
            <span className="control-label">Boundary</span>
            <select
              className="control-select"
              style={{ width: '100%' }}
              value={pairId}
              onChange={(e) => setPairId(e.target.value)}
            >
              <option value="ALL">All Applicable Boundaries ({boundaries.length})</option>
              {boundaries.map((b) => (
                <option key={b.pair_id} value={b.pair_id}>
                  {b.boundary_pair} ({b.country_a} ↔ {b.country_b})
                </option>
              ))}
            </select>
          </div>

          <div className="control-group">
            <span className="control-label">ADEP</span>
            <input
              type="text"
              placeholder="e.g. EGLL"
              maxLength={4}
              value={adep}
              onChange={(e) => setAdep(e.target.value.toUpperCase())}
              className="control-input"
              style={{ width: 68 }}
            />
          </div>

          <div className="control-group">
            <span className="control-label">ADES</span>
            <input
              type="text"
              placeholder="e.g. LFPG"
              maxLength={4}
              value={ades}
              onChange={(e) => setAdes(e.target.value.toUpperCase())}
              className="control-input"
              style={{ width: 68 }}
            />
          </div>

          <label className="control-group" style={{ cursor: 'pointer', userSelect: 'none' }}>
            <input
              type="checkbox"
              checked={fl305Only}
              onChange={(e) => setFl305Only(e.target.checked)}
            />
            <span style={{ fontSize: 12, fontWeight: 600 }}>FL305+ Only (FRA)</span>
          </label>

          <button className="pill-btn active" onClick={runSearch} style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
            <Search size={14} />
            Query Flights
          </button>
        </div>

        {listError && <div className="error-banner">{listError}</div>}

        <div className="modal-body-grid">
          <div className="table-scroll" style={{ maxHeight: 440 }}>
            <table className="fra-table">
              <thead>
                <tr>
                  <th>Flight ID</th>
                  <th>ADEP → ADES</th>
                  <th>Type / Op</th>
                  <th>Max FL</th>
                  <th>Actual NM</th>
                  <th>Excess NM</th>
                  <th>FRA Saved</th>
                </tr>
              </thead>
              <tbody>
                {loadingList ? (
                  <tr>
                    <td colSpan={7} style={{ textAlign: 'center', padding: 24, color: 'var(--text-muted)' }}>
                      Querying empirical flights for {date}...
                    </td>
                  </tr>
                ) : flights.length === 0 ? (
                  <tr>
                    <td colSpan={7} style={{ textAlign: 'center', padding: 24, color: 'var(--text-muted)' }}>
                      No matching flights found for {date}. Try another day or clear ADEP/ADES filters.
                    </td>
                  </tr>
                ) : (
                  flights.map((fl) => (
                    <tr
                      key={fl.ectrl_id}
                      className={selectedFlight?.ectrl_id === fl.ectrl_id ? 'selected-row' : ''}
                      onClick={() => selectFlightRow(fl)}
                    >
                      <td>
                        <b>{fl.ectrl_id}</b>
                        <div style={{ fontSize: 10.5, color: 'var(--text-muted)' }}>{fl.sample_crossing}</div>
                      </td>
                      <td>
                        <b>{fl.adep}</b> → <b>{fl.ades}</b>
                      </td>
                      <td>
                        {fl.ac_type} · {fl.ac_operator}
                      </td>
                      <td>
                        <span className={`badge ${fl.fra_applicable ? 'badge-fra' : 'badge-low'}`}>
                          FL{fl.max_actual_fl}
                        </span>
                      </td>
                      <td>{fl.actual_distance_nm.toFixed(1)} NM</td>
                      <td style={{ color: '#b45309' }}>+{fl.excess_nm.toFixed(1)} NM</td>
                      <td style={{ color: '#059669', fontWeight: 600 }}>
                        {fl.fra_time_saved_min.toFixed(1)}m · €{fl.fra_cost_saved_eur.toFixed(0)}
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>

          <div className="panel-card" style={{ background: 'var(--bg-input)', maxHeight: 440, overflow: 'auto' }}>
            {loadingDetail ? (
              <div className="panel-subtitle">Loading raw Planned / Actual / FRA trajectory metrics...</div>
            ) : detail ? (
              <>
                <div className="panel-header">
                  <div>
                    <div className="panel-title">
                      Flight {detail.flight.ectrl_id} ({detail.flight.adep} → {detail.flight.ades})
                    </div>
                    <div className="panel-subtitle">
                      {detail.flight.ac_type} ({detail.flight.ac_operator} · {detail.flight.ac_reg}) ·{' '}
                      {detail.flight.fra_applicable ? 'FL305+ FRA Applicable' : 'Below FL305'} (Max FL
                      {detail.flight.max_actual_fl})
                    </div>
                  </div>
                </div>

                <div className="cf-strip">
                  <div className="cf-box">
                    <div className="cf-label">Planned (Filed)</div>
                    <div className="cf-val">{detail.planned.distance_nm.toFixed(1)} NM</div>
                    <div className="cf-meta">
                      Air: {detail.planned.air_time_min.toFixed(1)} min · Max FL{detail.planned.max_fl}
                    </div>
                    <div className="cf-meta">
                      {detail.planned.waypoint_count} pts · {detail.planned.fir_sequence.length} FIRs
                    </div>
                  </div>
                  <div className="cf-box">
                    <div className="cf-label">Actual (Flown)</div>
                    <div className="cf-val">{detail.actual.distance_nm.toFixed(1)} NM</div>
                    <div className="cf-meta">
                      Air: {detail.actual.air_time_min.toFixed(1)} min · Max FL{detail.actual.max_fl}
                    </div>
                    <div className="cf-meta">
                      Delay: {detail.flight.arr_delay_min} min · {detail.actual.waypoint_count} pts
                    </div>
                  </div>
                  <div className="cf-box highlight">
                    <div className="cf-label">FRA Counterfactual (R={Math.round(detail.fra_counterfactual.realization_rate * 100)}%)</div>
                    <div className="cf-val" style={{ color: '#059669' }}>
                      {detail.fra_counterfactual.fra_ideal_distance_nm.toFixed(1)} NM
                    </div>
                    <div className="cf-meta">
                      Saved: {detail.fra_counterfactual.fra_distance_saved_nm.toFixed(1)} NM /{' '}
                      {detail.fra_counterfactual.fra_time_saved_min.toFixed(2)} min
                    </div>
                    <div className="cf-meta">
                      {detail.fra_counterfactual.fra_fuel_saved_kg.toFixed(0)} kg fuel · €
                      {detail.fra_counterfactual.fra_cost_saved_eur.toFixed(0)}
                    </div>
                  </div>
                </div>

                <div>
                  <div className="control-label" style={{ marginBottom: 6 }}>
                    Actual vs. Filed FIR Traversal Sequence (GCD {detail.fra_counterfactual.gcd_nm.toFixed(1)} NM)
                  </div>
                  <div className="table-scroll" style={{ maxHeight: 165 }}>
                    <table className="fra-table">
                      <thead>
                        <tr>
                          <th>#</th>
                          <th>Actual FIR</th>
                          <th>Actual Dwell</th>
                          <th>Filed FIR</th>
                          <th>Filed Dwell</th>
                        </tr>
                      </thead>
                      <tbody>
                        {detail.actual.fir_sequence.map((seg, i) => {
                          const filed = detail.planned.fir_sequence[i];
                          return (
                            <tr key={`${seg.seq_num}-${seg.fir_id}`}>
                              <td>{seg.seq_num}</td>
                              <td><b>{seg.fir_id}</b></td>
                              <td>{seg.dwell_min.toFixed(1)} min</td>
                              <td>{filed ? filed.fir_id : '—'}</td>
                              <td>{filed ? `${filed.dwell_min.toFixed(1)} min` : '—'}</td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              </>
            ) : (
              <div className="panel-subtitle">Select a flight row on the left to inspect its Planned / Actual / FRA data.</div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
