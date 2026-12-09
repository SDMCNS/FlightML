import React, { useMemo, useState } from 'react';
import { ArrowUpDown, Route } from 'lucide-react';
import type { CityPairRecord } from '../types';

interface CityPairRankingsProps {
  cityPairs: CityPairRecord[];
  selectedPair: CityPairRecord | null;
  onSelectPair: (cp: CityPairRecord) => void;
  airportFilter: string;
  onAirportFilterChange: (icao: string) => void;
}

type SortKey = 'fuel_saved_tonnes' | 'flights' | 'avg_cruise_cap_fl' | 'cdo_score_pct' | 'fuel_cost_saved_eur';

export const CityPairRankings: React.FC<CityPairRankingsProps> = ({
  cityPairs,
  selectedPair,
  onSelectPair,
  airportFilter,
  onAirportFilterChange,
}) => {
  const [search, setSearch] = useState('');
  const [sortBy, setSortBy] = useState<SortKey>('fuel_saved_tonnes');
  const [sortDesc, setSortDesc] = useState(true);

  const filtered = useMemo(() => {
    const q = search.trim().toUpperCase();
    const list = q ? cityPairs.filter((c) => c.city_pair.toUpperCase().includes(q)) : cityPairs;
    return [...list].sort((a, b) => (sortDesc ? b[sortBy] - a[sortBy] : a[sortBy] - b[sortBy]));
  }, [cityPairs, search, sortBy, sortDesc]);

  function toggleSort(k: SortKey) {
    if (sortBy === k) setSortDesc(!sortDesc);
    else {
      setSortBy(k);
      setSortDesc(true);
    }
  }

  return (
    <div className="panel-card" style={{ flex: 1, minHeight: 0 }}>
      <div className="panel-header">
        <div>
          <div className="panel-title">
            <Route size={15} color="#1d4ed8" />
            Priority City Pairs (ADEP → ADES)
          </div>
          <div className="panel-subtitle">
            Click any city pair to inspect flights &amp; 3-curve Vertical Situation Display
          </div>
        </div>
        <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
          <input
            type="text"
            value={airportFilter}
            onChange={(e) => onAirportFilterChange(e.target.value.toUpperCase())}
            placeholder="Airport ICAO (e.g. EGLL)"
            maxLength={4}
            title="Server-side filter: load all ECAC city pairs departing or arriving at this ICAO airport"
            className="control-group control-input"
            style={{ width: 155, padding: '5px 9px' }}
          />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Quick filter..."
            className="control-group control-input"
            style={{ width: 120, padding: '5px 9px' }}
          />
        </div>
      </div>

      <div className="table-scroll">
        <table className="v-table">
          <thead>
            <tr>
              <th title="ECAC-to-ECAC departure and arrival ICAO airport pair (ADEP → ADES), plus dominant aircraft type and mean Flown vs. Optimal cruise FL.">
                City Pair
              </th>
              <th
                title="Number of empirical flights evaluated on this city pair in the selected cycle (filtered when 'Procedural Only' is active)."
                onClick={() => toggleSort('flights')}
              >
                Flts <ArrowUpDown size={10} />
              </th>
              <th
                title="Mean Cruise Flight-Level Capping (FL_opt − FL_flown): how many flight levels below aerodynamic optimum aircraft are held down."
                onClick={() => toggleSort('avg_cruise_cap_fl')}
              >
                Cap FL <ArrowUpDown size={10} />
              </th>
              <th
                title="Estimated Continuous Climb Operations (CCO) / Continuous Descent Operations (CDO) efficiency scores (100% = uninterrupted smooth profile)."
                onClick={() => toggleSort('cdo_score_pct')}
              >
                CCO / CDO <ArrowUpDown size={10} />
              </th>
              <th
                title="Total Jet-A fuel (tonnes) that could be saved by replacing empirical step-climbs, capped cruise, and holding stacks with Ideal CCO/CDO."
                onClick={() => toggleSort('fuel_saved_tonnes')}
              >
                Excess Fuel <ArrowUpDown size={10} />
              </th>
              <th
                title="Direct fuel cost savings (€ EUR) unlocked by vertical + cruise optimization."
                onClick={() => toggleSort('fuel_cost_saved_eur')}
              >
                Value (€) <ArrowUpDown size={10} />
              </th>
            </tr>
          </thead>
          <tbody>
            {filtered.map((cp) => {
              const isSel = selectedPair?.city_pair === cp.city_pair;
              return (
                <tr key={cp.city_pair} className={isSel ? 'selected-row' : ''} onClick={() => onSelectPair(cp)}>
                  <td>
                    <b>{cp.city_pair}</b>
                    <div style={{ fontSize: 10.5, color: 'var(--text-muted)' }}>
                      {cp.dominant_ac_type} · Flown FL{cp.avg_flown_fl} / Opt FL{cp.avg_optimal_fl}
                    </div>
                  </td>
                  <td>{cp.flights.toLocaleString()}</td>
                  <td>
                    <span className={`badge ${cp.avg_cruise_cap_fl >= 20 ? 'badge-bad' : cp.avg_cruise_cap_fl >= 10 ? 'badge-warn' : 'badge-good'}`}>
                      -{cp.avg_cruise_cap_fl.toFixed(0)} FL
                    </span>
                  </td>
                  <td>
                    {cp.cco_score_pct.toFixed(0)}% / <b>{cp.cdo_score_pct.toFixed(0)}%</b>
                  </td>
                  <td>{cp.fuel_saved_tonnes.toLocaleString()} t</td>
                  <td style={{ color: '#059669', fontWeight: 600 }}>
                    €{Math.round(cp.fuel_cost_saved_eur).toLocaleString()}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
};
