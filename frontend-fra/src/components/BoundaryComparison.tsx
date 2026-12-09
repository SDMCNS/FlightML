import React, { useMemo, useState } from 'react';
import { ArrowUpDown, Layers } from 'lucide-react';
import type { BoundaryPairRecord } from '../types';

interface BoundaryComparisonProps {
  boundaries: BoundaryPairRecord[];
  selectedPairId: string | null;
  onSelectPair: (pairId: string) => void;
  realizationRate: number;
}

type SortField = 'fra_priority_score' | 'total_crossings' | 'mean_detour_nm' | 'time_saved_hours_total' | 'cost_saved_eur';

function badgeForClassification(cls: string) {
  if (cls.includes('PRIME')) return <span className="badge badge-prime">Prime Bottleneck</span>;
  if (cls.includes('MEDIUM')) return <span className="badge badge-medium">Medium Priority</span>;
  if (cls.includes('LIKELY_CROSS_BORDER_FRA')) return <span className="badge badge-fra">Effectively FRA</span>;
  return <span className="badge badge-low">Low Impact</span>;
}

export const BoundaryComparison: React.FC<BoundaryComparisonProps> = ({
  boundaries,
  selectedPairId,
  onSelectPair,
  realizationRate,
}) => {
  const [search, setSearch] = useState('');
  const [sortBy, setSortBy] = useState<SortField>('fra_priority_score');
  const [sortDesc, setSortDesc] = useState(true);

  const selectedBoundary = useMemo(
    () => boundaries.find((b) => b.pair_id === selectedPairId) ?? boundaries[0] ?? null,
    [boundaries, selectedPairId]
  );

  const filtered = useMemo(() => {
    const q = search.trim().toUpperCase();
    const list = q
      ? boundaries.filter(
          (b) =>
            b.boundary_pair.toUpperCase().includes(q) ||
            b.country_a.toUpperCase().includes(q) ||
            b.country_b.toUpperCase().includes(q)
        )
      : boundaries;

    return [...list].sort((a, b) => {
      const diff = a[sortBy] - b[sortBy];
      return sortDesc ? -diff : diff;
    });
  }, [boundaries, search, sortBy, sortDesc]);

  function toggleSort(field: SortField) {
    if (sortBy === field) {
      setSortDesc(!sortDesc);
    } else {
      setSortBy(field);
      setSortDesc(true);
    }
  }

  return (
    <div className="panel-card" style={{ flex: 1, minHeight: 0 }}>
      <div className="panel-header">
        <div>
          <div className="panel-title">
            <Layers size={16} color="#3b82f6" />
            Empirical Baseline vs. Counterfactual FRA Ranking
          </div>
          <div className="panel-subtitle">
            2024–2025 Empirical (202411–202510) vs. Pure FRA (R=100%) &amp; Operational FRA (R=85%)
          </div>
        </div>
        <input
          type="text"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          placeholder="Filter FIR or country..."
          className="control-group control-input"
          style={{ width: 190, padding: '6px 10px' }}
        />
      </div>

      {selectedBoundary && (
        <div className="cf-strip">
          <div className="cf-box">
            <div className="cf-label">2024–2025 Empirical Detour</div>
            <div className="cf-val">{selectedBoundary.mean_detour_nm.toFixed(1)} NM / xing</div>
            <div className="cf-meta">
              {selectedBoundary.boundary_pair} · Directness {selectedBoundary.directness_index_pct.toFixed(1)}%
            </div>
          </div>
          <div className="cf-box highlight">
            <div className="cf-label">Pure Idealised FRA (R = 100%)</div>
            <div className="cf-val">€{(selectedBoundary.pure_fra.cost_saved_eur / 1e6).toFixed(2)}M / yr</div>
            <div className="cf-meta">
              {selectedBoundary.pure_fra.time_saved_hours_total.toLocaleString()} hrs ·{' '}
              {selectedBoundary.pure_fra.co2_mitigated_tonnes.toLocaleString()} t CO₂
            </div>
          </div>
          <div className="cf-box">
            <div className="cf-label">
              Operational FRA ({Math.round(realizationRate * 100)}% Active)
            </div>
            <div className="cf-val">€{(selectedBoundary.cost_saved_eur / 1e6).toFixed(2)}M / yr</div>
            <div className="cf-meta">
              {selectedBoundary.time_saved_hours_total.toLocaleString()} hrs · SUA/Wx Gap: €
              {(selectedBoundary.operational_gap_eur / 1e6).toFixed(2)}M
            </div>
          </div>
        </div>
      )}

      <div className="table-scroll">
        <table className="fra-table">
          <thead>
            <tr>
              <th>Boundary Interface</th>
              <th>Status</th>
              <th onClick={() => toggleSort('fra_priority_score')}>
                BPI <ArrowUpDown size={11} style={{ verticalAlign: 'middle' }} />
              </th>
              <th onClick={() => toggleSort('total_crossings')}>
                Crossings <ArrowUpDown size={11} style={{ verticalAlign: 'middle' }} />
              </th>
              <th onClick={() => toggleSort('mean_detour_nm')}>
                Detour <ArrowUpDown size={11} style={{ verticalAlign: 'middle' }} />
              </th>
              <th onClick={() => toggleSort('time_saved_hours_total')}>
                Time Saved <ArrowUpDown size={11} style={{ verticalAlign: 'middle' }} />
              </th>
              <th onClick={() => toggleSort('cost_saved_eur')}>
                Value (€/yr) <ArrowUpDown size={11} style={{ verticalAlign: 'middle' }} />
              </th>
            </tr>
          </thead>
          <tbody>
            {filtered.map((b) => (
              <tr
                key={b.pair_id}
                className={b.pair_id === selectedPairId ? 'selected-row' : ''}
                onClick={() => onSelectPair(b.pair_id)}
              >
                <td>
                  <div style={{ fontWeight: 600 }}>{b.boundary_pair}</div>
                  <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                    {b.country_a} ↔ {b.country_b}
                  </div>
                </td>
                <td>{badgeForClassification(b.fra_classification)}</td>
                <td>
                  <b>{b.fra_priority_score.toFixed(1)}</b>
                </td>
                <td>{b.total_crossings.toLocaleString()}</td>
                <td>
                  {b.mean_detour_nm.toFixed(1)} NM
                  <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                    {b.time_saved_min_per_flight.toFixed(2)} min/flt
                  </div>
                </td>
                <td>{b.time_saved_hours_total.toLocaleString()} hrs</td>
                <td style={{ fontWeight: 600, color: '#059669' }}>
                  €{(b.cost_saved_eur / 1e6).toFixed(2)}M
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};
