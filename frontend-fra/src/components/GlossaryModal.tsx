import React, { useMemo, useState } from 'react';
import { BookMarked, Search, X } from 'lucide-react';

interface GlossaryModalProps {
  isOpen: boolean;
  onClose: () => void;
}

interface TermEntry {
  term: string;
  category: 'Airspace & Regulation' | 'Metrics & Economics' | 'Trajectory & Ops';
  definition: string;
}

const TERMS: TermEntry[] = [
  {
    term: 'FRA (Free Route Airspace)',
    category: 'Airspace & Regulation',
    definition:
      'A specified volume of airspace within which airspace users may freely plan a route between defined entry and exit waypoints without reference to the fixed ATS airway network.',
  },
  {
    term: 'SESAR CP1 AF3',
    category: 'Airspace & Regulation',
    definition:
      'Commission Implementing Regulation (EU) 2021/116 (Common Project 1), ATM Functionality 3: mandates cross-border Free Route Airspace implementation across European upper airspace.',
  },
  {
    term: 'FL305+ (Flight Level 305)',
    category: 'Airspace & Regulation',
    definition:
      '30,500 ft standard pressure altitude. Under CP1 AF3, European cross-border FRA applies in upper airspace above FL305, excluding terminal SID/STAR arrival and departure sequencing below FL100.',
  },
  {
    term: 'FIR / UIR',
    category: 'Airspace & Regulation',
    definition:
      'Flight Information Region (FIR) / Upper Information Region (UIR): standardized ICAO airspace volumes identified by 4-letter codes (e.g., LFFFUIR Paris, EDUUUIR Rhein, EGTTUIR London).',
  },
  {
    term: 'Maastricht UAC (MUAC)',
    category: 'Airspace & Regulation',
    definition:
      'Eurocontrol Maastricht Upper Area Control Centre, providing unified upper-airspace ATC across four States (Belgium, Luxembourg, Netherlands, and NW Germany) covering EBURUIR, EHAAFIR, and EDVVUIR.',
  },
  {
    term: 'FRA-BPI (Boundary Priority Index)',
    category: 'Metrics & Economics',
    definition:
      'A deterministic 0–100 composite score ranking FIR boundaries by traffic volume, mean lateral detour (NM), waypoint funneling, and deflection angle. High-scoring borders are flagged as Prime Bottlenecks.',
  },
  {
    term: 'Directness Index (%)',
    category: 'Metrics & Economics',
    definition:
      'Ratio of Great-Circle Distance (GCD) to Actual Flown Distance, expressed as a percentage. Values closer to 100% indicate near-direct FRA routing; lower values indicate airway dog-legs.',
  },
  {
    term: 'Mean Detour (NM)',
    category: 'Metrics & Economics',
    definition:
      'Average excess lateral track distance (in nautical miles) flown per boundary crossing compared with an idealised direct Free Route geodesic across that interface.',
  },
  {
    term: 'Operational FRA (R=85%) vs. Pure FRA (R=100%)',
    category: 'Metrics & Economics',
    definition:
      'Pure FRA (R=1.0) represents the theoretical ceiling removing 100% of measured boundary detours. Operational FRA (R=0.85) applies an 85% realization factor, reserving 15% for weather avoidance, military Special Use Airspace (SUA), and tactical ATC separation.',
  },
  {
    term: 'Cruise TAS (kts)',
    category: 'Trajectory & Ops',
    definition:
      'Cruise True Airspeed in knots (default 450 kts). Used to convert avoided lateral detour distance (NM) into aircraft block/air time saved: Time (min) = (Detour NM × R / TAS) × 60.',
  },
  {
    term: 'GCD (Great-Circle Distance)',
    category: 'Trajectory & Ops',
    definition:
      'Shortest spherical/geodesic distance along the Earth’s surface between departure (ADEP) and destination (ADES) airports, measured in nautical miles (NM).',
  },
  {
    term: 'ADEP / ADES',
    category: 'Trajectory & Ops',
    definition:
      'ICAO 4-letter codes for Aerodrome of Departure (ADEP, e.g., EGLL) and Aerodrome of Destination (ADES, e.g., LFPG).',
  },
  {
    term: 'Planned (Filed) vs. Actual (Flown)',
    category: 'Trajectory & Ops',
    definition:
      'Planned reflects the pre-departure filed ICAO flight plan (DDR2 Model 1); Actual reflects the empirical radar-tracked trajectory (DDR2 Model 3) including tactical ATC vectoring.',
  },
  {
    term: 'ReFuelEU SAF & Net vs. Gross CO₂',
    category: 'Metrics & Economics',
    definition:
      'EU Regulation 2023/2405 mandates Sustainable Aviation Fuel (SAF) blending from 2% (2025) to 42% (2045). Gross CO₂ is direct tailpipe combustion (3.16 × fuel); Net CO₂ adjusts for SAF’s 80% lifecycle carbon reduction.',
  },
];

export const GlossaryModal: React.FC<GlossaryModalProps> = ({ isOpen, onClose }) => {
  const [query, setQuery] = useState('');

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return TERMS;
    return TERMS.filter(
      (t) =>
        t.term.toLowerCase().includes(q) ||
        t.category.toLowerCase().includes(q) ||
        t.definition.toLowerCase().includes(q)
    );
  }, [query]);

  if (!isOpen) return null;

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-shell" style={{ width: 'min(920px, 95vw)' }} onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div>
            <div className="panel-title">
              <BookMarked size={17} color="#0284c7" />
              Glossary &amp; Stakeholder Terms
            </div>
            <div className="panel-subtitle">
              Definitions of airspace, SESAR CP1, trajectory, and economic terms used across the dashboard
            </div>
          </div>
          <button className="pill-btn" onClick={onClose} aria-label="Close glossary modal">
            <X size={18} />
          </button>
        </div>

        <div className="control-group" style={{ padding: '7px 12px' }}>
          <Search size={14} color="#475569" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search terms (e.g., FL305, MUAC, TAS, BPI, SAF)..."
            className="control-input"
            style={{ width: '100%' }}
          />
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(360px, 1fr))', gap: 10, maxHeight: '62vh', overflow: 'auto' }}>
          {filtered.map((item) => (
            <div key={item.term} className="cf-box" style={{ background: '#ffffff' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
                <div style={{ fontWeight: 700, fontSize: 13.5, color: '#0f172a' }}>{item.term}</div>
                <span className="badge badge-low">{item.category}</span>
              </div>
              <div className="cf-meta" style={{ marginTop: 6, fontSize: 12.5, lineHeight: 1.5, color: '#334155' }}>
                {item.definition}
              </div>
            </div>
          ))}
          {filtered.length === 0 && (
            <div className="panel-subtitle" style={{ padding: 16 }}>
              No matching terms found for "{query}".
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
