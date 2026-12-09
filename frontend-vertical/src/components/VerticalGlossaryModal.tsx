import React, { useMemo, useState } from 'react';
import { BookMarked, Search, X } from 'lucide-react';

interface VerticalGlossaryModalProps {
  isOpen: boolean;
  onClose: () => void;
}

interface TermEntry {
  term: string;
  category: 'Vertical Ops' | 'Airspace & Constraints' | 'Metrics & Scores';
  definition: string;
}

const TERMS: TermEntry[] = [
  {
    term: 'TOC / TOD (Top of Climb / Top of Descent)',
    category: 'Vertical Ops',
    definition:
      'TOC is the point where an aircraft reaches its initial cruising Flight Level; TOD is the point where it initiates descent from cruise toward the destination.',
  },
  {
    term: 'CCO (Continuous Climb Operations)',
    category: 'Vertical Ops',
    definition:
      'An aircraft operating technique enabling uninterrupted climb from takeoff/SID to cruising altitude without intermediate level-offs, minimizing fuel burn and noise.',
  },
  {
    term: 'CDO (Continuous Descent Operations)',
    category: 'Vertical Ops',
    definition:
      'An arrival technique where the aircraft descends continuously from TOD at near-idle thrust without level-off segments or airborne holding stacks.',
  },
  {
    term: 'VSD (Vertical Situation Display)',
    category: 'Vertical Ops',
    definition:
      'An altitude-versus-distance profile chart comparing Planned (filed), Actual (radar-flown), and Ideal (CCO/CDO) trajectories along ground distance (NM).',
  },
  {
    term: 'Level-Off (<FL245)',
    category: 'Vertical Ops',
    definition:
      'A horizontal flight segment (dFL/dt ≈ 0) during climb or descent below FL245, typically caused by sector handoff letters of agreement (LoAs) or crossing traffic.',
  },
  {
    term: 'Cruise Level Capping (Cap FL / KPI19)',
    category: 'Metrics & Scores',
    definition:
      'The vertical deficit (FL_opt − FL_flown) where ATC restricts an aircraft below its aerodynamic optimum cruising level, increasing specific fuel consumption.',
  },
  {
    term: 'FL100 SID/STAR Floor',
    category: 'Airspace & Constraints',
    definition:
      '10,000 ft standard pressure altitude. All fixes flown below FL100 are preserved verbatim in the Ideal Digital Twin trajectory to respect runway sequencing and noise abatement.',
  },
  {
    term: 'Procedural vs. Weather Hours',
    category: 'Airspace & Constraints',
    definition:
      'Airport hours with >5 delayed movements are classified as Weather-Impacted. Filtering to Procedural Only isolates inefficiencies addressable by airspace/ATC design.',
  },
  {
    term: 'ECAC-to-ECAC Scope',
    category: 'Airspace & Constraints',
    definition:
      'Restricts analysis to flights departing and arriving within the 44 European Civil Aviation Conference Member States and FIRs/UIRs, excluding oceanic/intercontinental sectors.',
  },
  {
    term: 'FIR Interruption Index (0–100)',
    category: 'Metrics & Scores',
    definition:
      'Composite FIR ranking combining sampled <FL245 climb/descent level-off frequency (55%) and full-month cruise level-capping rate ≥20 FL (45%).',
  },
  {
    term: 'Airborne Holding Stack',
    category: 'Vertical Ops',
    definition:
      'Low-altitude racetrack orbiting near congested arrival hubs; completely eliminated in unconstrained/metered Ideal Digital Twin trajectories.',
  },
  {
    term: 'Flight Categories (VFR / MVFR / IFR / LIFR)',
    category: 'Airspace & Constraints',
    definition:
      'FAA/ICAO METAR thresholds: VFR (>3,000 ft ceiling & >5 SM vis); MVFR (Marginal VFR: 1,000–3,000 ft &/or 3–5 SM, normal IFR ops); IFR (500–<1,000 ft &/or 1–<3 SM, triggers spacing/LVP); LIFR (<500 ft &/or <1 SM, severe CAT II/III capacity drop).',
  },
  {
    term: 'Wx Confirmed vs. Delay (VFR)',
    category: 'Airspace & Constraints',
    definition:
      'Two-stage attribution: high-delay airport hours (>5 delays/hr) are only marked Wx Confirmed when METARs show IFR/LIFR, wind ≥22 kt, gusts ≥28 kt, or TS/FG/FZ/SN. Benign VFR/MVFR hours are tagged Delay (VFR) and treated as ATC/capacity-addressable.',
  },
];

export const VerticalGlossaryModal: React.FC<VerticalGlossaryModalProps> = ({ isOpen, onClose }) => {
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
        <div className="panel-header">
          <div>
            <div className="panel-title">
              <BookMarked size={17} color="#0284c7" />
              Glossary &amp; Vertical Profile Terms
            </div>
            <div className="panel-subtitle">
              Definitions of CCO/CDO, TOC/TOD, level-capping, and FIR scorecard terms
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
            placeholder="Search terms (e.g., CCO, CDO, FL100, Cap, VSD)..."
            className="control-input"
            style={{ width: '100%' }}
          />
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(360px, 1fr))', gap: 10, maxHeight: '62vh', overflow: 'auto' }}>
          {filtered.map((item) => (
            <div key={item.term} className="cf-box" style={{ background: '#ffffff' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
                <div style={{ fontWeight: 700, fontSize: 13.5, color: '#0f172a' }}>{item.term}</div>
                <span className="badge badge-good">{item.category}</span>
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
