import React from 'react';
import { BookOpen, Calculator, CheckCircle2, X } from 'lucide-react';

interface VerticalAboutModalProps {
  isOpen: boolean;
  onClose: () => void;
}

export const VerticalAboutModal: React.FC<VerticalAboutModalProps> = ({ isOpen, onClose }) => {
  if (!isOpen) return null;

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-shell" onClick={(e) => e.stopPropagation()}>
        <div className="panel-header">
          <div>
            <div className="panel-title">
              <BookOpen size={17} color="#1d4ed8" />
              About · Vertical Profile (CCO/CDO) Maths &amp; Worked Examples
            </div>
            <div className="panel-subtitle">
              Covers climb (CCO), descent (CDO), holding, and cruise level-capping only — horizontal direct routing and 4D speed compression are strictly excluded
            </div>
          </div>
          <button className="pill-btn" onClick={onClose} aria-label="Close about modal">
            <X size={18} />
          </button>
        </div>

        <div className="cf-strip">
          <div className="cf-box">
            <div className="cf-label">1. Vertical-Only Scope (No Direct Routing)</div>
            <div className="cf-val">Climb, Descent &amp; Cap</div>
            <div className="cf-meta">
              Strictly models vertical economies in climb (CCO), descent (CDO), holding stacks, and cruise FL capping. Horizontal direct routing is excluded (see FRA Dashboard).
            </div>
          </div>
          <div className="cf-box">
            <div className="cf-label">2. Two-Stage Weather Attribution</div>
            <div className="cf-val">Delay + METAR Proof</div>
            <div className="cf-meta">
              High-delay hours (&gt;5 delays/hr) are only confirmed as Weather when METARs show <b>IFR/LIFR</b> (&lt;1,000 ft ceiling or &lt;3 SM vis), winds ≥22 kt, or TS/FG/FZ/SN. Benign <b>VFR/MVFR</b> (1,000–3,000 ft / 3–5 SM) hours are reclassified as ATC/capacity delays.
            </div>
          </div>
          <div className="cf-box highlight">
            <div className="cf-label">3. 100% Full-Dataset FIR Attribution</div>
            <div className="cf-val">Climb / Cap / Descent</div>
            <div className="cf-meta">
              100% of ECAC-to-ECAC &lt;FL245 level-offs and cruise level-caps (no sampling) are spatially joined to ECAC FIR polygons.
            </div>
          </div>
        </div>

        <div className="panel-card" style={{ background: 'var(--bg-input)' }}>
          <div className="panel-title">
            <Calculator size={15} color="#1d4ed8" />
            Core Mathematical Model
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(275px, 1fr))', gap: 10, fontSize: 12 }}>
            <div className="cf-box" style={{ background: '#ffffff' }}>
              <div className="cf-label">Pure Vertical Fuel, CO₂ &amp; Value</div>
              <div style={{ marginTop: 4, fontFamily: 'monospace', color: '#0f172a' }}>
                Fuel_Saved = CCO/CDO_Waste + Cap_Waste + Hold_Waste
                <br />
                Cap_Waste = Actual × 0.65 × min(0.15, 0.00045·Cap_FL)
                <br />
                CO2_Saved = Fuel_Saved × 3.16
                <br />
                Value_EUR = Fuel_Saved × €0.6421/kg
              </div>
              <div className="cf-meta" style={{ marginTop: 4 }}>
                Excludes horizontal direct routing &amp; 4D air-time compression. Uses exact cdo_analyzer level-off fuel on VSD (3.5% network baseline) + 36 kg/min holding.
              </div>
            </div>

            <div className="cf-box" style={{ background: '#ffffff' }}>
              <div className="cf-label">Cruise Cap &amp; CCO / CDO Scores</div>
              <div style={{ marginTop: 4, fontFamily: 'monospace', color: '#0f172a' }}>
                Cap_FL = max(0, FL_opt − FL_flown)
                <br />
                Excess_Ratio = (Actual − Ideal) / Actual
                <br />
                CCO = 100 − 0.45·Cap_FL − 120·Ratio
                <br />
                CDO = 100 − 4.5·Hold_min − 140·Ratio
              </div>
              <div className="cf-meta" style={{ marginTop: 4 }}>
                Scores clipped to [50, 99.5]% (CCO) and [45, 99.5]% (CDO).
              </div>
            </div>

            <div className="cf-box" style={{ background: '#ffffff' }}>
              <div className="cf-label">FIR Interruption Index (0–100)</div>
              <div style={{ marginTop: 4, fontFamily: 'monospace', color: '#0f172a' }}>
                Index = 0.55 × (LO_FIR / LO_max) × 100
                <br />
                &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;+ 0.45 × Cruise_Cap_Rate_%
              </div>
              <div className="cf-meta" style={{ marginTop: 4 }}>
                Combines sampled &lt;FL245 level-offs (55%) with full-month cruise capping rate ≥20 FL (45%).
              </div>
            </div>
          </div>
        </div>

        <div className="panel-card" style={{ background: 'var(--bg-input)' }}>
          <div className="panel-title">
            <CheckCircle2 size={15} color="#059669" />
            Worked Examples (Verifiable Arithmetic)
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: 10, fontSize: 12 }}>
            <div className="cf-box" style={{ background: '#ffffff' }}>
              <div className="cf-label">Example A · City-Pair Aggregation (1,200 Flights/mo)</div>
              <div className="cf-meta" style={{ marginTop: 5, lineHeight: 1.55, color: '#334155' }}>
                Suppose an ECAC trunk route flies <b>1,200 flights/mo</b> with mean <b>Actual Fuel = 2,600 kg</b>,{' '}
                <b>Ideal Fuel = 2,350 kg</b> (Excess Ratio = 250 / 2600 = <b>9.62%</b>), mean <b>Cap FL = 20 FL</b>, and{' '}
                mean <b>Holding = 1.5 min</b>:
                <br />• <b>Excess Fuel Saved:</b> 1,200 × 250 kg = <b>300 tonnes/mo</b>
                <br />• <b>CO₂ Mitigated:</b> 300 × 3.16 = <b>948 tonnes CO₂/mo</b>
                <br />• <b>CCO Score:</b> 100 − (0.45 × 20) − (120 × 0.0962) = <b>79.5%</b>
                <br />• <b>CDO Score:</b> 100 − (4.5 × 1.5) − (140 × 0.0962) = <b>79.8%</b>
              </div>
            </div>

            <div className="cf-box" style={{ background: '#ffffff' }}>
              <div className="cf-label">Example B · Single-Flight VSD (Pure Vertical Only)</div>
              <div className="cf-meta" style={{ marginTop: 5, lineHeight: 1.55, color: '#334155' }}>
                Consider a flight with <b>Actual Fuel = 4,520 kg</b>, capped at <b>FL350</b> vs. <b>FL370</b> (<b>-20 FL cap</b>),{' '}
                <b>0.0 min</b> holding, and <b>158.2 kg</b> climb/descent step waste (excluding horizontal routing):
                <br />• <b>Cruise Cap Penalty:</b> 4,520 × 0.65 × (0.00045 × 20) = <b>26.4 kg</b>
                <br />• <b>Total Vertical Fuel Saved:</b> 158.2 + 26.4 = <b>184.6 kg (4.1%)</b>
                <br />• <b>CO₂ &amp; Value:</b> 184.6 × 3.16 = <b>583.3 kg CO₂</b> · <b>€118.53</b> saved.
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
