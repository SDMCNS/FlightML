import React from 'react';
import { BookOpen, Calculator, CheckCircle2, X } from 'lucide-react';

interface AboutModalProps {
  isOpen: boolean;
  onClose: () => void;
}

export const AboutModal: React.FC<AboutModalProps> = ({ isOpen, onClose }) => {
  if (!isOpen) return null;

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-shell" style={{ width: 'min(980px, 95vw)' }} onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div>
            <div className="panel-title">
              <BookOpen size={17} color="#06b6d4" />
              About · Methodology, Maths &amp; Worked Examples
            </div>
            <div className="panel-subtitle">
              Deterministic SESAR CP1 AF3 (FL305+) Free Route Airspace assessment backed by 12 months of empirical radar trajectories
            </div>
          </div>
          <button className="pill-btn" onClick={onClose} aria-label="Close about modal">
            <X size={18} />
          </button>
        </div>

        <div className="cf-strip">
          <div className="cf-box">
            <div className="cf-label">1. Empirical Baseline</div>
            <div className="cf-val">202411 – 202510</div>
            <div className="cf-meta">
              12 contiguous months of DDR2 radar &amp; filed flight-plan archives, scaled month-by-month to official
              Eurocontrol network counts (11.12M flights/yr).
            </div>
          </div>
          <div className="cf-box">
            <div className="cf-label">2. FL305+ Applicability</div>
            <div className="cf-val">Upper Airspace Only</div>
            <div className="cf-meta">
              Per CP1 AF3 (EU 2021/116), Free Route Airspace applies above FL305. Flight drilldowns filter to flights
              reaching FL305+, excluding terminal SID/STAR sequencing below FL100.
            </div>
          </div>
          <div className="cf-box highlight">
            <div className="cf-label">3. Multi-FIR &amp; MUAC</div>
            <div className="cf-val">Unified + Per-FIR</div>
            <div className="cf-meta">
              Country focus aggregates all national FIRs/UIRs without double-counting shared borders; Maastricht UAC
              groups EBURUIR, EHAAFIR &amp; EDVVUIR across BE/LU/NL/DE.
            </div>
          </div>
        </div>

        <div className="panel-card" style={{ background: 'var(--bg-input)' }}>
          <div className="panel-title">
            <Calculator size={15} color="#3b82f6" />
            Core Mathematical Model
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: 12, fontSize: 12.5 }}>
            <div className="cf-box" style={{ background: 'var(--bg-secondary)' }}>
              <div className="cf-label">Counterfactual Detour &amp; Realization (R)</div>
              <div style={{ marginTop: 6, fontFamily: 'monospace', color: '#0f172a' }}>
                Detour_Saved = Crossings × Mean_Detour_NM × R
              </div>
              <div className="cf-meta" style={{ marginTop: 6 }}>
                <b>R = 1.00 (Pure FRA):</b> Theoretical ceiling removing 100% of boundary dog-legs.
                <br />
                <b>R = 0.85 (Operational FRA):</b> Realistic target reserving 15% for weather, military SUA, and tactical separation.
              </div>
            </div>

            <div className="cf-box" style={{ background: 'var(--bg-secondary)' }}>
              <div className="cf-label">Aircraft Block Time Saved (TAS)</div>
              <div style={{ marginTop: 6, fontFamily: 'monospace', color: '#0f172a' }}>
                Time_min = (Mean_Detour_NM × R / Cruise_TAS) × 60
              </div>
              <div className="cf-meta" style={{ marginTop: 6 }}>
                Default <b>Cruise TAS = 450 kts</b> (representative narrowbody/widebody cruise speed). Total annual hours =
                <code> Crossings × Time_min / 60</code>.
              </div>
            </div>

            <div className="cf-box" style={{ background: 'var(--bg-secondary)' }}>
              <div className="cf-label">Jet-A Fuel, CO₂ &amp; Economic Value</div>
              <div style={{ marginTop: 6, fontFamily: 'monospace', color: '#0f172a' }}>
                Fuel_kg = Detour_Saved_NM × 3.20 kg/NM
                <br />
                CO2_kg = Fuel_kg × 3.16
                <br />
                Value_EUR = Fuel_kg × €0.6421/kg
              </div>
              <div className="cf-meta" style={{ marginTop: 6 }}>
                Uses Eurocontrol standard narrowbody burn (3.20 kg/NM), ICAO/IPCC emission factor (3.16), and €0.6421/kg Jet-A baseline.
              </div>
            </div>

            <div className="cf-box" style={{ background: 'var(--bg-secondary)' }}>
              <div className="cf-label">ReFuelEU SAF &amp; 20-Year Forecast</div>
              <div style={{ marginTop: 6, fontFamily: 'monospace', color: '#0f172a' }}>
                CO2_net = CO2_gross × (1 − 0.80 × SAF_share(yr))
              </div>
              <div className="cf-meta" style={{ marginTop: 6 }}>
                Mandatory EU 2023/2405 SAF blend ramps <b>2% (2025) → 6% (2030) → 20% (2035) → 42% (2045)</b>, with 4
                fuel-price escalation regimes (0% to +6.5%/yr).
              </div>
            </div>
          </div>
        </div>

        <div className="panel-card" style={{ background: 'var(--bg-input)' }}>
          <div className="panel-title">
            <CheckCircle2 size={15} color="#10b981" />
            Worked Examples (Verifiable Arithmetic)
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: 12, fontSize: 12.5 }}>
            <div className="cf-box" style={{ background: 'var(--bg-secondary)' }}>
              <div className="cf-label">Example A · Major Cross-Border Gateway (1,000,000 Crossings/yr)</div>
              <div className="cf-meta" style={{ marginTop: 6, lineHeight: 1.6, color: '#334155' }}>
                Suppose a busy FIR↔FIR boundary sees <b>1,000,000 crossings/yr</b> with empirical <b>Mean Detour = 6.0 NM</b>,
                evaluated under <b>Operational FRA (R = 85%)</b> and <b>TAS = 450 kts</b>:
                <br />• <b>Distance Saved:</b> 1,000,000 × 6.0 × 0.85 = <b>5,100,000 NM/yr</b>
                <br />• <b>Time Saved:</b> (6.0 × 0.85 / 450) × 60 = <b>0.68 min/flight</b> → <b>11,333 aircraft-hrs/yr</b>
                <br />• <b>Fuel Saved:</b> 5,100,000 × 3.20 / 1000 = <b>16,320 tonnes/yr</b>
                <br />• <b>CO₂ Mitigated:</b> 16,320 × 3.16 = <b>51,571 tonnes CO₂/yr</b>
                <br />• <b>Economic Value:</b> 16,320,000 kg × €0.6421 = <b>€10.48M/yr</b> (Pure R=100% ceiling: €12.33M/yr)
              </div>
            </div>

            <div className="cf-box" style={{ background: 'var(--bg-secondary)' }}>
              <div className="cf-label">Example B · Single FL305+ Flight (EGLL → LIRF)</div>
              <div className="cf-meta" style={{ marginTop: 6, lineHeight: 1.6, color: '#334155' }}>
                Consider a single Airbus A320 cruising at <b>FL370</b> (eligible above FL305) with Great-Circle Distance
                <b> 780 NM</b> and empirical radar track <b>812 NM</b> (+32 NM lateral excess):
                <br />• <b>FRA Distance Saved (R = 85%):</b> 32.0 × 0.85 = <b>27.2 NM</b> (Ideal track = 784.8 NM)
                <br />• <b>Flight Time Saved (TAS 450 kts):</b> (27.2 / 450) × 60 = <b>3.63 minutes</b>
                <br />• <b>Fuel &amp; CO₂ Saved:</b> 27.2 × 3.20 = <b>87.0 kg fuel</b> → <b>275.0 kg CO₂</b>
                <br />• <b>Direct Fuel Saving:</b> 87.0 × €0.6421 = <b>€55.89</b> on this single flight.
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
