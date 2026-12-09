import React, { useEffect, useState } from 'react';
import { RotateCcw, SlidersHorizontal, X } from 'lucide-react';

export interface VerticalFormulaParams {
  levelOffFuelKg: number;
  cruiseBurnShare: number;
  capPenaltyPerFl: number;
  maxCapPenalty: number;
  holdFuelKgPerMin: number;
  co2PerKgFuel: number;
  jetAEurPerKg: number;
  interruptionLvlWeight: number;
  interruptionCapWeight: number;
}

export const DEFAULT_VERTICAL_FORMULA_PARAMS: VerticalFormulaParams = {
  levelOffFuelKg: 35.0,
  cruiseBurnShare: 0.65,
  capPenaltyPerFl: 0.00045,
  maxCapPenalty: 0.15,
  holdFuelKgPerMin: 36.0,
  co2PerKgFuel: 3.16,
  jetAEurPerKg: 0.6421,
  interruptionLvlWeight: 0.55,
  interruptionCapWeight: 0.45,
};

export function isVerticalFormulaCustom(p: VerticalFormulaParams): boolean {
  return (
    Math.abs(p.levelOffFuelKg - DEFAULT_VERTICAL_FORMULA_PARAMS.levelOffFuelKg) > 1e-4 ||
    Math.abs(p.cruiseBurnShare - DEFAULT_VERTICAL_FORMULA_PARAMS.cruiseBurnShare) > 1e-4 ||
    Math.abs(p.capPenaltyPerFl - DEFAULT_VERTICAL_FORMULA_PARAMS.capPenaltyPerFl) > 1e-6 ||
    Math.abs(p.maxCapPenalty - DEFAULT_VERTICAL_FORMULA_PARAMS.maxCapPenalty) > 1e-4 ||
    Math.abs(p.holdFuelKgPerMin - DEFAULT_VERTICAL_FORMULA_PARAMS.holdFuelKgPerMin) > 1e-4 ||
    Math.abs(p.co2PerKgFuel - DEFAULT_VERTICAL_FORMULA_PARAMS.co2PerKgFuel) > 1e-4 ||
    Math.abs(p.jetAEurPerKg - DEFAULT_VERTICAL_FORMULA_PARAMS.jetAEurPerKg) > 1e-4 ||
    Math.abs(p.interruptionLvlWeight - DEFAULT_VERTICAL_FORMULA_PARAMS.interruptionLvlWeight) > 1e-4 ||
    Math.abs(p.interruptionCapWeight - DEFAULT_VERTICAL_FORMULA_PARAMS.interruptionCapWeight) > 1e-4
  );
}

interface VerticalFormulaTunerModalProps {
  isOpen: boolean;
  onClose: () => void;
  params: VerticalFormulaParams;
  onApply: (next: VerticalFormulaParams) => void;
}

export const VerticalFormulaTunerModal: React.FC<VerticalFormulaTunerModalProps> = ({
  isOpen,
  onClose,
  params,
  onApply,
}) => {
  const [draft, setDraft] = useState<VerticalFormulaParams>(params);

  useEffect(() => {
    if (isOpen) setDraft(params);
  }, [isOpen, params]);

  if (!isOpen) return null;

  // Live worked example (single A320 flight: 4,000 kg actual fuel, 3 level-offs, 40 FL cap, 2 min holding)
  const exActualFuel = 4000;
  const exLevelOffs = 3;
  const exCapFl = 40;
  const exHoldMin = 2.0;

  const loWaste = exLevelOffs * draft.levelOffFuelKg;
  const capWaste = exActualFuel * draft.cruiseBurnShare * Math.min(draft.maxCapPenalty, draft.capPenaltyPerFl * exCapFl);
  const holdWaste = exHoldMin * draft.holdFuelKgPerMin;
  const totalSaved = Math.min(exActualFuel * 0.35, loWaste + capWaste + holdWaste);
  const co2Saved = totalSaved * draft.co2PerKgFuel;
  const eurSaved = totalSaved * draft.jetAEurPerKg;

  const handleApply = () => {
    onApply(draft);
    onClose();
  };

  const handleReset = () => {
    setDraft(DEFAULT_VERTICAL_FORMULA_PARAMS);
    onApply(DEFAULT_VERTICAL_FORMULA_PARAMS);
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-shell" style={{ width: 'min(1020px, 95vw)', maxHeight: '90vh', overflowY: 'auto' }} onClick={(e) => e.stopPropagation()}>
        <div className="panel-header">
          <div>
            <div className="panel-title">
              <SlidersHorizontal size={17} color="#1d4ed8" />
              CCO/CDO Math Formulae &amp; Temporary Parameter Overrides
            </div>
            <div className="panel-subtitle">
              Inspect exact vertical fuel-waste equations and temporarily override tunable coefficients in-session (cached Parquet baselines stay intact)
            </div>
          </div>
          <button className="pill-btn" onClick={onClose} aria-label="Close formula tuner">
            <X size={18} />
          </button>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: '1.15fr 1fr', gap: 14, marginTop: 8 }}>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            <div style={{ fontSize: 12.5, fontWeight: 700, color: '#0f172a' }}>
              Tunable Vertical Model Variables
            </div>

            <div className="cf-box" style={{ display: 'grid', gridTemplateColumns: '1fr 110px', gap: 10, alignItems: 'center' }}>
              <div>
                <div style={{ fontWeight: 700, fontSize: 12.5 }}>Level-Off Penalty (kg / segment &lt; FL245)</div>
                <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                  Excess fuel per climb/descent level-off segment. Default: 35.0 kg
                </div>
              </div>
              <input
                type="number"
                step={5}
                min={0}
                max={300}
                value={draft.levelOffFuelKg}
                onChange={(e) => setDraft({ ...draft, levelOffFuelKg: Math.min(300, Math.max(0, Number(e.target.value) || 0)) })}
                className="control-input"
              />
            </div>

            <div className="cf-box" style={{ display: 'grid', gridTemplateColumns: '1fr 110px', gap: 10, alignItems: 'center' }}>
              <div>
                <div style={{ fontWeight: 700, fontSize: 12.5 }}>Holding Stack Burn Rate (kg / min)</div>
                <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                  Fuel burn per minute of empirical holding. Default: 36.0 kg/min
                </div>
              </div>
              <input
                type="number"
                step={2}
                min={0}
                max={200}
                value={draft.holdFuelKgPerMin}
                onChange={(e) => setDraft({ ...draft, holdFuelKgPerMin: Math.min(200, Math.max(0, Number(e.target.value) || 0)) })}
                className="control-input"
              />
            </div>

            <div className="cf-box" style={{ display: 'grid', gridTemplateColumns: '1fr 110px', gap: 10, alignItems: 'center' }}>
              <div>
                <div style={{ fontWeight: 700, fontSize: 12.5 }}>Cruise Burn Share &amp; Penalty / FL</div>
                <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                  Cruise fuel fraction (def. 0.65) &amp; burn penalty per FL below optimal (def. 0.00045)
                </div>
              </div>
              <div style={{ display: 'flex', gap: 6 }}>
                <input
                  type="number"
                  step={0.05}
                  min={0.1}
                  max={1.0}
                  value={draft.cruiseBurnShare}
                  onChange={(e) => setDraft({ ...draft, cruiseBurnShare: Math.min(1, Math.max(0.1, Number(e.target.value) || 0.65)) })}
                  className="control-input"
                  style={{ width: 52 }}
                  title="Cruise burn share"
                />
                <input
                  type="number"
                  step={0.00005}
                  min={0}
                  max={0.005}
                  value={draft.capPenaltyPerFl}
                  onChange={(e) => setDraft({ ...draft, capPenaltyPerFl: Math.min(0.005, Math.max(0, Number(e.target.value) || 0)) })}
                  className="control-input"
                  style={{ width: 64 }}
                  title="Penalty per FL"
                />
              </div>
            </div>

            <div className="cf-box" style={{ display: 'grid', gridTemplateColumns: '1fr 110px', gap: 10, alignItems: 'center' }}>
              <div>
                <div style={{ fontWeight: 700, fontSize: 12.5 }}>Max Cruise-Cap Penalty Ceiling</div>
                <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                  Maximum fractional cruise fuel penalty cap. Default: 0.15 (15%)
                </div>
              </div>
              <input
                type="number"
                step={0.01}
                min={0.01}
                max={0.5}
                value={draft.maxCapPenalty}
                onChange={(e) => setDraft({ ...draft, maxCapPenalty: Math.min(0.5, Math.max(0.01, Number(e.target.value) || 0.15)) })}
                className="control-input"
              />
            </div>

            <div className="cf-box" style={{ display: 'grid', gridTemplateColumns: '1fr 110px', gap: 10, alignItems: 'center' }}>
              <div>
                <div style={{ fontWeight: 700, fontSize: 12.5 }}>CO₂ Factor (kg/kg) &amp; Jet-A Price (€/kg)</div>
                <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                  ICAO CO₂ multiplier (def. 3.16) &amp; Jet-A price (def. €0.6421/kg)
                </div>
              </div>
              <div style={{ display: 'flex', gap: 6 }}>
                <input
                  type="number"
                  step={0.01}
                  min={1.0}
                  max={5.0}
                  value={draft.co2PerKgFuel}
                  onChange={(e) => setDraft({ ...draft, co2PerKgFuel: Math.min(5, Math.max(1, Number(e.target.value) || 3.16)) })}
                  className="control-input"
                  style={{ width: 54 }}
                  title="CO2 factor"
                />
                <input
                  type="number"
                  step={0.05}
                  min={0.1}
                  max={5.0}
                  value={draft.jetAEurPerKg}
                  onChange={(e) => setDraft({ ...draft, jetAEurPerKg: Math.min(5, Math.max(0.1, Number(e.target.value) || 0.6421)) })}
                  className="control-input"
                  style={{ width: 62 }}
                  title="Jet-A EUR/kg"
                />
              </div>
            </div>

            <div className="cf-box" style={{ display: 'grid', gridTemplateColumns: '1fr 110px', gap: 10, alignItems: 'center' }}>
              <div>
                <div style={{ fontWeight: 700, fontSize: 12.5 }}>FIR Index Weights (Level-Off / Cap)</div>
                <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                  FIR Interruption Index weights (defaults: 0.55 level-offs, 0.45 cruise cap)
                </div>
              </div>
              <div style={{ display: 'flex', gap: 6 }}>
                <input
                  type="number"
                  step={0.05}
                  min={0}
                  max={1}
                  value={draft.interruptionLvlWeight}
                  onChange={(e) => setDraft({ ...draft, interruptionLvlWeight: Math.min(1, Math.max(0, Number(e.target.value) || 0)) })}
                  className="control-input"
                  style={{ width: 54 }}
                  title="Level-off weight"
                />
                <input
                  type="number"
                  step={0.05}
                  min={0}
                  max={1}
                  value={draft.interruptionCapWeight}
                  onChange={(e) => setDraft({ ...draft, interruptionCapWeight: Math.min(1, Math.max(0, Number(e.target.value) || 0)) })}
                  className="control-input"
                  style={{ width: 54 }}
                  title="Cruise cap weight"
                />
              </div>
            </div>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <div style={{ fontSize: 12.5, fontWeight: 700, color: '#0f172a' }}>
              Active Vertical Equations &amp; Live Worked Example
            </div>

            <div className="cf-box" style={{ background: '#f8fafc', fontFamily: 'ui-monospace, SFMono-Regular, Menlo, monospace', fontSize: 11.2, lineHeight: 1.6 }}>
              <div><b>1. Climb/Descent Level-Off Waste:</b><br /><code>W_lo = N_level_offs × {draft.levelOffFuelKg.toFixed(1)} kg</code></div>
              <div style={{ marginTop: 6 }}><b>2. Cruise-Cap Penalty (FL_opt − FL_flown):</b><br /><code>W_cap = Fuel_act × {draft.cruiseBurnShare.toFixed(2)} × min({draft.maxCapPenalty.toFixed(2)}, {draft.capPenaltyPerFl.toFixed(5)} × ΔFL)</code></div>
              <div style={{ marginTop: 6 }}><b>3. Holding Waste:</b><br /><code>W_hold = Hold_min × {draft.holdFuelKgPerMin.toFixed(1)} kg/min</code></div>
              <div style={{ marginTop: 6 }}><b>4. Total Vertical Fuel Saved:</b><br /><code>Fuel_saved = min(0.35 × Fuel_act, W_lo + W_cap + W_hold)</code></div>
              <div style={{ marginTop: 6 }}><b>5. CO₂ &amp; Cost Value:</b><br /><code>CO2 = Fuel_saved × {draft.co2PerKgFuel.toFixed(2)} · EUR = Fuel_saved × €{draft.jetAEurPerKg.toFixed(4)}</code></div>
              <div style={{ marginTop: 6 }}><b>6. FIR Interruption Index (0–100):</b><br /><code>Idx = {draft.interruptionLvlWeight.toFixed(2)}×(Lvl/MaxLvl×100) + {draft.interruptionCapWeight.toFixed(2)}×CapRate%</code></div>
            </div>

            <div className="cf-box" style={{ background: '#eff6ff', borderColor: '#bfdbfe' }}>
              <div style={{ fontWeight: 700, fontSize: 12, color: '#1d4ed8', marginBottom: 4 }}>
                Live Preview (4,000 kg burn · 3 level-offs · 40 FL cap · 2 min hold)
              </div>
              <div style={{ fontSize: 12, display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 4 }}>
                <div>Level-Off Waste: <b>{loWaste.toFixed(1)} kg</b></div>
                <div>Cruise-Cap Waste: <b>{capWaste.toFixed(1)} kg</b></div>
                <div>Holding Waste: <b>{holdWaste.toFixed(1)} kg</b></div>
                <div>Total Fuel Saved: <b>{totalSaved.toFixed(1)} kg</b></div>
                <div>CO₂ Mitigated: <b>{co2Saved.toFixed(1)} kg</b></div>
                <div>Cost Saved: <b>€{eurSaved.toFixed(2)}</b></div>
              </div>
            </div>

            <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8, marginTop: 'auto', paddingTop: 8 }}>
              <button
                className="pill-btn"
                onClick={handleReset}
                style={{ display: 'inline-flex', alignItems: 'center', gap: 6, border: '1px solid var(--bg-border)' }}
              >
                <RotateCcw size={14} />
                Reset Defaults
              </button>
              <button
                className="pill-btn active"
                onClick={handleApply}
                style={{ padding: '8px 16px', fontWeight: 700 }}
              >
                Apply Overrides to Dashboard
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
