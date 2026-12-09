import React, { useEffect, useState } from 'react';
import { RotateCcw, SlidersHorizontal, X } from 'lucide-react';

export interface FraFormulaParams {
  realizationRate: number;
  cruiseTasKts: number;
  kgFuelPerNm: number;
  co2PerKgFuel: number;
  jetAEurPerKg: number;
  trafficGrowthPct: number;
  safLifecycleReduction: number;
}

export const DEFAULT_FRA_FORMULA_PARAMS: FraFormulaParams = {
  realizationRate: 0.85,
  cruiseTasKts: 450,
  kgFuelPerNm: 3.2,
  co2PerKgFuel: 3.16,
  jetAEurPerKg: 0.6421,
  trafficGrowthPct: 2.0,
  safLifecycleReduction: 0.8,
};

export function isFraFormulaCustom(p: FraFormulaParams): boolean {
  return (
    Math.abs(p.realizationRate - DEFAULT_FRA_FORMULA_PARAMS.realizationRate) > 1e-4 ||
    Math.abs(p.cruiseTasKts - DEFAULT_FRA_FORMULA_PARAMS.cruiseTasKts) > 1e-4 ||
    Math.abs(p.kgFuelPerNm - DEFAULT_FRA_FORMULA_PARAMS.kgFuelPerNm) > 1e-4 ||
    Math.abs(p.co2PerKgFuel - DEFAULT_FRA_FORMULA_PARAMS.co2PerKgFuel) > 1e-4 ||
    Math.abs(p.jetAEurPerKg - DEFAULT_FRA_FORMULA_PARAMS.jetAEurPerKg) > 1e-4 ||
    Math.abs(p.trafficGrowthPct - DEFAULT_FRA_FORMULA_PARAMS.trafficGrowthPct) > 1e-4 ||
    Math.abs(p.safLifecycleReduction - DEFAULT_FRA_FORMULA_PARAMS.safLifecycleReduction) > 1e-4
  );
}

interface FormulaTunerModalProps {
  isOpen: boolean;
  onClose: () => void;
  params: FraFormulaParams;
  onApply: (next: FraFormulaParams) => void;
}

export const FormulaTunerModal: React.FC<FormulaTunerModalProps> = ({
  isOpen,
  onClose,
  params,
  onApply,
}) => {
  const [draft, setDraft] = useState<FraFormulaParams>(params);

  useEffect(() => {
    if (isOpen) setDraft(params);
  }, [isOpen, params]);

  if (!isOpen) return null;

  // Live worked example (100,000 crossings × 4.5 NM mean detour)
  const sampleDetourSaved = 100_000 * 4.5 * draft.realizationRate;
  const sampleHoursSaved = sampleDetourSaved / Math.max(200, draft.cruiseTasKts);
  const sampleFuelTonnes = (sampleDetourSaved * draft.kgFuelPerNm) / 1000;
  const sampleCo2Tonnes = sampleFuelTonnes * draft.co2PerKgFuel;
  const sampleEur = sampleFuelTonnes * 1000 * draft.jetAEurPerKg;
  const sampleNetYr10Co2 = sampleCo2Tonnes * (1 - 0.17 * draft.safLifecycleReduction);

  const handleApply = () => {
    onApply(draft);
    onClose();
  };

  const handleReset = () => {
    setDraft(DEFAULT_FRA_FORMULA_PARAMS);
    onApply(DEFAULT_FRA_FORMULA_PARAMS);
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-shell" style={{ width: 'min(980px, 95vw)', maxHeight: '90vh', overflowY: 'auto' }} onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div>
            <div className="panel-title">
              <SlidersHorizontal size={17} color="#0284c7" />
              FRA Math Formulae &amp; Temporary Parameter Overrides
            </div>
            <div className="panel-subtitle">
              Inspect exact counterfactual equations and temporarily override model coefficients in-session (cached baseline Parquets remain untouched)
            </div>
          </div>
          <button className="pill-btn" onClick={onClose} aria-label="Close formula tuner">
            <X size={18} />
          </button>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: '1.15fr 1fr', gap: 14, marginTop: 8 }}>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <div style={{ fontSize: 12.5, fontWeight: 700, color: '#0f172a' }}>
              Tunable Model Variables
            </div>

            <div className="cf-box" style={{ display: 'grid', gridTemplateColumns: '1fr 110px', gap: 10, alignItems: 'center' }}>
              <div>
                <div style={{ fontWeight: 700, fontSize: 12.5 }}>FRA Realization Rate (r)</div>
                <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                  Share of empirical detour NM recovered by FRA. Default: 0.85 (85%)
                </div>
              </div>
              <input
                type="number"
                step={0.05}
                min={0.1}
                max={1.0}
                value={draft.realizationRate}
                onChange={(e) => setDraft({ ...draft, realizationRate: Math.min(1, Math.max(0.1, Number(e.target.value) || 0.85)) })}
                className="control-input"
              />
            </div>

            <div className="cf-box" style={{ display: 'grid', gridTemplateColumns: '1fr 110px', gap: 10, alignItems: 'center' }}>
              <div>
                <div style={{ fontWeight: 700, fontSize: 12.5 }}>Cruise True Airspeed (TAS, kts)</div>
                <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                  Converts avoided detour NM into block-time saved. Default: 450 kts
                </div>
              </div>
              <input
                type="number"
                step={10}
                min={250}
                max={550}
                value={draft.cruiseTasKts}
                onChange={(e) => setDraft({ ...draft, cruiseTasKts: Math.min(550, Math.max(250, Number(e.target.value) || 450)) })}
                className="control-input"
              />
            </div>

            <div className="cf-box" style={{ display: 'grid', gridTemplateColumns: '1fr 110px', gap: 10, alignItems: 'center' }}>
              <div>
                <div style={{ fontWeight: 700, fontSize: 12.5 }}>Cruise Fuel Burn (kg Jet-A / NM)</div>
                <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                  Representative narrowbody/fleet cruise burn rate. Default: 3.20 kg/NM
                </div>
              </div>
              <input
                type="number"
                step={0.1}
                min={0.5}
                max={15.0}
                value={draft.kgFuelPerNm}
                onChange={(e) => setDraft({ ...draft, kgFuelPerNm: Math.min(15, Math.max(0.5, Number(e.target.value) || 3.2)) })}
                className="control-input"
              />
            </div>

            <div className="cf-box" style={{ display: 'grid', gridTemplateColumns: '1fr 110px', gap: 10, alignItems: 'center' }}>
              <div>
                <div style={{ fontWeight: 700, fontSize: 12.5 }}>Jet-A CO₂ Emission Factor (kg CO₂ / kg)</div>
                <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                  ICAO / IPCC stoichiometric factor. Default: 3.16
                </div>
              </div>
              <input
                type="number"
                step={0.01}
                min={1.0}
                max={5.0}
                value={draft.co2PerKgFuel}
                onChange={(e) => setDraft({ ...draft, co2PerKgFuel: Math.min(5, Math.max(1, Number(e.target.value) || 3.16)) })}
                className="control-input"
              />
            </div>

            <div className="cf-box" style={{ display: 'grid', gridTemplateColumns: '1fr 110px', gap: 10, alignItems: 'center' }}>
              <div>
                <div style={{ fontWeight: 700, fontSize: 12.5 }}>Jet-A Fuel Price (€ / kg)</div>
                <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                  Eurocontrol economic benchmark. Default: €0.6421/kg
                </div>
              </div>
              <input
                type="number"
                step={0.05}
                min={0.1}
                max={5.0}
                value={draft.jetAEurPerKg}
                onChange={(e) => setDraft({ ...draft, jetAEurPerKg: Math.min(5, Math.max(0.1, Number(e.target.value) || 0.6421)) })}
                className="control-input"
              />
            </div>

            <div className="cf-box" style={{ display: 'grid', gridTemplateColumns: '1fr 110px', gap: 10, alignItems: 'center' }}>
              <div>
                <div style={{ fontWeight: 700, fontSize: 12.5 }}>Horizon Traffic Growth (%/yr) &amp; SAF Reduction</div>
                <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                  Annual traffic compounding (default 2.0%) and SAF lifecycle CO₂ reduction (default 0.80)
                </div>
              </div>
              <div style={{ display: 'flex', gap: 6 }}>
                <input
                  type="number"
                  step={0.5}
                  min={-5}
                  max={10}
                  value={draft.trafficGrowthPct}
                  onChange={(e) => setDraft({ ...draft, trafficGrowthPct: Math.min(10, Math.max(-5, Number(e.target.value) || 0)) })}
                  className="control-input"
                  style={{ width: 52 }}
                  title="Traffic growth %/yr"
                />
                <input
                  type="number"
                  step={0.05}
                  min={0}
                  max={1}
                  value={draft.safLifecycleReduction}
                  onChange={(e) => setDraft({ ...draft, safLifecycleReduction: Math.min(1, Math.max(0, Number(e.target.value) || 0)) })}
                  className="control-input"
                  style={{ width: 52 }}
                  title="SAF lifecycle reduction (0..1)"
                />
              </div>
            </div>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <div style={{ fontSize: 12.5, fontWeight: 700, color: '#0f172a' }}>
              Active Mathematical Formulae &amp; Live Benchmark
            </div>

            <div className="cf-box" style={{ background: '#f8fafc', fontFamily: 'ui-monospace, SFMono-Regular, Menlo, monospace', fontSize: 11.5, lineHeight: 1.65 }}>
              <div><b>1. Detour Saved (NM):</b><br /><code>D_saved = Crossings × Mean_Detour_NM × {draft.realizationRate.toFixed(2)}</code></div>
              <div style={{ marginTop: 6 }}><b>2. Time Saved (hrs):</b><br /><code>T_hrs = D_saved / {draft.cruiseTasKts} kts</code></div>
              <div style={{ marginTop: 6 }}><b>3. Fuel Saved (tonnes):</b><br /><code>Fuel_t = (D_saved × {draft.kgFuelPerNm.toFixed(2)} kg/NM) / 1000</code></div>
              <div style={{ marginTop: 6 }}><b>4. CO₂ Mitigated (tonnes):</b><br /><code>CO2_t = Fuel_t × {draft.co2PerKgFuel.toFixed(2)}</code></div>
              <div style={{ marginTop: 6 }}><b>5. Fuel Cost Saved (€):</b><br /><code>Cost_EUR = Fuel_t × 1000 × €{draft.jetAEurPerKg.toFixed(4)}</code></div>
              <div style={{ marginTop: 6 }}><b>6. Net CO₂ w/ ReFuelEU SAF:</b><br /><code>CO2_net(t) = CO2_t × (1 + {draft.trafficGrowthPct.toFixed(1)}%)^(y-1) × (1 - SAF_y × {draft.safLifecycleReduction.toFixed(2)})</code></div>
            </div>

            <div className="cf-box" style={{ background: '#f0f9ff', borderColor: '#bae6fd' }}>
              <div style={{ fontWeight: 700, fontSize: 12, color: '#0369a1', marginBottom: 4 }}>
                Live Preview (100,000 crossings × 4.5 NM mean detour)
              </div>
              <div style={{ fontSize: 12, display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 4 }}>
                <div>Detour Saved: <b>{Math.round(sampleDetourSaved).toLocaleString()} NM</b></div>
                <div>Time Saved: <b>{Math.round(sampleHoursSaved).toLocaleString()} hrs</b></div>
                <div>Fuel Saved: <b>{sampleFuelTonnes.toFixed(1)} t</b></div>
                <div>CO₂ Mitigated: <b>{sampleCo2Tonnes.toFixed(1)} t</b></div>
                <div>Economic Value: <b>€{Math.round(sampleEur).toLocaleString()}</b></div>
                <div>Net CO₂ (Yr10, 17% SAF): <b>{sampleNetYr10Co2.toFixed(1)} t</b></div>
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
