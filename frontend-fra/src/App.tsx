import React, { useEffect, useMemo, useState } from 'react';
import { BookMarked, BookOpen, Clock, Compass, Euro, FileText, Fuel, Globe2, HelpCircle, Plane, SlidersHorizontal } from 'lucide-react';
import {
  fetchBoundaries,
  fetchBoundaryGeometries,
  fetchCountries,
  fetchFirGeometry,
  fetchFirs,
  fetchForecast,
  fetchMonthlySeries,
  fetchOverview,
} from './services/api';
import type {
  BoundaryGeometryCollection,
  BoundaryPairRecord,
  CountrySummaryRecord,
  FIRGeometryCollection,
  FIRSummaryRecord,
  ForecastResponse,
  FRAOverviewResponse,
  MonthlySeriesResponse,
} from './types';
import { FIRBoundaryMap } from './components/FIRBoundaryMap';
import { BoundaryComparison } from './components/BoundaryComparison';
import { SeasonalityChart } from './components/SeasonalityChart';
import { HorizonForecaster } from './components/HorizonForecaster';
import { FlightDrilldownModal } from './components/FlightDrilldownModal';
import { AboutModal } from './components/AboutModal';
import { GlossaryModal } from './components/GlossaryModal';
import { SummaryReportModal } from './components/SummaryReportModal';
import {
  DEFAULT_FRA_FORMULA_PARAMS,
  FormulaTunerModal,
  isFraFormulaCustom,
  type FraFormulaParams,
} from './components/FormulaTunerModal';

export const App: React.FC = () => {
  const [selectedCountry, setSelectedCountry] = useState<string>('ALL');
  const [selectedFir, setSelectedFir] = useState<string>('ALL');
  const [realizationRate, setRealizationRate] = useState<number>(DEFAULT_FRA_FORMULA_PARAMS.realizationRate);
  const crossBorderOnly = true;
  const [cruiseTasKts, setCruiseTasKts] = useState<number>(DEFAULT_FRA_FORMULA_PARAMS.cruiseTasKts);
  const [trafficGrowthPct, setTrafficGrowthPct] = useState<number>(DEFAULT_FRA_FORMULA_PARAMS.trafficGrowthPct);
  const [fuelRegime, setFuelRegime] = useState<string>('median');
  const [kgFuelPerNm, setKgFuelPerNm] = useState<number>(DEFAULT_FRA_FORMULA_PARAMS.kgFuelPerNm);
  const [co2PerKgFuel, setCo2PerKgFuel] = useState<number>(DEFAULT_FRA_FORMULA_PARAMS.co2PerKgFuel);
  const [jetAEurPerKg, setJetAEurPerKg] = useState<number>(DEFAULT_FRA_FORMULA_PARAMS.jetAEurPerKg);
  const [safLifecycleReduction, setSafLifecycleReduction] = useState<number>(DEFAULT_FRA_FORMULA_PARAMS.safLifecycleReduction);
  const [drilldownOpen, setDrilldownOpen] = useState<boolean>(false);
  const [aboutOpen, setAboutOpen] = useState<boolean>(false);
  const [glossaryOpen, setGlossaryOpen] = useState<boolean>(false);
  const [reportOpen, setReportOpen] = useState<boolean>(false);
  const [tunerOpen, setTunerOpen] = useState<boolean>(false);
  const [analyticsTab, setAnalyticsTab] = useState<'seasonality' | 'forecast'>('seasonality');

  const formulaParams: FraFormulaParams = useMemo(
    () => ({
      realizationRate,
      cruiseTasKts,
      kgFuelPerNm,
      co2PerKgFuel,
      jetAEurPerKg,
      trafficGrowthPct,
      safLifecycleReduction,
    }),
    [realizationRate, cruiseTasKts, kgFuelPerNm, co2PerKgFuel, jetAEurPerKg, trafficGrowthPct, safLifecycleReduction]
  );
  const hasCustomFormula = isFraFormulaCustom(formulaParams);

  const [overview, setOverview] = useState<FRAOverviewResponse | null>(null);
  const [countries, setCountries] = useState<CountrySummaryRecord[]>([]);
  const [firs, setFirs] = useState<FIRSummaryRecord[]>([]);
  const [boundaries, setBoundaries] = useState<BoundaryPairRecord[]>([]);
  const [selectedPairId, setSelectedPairId] = useState<string | null>(null);
  const [geometry, setGeometry] = useState<FIRGeometryCollection | null>(null);
  const [boundaryGeometry, setBoundaryGeometry] = useState<BoundaryGeometryCollection | null>(null);
  const [monthly, setMonthly] = useState<MonthlySeriesResponse | null>(null);
  const [forecast, setForecast] = useState<ForecastResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const activeCountryObj = useMemo(
    () => (selectedCountry !== 'ALL' ? countries.find((c) => c.country === selectedCountry) ?? null : null),
    [countries, selectedCountry]
  );

  // FIR options filtered to the chosen Country when a Country is selected
  const visibleFirs = useMemo(() => {
    if (activeCountryObj) {
      return activeCountryObj.per_fir_breakdown;
    }
    return firs;
  }, [activeCountryObj, firs]);

  // Load overview, Countries, FIR list, and boundaries when global controls change
  useEffect(() => {
    let cancelled = false;
    async function loadCore() {
      try {
        setError(null);
        const [ov, cRes, firRes, bRes, bGeo] = await Promise.all([
          fetchOverview({ realizationRate, cruiseTasKts, crossBorderOnly, kgFuelPerNm, co2PerKgFuel, jetAEurPerKg }),
          fetchCountries({ realizationRate, cruiseTasKts, crossBorderOnly, kgFuelPerNm, co2PerKgFuel, jetAEurPerKg }),
          fetchFirs({ realizationRate, cruiseTasKts, crossBorderOnly, kgFuelPerNm, co2PerKgFuel, jetAEurPerKg }),
          fetchBoundaries({
            fir: selectedFir,
            country: selectedCountry,
            realizationRate,
            cruiseTasKts,
            crossBorderOnly,
            kgFuelPerNm,
            co2PerKgFuel,
            jetAEurPerKg,
            limit: 150,
          }),
          fetchBoundaryGeometries({
            fir: selectedFir,
            country: selectedCountry,
            realizationRate,
            cruiseTasKts,
            crossBorderOnly,
            kgFuelPerNm,
            co2PerKgFuel,
            jetAEurPerKg,
            limit: 150,
          }),
        ]);
        if (cancelled) return;
        setOverview(ov);
        setCountries(cRes.countries);
        setFirs(firRes.firs);
        setBoundaries(bRes.boundaries);
        setBoundaryGeometry(bGeo);
        if (bRes.boundaries.length > 0) {
          const stillExists = selectedPairId && bRes.boundaries.some((b) => b.pair_id === selectedPairId);
          if (!stillExists) {
            setSelectedPairId(bRes.boundaries[0].pair_id);
          }
        } else {
          setSelectedPairId(null);
        }
      } catch (err) {
        if (!cancelled) setError(err instanceof Error ? err.message : 'Failed to load FRA dashboard data');
      }
    }
    loadCore();
    return () => {
      cancelled = true;
    };
  }, [selectedCountry, selectedFir, realizationRate, cruiseTasKts, crossBorderOnly, kgFuelPerNm, co2PerKgFuel, jetAEurPerKg]);

  // Load GeoJSON geometry when selectedCountry or selectedFir changes
  useEffect(() => {
    let cancelled = false;
    const firTarget = selectedFir !== 'ALL' ? selectedFir : selectedCountry !== 'ALL' ? 'COUNTRY' : 'ALL';
    fetchFirGeometry(firTarget, selectedCountry)
      .then((geo) => {
        if (!cancelled) setGeometry(geo);
      })
      .catch(() => {
        if (!cancelled) setGeometry(null);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedCountry, selectedFir]);

  // Determine target scope for seasonality & forecast
  const analyticsPairId = useMemo(() => {
    if (selectedPairId) return selectedPairId;
    if (selectedFir !== 'ALL') return `FIR:${selectedFir}`;
    if (selectedCountry !== 'ALL') return `COUNTRY:${selectedCountry}`;
    return 'ALL';
  }, [selectedPairId, selectedFir, selectedCountry]);

  const analyticsLabel = useMemo(() => {
    const match = boundaries.find((b) => b.pair_id === selectedPairId);
    if (match) return match.boundary_pair;
    if (selectedFir !== 'ALL') return `${selectedFir} Perimeter`;
    if (selectedCountry !== 'ALL') return `${selectedCountry} (All FIRs)`;
    return 'Pan-European Network (ALL)';
  }, [boundaries, selectedPairId, selectedFir, selectedCountry]);

  useEffect(() => {
    let cancelled = false;
    Promise.all([
      fetchMonthlySeries({ pairId: analyticsPairId, realizationRate, cruiseTasKts, crossBorderOnly, kgFuelPerNm, co2PerKgFuel, jetAEurPerKg }),
      fetchForecast({
        pairId: analyticsPairId,
        realizationRate,
        trafficGrowthPct,
        fuelRegime,
        cruiseTasKts,
        crossBorderOnly,
        kgFuelPerNm,
        co2PerKgFuel,
        jetAEurPerKg,
        safLifecycleReduction,
      }),
    ])
      .then(([m, f]) => {
        if (cancelled) return;
        setMonthly(m);
        setForecast(f);
      })
      .catch(() => {
        if (cancelled) return;
      });
    return () => {
      cancelled = true;
    };
  }, [analyticsPairId, realizationRate, cruiseTasKts, crossBorderOnly, trafficGrowthPct, fuelRegime, kgFuelPerNm, co2PerKgFuel, jetAEurPerKg, safLifecycleReduction]);

  // Compute scope KPI totals (Pan-European, unified Country, or single FIR)
  const kpis = useMemo(() => {
    if (selectedCountry === 'ALL' && selectedFir === 'ALL' && overview) {
      return {
        crossings: overview.total_crossings,
        hours: overview.total_time_saved_hours,
        detourNm: overview.total_detour_nm_saved,
        fuelT: overview.total_fuel_saved_tonnes,
        co2T: overview.total_co2_mitigated_tonnes,
        costEur: overview.total_cost_saved_eur,
        pureCostEur: overview.pure_fra_total_cost_eur,
        boundaryCount: overview.total_boundaries,
        primeCount: overview.prime_bottleneck_count,
      };
    }
    if (selectedFir === 'ALL' && activeCountryObj) {
      return {
        crossings: activeCountryObj.total_crossings,
        hours: activeCountryObj.time_saved_hours_total,
        detourNm: activeCountryObj.detour_nm_saved,
        fuelT: activeCountryObj.fuel_saved_tonnes,
        co2T: activeCountryObj.co2_mitigated_tonnes,
        costEur: activeCountryObj.cost_saved_eur,
        pureCostEur: activeCountryObj.pure_fra_cost_saved_eur,
        boundaryCount: activeCountryObj.interface_count,
        primeCount: activeCountryObj.prime_interface_count,
      };
    }
    return {
      crossings: boundaries.reduce((s, b) => s + b.total_crossings, 0),
      hours: boundaries.reduce((s, b) => s + b.time_saved_hours_total, 0),
      detourNm: boundaries.reduce((s, b) => s + b.detour_nm_saved, 0),
      fuelT: boundaries.reduce((s, b) => s + b.fuel_saved_tonnes, 0),
      co2T: boundaries.reduce((s, b) => s + b.co2_mitigated_tonnes, 0),
      costEur: boundaries.reduce((s, b) => s + b.cost_saved_eur, 0),
      pureCostEur: boundaries.reduce((s, b) => s + b.pure_fra.cost_saved_eur, 0),
      boundaryCount: boundaries.length,
      primeCount: boundaries.filter((b) => b.fra_classification.includes('PRIME')).length,
    };
  }, [selectedCountry, selectedFir, overview, activeCountryObj, boundaries]);

  return (
    <div className="fra-shell">
      <header className="fra-header">
        <div className="fra-brand">
          <div className="fra-logo">
            <Compass size={20} />
          </div>
          <div>
            <div className="fra-brand-title">FlightML · FRA Stakeholder Value-Add Assessment</div>
            <div className="fra-brand-sub">
              SESAR CP1 AF3 (FL305+ Upper Airspace) · 2024–2025 Empirical Baseline (202411–202510)
            </div>
          </div>
        </div>

        <div className="fra-controls">
          <div className="control-group">
            <span className="control-label">Country / UAC</span>
            <select
              className="control-select"
              value={selectedCountry}
              onChange={(e) => {
                setSelectedCountry(e.target.value);
                setSelectedFir('ALL');
                setSelectedPairId(null);
              }}
            >
              <option value="ALL">All ECAC States</option>
              {countries.map((c) => (
                <option key={c.country} value={c.country}>
                  {c.country} ({c.fir_count} FIR{c.fir_count > 1 ? 's' : ''}) — €{(c.cost_saved_eur / 1e6).toFixed(1)}M
                </option>
              ))}
            </select>
          </div>

          <div className="control-group">
            <span className="control-label">FIR Focus</span>
            <select
              className="control-select"
              value={selectedFir}
              onChange={(e) => {
                setSelectedFir(e.target.value);
                setSelectedPairId(null);
              }}
            >
              <option value="ALL">
                {selectedCountry === 'ALL' ? 'All ECAC FIRs' : `All ${selectedCountry} FIRs (${visibleFirs.length})`}
              </option>
              {visibleFirs.map((f) => (
                <option key={f.fir_id} value={f.fir_id}>
                  {f.fir_id} — €{(f.cost_saved_eur / 1e6).toFixed(1)}M
                </option>
              ))}
            </select>
          </div>

          <div className="pill-toggle">
            <button
              className={`pill-btn ${Math.abs(realizationRate - 0.85) < 0.01 ? 'active' : ''}`}
              onClick={() => setRealizationRate(0.85)}
            >
              Operational (85%)
            </button>
            <button
              className={`pill-btn ${Math.abs(realizationRate - 1.0) < 0.01 ? 'active' : ''}`}
              onClick={() => setRealizationRate(1.0)}
            >
              Pure FRA (100%)
            </button>
          </div>

          <div
            className="control-group"
            title="Cruise True Airspeed (TAS) in knots: converts avoided lateral detour distance (NM) into aircraft block/air time saved: Time Saved (min) = (Detour NM × Realization Rate / TAS) × 60"
          >
            <span className="control-label" style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
              Cruise TAS <HelpCircle size={12} />
            </span>
            <input
              type="number"
              min={300}
              max={520}
              step={10}
              value={cruiseTasKts}
              onChange={(e) => setCruiseTasKts(Number(e.target.value) || 450)}
              className="control-input"
              style={{ width: 52 }}
            />
            <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>kts</span>
          </div>

          <button
            className="pill-btn active"
            onClick={() => setDrilldownOpen(true)}
            style={{ display: 'inline-flex', alignItems: 'center', gap: 6, padding: '7px 12px' }}
          >
            <Plane size={14} />
            Inspect Flights (FL305+)
          </button>

          <button
            className="pill-btn"
            onClick={() => setReportOpen(true)}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 6,
              padding: '7px 12px',
              border: '1px solid #059669',
              color: '#059669',
            }}
          >
            <FileText size={14} />
            All ECAC Report
          </button>

          <button
            className={`pill-btn ${hasCustomFormula ? 'active' : ''}`}
            onClick={() => setTunerOpen(true)}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 6,
              padding: '7px 12px',
              border: hasCustomFormula ? '1px solid #0284c7' : '1px solid var(--bg-border)',
            }}
            title="View math formulae and temporarily override tunable model variables"
          >
            <SlidersHorizontal size={14} />
            {hasCustomFormula ? 'Tune Formulae (Custom)' : 'Tune Formulae'}
          </button>

          <button
            className="pill-btn"
            onClick={() => setAboutOpen(true)}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 6,
              padding: '7px 12px',
              border: '1px solid var(--bg-border)',
            }}
          >
            <BookOpen size={14} />
            About &amp; Maths
          </button>

          <button
            className="pill-btn"
            onClick={() => setGlossaryOpen(true)}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 6,
              padding: '7px 12px',
              border: '1px solid var(--bg-border)',
            }}
          >
            <BookMarked size={14} />
            Terms
          </button>
        </div>
      </header>

      <main className="fra-main">
        {error && <div className="error-banner">{error}</div>}

        {activeCountryObj && (
          <section className="panel-card" style={{ padding: '7px 12px', flexShrink: 0, gap: 6 }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10 }}>
              <div style={{ fontSize: 12.5, fontWeight: 700 }}>
                {activeCountryObj.country} ({activeCountryObj.fir_count} FIRs)
                <span style={{ fontWeight: 400, color: 'var(--text-muted)', marginLeft: 8, fontSize: 11.5 }}>
                  {activeCountryObj.is_multinational ? 'Multi-state upper airspace (BE/LU/NL/DE) · ' : ''}
                  Click a FIR chip to isolate:
                </span>
              </div>
              <div className="country-fir-strip" style={{ flexWrap: 'nowrap', overflowX: 'auto' }}>
                {activeCountryObj.per_fir_breakdown.map((f) => (
                  <button
                    key={f.fir_id}
                    className="fir-chip"
                    style={{
                      padding: '3px 8px',
                      fontSize: 11.5,
                      borderColor: selectedFir === f.fir_id ? 'var(--accent-cyan)' : undefined,
                      background: selectedFir === f.fir_id ? 'rgba(2,132,199,0.12)' : undefined,
                    }}
                    onClick={() => setSelectedFir(selectedFir === f.fir_id ? 'ALL' : f.fir_id)}
                  >
                    <b>{f.fir_id}</b>
                    <span style={{ color: 'var(--text-muted)' }}>€{(f.cost_saved_eur / 1e6).toFixed(1)}M</span>
                  </button>
                ))}
                {selectedFir !== 'ALL' && (
                  <button className="pill-btn active" style={{ padding: '3px 8px', fontSize: 11 }} onClick={() => setSelectedFir('ALL')}>
                    All
                  </button>
                )}
              </div>
            </div>
          </section>
        )}

        <section className="kpi-grid">
          <div className="kpi-card">
            <div className="kpi-top">
              <span>ANNUAL AIRCRAFT TIME SAVED</span>
              <Clock size={16} color="#06b6d4" />
            </div>
            <div className="kpi-value">{Math.round(kpis.hours).toLocaleString()} hrs</div>
            <div className="kpi-sub">
              Across {kpis.crossings.toLocaleString()} boundary crossings ({kpis.boundaryCount} interfaces)
            </div>
          </div>

          <div className="kpi-card">
            <div className="kpi-top">
              <span>TRACK DISTANCE AVOIDED</span>
              <Globe2 size={16} color="#3b82f6" />
            </div>
            <div className="kpi-value">{(kpis.detourNm / 1e6).toFixed(2)}M NM</div>
            <div className="kpi-sub">
              {kpis.primeCount} Prime Bottleneck interfaces flagged for immediate FRA
            </div>
          </div>

          <div className="kpi-card">
            <div className="kpi-top">
              <span>JET-A FUEL &amp; CO₂ MITIGATED</span>
              <Fuel size={16} color="#f59e0b" />
            </div>
            <div className="kpi-value">{Math.round(kpis.co2T).toLocaleString()} t CO₂</div>
            <div className="kpi-sub">
              {Math.round(kpis.fuelT).toLocaleString()} tonnes Jet-A fuel saved annually
            </div>
          </div>

          <div className="kpi-card">
            <div className="kpi-top">
              <span>ECONOMIC VALUE UNLOCKED</span>
              <Euro size={16} color="#10b981" />
            </div>
            <div className="kpi-value" style={{ color: '#059669' }}>
              €{(kpis.costEur / 1e6).toFixed(2)}M / yr
            </div>
            <div className="kpi-sub">
              Pure FRA (R=100%) ceiling: €{(kpis.pureCostEur / 1e6).toFixed(2)}M / yr
            </div>
          </div>
        </section>

        <section className="workspace-grid">
          <FIRBoundaryMap
            geometry={geometry}
            boundaryGeometry={boundaryGeometry}
            selectedPairId={selectedPairId}
            onSelectPair={setSelectedPairId}
            selectedFir={selectedFir !== 'ALL' ? selectedFir : selectedCountry !== 'ALL' ? 'COUNTRY' : 'ALL'}
          />

          <div className="right-stack">
            <div className="right-top">
              <BoundaryComparison
                boundaries={boundaries}
                selectedPairId={selectedPairId}
                onSelectPair={setSelectedPairId}
                realizationRate={realizationRate}
              />
            </div>

            <div className="right-bottom">
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 4, flexShrink: 0 }}>
                <div className="pill-toggle">
                  <button
                    className={`pill-btn ${analyticsTab === 'seasonality' ? 'active' : ''}`}
                    onClick={() => setAnalyticsTab('seasonality')}
                  >
                    12-Month Seasonality
                  </button>
                  <button
                    className={`pill-btn ${analyticsTab === 'forecast' ? 'active' : ''}`}
                    onClick={() => setAnalyticsTab('forecast')}
                  >
                    1 / 5 / 20-Year Forecaster &amp; SAF
                  </button>
                </div>
                <span className="panel-subtitle">
                  Scope: <b>{analyticsLabel}</b>
                </span>
              </div>

              {analyticsTab === 'seasonality' ? (
                <SeasonalityChart data={monthly} scopeLabel={analyticsLabel} />
              ) : (
                <HorizonForecaster
                  forecast={forecast}
                  scopeLabel={analyticsLabel}
                  trafficGrowthPct={trafficGrowthPct}
                  onChangeTrafficGrowth={setTrafficGrowthPct}
                  fuelRegime={fuelRegime}
                  onChangeFuelRegime={setFuelRegime}
                  realizationRate={realizationRate}
                  onChangeRealizationRate={setRealizationRate}
                />
              )}
            </div>
          </div>
        </section>
      </main>

      <FlightDrilldownModal
        isOpen={drilldownOpen}
        onClose={() => setDrilldownOpen(false)}
        selectedCountry={selectedCountry}
        selectedFir={selectedFir}
        boundaries={boundaries}
        initialPairId={selectedPairId}
        realizationRate={realizationRate}
        cruiseTasKts={cruiseTasKts}
      />

      <AboutModal isOpen={aboutOpen} onClose={() => setAboutOpen(false)} />
      <GlossaryModal isOpen={glossaryOpen} onClose={() => setGlossaryOpen(false)} />
      <SummaryReportModal
        isOpen={reportOpen}
        onClose={() => setReportOpen(false)}
        realizationRate={realizationRate}
        cruiseTasKts={cruiseTasKts}
        crossBorderOnly={crossBorderOnly}
        trafficGrowthPct={trafficGrowthPct}
        fuelRegime={fuelRegime}
        kgFuelPerNm={kgFuelPerNm}
        co2PerKgFuel={co2PerKgFuel}
        jetAEurPerKg={jetAEurPerKg}
        safLifecycleReduction={safLifecycleReduction}
      />
      <FormulaTunerModal
        isOpen={tunerOpen}
        onClose={() => setTunerOpen(false)}
        params={formulaParams}
        onApply={(next) => {
          setRealizationRate(next.realizationRate);
          setCruiseTasKts(next.cruiseTasKts);
          setKgFuelPerNm(next.kgFuelPerNm);
          setCo2PerKgFuel(next.co2PerKgFuel);
          setJetAEurPerKg(next.jetAEurPerKg);
          setTrafficGrowthPct(next.trafficGrowthPct);
          setSafLifecycleReduction(next.safLifecycleReduction);
        }}
      />
    </div>
  );
};
