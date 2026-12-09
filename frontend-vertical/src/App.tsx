import React, { useEffect, useState } from 'react';
import { BookMarked, BookOpen, Compass, Euro, Fuel, Gauge, SlidersHorizontal, TrendingUp } from 'lucide-react';
import {
  fetchCityPairFlights,
  fetchCityPairs,
  fetchFlightVSD,
  fetchVerticalFirGeometries,
  fetchVerticalFirs,
  fetchVerticalPeriods,
} from './services/api';
import type {
  CityPairRecord,
  CityPairsSummary,
  FIRVerticalGeoCollection,
  FIRVerticalRecord,
  FlightVSDResponse,
  VerticalFlightRecord,
} from './types';
import { CityPairRankings } from './components/CityPairRankings';
import { FIRVerticalScorecard } from './components/FIRVerticalScorecard';
import { VerticalProfileVSD } from './components/VerticalProfileVSD';
import { FlightDrilldownTable } from './components/FlightDrilldownTable';
import { VerticalAboutModal } from './components/VerticalAboutModal';
import { VerticalGlossaryModal } from './components/VerticalGlossaryModal';
import {
  DEFAULT_VERTICAL_FORMULA_PARAMS,
  isVerticalFormulaCustom,
  VerticalFormulaTunerModal,
  type VerticalFormulaParams,
} from './components/VerticalFormulaTunerModal';

const MONTH_NAMES = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

function formatPeriodLabel(p: string): string {
  if (p.length !== 6) return p;
  const yr = p.slice(0, 4);
  const mo = parseInt(p.slice(4, 6), 10);
  const name = MONTH_NAMES[mo - 1] || p.slice(4, 6);
  return `${name} ${yr} (${p})`;
}

export const App: React.FC = () => {
  const [periods, setPeriods] = useState<string[]>(['202509']);
  const [period, setPeriod] = useState<string>('202509');
  const [airportFilter, setAirportFilter] = useState<string>('');
  const [flightDate, setFlightDate] = useState<string>('');
  const [excludeWeather, setExcludeWeather] = useState<boolean>(false);
  const [leftTab, setLeftTab] = useState<'city-pairs' | 'firs'>('city-pairs');
  const [aboutOpen, setAboutOpen] = useState<boolean>(false);
  const [glossaryOpen, setGlossaryOpen] = useState<boolean>(false);
  const [tunerOpen, setTunerOpen] = useState<boolean>(false);
  const [formulaParams, setFormulaParams] = useState<VerticalFormulaParams>(DEFAULT_VERTICAL_FORMULA_PARAMS);
  const hasCustomFormula = isVerticalFormulaCustom(formulaParams);

  const [summary, setSummary] = useState<CityPairsSummary | null>(null);
  const [cityPairs, setCityPairs] = useState<CityPairRecord[]>([]);
  const [selectedPair, setSelectedPair] = useState<CityPairRecord | null>(null);
  const [firs, setFirs] = useState<FIRVerticalRecord[]>([]);
  const [firGeom, setFirGeom] = useState<FIRVerticalGeoCollection | null>(null);

  const [flights, setFlights] = useState<VerticalFlightRecord[]>([]);
  const [selectedFlight, setSelectedFlight] = useState<VerticalFlightRecord | null>(null);
  const [vsd, setVsd] = useState<FlightVSDResponse | null>(null);
  const [loadingVsd, setLoadingVsd] = useState<boolean>(false);
  const [showFlightOnMap, setShowFlightOnMap] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchVerticalPeriods()
      .then((res) => {
        if (res.periods.length > 0) {
          setPeriods([...res.periods].sort());
          setPeriod(res.default_period);
        }
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    let cancelled = false;
    setError(null);
    Promise.all([
      fetchCityPairs({
        period,
        excludeWeatherHours: excludeWeather,
        airport: airportFilter.length >= 3 ? airportFilter : undefined,
        limit: 150,
        overrides: formulaParams,
      }),
      fetchVerticalFirs(period, formulaParams),
      fetchVerticalFirGeometries(period, formulaParams),
    ])
      .then(([cpRes, firRes, geoRes]) => {
        if (cancelled) return;
        setSummary(cpRes.summary);
        setCityPairs(cpRes.city_pairs);
        setFirs(firRes.firs);
        setFirGeom(geoRes);
        if (cpRes.city_pairs.length > 0) {
          setSelectedPair(cpRes.city_pairs[0]);
        } else {
          setSelectedPair(null);
        }
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof Error ? err.message : 'Failed to load vertical optimiser data');
      });
    return () => {
      cancelled = true;
    };
  }, [period, excludeWeather, airportFilter, formulaParams]);

  useEffect(() => {
    if (!selectedPair) {
      setFlights([]);
      setSelectedFlight(null);
      return;
    }
    let cancelled = false;
    fetchCityPairFlights({
      adep: selectedPair.adep,
      ades: selectedPair.ades,
      period,
      date: flightDate || undefined,
      excludeWeatherHours: excludeWeather,
      limit: 100,
      overrides: formulaParams,
    })
      .then((res) => {
        if (cancelled) return;
        setFlights(res.flights);
        if (res.flights.length > 0) {
          setSelectedFlight(res.flights[0]);
        } else {
          setSelectedFlight(null);
        }
      })
      .catch(() => {
        if (!cancelled) setFlights([]);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedPair, period, excludeWeather, flightDate, formulaParams]);

  useEffect(() => {
    if (!selectedFlight) {
      setVsd(null);
      return;
    }
    let cancelled = false;
    setLoadingVsd(true);
    fetchFlightVSD(selectedFlight.ectrl_id, period, formulaParams)
      .then((res) => {
        if (!cancelled) setVsd(res);
      })
      .catch(() => {
        if (!cancelled) setVsd(null);
      })
      .finally(() => {
        if (!cancelled) setLoadingVsd(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedFlight, period, formulaParams]);

  return (
    <div className="v-shell">
      <header className="v-header">
        <div className="v-brand">
          <div className="v-logo">
            <TrendingUp size={19} />
          </div>
          <div>
            <div className="v-brand-title">FlightML · TOC/TOD &amp; Vertical Profile (CCO/CDO) Optimiser</div>
            <div className="v-brand-sub">
              Planned vs. Actual vs. Ideal 4D Climb, Cruise-Cap &amp; Descent Diagnostics (SID/STAR &lt;FL100 Preserved)
            </div>
          </div>
        </div>

        <div className="v-controls">
          <div className="control-group">
            <span className="control-label">Cycle</span>
            <select
              className="control-select"
              value={period}
              onChange={(e) => {
                setPeriod(e.target.value);
                setFlightDate('');
              }}
            >
              {periods.map((p) => (
                <option key={p} value={p}>
                  {formatPeriodLabel(p)}
                </option>
              ))}
            </select>
          </div>

          <div className="pill-toggle">
            <button
              className={`pill-btn ${!excludeWeather ? 'active' : ''}`}
              onClick={() => setExcludeWeather(false)}
            >
              All Operations
            </button>
            <button
              className={`pill-btn ${excludeWeather ? 'active' : ''}`}
              onClick={() => setExcludeWeather(true)}
              title="Excludes flights with confirmed adverse METARs (retaining VFR delay clusters as ATC-addressable)"
            >
              Excl. Confirmed Weather
            </button>
          </div>

          <button
            className={`pill-btn ${hasCustomFormula ? 'active' : ''}`}
            onClick={() => setTunerOpen(true)}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 6,
              border: hasCustomFormula ? '1px solid #1d4ed8' : '1px solid var(--bg-border)',
            }}
            title="View CCO/CDO math formulae and temporarily override tunable model variables"
          >
            <SlidersHorizontal size={14} />
            {hasCustomFormula ? 'Tune Formulae (Custom)' : 'Tune Formulae'}
          </button>

          <button
            className="pill-btn"
            onClick={() => setAboutOpen(true)}
            style={{ display: 'inline-flex', alignItems: 'center', gap: 6, border: '1px solid var(--bg-border)' }}
          >
            <BookOpen size={14} />
            About &amp; Maths
          </button>

          <button
            className="pill-btn"
            onClick={() => setGlossaryOpen(true)}
            style={{ display: 'inline-flex', alignItems: 'center', gap: 6, border: '1px solid var(--bg-border)' }}
          >
            <BookMarked size={14} />
            Terms
          </button>
        </div>
      </header>

      <main className="v-main">
        {error && <div className="error-banner">{error}</div>}

        <section className="kpi-grid">
          <div className="kpi-card">
            <div className="kpi-top">
              <span>FLIGHTS &amp; CITY PAIRS</span>
              <Compass size={15} color="#1d4ed8" />
            </div>
            <div className="kpi-value">{summary ? summary.total_flights.toLocaleString() : '—'}</div>
            <div className="kpi-sub">
              Across {summary ? summary.total_city_pairs.toLocaleString() : '—'} city pairs ({period})
            </div>
          </div>

          <div className="kpi-card">
            <div className="kpi-top">
              <span>MEAN CCO / CDO COMPLIANCE</span>
              <Gauge size={15} color="#7c3aed" />
            </div>
            <div className="kpi-value">
              {summary ? `${summary.avg_cco_score_pct}% / ${summary.avg_cdo_score_pct}%` : '—'}
            </div>
            <div className="kpi-sub">
              {summary ? `100% = ideal · Mean cruise cap: -${summary.avg_cruise_cap_fl} FL` : '—'}
            </div>
          </div>

          <div className="kpi-card">
            <div className="kpi-top">
              <span>VERTICAL FUEL &amp; CO₂ WASTE</span>
              <Fuel size={15} color="#d97706" />
            </div>
            <div className="kpi-value">
              {summary ? `${Math.round(summary.total_co2_saved_tonnes).toLocaleString()} t CO₂` : '—'}
            </div>
            <div className="kpi-sub">
              {summary ? `${Math.round(summary.total_fuel_saved_tonnes).toLocaleString()} tonnes excess Jet-A` : '—'}
            </div>
          </div>

          <div className="kpi-card">
            <div className="kpi-top">
              <span>UNLOCKABLE FUEL VALUE</span>
              <Euro size={15} color="#059669" />
            </div>
            <div className="kpi-value" style={{ color: '#059669' }}>
              {summary ? `€${(summary.total_fuel_cost_saved_eur / 1e6).toFixed(2)}M` : '—'}
            </div>
            <div className="kpi-sub">
              {excludeWeather
                ? `Confirmed Wx excluded (${summary?.metar_verified_airports ?? 0} airports METAR-verified)`
                : `Total monthly savings · ${summary?.metar_verified_airport_days?.toLocaleString() ?? 0} METAR days verified`}
            </div>
          </div>
        </section>

        <section className="workspace-grid">
          <div className="col-stack">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexShrink: 0 }}>
              <div className="pill-toggle">
                <button
                  className={`pill-btn ${leftTab === 'city-pairs' ? 'active' : ''}`}
                  onClick={() => setLeftTab('city-pairs')}
                >
                  City-Pair Rankings (ADEP → ADES)
                </button>
                <button
                  className={`pill-btn ${leftTab === 'firs' ? 'active' : ''}`}
                  onClick={() => setLeftTab('firs')}
                >
                  FIR CCO/CDO Scorecard
                </button>
              </div>
            </div>

            {leftTab === 'city-pairs' ? (
              <CityPairRankings
                cityPairs={cityPairs}
                selectedPair={selectedPair}
                onSelectPair={(cp) => {
                  setSelectedPair(cp);
                  setFlightDate('');
                }}
                airportFilter={airportFilter}
                onAirportFilterChange={setAirportFilter}
              />
            ) : (
              <FIRVerticalScorecard
                firs={firs}
                geometry={firGeom}
                flightOverlay={showFlightOnMap ? vsd : null}
                onClearFlightOverlay={() => setShowFlightOnMap(false)}
              />
            )}
          </div>

          <div className="col-stack">
            <VerticalProfileVSD
              vsd={vsd}
              loading={loadingVsd}
              onShowOnFirMap={() => {
                setShowFlightOnMap(true);
                setLeftTab('firs');
              }}
            />
            <FlightDrilldownTable
              cityPair={selectedPair}
              period={period}
              dateFilter={flightDate}
              onDateFilterChange={setFlightDate}
              flights={flights}
              selectedFlightId={selectedFlight?.ectrl_id ?? null}
              onSelectFlight={setSelectedFlight}
            />
          </div>
        </section>
      </main>

      <VerticalAboutModal isOpen={aboutOpen} onClose={() => setAboutOpen(false)} />
      <VerticalGlossaryModal isOpen={glossaryOpen} onClose={() => setGlossaryOpen(false)} />
      <VerticalFormulaTunerModal
        isOpen={tunerOpen}
        onClose={() => setTunerOpen(false)}
        params={formulaParams}
        onApply={setFormulaParams}
      />
    </div>
  );
};
