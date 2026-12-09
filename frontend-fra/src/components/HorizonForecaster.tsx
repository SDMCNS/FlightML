import React from 'react';
import { TrendingUp } from 'lucide-react';
import type { ForecastResponse } from '../types';

interface HorizonForecasterProps {
  forecast: ForecastResponse | null;
  scopeLabel: string;
  trafficGrowthPct: number;
  onChangeTrafficGrowth: (val: number) => void;
  fuelRegime: string;
  onChangeFuelRegime: (val: string) => void;
  realizationRate: number;
  onChangeRealizationRate: (val: number) => void;
}

const REGIME_LABELS: Record<string, string> = {
  constant: 'Constant (€0.64/kg)',
  optimistic: 'Optimistic (+1.5%/yr)',
  median: 'Median (+3.5%/yr)',
  shock: 'Energy Shock (+6.5%/yr)',
};

export const HorizonForecaster: React.FC<HorizonForecasterProps> = ({
  forecast,
  scopeLabel,
  trafficGrowthPct,
  onChangeTrafficGrowth,
  fuelRegime,
  onChangeFuelRegime,
  realizationRate,
  onChangeRealizationRate,
}) => {
  const h1 = forecast?.horizons?.['1y'];
  const h5 = forecast?.horizons?.['5y'];
  const h20 = forecast?.horizons?.['20y'];

  return (
    <div className="panel-card" style={{ flex: 1, minHeight: 0, overflow: 'auto' }}>
      <div className="panel-header">
        <div>
          <div className="panel-title">
            <TrendingUp size={16} color="#10b981" />
            1 / 5 / 20-Year Horizon Forecaster &amp; ReFuelEU SAF Model
          </div>
          <div className="panel-subtitle">
            Scope: <b>{scopeLabel}</b> · SAF blending 2% (2025) → 42% (2045)
          </div>
        </div>
      </div>

      <div className="slider-row">
        <div className="slider-item">
          <label>
            <span>FRA Realization Rate</span>
            <b>{Math.round(realizationRate * 100)}%</b>
          </label>
          <input
            type="range"
            min={0.5}
            max={1.0}
            step={0.05}
            value={realizationRate}
            onChange={(e) => onChangeRealizationRate(parseFloat(e.target.value))}
          />
        </div>

        <div className="slider-item">
          <label>
            <span>Annual Traffic Growth</span>
            <b>+{trafficGrowthPct.toFixed(1)}%/yr</b>
          </label>
          <input
            type="range"
            min={0}
            max={5}
            step={0.5}
            value={trafficGrowthPct}
            onChange={(e) => onChangeTrafficGrowth(parseFloat(e.target.value))}
          />
        </div>

        <div className="slider-item">
          <label>
            <span>Jet-A Price Regime</span>
            <b>{forecast ? `+${forecast.fuel_escalation_pct}%/yr` : ''}</b>
          </label>
          <select
            value={fuelRegime}
            onChange={(e) => onChangeFuelRegime(e.target.value)}
            className="control-group control-select"
            style={{ padding: '4px 8px' }}
          >
            {Object.entries(REGIME_LABELS).map(([key, label]) => (
              <option key={key} value={key}>
                {label}
              </option>
            ))}
          </select>
        </div>
      </div>

      {h1 && h5 && h20 ? (
        <>
          <div className="horizon-cards">
            {[
              { title: '1-Year Horizon', snap: h1 },
              { title: '5-Year Horizon', snap: h5 },
              { title: '20-Year Horizon', snap: h20 },
            ].map(({ title, snap }) => (
              <div key={title} className="cf-box">
                <div className="cf-label">{title}</div>
                <div className="cf-val" style={{ color: '#059669' }}>
                  €
                  {snap.cumulative_cost_saved_eur >= 1e9
                    ? `${(snap.cumulative_cost_saved_eur / 1e9).toFixed(2)}B`
                    : `${(snap.cumulative_cost_saved_eur / 1e6).toFixed(1)}M`}
                </div>
                <div className="cf-meta">
                  {Math.round(snap.cumulative_time_saved_hours).toLocaleString()} acft-hrs saved
                </div>
                <div className="cf-meta">
                  {Math.round(snap.cumulative_fuel_saved_tonnes).toLocaleString()} t fuel
                </div>
                <div className="cf-meta">
                  CO₂: {Math.round(snap.cumulative_co2_gross_tonnes).toLocaleString()}t gross /{' '}
                  {Math.round(snap.cumulative_co2_net_tonnes).toLocaleString()}t net
                </div>
              </div>
            ))}
          </div>

          <div className="map-legend" style={{ justifyContent: 'space-between' }}>
            <span>
              20Y Regime Spread: Constant €{(h20.cumulative_cost_all_regimes_eur.constant / 1e6).toFixed(0)}M → Shock €
              {(h20.cumulative_cost_all_regimes_eur.shock / 1e6).toFixed(0)}M
            </span>
            <span>20Y Net CO₂ Mitigated: {Math.round(h20.cumulative_co2_net_tonnes).toLocaleString()} t</span>
          </div>
        </>
      ) : (
        <div className="panel-subtitle">Loading forecast...</div>
      )}
    </div>
  );
};
