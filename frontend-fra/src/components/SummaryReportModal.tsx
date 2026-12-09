import React, { useEffect, useState } from 'react';
import { Copy, Download, FileText, Printer, X } from 'lucide-react';
import {
  fetchBoundaries,
  fetchCountries,
  fetchForecast,
  fetchMonthlySeries,
  fetchOverview,
} from '../services/api';
import type {
  BoundaryPairRecord,
  CountrySummaryRecord,
  ForecastResponse,
  FRAOverviewResponse,
  MonthlySeriesResponse,
} from '../types';

interface SummaryReportModalProps {
  isOpen: boolean;
  onClose: () => void;
  realizationRate: number;
  cruiseTasKts: number;
  crossBorderOnly: boolean;
  trafficGrowthPct: number;
  fuelRegime: string;
  kgFuelPerNm?: number;
  co2PerKgFuel?: number;
  jetAEurPerKg?: number;
  safLifecycleReduction?: number;
}

export const SummaryReportModal: React.FC<SummaryReportModalProps> = ({
  isOpen,
  onClose,
  realizationRate,
  cruiseTasKts,
  crossBorderOnly,
  trafficGrowthPct,
  fuelRegime,
  kgFuelPerNm,
  co2PerKgFuel,
  jetAEurPerKg,
  safLifecycleReduction,
}) => {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [overview, setOverview] = useState<FRAOverviewResponse | null>(null);
  const [countries, setCountries] = useState<CountrySummaryRecord[]>([]);
  const [boundaries, setBoundaries] = useState<BoundaryPairRecord[]>([]);
  const [monthly, setMonthly] = useState<MonthlySeriesResponse | null>(null);
  const [forecast, setForecast] = useState<ForecastResponse | null>(null);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (!isOpen) return;
    let cancelled = false;
    setLoading(true);
    setError(null);

    Promise.all([
      fetchOverview({ realizationRate, cruiseTasKts, crossBorderOnly, kgFuelPerNm, co2PerKgFuel, jetAEurPerKg }),
      fetchCountries({ realizationRate, cruiseTasKts, crossBorderOnly, kgFuelPerNm, co2PerKgFuel, jetAEurPerKg }),
      fetchBoundaries({ fir: 'ALL', country: 'ALL', realizationRate, cruiseTasKts, crossBorderOnly, kgFuelPerNm, co2PerKgFuel, jetAEurPerKg, limit: 30 }),
      fetchMonthlySeries({ pairId: 'ALL', realizationRate, cruiseTasKts, crossBorderOnly, kgFuelPerNm, co2PerKgFuel, jetAEurPerKg }),
      fetchForecast({
        pairId: 'ALL',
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
      .then(([ov, cRes, bRes, mRes, fRes]) => {
        if (cancelled) return;
        setOverview(ov);
        setCountries(cRes.countries);
        setBoundaries(bRes.boundaries);
        setMonthly(mRes);
        setForecast(fRes);
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof Error ? err.message : 'Failed to generate All ECAC report');
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [isOpen, realizationRate, cruiseTasKts, crossBorderOnly, trafficGrowthPct, fuelRegime]);

  if (!isOpen) return null;

  function buildMarkdownReport(): string {
    if (!overview || !forecast) return '';
    const rPct = Math.round(realizationRate * 100);
    const h1 = forecast.horizons['1y'];
    const h5 = forecast.horizons['5y'];
    const h20 = forecast.horizons['20y'];

    const lines: string[] = [
      `# All-ECAC Free Route Airspace (FRA) Stakeholder Assessment Report`,
      ``,
      `- **Scope:** Pan-European ECAC Upper Airspace (FL305+, SESAR CP1 AF3)`,
      `- **Empirical Baseline:** 12 Contiguous Months (202411–202510, Eurocontrol Network Reconciled)`,
      `- **Scenario Parameters:** Realization Rate \`${rPct}%\` | Cruise TAS \`${cruiseTasKts} kts\` | Traffic Growth \`+${trafficGrowthPct}%/yr\` | Fuel Regime \`${fuelRegime}\` | Interfaces: \`${crossBorderOnly ? 'Cross-Border Only' : 'All Interfaces'}\``,
      ``,
      `## 1. Pan-European Executive Summary (Annualized)`,
      `| Metric | Operational (${rPct}% Realized) | Pure Idealised FRA (100%) |`,
      `| :--- | :---: | :---: |`,
      `| Boundary Crossings Evaluated | ${overview.total_crossings.toLocaleString()} | ${overview.total_crossings.toLocaleString()} |`,
      `| Aircraft Block Time Saved | ${Math.round(overview.total_time_saved_hours).toLocaleString()} hrs | ${Math.round(overview.pure_fra_total_hours).toLocaleString()} hrs |`,
      `| Track Distance Avoided | ${Math.round(overview.total_detour_nm_saved).toLocaleString()} NM | — |`,
      `| Jet-A Fuel Saved | ${Math.round(overview.total_fuel_saved_tonnes).toLocaleString()} t | — |`,
      `| CO₂ Mitigated (Gross) | ${Math.round(overview.total_co2_mitigated_tonnes).toLocaleString()} t | — |`,
      `| Economic Value Unlocked | €${(overview.total_cost_saved_eur / 1e6).toFixed(2)}M | €${(overview.pure_fra_total_cost_eur / 1e6).toFixed(2)}M |`,
      ``,
      `## 2. Top 10 Priority Boundary Gateways`,
      `| Rank | Boundary Pair | Countries | Crossings | Mean Detour | Time Saved (hrs) | Value (€M/yr) |`,
      `| :---: | :--- | :--- | :---: | :---: | :---: | :---: |`,
      ...boundaries.slice(0, 10).map(
        (b) =>
          `| #${b.priority_rank} | ${b.boundary_pair} | ${b.country_a} ↔ ${b.country_b} | ${b.total_crossings.toLocaleString()} | ${b.mean_detour_nm.toFixed(1)} NM | ${Math.round(b.time_saved_hours_total).toLocaleString()} | €${(b.cost_saved_eur / 1e6).toFixed(2)}M |`
      ),
      ``,
      `## 3. ECAC States & Multi-State UAC Breakdown (Top 15)`,
      `| State / UAC | FIRs | Interfaces | Crossings | Time Saved (hrs) | CO₂ Mitigated (t) | Value (€M/yr) |`,
      `| :--- | :---: | :---: | :---: | :---: | :---: | :---: |`,
      ...countries.slice(0, 15).map(
        (c) =>
          `| ${c.country} | ${c.fir_count} | ${c.interface_count} | ${c.total_crossings.toLocaleString()} | ${Math.round(c.time_saved_hours_total).toLocaleString()} | ${Math.round(c.co2_mitigated_tonnes).toLocaleString()} | €${(c.cost_saved_eur / 1e6).toFixed(2)}M |`
      ),
      ``,
      `## 4. Multi-Horizon Forecast & ReFuelEU SAF Impact`,
      `| Horizon | Cumulative Aircraft-Hours | Fuel Saved (t) | Gross CO₂ (t) | Net Lifecycle CO₂ (t) | Cumulative Value |`,
      `| :--- | :---: | :---: | :---: | :---: | :---: |`,
      ...[h1, h5, h20].map(
        (h) =>
          `| ${h.horizon_years}-Year | ${Math.round(h.cumulative_time_saved_hours).toLocaleString()} hrs | ${Math.round(h.cumulative_fuel_saved_tonnes).toLocaleString()} | ${Math.round(h.cumulative_co2_gross_tonnes).toLocaleString()} | ${Math.round(h.cumulative_co2_net_tonnes).toLocaleString()} | €${(h.cumulative_cost_saved_eur / 1e6).toFixed(1)}M |`
      ),
    ];

    if (monthly && monthly.months.length > 0) {
      const peak = monthly.months.reduce((a, b) => (b.cost_saved_eur > a.cost_saved_eur ? b : a));
      const trough = monthly.months.reduce((a, b) => (b.cost_saved_eur < a.cost_saved_eur ? b : a));
      lines.push(
        ``,
        `## 5. Seasonality Summary`,
        `- **Peak Month:** ${peak.month_label} (${peak.crossings.toLocaleString()} crossings, €${(peak.cost_saved_eur / 1e6).toFixed(2)}M)`,
        `- **Trough Month:** ${trough.month_label} (${trough.crossings.toLocaleString()} crossings, €${(trough.cost_saved_eur / 1e6).toFixed(2)}M)`
      );
    }

    return lines.join('\n');
  }

  function downloadFile(filename: string, content: string, mime: string) {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  }

  function handleDownloadCsv() {
    const header = 'Rank,BoundaryPair,CountryA,CountryB,Classification,FRA_BPI,Crossings,MeanDetourNM,TimeSavedHours,FuelSavedTonnes,CO2MitigatedTonnes,CostSavedEUR\n';
    const rows = boundaries
      .map((b) =>
        [
          b.priority_rank,
          `"${b.boundary_pair}"`,
          `"${b.country_a}"`,
          `"${b.country_b}"`,
          `"${b.fra_classification}"`,
          b.fra_priority_score,
          b.total_crossings,
          b.mean_detour_nm,
          b.time_saved_hours_total,
          b.fuel_saved_tonnes,
          b.co2_mitigated_tonnes,
          b.cost_saved_eur,
        ].join(',')
      )
      .join('\n');
    downloadFile('ecac_fra_summary_report.csv', header + rows, 'text/csv;charset=utf-8;');
  }

  async function handleCopyMarkdown() {
    const md = buildMarkdownReport();
    if (!md) return;
    await navigator.clipboard.writeText(md);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  }

  function handlePrintReport() {
    const el = document.getElementById('ecac-printable-report');
    if (!el) return;
    const win = window.open('', '_blank', 'width=1024,height=768');
    if (!win) return;
    win.document.write(`
      <html>
        <head>
          <title>All-ECAC FRA Stakeholder Summary Report</title>
          <style>
            body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; padding: 28px; color: #0f172a; }
            h1 { font-size: 20px; margin-bottom: 6px; }
            h2 { font-size: 15px; margin-top: 20px; margin-bottom: 8px; border-bottom: 1px solid #cbd5e1; padding-bottom: 4px; }
            p, li { font-size: 12.5px; color: #334155; }
            table { width: 100%; border-collapse: collapse; font-size: 11.5px; margin-top: 6px; }
            th, td { border: 1px solid #cbd5e1; padding: 6px 8px; text-align: left; }
            th { background: #f1f5f9; }
            .grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin: 12px 0; }
            .box { border: 1px solid #cbd5e1; border-radius: 6px; padding: 8px 10px; }
            .lbl { font-size: 10px; text-transform: uppercase; color: #475569; font-weight: 600; }
            .val { font-size: 16px; font-weight: 700; margin-top: 2px; }
          </style>
        </head>
        <body>${el.innerHTML}</body>
      </html>
    `);
    win.document.close();
    win.focus();
    win.print();
  }

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-shell" style={{ width: 'min(1120px, 95vw)' }} onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div>
            <div className="panel-title">
              <FileText size={17} color="#059669" />
              All-ECAC Network Summary Report (202411–202510)
            </div>
            <div className="panel-subtitle">
              FL305+ Upper Airspace · Realization {Math.round(realizationRate * 100)}% · TAS {cruiseTasKts} kts ·{' '}
              {crossBorderOnly ? 'Cross-Border Gateways' : 'All FIR Interfaces'}
            </div>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
            <button
              className="pill-btn"
              style={{ border: '1px solid var(--bg-border)', display: 'inline-flex', alignItems: 'center', gap: 5 }}
              onClick={handleCopyMarkdown}
              disabled={loading || !overview}
            >
              <Copy size={13} />
              {copied ? 'Copied!' : 'Copy Markdown'}
            </button>
            <button
              className="pill-btn"
              style={{ border: '1px solid var(--bg-border)', display: 'inline-flex', alignItems: 'center', gap: 5 }}
              onClick={() => downloadFile('ecac_fra_summary_report.md', buildMarkdownReport(), 'text/markdown;charset=utf-8;')}
              disabled={loading || !overview}
            >
              <Download size={13} />
              Export .MD
            </button>
            <button
              className="pill-btn"
              style={{ border: '1px solid var(--bg-border)', display: 'inline-flex', alignItems: 'center', gap: 5 }}
              onClick={handleDownloadCsv}
              disabled={loading || boundaries.length === 0}
            >
              <Download size={13} />
              Export .CSV
            </button>
            <button
              className="pill-btn active"
              style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}
              onClick={handlePrintReport}
              disabled={loading || !overview}
            >
              <Printer size={13} />
              Print / PDF
            </button>
            <button className="pill-btn" onClick={onClose} aria-label="Close report modal">
              <X size={18} />
            </button>
          </div>
        </div>

        {error && <div className="error-banner">{error}</div>}

        {loading || !overview || !forecast ? (
          <div className="panel-subtitle" style={{ padding: 20 }}>
            Generating Pan-European All-ECAC report...
          </div>
        ) : (
          <div id="ecac-printable-report" style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
            <div className="kpi-grid">
              <div className="kpi-card">
                <div className="kpi-top">ECAC CROSSINGS</div>
                <div className="kpi-value">{overview.total_crossings.toLocaleString()}</div>
                <div className="kpi-sub">
                  {overview.total_boundaries} interfaces ({overview.prime_bottleneck_count} Prime)
                </div>
              </div>
              <div className="kpi-card">
                <div className="kpi-top">AIRCRAFT TIME SAVED</div>
                <div className="kpi-value">{Math.round(overview.total_time_saved_hours).toLocaleString()} hrs</div>
                <div className="kpi-sub">
                  {(overview.total_detour_nm_saved / 1e6).toFixed(2)}M NM avoided/yr
                </div>
              </div>
              <div className="kpi-card">
                <div className="kpi-top">FUEL &amp; CO₂ MITIGATED</div>
                <div className="kpi-value">{Math.round(overview.total_co2_mitigated_tonnes).toLocaleString()} t</div>
                <div className="kpi-sub">
                  {Math.round(overview.total_fuel_saved_tonnes).toLocaleString()} t Jet-A saved/yr
                </div>
              </div>
              <div className="kpi-card">
                <div className="kpi-top">ANNUAL VALUE ({Math.round(realizationRate * 100)}%)</div>
                <div className="kpi-value" style={{ color: '#059669' }}>
                  €{(overview.total_cost_saved_eur / 1e6).toFixed(2)}M
                </div>
                <div className="kpi-sub">
                  Pure FRA ceiling: €{(overview.pure_fra_total_cost_eur / 1e6).toFixed(2)}M/yr
                </div>
              </div>
            </div>

            <div className="horizon-cards">
              {(['1y', '5y', '20y'] as const).map((hk) => {
                const h = forecast.horizons[hk];
                return (
                  <div key={hk} className="cf-box">
                    <div className="cf-label">
                      All-ECAC {h.horizon_years}-Year Cumulative ({fuelRegime}, +{trafficGrowthPct}%/yr)
                    </div>
                    <div className="cf-val" style={{ color: '#059669' }}>
                      €
                      {h.cumulative_cost_saved_eur >= 1e9
                        ? `${(h.cumulative_cost_saved_eur / 1e9).toFixed(2)}B`
                        : `${(h.cumulative_cost_saved_eur / 1e6).toFixed(1)}M`}
                    </div>
                    <div className="cf-meta">
                      {Math.round(h.cumulative_time_saved_hours).toLocaleString()} acft-hrs ·{' '}
                      {Math.round(h.cumulative_co2_net_tonnes).toLocaleString()} t net CO₂
                    </div>
                  </div>
                );
              })}
            </div>

            <div className="modal-body-grid">
              <div>
                <div className="control-label" style={{ marginBottom: 6 }}>
                  Top Priority Boundary Gateways (All ECAC)
                </div>
                <div className="table-scroll" style={{ maxHeight: 260 }}>
                  <table className="fra-table">
                    <thead>
                      <tr>
                        <th>#</th>
                        <th>Boundary</th>
                        <th>Crossings</th>
                        <th>Detour</th>
                        <th>Hours</th>
                        <th>Value (€M)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {boundaries.slice(0, 15).map((b) => (
                        <tr key={b.pair_id}>
                          <td>{b.priority_rank}</td>
                          <td>
                            <b>{b.boundary_pair}</b>
                            <div style={{ fontSize: 10.5, color: 'var(--text-muted)' }}>
                              {b.country_a} ↔ {b.country_b}
                            </div>
                          </td>
                          <td>{b.total_crossings.toLocaleString()}</td>
                          <td>{b.mean_detour_nm.toFixed(1)} NM</td>
                          <td>{Math.round(b.time_saved_hours_total).toLocaleString()}</td>
                          <td style={{ color: '#059669', fontWeight: 600 }}>
                            €{(b.cost_saved_eur / 1e6).toFixed(2)}M
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <div>
                <div className="control-label" style={{ marginBottom: 6 }}>
                  ECAC States &amp; Maastricht UAC Summary ({countries.length} Entities)
                </div>
                <div className="table-scroll" style={{ maxHeight: 260 }}>
                  <table className="fra-table">
                    <thead>
                      <tr>
                        <th>State / UAC</th>
                        <th>FIRs</th>
                        <th>Crossings</th>
                        <th>Hours</th>
                        <th>CO₂ (t)</th>
                        <th>Value (€M)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {countries.map((c) => (
                        <tr key={c.country}>
                          <td>
                            <b>{c.country}</b>
                          </td>
                          <td>{c.fir_count}</td>
                          <td>{c.total_crossings.toLocaleString()}</td>
                          <td>{Math.round(c.time_saved_hours_total).toLocaleString()}</td>
                          <td>{Math.round(c.co2_mitigated_tonnes).toLocaleString()}</td>
                          <td style={{ color: '#059669', fontWeight: 600 }}>
                            €{(c.cost_saved_eur / 1e6).toFixed(2)}M
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
