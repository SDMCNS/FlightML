import React, { useEffect, useRef, useState } from 'react';
import L from 'leaflet';
import 'leaflet/dist/leaflet.css';
import { MapPin } from 'lucide-react';
import type { FIRVerticalGeoCollection, FIRVerticalRecord, FlightVSDResponse } from '../types';
import { FIREvolutionModal } from './FIREvolutionModal';

interface FIRVerticalScorecardProps {
  firs: FIRVerticalRecord[];
  geometry: FIRVerticalGeoCollection | null;
  flightOverlay?: FlightVSDResponse | null;
  onClearFlightOverlay?: () => void;
}

function colorForIndex(idx: number): string {
  if (idx >= 55) return '#dc2626';
  if (idx >= 30) return '#d97706';
  return '#059669';
}

export const FIRVerticalScorecard: React.FC<FIRVerticalScorecardProps> = ({
  firs,
  geometry,
  flightOverlay,
  onClearFlightOverlay,
}) => {
  const mapRef = useRef<L.Map | null>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const geoLayerRef = useRef<L.GeoJSON | null>(null);
  const layerGroupRef = useRef<L.LayerGroup | null>(null);
  const flightLayerRef = useRef<L.LayerGroup | null>(null);

  const [hoveredFir, setHoveredFir] = useState<string | null>(null);
  const [modalFir, setModalFir] = useState<string | null>(null);

  useEffect(() => {
    if (!containerRef.current) return;
    const el = containerRef.current as HTMLElement & { _leaflet_id?: unknown };
    if (el._leaflet_id) delete el._leaflet_id;

    const map = L.map(el, { center: [49.0, 10.0], zoom: 4, zoomControl: true });
    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
      attribution: '&copy; OpenStreetMap contributors',
      maxZoom: 18,
    }).addTo(map);

    layerGroupRef.current = L.layerGroup().addTo(map);
    flightLayerRef.current = L.layerGroup().addTo(map);
    mapRef.current = map;

    const ro = new ResizeObserver(() => map.invalidateSize());
    ro.observe(el);

    return () => {
      ro.disconnect();
      map.remove();
      mapRef.current = null;
      layerGroupRef.current = null;
      geoLayerRef.current = null;
    };
  }, []);

  useEffect(() => {
    const group = layerGroupRef.current;
    if (!group || !geometry) return;
    group.clearLayers();

    const gj = L.geoJSON(geometry as unknown as GeoJSON.GeoJsonObject, {
      style: (feature) => {
        const idx = Number(feature?.properties?.interruption_index ?? 0);
        const col = colorForIndex(idx);
        return { color: col, weight: 1.5, fillColor: col, fillOpacity: 0.22 };
      },
      onEachFeature: (feature, lyr) => {
        const p = feature.properties;
        lyr.on('click', () => setModalFir(p.fir_id));
        lyr.bindTooltip(
          `<div style="font-size:12px;">
            <b>${p.fir_id}</b> (click for 12-month history)<br/>
            Interruption Index: <b>${Number(p.interruption_index).toFixed(1)}</b><br/>
            Cruise Cap Rate: ${Number(p.cruise_cap_rate_pct).toFixed(1)}%<br/>
            Sample Level-Offs: ${p.climb_level_offs_sample} climb / ${p.descent_level_offs_sample} descent
          </div>`,
          { sticky: true }
        );
      },
    }).addTo(group);

    geoLayerRef.current = gj;
  }, [geometry]);

  // Highlight hovered FIR polygon on map when hovering table rows
  useEffect(() => {
    const gj = geoLayerRef.current;
    if (!gj) return;
    gj.eachLayer((lyr) => {
      const path = lyr as L.Path & { feature?: { properties?: { fir_id?: string; interruption_index?: number } } };
      const fid = path.feature?.properties?.fir_id;
      const idx = Number(path.feature?.properties?.interruption_index ?? 0);
      const baseCol = colorForIndex(idx);
      if (hoveredFir && fid === hoveredFir) {
        path.setStyle({
          color: '#0284c7',
          weight: 3.5,
          fillColor: '#0284c7',
          fillOpacity: 0.45,
        });
        path.bringToFront();
      } else {
        path.setStyle({
          color: baseCol,
          weight: 1.5,
          fillColor: baseCol,
          fillOpacity: 0.22,
        });
      }
    });
  }, [hoveredFir]);

  // Overlay selected flight's Actual vs Ideal tracks + level-off markers
  useEffect(() => {
    const map = mapRef.current;
    const flLayer = flightLayerRef.current;
    if (!map || !flLayer) return;
    flLayer.clearLayers();
    if (!flightOverlay) return;

    const actualCoords: L.LatLngExpression[] = flightOverlay.curves.actual
      .filter((p) => p.latitude != null && p.longitude != null)
      .map((p) => [p.latitude!, p.longitude!]);
    const idealCoords: L.LatLngExpression[] = flightOverlay.curves.ideal
      .filter((p) => p.latitude != null && p.longitude != null)
      .map((p) => [p.latitude!, p.longitude!]);

    if (actualCoords.length >= 2) {
      const line = L.polyline(actualCoords, { color: '#7c3aed', weight: 3, opacity: 0.9 }).addTo(flLayer);
      line.bindTooltip(`Actual: ${flightOverlay.summary.callsign} (${flightOverlay.summary.adep} → ${flightOverlay.summary.ades})`);
      map.fitBounds(line.getBounds(), { padding: [26, 26], maxZoom: 7 });
    }
    if (idealCoords.length >= 2) {
      L.polyline(idealCoords, { color: '#059669', weight: 2.5, dashArray: '6 4', opacity: 0.9 }).addTo(flLayer);
    }

    for (const ev of flightOverlay.events) {
      if (ev.latitude == null || ev.longitude == null) continue;
      L.circleMarker([ev.latitude, ev.longitude], {
        radius: 5,
        color: '#ffffff',
        weight: 1.5,
        fillColor: '#dc2626',
        fillOpacity: 1,
      })
        .bindTooltip(`${ev.label} @ FL${ev.flight_level} (${ev.distance_nm} NM)`)
        .addTo(flLayer);
    }
  }, [flightOverlay]);

  return (
    <div className="panel-card" style={{ flex: 1, minHeight: 0 }}>
      <div className="panel-header">
        <div>
          <div className="panel-title">
            <MapPin size={15} color="#dc2626" />
            FIR CCO/CDO &amp; Level-Cap Scorecard
          </div>
          <div className="panel-subtitle">
            Hover any FIR row to highlight on map · Click any FIR to view its 12-month evolution
          </div>
        </div>
        {flightOverlay && onClearFlightOverlay && (
          <button
            className="pill-btn"
            style={{ border: '1px solid var(--bg-border)', fontSize: 11, padding: '3px 8px' }}
            onClick={onClearFlightOverlay}
          >
            Clear {flightOverlay.summary.callsign} Track
          </button>
        )}
      </div>

      <div ref={containerRef} className="map-box" style={{ minHeight: 165, flex: 0.85 }} />

      <div className="table-scroll" style={{ flex: 1 }}>
        <table className="v-table">
          <thead>
            <tr>
              <th title="ECAC Flight Information Region (FIR) or Upper Information Region (UIR) ICAO identifier.">FIR</th>
              <th title="Composite CCO/CDO Interruption Index (0–100): 55% normalized <FL245 level-offs + 45% cruise level-capping rate.">
                Index
              </th>
              <th title="Share of ECAC-to-ECAC flights in this FIR capped ≥20 FL below aerodynamic optimum (FL_opt). Lower is better (0% = no capping).">
                % Capped
              </th>
              <th title="Number of climb level-off events (<FL245) spatially attributed to this FIR in the stratified sample.">
                Climb LO
              </th>
              <th title="Number of descent level-off events (<FL245) spatially attributed to this FIR in the stratified sample.">
                Descent LO
              </th>
              <th title="Sampled level-off events split by altitude band: FL50–120 / FL120–180 / FL180–245.">
                Bands (50-120 / 120-180 / 180-245)
              </th>
            </tr>
          </thead>
          <tbody>
            {firs.slice(0, 40).map((f) => (
              <tr
                key={f.fir_id}
                className={hoveredFir === f.fir_id ? 'selected-row' : ''}
                onMouseEnter={() => setHoveredFir(f.fir_id)}
                onMouseLeave={() => setHoveredFir(null)}
                onClick={() => setModalFir(f.fir_id)}
              >
                <td><b>{f.fir_id}</b></td>
                <td>
                  <span className={`badge ${f.interruption_index >= 55 ? 'badge-bad' : f.interruption_index >= 30 ? 'badge-warn' : 'badge-good'}`}>
                    {f.interruption_index.toFixed(1)}
                  </span>
                </td>
                <td>{f.cruise_cap_rate_pct.toFixed(1)}%</td>
                <td>{f.climb_level_offs_sample}</td>
                <td>{f.descent_level_offs_sample}</td>
                <td style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                  {f.band_fl50_120} / {f.band_fl120_180} / {f.band_fl180_245}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <FIREvolutionModal firId={modalFir} onClose={() => setModalFir(null)} />
    </div>
  );
};
