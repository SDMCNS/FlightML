import React, { useEffect, useRef } from 'react';
import L from 'leaflet';
import 'leaflet/dist/leaflet.css';
import { MapPin } from 'lucide-react';
import type { BoundaryGeometryCollection, FIRGeometryCollection } from '../types';

interface FIRBoundaryMapProps {
  geometry: FIRGeometryCollection | null;
  boundaryGeometry: BoundaryGeometryCollection | null;
  selectedPairId: string | null;
  onSelectPair: (pairId: string) => void;
  selectedFir: string;
}

function getBoundaryColor(classification: string): string {
  if (classification.includes('PRIME')) return '#ef4444';
  if (classification.includes('MEDIUM')) return '#f59e0b';
  if (classification.includes('LIKELY_CROSS_BORDER_FRA')) return '#10b981';
  return '#64748b';
}

export const FIRBoundaryMap: React.FC<FIRBoundaryMapProps> = ({
  geometry,
  boundaryGeometry,
  selectedPairId,
  onSelectPair,
  selectedFir,
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const mapRef = useRef<L.Map | null>(null);
  const geoLayerRef = useRef<L.LayerGroup | null>(null);
  const gatewayLayerRef = useRef<L.LayerGroup | null>(null);

  useEffect(() => {
    if (!containerRef.current) return;
    const el = containerRef.current as HTMLElement & { _leaflet_id?: unknown };
    if (el._leaflet_id) delete el._leaflet_id;

    const map = L.map(el, {
      center: [49.0, 10.0],
      zoom: 4,
      zoomControl: true,
    });

    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
      attribution: '&copy; OpenStreetMap contributors',
      maxZoom: 18,
    }).addTo(map);

    geoLayerRef.current = L.layerGroup().addTo(map);
    gatewayLayerRef.current = L.layerGroup().addTo(map);
    mapRef.current = map;

    const ro = new ResizeObserver(() => {
      map.invalidateSize();
    });
    ro.observe(el);

    return () => {
      ro.disconnect();
      map.remove();
      mapRef.current = null;
      geoLayerRef.current = null;
      gatewayLayerRef.current = null;
    };
  }, []);

  // Render subtle FIR background polygons
  useEffect(() => {
    const map = mapRef.current;
    const geoLayer = geoLayerRef.current;
    if (!map || !geoLayer) return;

    geoLayer.clearLayers();
    if (!geometry || geometry.features.length === 0) return;

    const gj = L.geoJSON(geometry as unknown as GeoJSON.GeoJsonObject, {
      style: (feature) => {
        const role = feature?.properties?.role;
        const isSelected = role === 'selected' && selectedFir !== 'ALL';
        return {
          color: isSelected ? '#0ea5e9' : '#475569',
          weight: isSelected ? 1.5 : 0.75,
          opacity: isSelected ? 0.65 : 0.35,
          fillColor: isSelected ? '#06b6d4' : '#1e293b',
          fillOpacity: isSelected ? 0.14 : 0.05,
        };
      },
      onEachFeature: (feature, layer) => {
        const props = feature.properties || {};
        layer.bindTooltip(`${props.fir_id || 'FIR'}`, { sticky: true });
      },
    }).addTo(geoLayer);

    const bounds = gj.getBounds();
    if (bounds.isValid()) {
      map.fitBounds(bounds, { padding: [24, 24], maxZoom: 6 });
    }
  }, [geometry, selectedFir]);

  // Render color-coded actual shared FIR boundary gateway lines
  useEffect(() => {
    const gatewayLayer = gatewayLayerRef.current;
    if (!gatewayLayer) return;
    gatewayLayer.clearLayers();

    if (!boundaryGeometry || boundaryGeometry.features.length === 0) return;

    // Sort so selected & prime gateways render on top of lower-priority ones
    const sortedFeatures = [...boundaryGeometry.features].sort((a, b) => {
      const aSel = a.properties.pair_id === selectedPairId ? 1 : 0;
      const bSel = b.properties.pair_id === selectedPairId ? 1 : 0;
      if (aSel !== bSel) return aSel - bSel;
      return a.properties.fra_priority_score - b.properties.fra_priority_score;
    });

    L.geoJSON(
      {
        type: 'FeatureCollection',
        features: sortedFeatures,
      } as unknown as GeoJSON.GeoJsonObject,
      {
        style: (feature) => {
          const props = feature?.properties;
          if (!props) return {};
          const isSelected = props.pair_id === selectedPairId;
          const isPrime = props.fra_classification.includes('PRIME');
          const color = isSelected ? '#38bdf8' : getBoundaryColor(props.fra_classification);
          return {
            color,
            weight: isSelected ? 7 : isPrime ? 5 : 3.5,
            opacity: isSelected ? 1 : 0.9,
            lineCap: 'round',
            lineJoin: 'round',
          };
        },
        onEachFeature: (feature, layer) => {
          const p = feature.properties;
          layer.on('click', () => onSelectPair(p.pair_id));
          layer.bindTooltip(
            `<div style="font-size:12px;">
              <b>${p.boundary_pair}</b> (${p.country_a} ↔ ${p.country_b})<br/>
              Crossings: ${Number(p.total_crossings).toLocaleString()}<br/>
              Mean Detour: ${Number(p.mean_detour_nm).toFixed(1)} NM (${Number(p.time_saved_min_per_flight).toFixed(2)} min/flt)<br/>
              FRA-BPI: <b>${Number(p.fra_priority_score).toFixed(1)}</b> · Value: €${(Number(p.cost_saved_eur) / 1e6).toFixed(2)}M/yr
            </div>`,
            { sticky: true }
          );
        },
      }
    ).addTo(gatewayLayer);
  }, [boundaryGeometry, selectedPairId, onSelectPair]);

  return (
    <div className="panel-card" style={{ height: '100%' }}>
      <div className="panel-header">
        <div>
          <div className="panel-title">
            <MapPin size={16} color="#06b6d4" />
            FIR Gateway &amp; Shared Boundary Map
          </div>
          <div className="panel-subtitle">
            Shared FIR borders color-coded by FRA efficiency — click any gateway border to inspect
          </div>
        </div>
      </div>

      <div ref={containerRef} className="map-box" />

      <div className="map-legend">
        <span>
          <span className="legend-dot" style={{ background: '#ef4444' }} />
          Prime Bottleneck Gateway
        </span>
        <span>
          <span className="legend-dot" style={{ background: '#f59e0b' }} />
          Medium Priority Gateway
        </span>
        <span>
          <span className="legend-dot" style={{ background: '#10b981' }} />
          Effectively Cross-Border FRA Gateway
        </span>
        <span>
          <span className="legend-dot" style={{ background: '#38bdf8' }} />
          Selected Gateway
        </span>
      </div>
    </div>
  );
};
