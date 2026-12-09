"""Unit and integration tests for the FRA Stakeholder Value-Add Dashboard API router."""

from __future__ import annotations

from starlette.testclient import TestClient

from flightml.api.app import app

client = TestClient(app)


def test_existing_root_and_summary_untouched():
    """Verify existing FlightML API contracts remain intact."""
    res_root = client.get("/")
    assert res_root.status_code == 200
    assert res_root.json()["service"] == "FlightML API"

    res_sum = client.get("/api/v1/summary")
    assert res_sum.status_code == 200
    assert res_sum.json()["total_flights"] > 0


def test_fra_dashboard_overview():
    res = client.get("/api/v1/fra-dashboard/overview?realization_rate=0.85")
    assert res.status_code == 200
    data = res.json()
    assert data["months_count"] == 12
    assert data["total_boundaries"] > 10
    assert data["total_crossings"] > 1_000_000
    assert data["total_time_saved_hours"] > 0
    assert data["total_fuel_saved_tonnes"] > 0
    assert data["total_co2_mitigated_tonnes"] > 0
    assert data["total_cost_saved_eur"] > 0
    assert data["pure_fra_total_cost_eur"] > data["total_cost_saved_eur"]


def test_fra_dashboard_firs_and_single_fir_filter():
    res_firs = client.get("/api/v1/fra-dashboard/firs")
    assert res_firs.status_code == 200
    firs_data = res_firs.json()
    assert firs_data["count"] > 10
    first_fir = firs_data["firs"][0]
    assert "fir_id" in first_fir
    assert "time_saved_hours_total" in first_fir
    assert "avg_fra_bpi" in first_fir

    # Filter boundaries to LFFF
    res_lfff = client.get("/api/v1/fra-dashboard/boundaries?fir=LFFF&realization_rate=1.0")
    assert res_lfff.status_code == 200
    b_data = res_lfff.json()
    assert b_data["count"] > 0
    for b in b_data["boundaries"]:
        assert "LFFF" in b["fir_a"] or "LFFF" in b["fir_b"]
        assert b["pure_fra"]["cost_saved_eur"] >= b["operational_fra"]["cost_saved_eur"]
        assert b["time_saved_min_per_flight"] >= 0


def test_fra_dashboard_monthly_and_forecast():
    res_b = client.get("/api/v1/fra-dashboard/boundaries?limit=1")
    assert res_b.status_code == 200
    pair_id = res_b.json()["boundaries"][0]["pair_id"]

    res_m = client.get(f"/api/v1/fra-dashboard/boundaries/{pair_id}/monthly?realization_rate=0.85")
    assert res_m.status_code == 200
    m_data = res_m.json()
    assert len(m_data["months"]) == 12
    assert m_data["months"][0]["period"] == "202411"
    assert m_data["months"][-1]["period"] == "202510"

    res_f = client.get(
        f"/api/v1/fra-dashboard/boundaries/{pair_id}/forecast?realization_rate=1.0&traffic_growth_pct=2.5&fuel_regime=shock"
    )
    assert res_f.status_code == 200
    f_data = res_f.json()
    assert set(f_data["horizons"].keys()) == {"1y", "5y", "20y"}
    assert len(f_data["yearly_series"]) == 20
    assert f_data["horizons"]["20y"]["cumulative_cost_saved_eur"] > f_data["horizons"]["5y"]["cumulative_cost_saved_eur"]
    assert f_data["yearly_series"][0]["saf_mandate_pct"] == 2.0
    assert f_data["yearly_series"][-1]["saf_mandate_pct"] == 42.0


def test_fra_dashboard_fir_geometry():
    res_geo = client.get("/api/v1/fra-dashboard/firs/LFFF/geometry")
    assert res_geo.status_code == 200
    geo = res_geo.json()
    assert geo["type"] == "FeatureCollection"
    assert len(geo["features"]) >= 2
    roles = {f["properties"]["role"] for f in geo["features"]}
    assert "selected" in roles
    assert "adjacent" in roles


def test_fra_dashboard_spa_mount():
    res_spa = client.get("/fra-dashboard/")
    assert res_spa.status_code == 200
    assert "FRA Stakeholder Value-Add Assessment" in res_spa.text


def test_fra_dashboard_boundary_gateway_geometries():
    res = client.get("/api/v1/fra-dashboard/boundaries/geometry?limit=25")
    assert res.status_code == 200
    data = res.json()
    assert data["type"] == "FeatureCollection"
    assert data["count"] > 10
    first = data["features"][0]
    assert first["geometry"]["type"] in ("LineString", "MultiLineString")
    assert "pair_id" in first["properties"]
    assert "fra_classification" in first["properties"]


def test_fra_dashboard_countries_and_muac():
    res = client.get("/api/v1/fra-dashboard/countries")
    assert res.status_code == 200
    data = res.json()
    assert data["count"] > 10
    by_name = {c["country"]: c for c in data["countries"]}
    assert "France" in by_name
    assert len(by_name["France"]["per_fir_breakdown"]) >= 1
    assert "Maastricht UAC (MUAC)" in by_name
    muac = by_name["Maastricht UAC (MUAC)"]
    assert muac["is_multinational"] is True
    assert set(muac["firs"]) == {"EBURUIR", "EDVVUIR", "EHAAFIR"}


def test_fra_dashboard_flights_day_and_detail():
    res = client.get("/api/v1/fra-dashboard/flights?date=2025-10-01&min_fl=305&limit=5")
    assert res.status_code == 200
    data = res.json()
    assert data["min_fl"] == 305.0
    assert data["count"] >= 1
    fl = data["flights"][0]
    assert fl["max_actual_fl"] >= 305
    assert fl["fra_applicable"] is True

    detail = client.get(f"/api/v1/fra-dashboard/flights/{fl['period']}/{fl['ectrl_id']}")
    assert detail.status_code == 200
    d = detail.json()
    assert d["flight"]["ectrl_id"] == fl["ectrl_id"]
    assert "planned" in d and "actual" in d and "fra_counterfactual" in d
    assert len(d["actual"]["fir_sequence"]) >= 1

