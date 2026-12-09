"""
Mathematical, Conservation-Law & Edge-Case Stress Tests for the FRA Stakeholder Dashboard.

Verifies closed-form arithmetic, physical/economic conservation invariants across all
empirical ECAC boundaries, TAS inverse-proportionality, Country/MUAC deduplication,
12-month reconciliation, ReFuelEU SAF lifecycle abatement, FL305+ enforcement,
and invalid-input resilience.
"""

from __future__ import annotations

import math
import pytest
from starlette.testclient import TestClient

from flightml.api.app import app
from flightml.api.routers.fra_stakeholder import (
    CO2_PER_KG_FUEL,
    JET_A_PRICE_EUR_PER_KG,
    KG_FUEL_PER_NM_CRUISE,
    _compute_counterfactual_metrics,
)

client = TestClient(app)


def test_worked_example_a_exact_arithmetic():
    """Verify exact closed-form arithmetic for 1,000,000 crossings at 6.0 NM detour, R=0.85, TAS=450."""
    cf = _compute_counterfactual_metrics(
        crossings=1_000_000,
        mean_detour_nm=6.0,
        realization_rate=0.85,
        cruise_tas_kts=450.0,
    )
    assert cf["detour_nm_saved"] == pytest.approx(5_100_000.0, rel=1e-6)
    assert cf["time_saved_min_per_flight"] == pytest.approx(0.68, abs=1e-3)
    assert cf["time_saved_hours_total"] == pytest.approx(11_333.3, abs=0.5)
    assert cf["fuel_saved_tonnes"] == pytest.approx(16_320.0, rel=1e-5)
    assert cf["co2_mitigated_tonnes"] == pytest.approx(16_320.0 * 3.16, abs=0.5)
    assert cf["cost_saved_eur"] == pytest.approx(16_320_000.0 * 0.6421, abs=1.0)


def test_conservation_laws_across_all_empirical_boundaries():
    """Every single empirical boundary must satisfy fuel, CO2, cost, time, and counterfactual invariants."""
    res = client.get("/api/v1/fra-dashboard/boundaries?limit=500&realization_rate=0.85&cruise_tas_kts=450")
    assert res.status_code == 200
    boundaries = res.json()["boundaries"]
    assert len(boundaries) > 100

    for b in boundaries:
        # Non-negativity & finiteness
        for key in (
            "total_crossings",
            "mean_detour_nm",
            "detour_nm_saved",
            "fuel_saved_tonnes",
            "co2_mitigated_tonnes",
            "cost_saved_eur",
            "time_saved_min_per_flight",
            "time_saved_hours_total",
        ):
            val = b[key]
            assert math.isfinite(val) and val >= 0.0, f"{b['pair_id']} invalid {key}={val}"

        # Physical/economic conservation
        assert b["co2_mitigated_tonnes"] == pytest.approx(b["fuel_saved_tonnes"] * CO2_PER_KG_FUEL, abs=0.5)
        assert b["cost_saved_eur"] == pytest.approx(
            b["fuel_saved_tonnes"] * 1000.0 * JET_A_PRICE_EUR_PER_KG, abs=150.0
        )
        assert b["time_saved_hours_total"] == pytest.approx(b["detour_nm_saved"] / 450.0, abs=1.0)

        # Pure (R=1.0) >= Operational (R=0.85) and exact gap
        assert b["pure_fra"]["cost_saved_eur"] >= b["operational_fra"]["cost_saved_eur"]
        assert b["operational_gap_eur"] == pytest.approx(
            b["pure_fra"]["cost_saved_eur"] - b["operational_fra"]["cost_saved_eur"], abs=1.0
        )


def test_tas_inverse_proportionality_and_fuel_invariance():
    """Doubling Cruise TAS must halve time saved while leaving fuel, CO2, and EUR unchanged."""
    r_slow = client.get("/api/v1/fra-dashboard/overview?realization_rate=0.85&cruise_tas_kts=250").json()
    r_fast = client.get("/api/v1/fra-dashboard/overview?realization_rate=0.85&cruise_tas_kts=500").json()

    assert r_slow["total_time_saved_hours"] == pytest.approx(2.0 * r_fast["total_time_saved_hours"], rel=1e-3)
    assert r_slow["total_fuel_saved_tonnes"] == pytest.approx(r_fast["total_fuel_saved_tonnes"], rel=1e-6)
    assert r_slow["total_co2_mitigated_tonnes"] == pytest.approx(r_fast["total_co2_mitigated_tonnes"], rel=1e-6)
    assert r_slow["total_cost_saved_eur"] == pytest.approx(r_fast["total_cost_saved_eur"], rel=1e-6)


def test_parameter_sweep_monotonicity():
    """Sweep realization_rate and verify strict linear scaling of economic & environmental outputs."""
    rates = [0.5, 0.7, 0.85, 1.0]
    costs = []
    for r in rates:
        ov = client.get(f"/api/v1/fra-dashboard/overview?realization_rate={r}&cruise_tas_kts=450").json()
        costs.append(ov["total_cost_saved_eur"])

    assert costs == sorted(costs)
    # Linear scaling: cost(1.0) == 2 * cost(0.5)
    assert costs[-1] == pytest.approx(2.0 * costs[0], rel=1e-3)


def test_overview_and_country_border_deduplication():
    """Overview totals must equal sum of ALL boundaries; country totals must never double-count shared borders."""
    ov = client.get("/api/v1/fra-dashboard/overview?realization_rate=0.85").json()
    all_b = client.get("/api/v1/fra-dashboard/boundaries?limit=500&realization_rate=0.85").json()["boundaries"]

    assert ov["total_boundaries"] == len(all_b)
    assert ov["total_crossings"] == sum(b["total_crossings"] for b in all_b)
    assert ov["total_cost_saved_eur"] == pytest.approx(sum(b["cost_saved_eur"] for b in all_b), rel=1e-4)

    # Check Country unified calculation vs /boundaries?country=...
    countries = client.get("/api/v1/fra-dashboard/countries?realization_rate=0.85").json()["countries"]
    for c_obj in countries[:8]:
        c_name = c_obj["country"]
        c_boundaries = client.get(
            f"/api/v1/fra-dashboard/boundaries?country={c_name}&limit=500&realization_rate=0.85"
        ).json()["boundaries"]
        assert c_obj["interface_count"] == len(c_boundaries)
        assert c_obj["cost_saved_eur"] == pytest.approx(sum(b["cost_saved_eur"] for b in c_boundaries), abs=10.0)


def test_monthly_reconciliation_against_annual_total():
    """Sum of 12 monthly slices for ALL must match the annualized overview total."""
    ov = client.get("/api/v1/fra-dashboard/overview?realization_rate=0.85").json()
    monthly = client.get("/api/v1/fra-dashboard/boundaries/ALL/monthly?realization_rate=0.85").json()["months"]
    assert len(monthly) == 12
    # Overview filters min_crossings=1000 across 12m, while ALL monthly sums all cached cross-border rows (>=500/mo),
    # so monthly sum must be >= overview and within ~2%
    m_cost = sum(m["cost_saved_eur"] for m in monthly)
    assert m_cost >= ov["total_cost_saved_eur"] * 0.99
    assert m_cost <= ov["total_cost_saved_eur"] * 1.05


def test_forecast_zero_growth_and_saf_lifecycle_math():
    """Verify exact 20x linearity under 0% growth + constant fuel, plus ReFuelEU SAF lifecycle abatement."""
    f_zero = client.get(
        "/api/v1/fra-dashboard/boundaries/ALL/forecast?realization_rate=0.85&traffic_growth_pct=0.0&fuel_regime=constant"
    ).json()
    h1 = f_zero["horizons"]["1y"]
    h20 = f_zero["horizons"]["20y"]

    assert h20["cumulative_time_saved_hours"] == pytest.approx(20.0 * h1["cumulative_time_saved_hours"], rel=1e-3)
    assert h20["cumulative_fuel_saved_tonnes"] == pytest.approx(20.0 * h1["cumulative_fuel_saved_tonnes"], rel=1e-3)
    assert h20["cumulative_co2_gross_tonnes"] == pytest.approx(20.0 * h1["cumulative_co2_gross_tonnes"], rel=1e-3)
    assert h20["cumulative_cost_saved_eur"] == pytest.approx(20.0 * h1["cumulative_cost_saved_eur"], rel=1e-4)

    # Check Year 1 (2% SAF -> 0.984) and Year 20 (42% SAF -> 0.664) net/gross ratios
    y1 = f_zero["yearly_series"][0]
    y20 = f_zero["yearly_series"][19]
    assert y1["saf_mandate_pct"] == 2.0
    assert y20["saf_mandate_pct"] == 42.0
    assert y1["annual_co2_net_tonnes"] / y1["annual_co2_gross_tonnes"] == pytest.approx(1.0 - 0.80 * 0.02, rel=1e-3)
    assert y20["annual_co2_net_tonnes"] / y20["annual_co2_gross_tonnes"] == pytest.approx(1.0 - 0.80 * 0.42, rel=1e-3)

    # Check fuel regime ordering at 20y
    regimes = h20["cumulative_cost_all_regimes_eur"]
    assert regimes["constant"] < regimes["optimistic"] < regimes["median"] < regimes["shock"]


def test_single_flight_fl305_and_planned_actual_fra_math():
    """Verify FL305+ filtering and exact single-flight Planned vs Actual vs FRA calculations."""
    res = client.get("/api/v1/fra-dashboard/flights?date=2025-07-15&country=France&min_fl=305&limit=5")
    assert res.status_code == 200
    flights = res.json()["flights"]
    assert len(flights) >= 1
    for fl in flights:
        assert fl["max_actual_fl"] >= 305
        assert fl["fra_applicable"] is True

    fl0 = flights[0]
    d = client.get(
        f"/api/v1/fra-dashboard/flights/{fl0['period']}/{fl0['ectrl_id']}?realization_rate=0.85&cruise_tas_kts=450"
    ).json()
    cf = d["fra_counterfactual"]
    actual_nm = d["actual"]["distance_nm"]
    gcd_nm = cf["gcd_nm"]

    expected_excess = max(0.0, actual_nm - gcd_nm)
    expected_saved_nm = expected_excess * 0.85
    assert cf["excess_vs_gcd_nm"] == pytest.approx(expected_excess, abs=0.2)
    assert cf["fra_distance_saved_nm"] == pytest.approx(expected_saved_nm, abs=0.2)
    assert cf["fra_ideal_distance_nm"] == pytest.approx(max(gcd_nm, actual_nm - expected_saved_nm), abs=0.2)
    assert cf["fra_fuel_saved_kg"] == pytest.approx(expected_saved_nm * KG_FUEL_PER_NM_CRUISE, abs=1.0)
    assert cf["fra_co2_saved_kg"] == pytest.approx(cf["fra_fuel_saved_kg"] * CO2_PER_KG_FUEL, abs=2.0)
    assert cf["fra_cost_saved_eur"] == pytest.approx(cf["fra_fuel_saved_kg"] * JET_A_PRICE_EUR_PER_KG, abs=1.0)
    assert cf["fra_time_saved_min"] == pytest.approx((expected_saved_nm / 450.0) * 60.0, abs=0.05)


def test_error_handling_and_edge_cases():
    """Verify invalid dates, invalid fuel regimes, and missing IDs return clean 4xx errors."""
    assert client.get("/api/v1/fra-dashboard/flights?date=not-a-date").status_code == 400
    assert client.get("/api/v1/fra-dashboard/flights?date=2023-01-01").status_code == 400
    assert client.get("/api/v1/fra-dashboard/boundaries/ALL/forecast?fuel_regime=invalid").status_code == 400
    assert client.get("/api/v1/fra-dashboard/boundaries/NO_SUCH_PAIR/monthly").status_code == 404
    assert client.get("/api/v1/fra-dashboard/flights/202510/999999999").status_code == 404
