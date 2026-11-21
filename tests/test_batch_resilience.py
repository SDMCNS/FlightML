"""
Unit and integration tests for the Batch Resilience Pre-Generation Engine
and instant loading cache for DME and Radar networks.
"""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from flightml.cli import app
from flightml.eval.batch_resilience import (
    precompute_dme_resilience_batch,
    precompute_radar_resilience_batch,
    run_full_batch_precompute,
)
from flightml.eval.dme_permutations import (
    simulate_dme_permutations,
    save_dme_resilience_analysis,
    load_dme_resilience_analysis,
    has_cached_dme_resilience_analysis,
)
from flightml.eval.radar_permutations import (
    simulate_radar_permutations,
    save_radar_resilience_analysis,
    load_radar_resilience_analysis,
    has_cached_radar_resilience_analysis,
)

runner = CliRunner()


def test_dme_analysis_save_and_load(dataset, tmp_path):
    """Verify that DMEFIRResilienceAnalysis can be pickled to disk and loaded with 100% fidelity."""
    analysis = simulate_dme_permutations(
        dataset=dataset,
        fir_id="EGTTFIR",
        period="202507",
        target_standard="RNAV_5",
        max_permutations=2,
    )
    saved_path = save_dme_resilience_analysis(analysis, output_dir=tmp_path)
    assert saved_path.exists()
    assert saved_path.name == "EGTTFIR_RNAV_5_202507.pkl"

    assert has_cached_dme_resilience_analysis("EGTTFIR", "RNAV_5", "202507", analyses_dir=tmp_path)

    loaded = load_dme_resilience_analysis("EGTTFIR", "RNAV_5", "202507", analyses_dir=tmp_path)
    assert loaded is not None
    assert loaded.fir_id == "EGTTFIR"
    assert loaded.target_standard == "RNAV_5"
    assert loaded.baseline_station_count == analysis.baseline_station_count
    assert len(loaded.permutations) == len(analysis.permutations)
    assert loaded.optimal_permutation is not None
    assert loaded.optimal_permutation.permutation_id == analysis.optimal_permutation.permutation_id


def test_radar_analysis_save_and_load(dataset, tmp_path):
    """Verify that RadarFIRResilienceAnalysis can be pickled to disk and loaded with 100% fidelity."""
    analysis = simulate_radar_permutations(
        dataset=dataset,
        fir_id="EDUUUIR",
        period="202507",
        target_standard="VIEW_1",
        max_permutations=2,
    )
    saved_path = save_radar_resilience_analysis(analysis, output_dir=tmp_path)
    assert saved_path.exists()
    assert saved_path.name == "EDUUUIR_VIEW_1_202507.pkl"

    assert has_cached_radar_resilience_analysis("EDUUUIR", "VIEW_1", "202507", analyses_dir=tmp_path)

    loaded = load_radar_resilience_analysis("EDUUUIR", "VIEW_1", "202507", analyses_dir=tmp_path)
    assert loaded is not None
    assert loaded.fir_id == "EDUUUIR"
    assert loaded.target_standard == "VIEW_1"
    assert loaded.baseline_station_count == analysis.baseline_station_count
    assert len(loaded.permutations) == len(analysis.permutations)
    assert loaded.optimal_permutation is not None
    assert loaded.optimal_permutation.permutation_id == analysis.optimal_permutation.permutation_id


def test_batch_dme_precompute_limited(dataset):
    """Verify that precompute_dme_resilience_batch executes properly with constraints and skips cached tasks."""
    res = precompute_dme_resilience_batch(
        dataset=dataset,
        period="202507",
        standards=["RNAV_5"],
        firs=["EGTTFIR"],
        max_firs=1,
        max_permutations=2,
        force=True,
    )
    assert res["system"] == "DME"
    assert res["computed_count"] >= 1
    assert res["error_count"] == 0

    # Second run without force should skip because it's cached
    res2 = precompute_dme_resilience_batch(
        dataset=dataset,
        period="202507",
        standards=["RNAV_5"],
        firs=["EGTTFIR"],
        max_firs=1,
        max_permutations=2,
        force=False,
    )
    assert res2["skipped_count"] >= 1


def test_batch_radar_precompute_limited(dataset):
    """Verify that precompute_radar_resilience_batch executes properly with constraints and skips cached tasks."""
    res = precompute_radar_resilience_batch(
        dataset=dataset,
        period="202507",
        standards=["VIEW_1"],
        firs=["EDUUUIR"],
        max_firs=1,
        max_permutations=2,
        force=True,
    )
    assert res["system"] == "RADAR"
    assert res["computed_count"] >= 1
    assert res["error_count"] == 0

    # Second run without force should skip because it's cached
    res2 = precompute_radar_resilience_batch(
        dataset=dataset,
        period="202507",
        standards=["VIEW_1"],
        firs=["EDUUUIR"],
        max_firs=1,
        max_permutations=2,
        force=False,
    )
    assert res2["skipped_count"] >= 1


def test_cli_batch_resilience_help():
    """Verify CLI batch-resilience command help output."""
    result = runner.invoke(app, ["batch-resilience", "--help"])
    assert result.exit_code == 0
    assert "Batch pre-generate DME and Radar network resilience" in result.output
    assert "--system" in result.output
    assert "--max-firs" in result.output

