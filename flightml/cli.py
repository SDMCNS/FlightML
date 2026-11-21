from __future__ import annotations

from typing import Optional, Any
from pathlib import Path
import pandas as pd
import typer
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import (
    Progress,
    SpinnerColumn,
    TextColumn,
    BarColumn,
    TaskProgressColumn,
    TimeRemainingColumn,
    TimeElapsedColumn,
    MofNCompleteColumn,
)
import uvicorn

from flightml.data.dataset import FlightDataset
from flightml.data.parquet_converter import convert_all
from flightml.geo.fir_engine import FIREngine
from flightml.geo.trajectory import analyze_trajectory
from flightml.weather.metar_client import MetarClient
from flightml.weather.wind_calc import find_optimal_runways
from flightml.weather.delay_weather import analyze_delayed_flight_weather
from flightml.models.delay_predictor import DelayPredictor, MODEL_DIR
from flightml.models.reactionary_delay import ReactionaryDelayAnalyzer
from flightml.models.gnn_delay import AirportGraphDelayModel
from flightml.features.sector_bottlenecks import analyze_fir_bottlenecks
from flightml.eval.diagnostics import diagnose_flight_bottlenecks
from flightml.eval.fuel_carbon import compute_flight_fuel_and_emissions
from flightml.eval.flight_twins import compare_twin_flights, render_twin_comparison_map
from flightml.models.airline_stress import stress_test_airline
from flightml.sim.what_if import simulate_turnaround_mitigation, simulate_runway_weather_scenario
from flightml.sim.gdp_optimizer import optimize_ground_delay_program
from flightml.viz.map_builder import create_trajectory_map
from flightml.eval.macro_comparison import compare_aviation_periods
from flightml.eval.longitudinal import LongitudinalEngine
from flightml.models.airspace_forecaster import AirspaceForecaster
from flightml.eval.airline_economics import AirlineEconomicsEngine
from flightml.models.delay_contagion_graph import DelayContagionGraphEngine
from flightml.eval.cdo_analyzer import (
    analyze_cdo_descent,
    analyze_cco_climb,
    analyze_vertical_profile_efficiency,
)
from flightml.eval.pru_kpis import (
    compute_flight_pru_kpis,
    analyze_network_level_capping,
)
from flightml.geo.fra_analyzer import (
    analyze_flight_fra_adherence,
    compare_fra_evolution,
)
from flightml.features.radio_workload import estimate_airport_and_sector_radio_workload
from flightml.eval.crco_economics import (
    compute_flight_crco_charges,
    detect_route_charge_avoidance,
)
from flightml.geo.conflict_scanner import (
    scan_airspace_proximity_events,
    compute_sector_complexity_index,
)
from flightml.weather.runway_safety import assess_flight_runway_safety
from flightml.eval.contrail_climate import analyze_flight_wind_and_contrails
from flightml.eval.eco_route_optimizer import optimize_eco_minimal_contrail_trajectory
from flightml.sim.tail_swap_optimizer import optimize_hub_tail_swaps
from flightml.eval.multi_level_kpis import get_dataset_date_bounds
from flightml.data.archive_ingest import EurocontrolArchiveIngestor, list_available_periods
from flightml.weather.network_weather_impact import analyze_network_weather_impact
from flightml.geo.airac_diff import compare_airac_cycles
from flightml.eval.recurring_series import analyze_recurring_flight_series
from flightml.features.fir_saturation import (
    calculate_fir_hourly_saturation,
    calculate_flight_fir_dwell_inefficiency,
)
from flightml.features.aua_saturation import (
    calculate_aua_hourly_saturation,
    calculate_flight_aua_dwell_inefficiency,
)
from flightml.eval.surface_taxi import (
    analyze_airport_taxi_out_performance,
    analyze_flight_taxi_out,
)
from flightml.eval.jet_fuel_prices import (
    get_all_weekly_fuel_prices_df,
    get_weekly_fuel_price,
)
from flightml.geo.fra_boundary_engine import (
    analyze_fir_boundary_inefficiencies,
    get_boundary_detail,
    get_worst_flights_for_boundary,
    calculate_fra_long_term_forecast,
)

app = typer.Typer(
    name="flightml",
    help="FlightML: Global Aviation Network Intelligence, 4D Trajectory ML & Weather Fusion",
    add_completion=False,
)
console = Console()


def _output_json(obj: Any) -> None:
    """Print formatted JSON to stdout for CLI --json support."""
    import json
    from dataclasses import asdict, is_dataclass
    import pandas as pd

    def default_serializer(o: Any) -> Any:
        if isinstance(o, pd.DataFrame):
            return o.to_dict(orient="records")
        if is_dataclass(o) and not isinstance(o, type):
            return asdict(o)
        if hasattr(o, "to_dict") and callable(getattr(o, "to_dict")):
            return o.to_dict()
        return str(o)

    if isinstance(obj, pd.DataFrame):
        data = obj.to_dict(orient="records")
    elif is_dataclass(obj) and not isinstance(obj, type):
        data = asdict(obj)
    elif hasattr(obj, "to_dict") and callable(getattr(obj, "to_dict")):
        data = obj.to_dict()
    else:
        data = obj

    print(json.dumps(data, indent=2, default=default_serializer))


@app.command("summary")
def summary_cmd() -> None:
    """Display comprehensive dataset summary metrics."""
    with console.status("[cyan]Loading dataset metrics via DuckDB..."):
        ds = FlightDataset()
        stats = ds.get_summary()

    table = Table(title="✈️  FlightML Dataset Overview", header_style="bold magenta")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Total Processed Flights", f"{stats['total_flights']:,}")
    table.add_row("Unique Aircraft Operators", f"{stats['total_operators']:,}")
    table.add_row("Origin Airports (ADEP)", f"{stats['unique_dep_airports']:,}")
    table.add_row("Destination Airports (ADES)", f"{stats['unique_arr_airports']:,}")
    table.add_row("Date Coverage", stats["date_range"])
    table.add_row("Mean Departure Delay", f"{stats['avg_dep_delay_min']} min")
    table.add_row("Mean Arrival Delay", f"{stats['avg_arr_delay_min']} min")
    table.add_row("Airports Catalog", f"{stats['airports_catalog']:,}")
    table.add_row("Runways Catalog", f"{stats['runways_catalog']:,}")
    table.add_row("FIR Airspaces Catalog", f"{stats['fir_airspaces']:,}")

    console.print(table)


@app.command("convert")
def convert_cmd(
    include_trajectories: bool = typer.Option(
        True, "--include-trajectories", "-t", help="Convert large 4D trajectory CSVs"
    )
) -> None:
    """Convert CSV datasets to high-speed compressed Apache Parquet."""
    console.print("[bold yellow]Starting High-Speed Parquet Conversion...[/bold yellow]")
    convert_all(include_trajectories=include_trajectories)
    console.print("[bold green]Conversion completed successfully![/bold green]")


@app.command("top-airports")
def top_airports_cmd(
    limit: int = typer.Option(10, "--limit", "-l", help="Number of airports to show")
) -> None:
    """List busiest airports by departures and average delay."""
    ds = FlightDataset()
    df = ds.get_top_airports(limit=limit)

    table = Table(title=f"Top {limit} Busiest Airports (Departures)", header_style="bold cyan")
    table.add_column("ICAO", style="bold")
    table.add_column("Name", style="white")
    table.add_column("City", style="dim")
    table.add_column("Country", style="dim")
    table.add_column("Departures", justify="right", style="green")
    table.add_column("Avg Dep Delay", justify="right", style="yellow")

    for _, row in df.iterrows():
        table.add_row(
            row["ident"],
            str(row["name"]),
            str(row["municipality"]),
            str(row["iso_country"]),
            f"{row['departure_count']:,}",
            f"{row['avg_dep_delay_min']} min",
        )
    console.print(table)


@app.command("top-delays")
def top_delays_cmd(
    limit: int = typer.Option(10, "--limit", "-l", help="Number of routes to show"),
    min_flights: int = typer.Option(50, "--min-flights", "-m", help="Minimum flight threshold"),
) -> None:
    """Identify network routes with the worst average arrival delays."""
    ds = FlightDataset()
    df = ds.get_top_delayed_routes(min_flights=min_flights, limit=limit)

    table = Table(title=f"Worst Delayed Corridors (min {min_flights} flights)", header_style="bold red")
    table.add_column("ADEP", style="bold cyan")
    table.add_column("ADES", style="bold cyan")
    table.add_column("Flights", justify="right")
    table.add_column("Avg Dep Delay", justify="right", style="yellow")
    table.add_column("Avg Arr Delay", justify="right", style="bold red")
    table.add_column("Avg Dist (nm)", justify="right")

    for _, row in df.iterrows():
        table.add_row(
            row["adep"],
            row["ades"],
            str(row["flight_count"]),
            f"{row['avg_dep_delay']} min",
            f"{row['avg_arr_delay']} min",
            f"{row['avg_distance_nm']} nm",
        )
    console.print(table)


@app.command("trajectory")
def trajectory_cmd(
    ectrl_id: int = typer.Argument(..., help="ECTRL ID of the flight to analyze")
) -> None:
    """Analyze 4D trajectory, path extension ratio, and holding loops."""
    ds = FlightDataset()
    fl = ds.get_flight(ectrl_id)
    if not fl:
        console.print(f"[red]Flight with ECTRL ID {ectrl_id} not found![/red]")
        raise typer.Exit(code=1)

    trajs = ds.get_trajectory(ectrl_id)
    metrics = analyze_trajectory(trajs["actual"], trajs["planned"])

    console.print(f"\n[bold green]Flight Analysis:[/bold green] ECTRL {ectrl_id}")
    console.print(f"Route: [cyan]{fl['adep']}[/cyan] -> [cyan]{fl['ades']}[/cyan] | Operator: [magenta]{fl['ac_operator']}[/magenta] | Aircraft: [yellow]{fl['ac_type']}[/yellow]")
    console.print(f"Off-block Delay: [yellow]{fl['dep_delay_min']} min[/yellow] | Arrival Delay: [yellow]{fl['arr_delay_min']} min[/yellow]")

    table = Table(title="Trajectory Performance Metrics", header_style="bold blue")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Actual Distance Flown", f"{metrics.actual_distance_nm:.1f} nm")
    table.add_row("Planned Distance", f"{metrics.planned_distance_nm:.1f} nm")
    table.add_row("Great Circle Distance", f"{metrics.great_circle_distance_nm:.1f} nm")
    table.add_row("Horizontal Inefficiency Ratio", f"{metrics.horizontal_extension_ratio:.3f}x")
    table.add_row("Max Vertical Deviation", f"{metrics.max_vertical_deviation_fl:.0f} FL")
    table.add_row("Holding Patterns Detected", str(len(metrics.holding_events)))
    table.add_row("Total Holding Duration", f"{metrics.total_holding_duration_min:.1f} min")

    console.print(table)

    if metrics.holding_events:
        h_table = Table(title="Detected Airborne Holding Loops", header_style="bold yellow")
        h_table.add_column("Start Time")
        h_table.add_column("End Time")
        h_table.add_column("Duration")
        h_table.add_column("Center Lat / Lon")
        h_table.add_column("Flight Level")

        for h in metrics.holding_events:
            h_table.add_row(
                h.start_time,
                h.end_time,
                f"{h.duration_min:.1f} min",
                f"{h.center_lat:.3f}, {h.center_lon:.3f}",
                f"FL{h.flight_level:.0f}",
            )
        console.print(h_table)


@app.command("diagnose")
def diagnose_cmd(
    ectrl_id: int = typer.Argument(..., help="ECTRL ID of the flight to diagnose")
) -> None:
    """Diagnose multi-factor root causes of flight delay (Reactionary, Weather, Holding, Ground)."""
    ds = FlightDataset()
    client = MetarClient()
    with console.status("[cyan]Running multi-modal delay diagnostic engine..."):
        diag = diagnose_flight_bottlenecks(ds, client, ectrl_id)

    console.print(f"\n[bold]Flight Delay Diagnostic Report:[/bold] ECTRL {ectrl_id} ({diag.ac_operator} - {diag.ac_reg})")
    console.print(f"Route: [cyan]{diag.adep}[/cyan] -> [cyan]{diag.ades}[/cyan]")
    console.print(f"Total Arrival Delay: [bold yellow]{diag.total_arr_delay_min} mins[/bold yellow] | Departure Delay: [yellow]{diag.total_dep_delay_min} mins[/yellow]")

    table = Table(title="Delay Root Cause Decomposition", header_style="bold magenta")
    table.add_column("Factor", style="cyan")
    table.add_column("Impact", style="yellow")

    table.add_row("Reactionary Delay (Inbound Tail)", f"{diag.reactionary_delay_min} mins")
    table.add_row("Airborne Holding Delay", f"{diag.holding_delay_min} mins")
    table.add_row("Weather Attribution", diag.weather_attribution)
    table.add_row("Primary Bottleneck Factor", f"[bold red]{diag.primary_bottleneck_factor}[/bold red]")

    console.print(table)
    console.print(f"\n[bold green]Actionable Mitigation Recommendation:[/bold green]")
    console.print(f"[white]{diag.mitigation_recommendation}[/white]\n")


@app.command("bottlenecks")
def bottlenecks_cmd(
    limit: int = typer.Option(10, "--limit", "-l", help="Number of FIR sectors to show")
) -> None:
    """Identify the most congested Flight Information Region (FIR) airspaces."""
    ds = FlightDataset()
    with console.status("[cyan]Analyzing European FIR traffic density and waypoint traversals..."):
        df = analyze_fir_bottlenecks(ds, limit=limit)

    table = Table(title=f"Top {limit} Congested European Airspace Sectors", header_style="bold red")
    table.add_column("Airspace ID (FIR)", style="bold cyan")
    table.add_column("Unique Flights", justify="right", style="green")
    table.add_column("Waypoint Density", justify="right", style="yellow")
    table.add_column("Vertical Strata (FL)", justify="center", style="dim")

    for _, row in df.iterrows():
        table.add_row(
            str(row["airspace_id"]),
            f"{int(row['unique_flights']):,}",
            f"{int(row['waypoint_traversals']):,}",
            f"FL{int(row['min_fl'])} - FL{int(row['max_fl'])}",
        )
    console.print(table)


@app.command("train-gnn")
def train_gnn_cmd(
    epochs: int = typer.Option(40, "--epochs", "-e", help="Training epochs"),
    top_n: int = typer.Option(20, "--top-n", "-n", help="Top airports to include in graph"),
) -> None:
    """Train the Spatio-Temporal Graph Neural Network (ST-GNN) on airport network graph."""
    ds = FlightDataset()
    model = AirportGraphDelayModel(top_n_airports=top_n)
    console.print(f"[bold cyan]Constructing airport network graph for top {top_n} hubs...[/bold cyan]")
    with console.status(f"[cyan]Training PyTorch ST-GNN on {model.device}..."):
        res = model.train_baseline(ds, epochs=epochs)

    console.print(f"[bold green]✓ ST-GNN Training Complete![/bold green]")
    console.print(f"Device: [cyan]{res['device']}[/cyan] | Final MSE Loss: [yellow]{res['final_loss']}[/yellow] across {res['epochs']} epochs")


@app.command("map")
def map_cmd(
    ectrl_id: int = typer.Argument(..., help="ECTRL ID of the flight to visualize"),
    output: str = typer.Option(None, "--output", "-o", help="Path to save HTML map"),
) -> None:
    """Generate interactive 4D trajectory HTML map with holding stacks (unblocked tiles)."""
    ds = FlightDataset()
    fl = ds.get_flight(ectrl_id)
    if not fl:
        console.print(f"[red]Flight with ECTRL ID {ectrl_id} not found![/red]")
        raise typer.Exit(code=1)

    trajs = ds.get_trajectory(ectrl_id)
    out_file = output or f"flight_{ectrl_id}_map.html"
    create_trajectory_map(fl, trajs["actual"], trajs["planned"], output_html_path=out_file)
    console.print(f"[bold green]Interactive trajectory map created:[/bold green] [cyan]{out_file}[/cyan]")


@app.command("weather-delayed")
def weather_delayed_cmd(
    ectrl_id: int = typer.Argument(..., help="ECTRL ID of delayed flight")
) -> None:
    """Fetch on-demand IEM METAR weather and attribute delay root cause."""
    ds = FlightDataset()
    client = MetarClient()
    with console.status("[cyan]Retrieving on-demand METAR observations via IEM..."):
        res = analyze_delayed_flight_weather(ds, client, ectrl_id)

    if "error" in res:
        console.print(f"[red]{res['error']}[/red]")
        raise typer.Exit(code=1)

    console.print(f"\n[bold]Delayed Flight Weather Analysis:[/bold] ECTRL {ectrl_id}")
    console.print(f"Route: [cyan]{res['adep']}[/cyan] -> [cyan]{res['ades']}[/cyan] | Arr Delay: [yellow]{res['arr_delay_min']} min[/yellow]")

    if res["adverse_weather_detected"]:
        console.print("[bold red]⚠️ Adverse Weather Detected at Aerodromes:[/bold red]")
        for reason in res["weather_attribution_reasons"]:
            console.print(f" - [red]{reason}[/red]")
    else:
        console.print("[bold green]✓ Normal weather observed at endpoints (likely non-weather delay).[/bold green]")

    if res["arr_metar"]:
        console.print(f"Destination METAR ({res['ades']}): [dim]{res['arr_metar']['raw_metar']}[/dim]")


@app.command("reactionary")
def reactionary_cmd(
    operator: str = typer.Option(None, "--operator", "-op", help="Filter by airline (e.g. RYR, BAW, DLH)"),
    start: str = typer.Option("2016-11-01", "--start", help="Start date (YYYY-MM-DD)"),
    end: str = typer.Option("2016-11-04", "--end", help="End date (YYYY-MM-DD)"),
) -> None:
    """Analyze aircraft tail rotations and reactionary delay propagation."""
    ds = FlightDataset()
    analyzer = ReactionaryDelayAnalyzer(ds)
    with console.status("[cyan]Analyzing aircraft rotations and turnaround delay propagation..."):
        res = analyzer.compute_network_reactionary_multiplier(operator=operator, date_start=start, date_end=end)

    if "error" in res:
        console.print(f"[red]{res['error']}[/red]")
        raise typer.Exit(code=1)

    title = f"Reactionary Delay Analysis ({operator.upper() if operator else 'All Carriers'})"
    table = Table(title=title, header_style="bold magenta")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Turnarounds Analyzed", f"{res['total_turnarounds_analyzed']:,}")
    table.add_row("Reactionary Incidents", f"{res['reactionary_delay_incidents']:,}")
    table.add_row("Reactionary Incident Rate", f"{res['reactionary_incident_rate']}%")
    table.add_row("Total Inbound Delay", f"{res['total_incoming_delay_min']:,} min")
    table.add_row("Propagated Downstream Delay", f"{res['total_propagated_delay_min']:,} min")
    table.add_row("Ground Buffer Absorbed Delay", f"{res['total_absorbed_delay_min']:,} min")
    table.add_row("Delay Propagation Ratio", f"{res['delay_propagation_ratio'] * 100:.1f}%")
    table.add_row("Buffer Absorption Rate", f"{res['ground_buffer_absorption_rate'] * 100:.1f}%")

    console.print(table)


@app.command("weather-winds")
def weather_winds_cmd(
    airport: str = typer.Option(..., "--airport", "-a", help="Airport ICAO code"),
    wind_dir: float = typer.Option(..., "--wind-dir", "-d", help="Wind direction in degrees (0-360)"),
    wind_speed: float = typer.Option(..., "--wind-speed", "-s", help="Wind speed in knots"),
    gust: float = typer.Option(None, "--gust", "-g", help="Wind gust in knots"),
) -> None:
    """Calculate crosswinds and determine optimal active runways."""
    ds = FlightDataset()
    airport = airport.upper()
    runways_df = ds.query("SELECT * FROM raw_runways WHERE airport_ident = ?", [airport])
    if runways_df.empty:
        console.print(f"[red]No runways cataloged for {airport}![/red]")
        raise typer.Exit(code=1)

    candidates = find_optimal_runways(runways_df.to_dict(orient="records"), wind_dir, wind_speed, gust)

    table = Table(title=f"Runway Wind Impact for {airport} (Winds: {wind_dir:.0f}° @ {wind_speed:.0f} kts)", header_style="bold cyan")
    table.add_column("Runway", style="bold")
    table.add_column("Heading", justify="right")
    table.add_column("Crosswind", justify="right")
    table.add_column("Side")
    table.add_column("Head/Tailwind", justify="right")
    table.add_column("Status", justify="center")

    for c in candidates:
        cw_color = "red" if c.crosswind_limit_exceeded else "yellow" if c.crosswind_kts > 15 else "green"
        status = "[red]EXCEEDED[/red]" if (c.crosswind_limit_exceeded or c.tailwind_limit_exceeded) else "[green]ACCEPTABLE[/green]"
        hw_desc = f"[red]{c.tailwind_kts:.1f} kts Tailwind[/red]" if c.is_tailwind else f"[green]{c.headwind_kts:.1f} kts Headwind[/green]"

        table.add_row(
            c.runway_ident,
            f"{c.runway_heading_deg:.0f}°",
            f"[{cw_color}]{c.crosswind_kts:.1f} kts[/{cw_color}]",
            c.crosswind_side,
            hw_desc,
            status,
        )
    console.print(table)


@app.command("fir-locate")
def fir_locate_cmd(
    lat: float = typer.Option(..., "--lat", help="Latitude in decimal degrees"),
    lon: float = typer.Option(..., "--lon", help="Longitude in decimal degrees"),
    flight_level: float = typer.Option(350.0, "--fl", help="Flight Level (default: 350)"),
) -> None:
    """Identify which FIR airspace sector contains a given 3D coordinate."""
    engine = FIREngine()
    firs = engine.locate_fir(lat, lon, flight_level)
    if firs:
        console.print(f"[green]Coordinate ({lat:.4f}, {lon:.4f}) at FL{flight_level:.0f} is inside:[/green] [bold cyan]{', '.join(firs)}[/bold cyan]")
    else:
        console.print(f"[yellow]No enclosing FIR boundary found for ({lat:.4f}, {lon:.4f}) at FL{flight_level:.0f}.[/yellow]")


@app.command("predict-delay")
def predict_delay_cmd(
    adep: str = typer.Option(..., "--adep", help="Departure airport ICAO"),
    ades: str = typer.Option(..., "--ades", help="Destination airport ICAO"),
    operator: str = typer.Option("BAW", "--operator", help="Airline operator ICAO"),
    market_segment: str = typer.Option("Traditional Scheduled", "--segment"),
    requested_fl: float = typer.Option(350.0, "--fl", help="Cruising flight level"),
    distance: float = typer.Option(3400.0, "--dist", help="Distance in nautical miles"),
    hour: int = typer.Option(10, "--hour", help="Departure hour (0-23)"),
    dayofweek: int = typer.Option(2, "--dow", help="Day of week (0-6)"),
) -> None:
    """Predict flight delay using trained gradient-boosted ML model."""
    model_path = MODEL_DIR / "arr_delay_min_model.pkl"
    if model_path.exists():
        predictor = DelayPredictor.load(model_path)
    else:
        with console.status("[cyan]Training baseline delay model..."):
            ds = FlightDataset()
            predictor = DelayPredictor()
            df = predictor.prepare_data(ds, sample_size=40000)
            predictor.train(df)
            predictor.save(model_path)

    pred = predictor.predict({
        "adep": adep.upper(),
        "ades": ades.upper(),
        "ac_operator": operator.upper(),
        "market_segment": market_segment,
        "requested_fl": requested_fl,
        "actual_distance_nm": distance,
        "dep_hour": hour,
        "dep_dayofweek": dayofweek,
        "filed_air_time_min": (distance / 450.0) * 60.0,
    })

    risk = "HIGH" if pred > 15 else "MODERATE" if pred > 5 else "LOW"
    risk_color = "red" if risk == "HIGH" else "yellow" if risk == "MODERATE" else "green"

    console.print(f"\n[bold]Flight Delay Prediction:[/bold] [cyan]{adep.upper()}[/cyan] -> [cyan]{ades.upper()}[/cyan] ({operator.upper()})")
    console.print(f"Predicted Arrival Delay: [bold {risk_color}]{pred} minutes[/bold {risk_color}]")
    console.print(f"Operational Risk Level: [{risk_color}]{risk}[/{risk_color}]")


@app.command("fuel-impact")
def fuel_impact_cmd(
    ectrl_id: int = typer.Argument(..., help="ECTRL ID of the flight to evaluate"),
    period: str = typer.Option("201611", "--period", "-P", help="Eurocontrol dataset period (e.g. 201611, 202510)"),
    price_per_kg: float | None = typer.Option(None, "--price", "-p", help="Fuel price per kg in EUR (defaults to official EIA weekly spot price in EUR for flight date)"),
) -> None:
    """Calculate excess fuel burn, CO2 emissions, and Euro (€) financial penalty from holdings and detour."""
    ds = FlightDataset(period=period)
    with console.status("[cyan]Computing flight trajectory fuel burn and carbon metrics..."):
        impact = compute_flight_fuel_and_emissions(ds, ectrl_id, fuel_price_per_kg=price_per_kg)

    console.print(f"\n[bold green]Environmental & Fuel Impact:[/bold green] ECTRL {ectrl_id} ({impact.ac_type}) - Period {period}")
    table = Table(title="Fuel & Carbon Inefficiency Analysis", header_style="bold yellow")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Excess Distance Flown", f"{impact.excess_distance_nm:.1f} nm")
    table.add_row("Terminal Holding Duration", f"{impact.holding_duration_min:.1f} min")
    table.add_row("Holding Stack Fuel Burned", f"{impact.excess_holding_fuel_kg:.1f} kg")
    table.add_row("Route Detour Fuel Burned", f"{impact.excess_routing_fuel_kg:.1f} kg")
    table.add_row("Total Excess Fuel Burned", f"[bold red]{impact.total_excess_fuel_kg:,.1f} kg[/bold red]")
    table.add_row("Total Excess CO₂ Emitted", f"[bold red]{impact.excess_co2_kg:,.1f} kg ({impact.excess_co2_kg/1000.0:.2f} metric tons)[/bold red]")
    table.add_row("Weekly Jet Fuel Price", f"€{impact.fuel_price_eur_per_gallon:.3f}/gal (€{impact.fuel_price_eur_per_kg:.4f}/kg)")
    table.add_row("Price Week & Benchmark", f"{impact.fuel_price_week} [{impact.fuel_price_source}]")
    table.add_row("Estimated Excess Fuel Cost", f"[bold yellow]€{impact.estimated_excess_fuel_cost_eur:,.2f} EUR[/bold yellow]")

    console.print(table)


@app.command("fuel-prices")
def fuel_prices_cmd(
    period: str | None = typer.Option(None, "--period", "-P", help="Filter by Eurocontrol period (e.g. 201611, 202510)"),
) -> None:
    """Display official EIA / IATA historical weekly jet fuel spot prices (in Euros EUR) across dataset periods."""
    df = get_all_weekly_fuel_prices_df()
    if period:
        df = df[df["period_id"] == period.strip()]

    title = f"⛽ Weekly Aviation Jet Fuel Spot Prices in Euros (Source: EIA / IATA Benchmark)"
    table = Table(title=title, header_style="bold magenta")
    table.add_column("Period", style="cyan", justify="center")
    table.add_column("Week Range", style="bold white")
    table.add_column("Price (€/gal)", justify="right", style="bold green")
    table.add_column("Price (€/kg)", justify="right", style="yellow")
    table.add_column("Price (€/metric ton)", justify="right", style="bold yellow")
    table.add_column("Benchmark Source", style="dim")

    for _, row in df.iterrows():
        table.add_row(
            str(row["period_id"]),
            f"{row['year']}-W{int(row['week_number']):02d} ({row['week_start']} ➔ {row['week_end']})",
            f"€{row['price_eur_per_gallon']:.3f}",
            f"€{row['price_eur_per_kg']:.4f}",
            f"€{row['price_eur_per_metric_ton']:,.2f}",
            str(row["source"]),
        )
    console.print(table)


@app.command("simulate-buffer")
def simulate_buffer_cmd(
    operator: str = typer.Option("RYR", "--operator", "-op", help="Airline ICAO code (e.g. RYR, DLH, BAW)"),
    extra_min: float = typer.Option(10.0, "--extra-min", "-m", help="Extra scheduled turnaround buffer in minutes"),
    start: str = typer.Option("2016-11-01", "--start"),
    end: str = typer.Option("2016-11-04", "--end"),
) -> None:
    """Simulate how expanding turnaround buffers reduces reactionary delays across a fleet."""
    ds = FlightDataset()
    with console.status(f"[cyan]Simulating +{extra_min:.0f} min turnaround buffer for {operator}..."):
        res = simulate_turnaround_mitigation(
            ds, operator=operator, extra_buffer_min=extra_min, start_date=start, end_date=end
        )

    if "error" in res:
        console.print(f"[red]{res['error']}[/red]")
        raise typer.Exit(code=1)

    table = Table(title=f"What-If Simulation: +{extra_min:.0f} min Turnaround Buffer for {operator.upper()}", header_style="bold magenta")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Baseline Reactionary Incidents", f"{res['baseline_reactionary_incidents']:,}")
    table.add_row("Incidents Prevented", f"[bold green]{res['incidents_prevented']:,}[/bold green]")
    table.add_row("Baseline Propagated Delay", f"{res['baseline_propagated_delay_min']:,.1f} min")
    table.add_row("Delay Minutes Saved", f"[bold green]{res['delay_minutes_saved']:,.1f} min[/bold green]")
    table.add_row("Reactionary Delay Reduction", f"[bold yellow]{res['delay_reduction_percentage']}%[/bold yellow]")

    console.print(table)


@app.command("gdp")
def gdp_cmd(
    airport: str = typer.Option("EGLL", "--airport", "-a", help="Destination airport subject to capacity degradation"),
    date: str = typer.Option("2016-11-01", "--date", help="Program date (YYYY-MM-DD)"),
    start_hour: int = typer.Option(6, "--start", help="Program start hour (0-23)"),
    end_hour: int = typer.Option(12, "--end", help="Program end hour (0-23)"),
    rate: int = typer.Option(25, "--rate", "-r", help="Degraded arrival capacity rate (movements / hr)"),
    price: float | None = typer.Option(None, "--price", "-p", help="Fuel price per kg in EUR"),
) -> None:
    """Run Ration-by-Schedule (RBS) Ground Delay Program (GDP) optimization to prevent airborne holdings."""
    ds = FlightDataset()
    with console.status(f"[cyan]Optimizing Ground Delay Program (GDP) for {airport} ({rate} arr/hr)..."):
        res = optimize_ground_delay_program(
            ds,
            target_airport=airport,
            program_date=date,
            start_hour=start_hour,
            end_hour=end_hour,
            degraded_capacity_rate_per_hr=rate,
            fuel_price_per_kg=price,
        )

    console.print(f"\n[bold green]Ground Delay Program (GDP) Analysis:[/bold green] {airport} (Rate: {rate} movements/hr)")
    table = Table(title=f"GDP Optimization Impact ({res.program_start} to {res.program_end})", header_style="bold cyan")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Total Flights Regulated", f"{res.total_flights_regulated:,}")
    table.add_row("Ground Delay Assigned (at Origin)", f"{res.total_ground_delay_assigned_min:,.1f} min")
    table.add_row("Airborne Holding Delay Prevented", f"[bold green]{res.total_airborne_delay_prevented_min:,.1f} min[/bold green]")
    table.add_row("Total Jet-A Fuel Saved", f"[bold green]{res.total_fuel_saved_kg:,.1f} kg ({res.total_fuel_saved_kg/1000.0:,.1f} metric tons)[/bold green]")
    table.add_row("Total CO₂ Emissions Prevented", f"[bold green]{res.total_co2_saved_kg:,.1f} kg ({res.total_co2_saved_kg/1000.0:,.1f} metric tons)[/bold green]")
    table.add_row("Direct Fuel Cost Saved", f"[bold yellow]€{res.total_fuel_cost_saved_eur:,.2f} EUR[/bold yellow]")

    console.print(table)

    if res.slot_assignments:
        s_table = Table(title="Sample Controlled Time of Arrival (CTA) Slot Assignments", header_style="bold yellow")
        s_table.add_column("Flight ID")
        s_table.add_column("Operator")
        s_table.add_column("Origin")
        s_table.add_column("Aircraft")
        s_table.add_column("Original ETA")
        s_table.add_column("Assigned Slot")
        s_table.add_column("Ground Delay")
        s_table.add_column("Fuel Saved")

        for s in res.slot_assignments[:8]:
            s_table.add_row(
                str(s.ectrl_id),
                s.ac_operator,
                s.adep,
                s.ac_type,
                s.original_arrival_time[-8:],
                s.assigned_slot_time[-8:],
                f"{s.ground_delay_assigned_min:.1f} min",
                f"{s.fuel_saved_kg:.1f} kg",
            )
        console.print(s_table)


@app.command("compare-twins")
def compare_twins_cmd(
    adep: str = typer.Option("RKSI", "--adep", help="Departure airport ICAO"),
    ades: str = typer.Option("EGLL", "--ades", help="Destination airport ICAO"),
    ac_type: str = typer.Option("B77W", "--ac", help="Aircraft type ICAO code"),
    map_out: str = typer.Option(None, "--map", "-m", help="Path to save dual-trajectory comparison map HTML"),
) -> None:
    """Compare and contrast the most and least efficient flights of identical complexity."""
    ds = FlightDataset()
    with console.status(f"[cyan]Benchmarking twin flight efficiency for {adep} -> {ades} ({ac_type})..."):
        comp = compare_twin_flights(ds, adep=adep, ades=ades, ac_type=ac_type)

    if not comp:
        console.print(f"[red]Not enough matching flights for {adep} -> {ades} ({ac_type})[/red]")
        raise typer.Exit(code=1)

    console.print(f"\n[bold green]Twin-Flight Efficiency Benchmark:[/bold green] [cyan]{adep}[/cyan] ➔ [cyan]{ades}[/cyan] ({ac_type})")
    
    table = Table(title="Most Efficient vs Least Efficient Operational Comparison", header_style="bold magenta")
    table.add_column("Metric", style="cyan")
    table.add_column("High-Efficiency Flight", style="green")
    table.add_column("Low-Efficiency Flight", style="red")
    table.add_column("Disparity Delta", style="bold yellow")

    table.add_row("ECTRL Flight ID", str(comp.fast_id), str(comp.slow_id), "-")
    table.add_row("Operator", comp.fast_operator, comp.slow_operator, "-")
    table.add_row("Actual Distance", f"{comp.fast_actual_distance_nm:.1f} nm", f"{comp.slow_actual_distance_nm:.1f} nm", f"+{comp.distance_penalty_nm:.1f} nm")
    table.add_row("Actual Air Time", f"{comp.fast_air_time_min:.1f} min", f"{comp.slow_air_time_min:.1f} min", f"+{comp.air_time_penalty_min:.1f} min")
    table.add_row("Extension Ratio (KEA)", f"{comp.fast_extension_ratio:.3f}x", f"{comp.slow_extension_ratio:.3f}x", f"+{comp.slow_extension_ratio - comp.fast_extension_ratio:.3f}x")
    table.add_row("Fuel Burned", f"{comp.fast_fuel_kg:,.1f} kg", f"{comp.slow_fuel_kg:,.1f} kg", f"+{comp.excess_fuel_burned_kg:,.1f} kg")
    table.add_row("CO₂ Emitted", f"{comp.fast_fuel_kg*3.16/1000:,.1f} tons", f"{comp.slow_fuel_kg*3.16/1000:,.1f} tons", f"+{comp.excess_co2_kg/1000:,.1f} tons")
    table.add_row("Excess Fuel Cost", "€0.00", f"€{comp.excess_fuel_cost_eur:,.2f}", f"€{comp.excess_fuel_cost_eur:,.2f} EUR")

    console.print(table)

    if comp.divergence_lat and comp.divergence_lon:
        console.print(f"[yellow]Major route divergence detected at coordinates:[/yellow] ({comp.divergence_lat:.3f}°, {comp.divergence_lon:.3f}°)")

    if map_out:
        render_twin_comparison_map(ds, comp, output_html_path=map_out)
        console.print(f"[bold green]Dual-trajectory map saved:[/bold green] [cyan]{map_out}[/cyan]")


@app.command("stress-test")
def stress_test_cmd(
    operator: str = typer.Option("RYR", "--operator", "-op", help="Airline operator ICAO (e.g. RYR, DLH, BAW)"),
    start: str = typer.Option("2016-11-01", "--start"),
    end: str = typer.Option("2016-11-04", "--end"),
) -> None:
    """Stress-test airline scheduling models under operational delay shock waves."""
    ds = FlightDataset()
    with console.status(f"[cyan]Running fleet operational stress simulation for {operator}..."):
        res = stress_test_airline(ds, operator=operator, start_date=start, end_date=end)

    if not res.fragility_curve:
        console.print(f"[red]No flight rotation data found for {operator}[/red]")
        raise typer.Exit(code=1)

    console.print(f"\n[bold green]Airline Operational Stress Test:[/bold green] [cyan]{operator.upper()}[/cyan]")
    console.print(f"Rotations Analyzed: {res.total_rotations:,} | Mean Turnaround Buffer: {res.mean_scheduled_turnaround_min:.1f} min")
    console.print(f"Resilience Rating: [bold yellow]{res.resilience_grade}[/bold yellow] | 50% Infection Threshold: [bold red]{res.resilience_threshold_shock_min:.0f} min shock[/bold red]\n")

    table = Table(title="Injected Shock vs Downstream Contagion Curve", header_style="bold magenta")
    table.add_column("Injected Shock", style="cyan")
    table.add_column("Fleet Infection Rate", justify="right")
    table.add_column("Total Propagated Delay", justify="right", style="yellow")
    table.add_column("Cascading Multiplier", justify="right", style="bold red")

    for pt in res.fragility_curve:
        inf_color = "red" if pt["infection_rate_pct"] >= 50 else "yellow" if pt["infection_rate_pct"] >= 25 else "green"
        table.add_row(
            f"+{pt['injected_shock_min']:.0f} min",
            f"[{inf_color}]{pt['infection_rate_pct']:.1f}%[/{inf_color}]",
            f"{pt['propagated_delay_total_min']:,.1f} min",
            f"{pt['cascade_multiplier']:.3f}x",
        )
    console.print(table)


@app.command("list-periods")
def list_periods_cmd() -> None:
    """List all available ingested Eurocontrol data periods."""
    periods = list_available_periods()
    table = Table(title="Available Aviation Data Periods", header_style="bold magenta")
    table.add_column("Period ID", style="cyan")
    table.add_column("Status", style="green")

    for p in periods:
        table.add_row(p, "Ready (Parquet Partitioned)")
    console.print(table)


@app.command("ingest-archive")
def ingest_archive_cmd(
    archive_path: str = typer.Argument(..., help="Path to monthly Eurocontrol zip file (e.g. data/202510.zip)"),
) -> None:
    """Extract, classify, and ingest a monthly Eurocontrol archive into partitioned Parquet."""
    path = Path(archive_path)
    if not path.exists():
        console.print(f"[bold red]Archive not found at: {path}[/bold red]")
        raise typer.Exit(code=1)

    ingestor = EurocontrolArchiveIngestor()
    console.print(f"[bold cyan]Ingesting Eurocontrol Archive:[/bold cyan] {path.name}")
    results = ingestor.ingest_zip(path)
    console.print(f"\n[bold green]Successfully ingested {len(results)} tables into partitioned Parquet![/bold green]")


@app.command("compare-periods")
def compare_periods_cmd(
    p1: str = typer.Option("201611", "--p1", help="Baseline period ID (e.g. 201611)"),
    p2: str = typer.Option("202510", "--p2", help="Comparison period ID (e.g. 202510)"),
) -> None:
    """Deep macro comparison between two Eurocontrol monthly archives (traffic, delay, airlines, fleet)."""
    with console.status(f"[cyan]Comparing aviation periods {p1} vs {p2}..."):
        comp = compare_aviation_periods(period1=p1, period2=p2)

    console.print(f"\n[bold green]Macro Evolution Comparison:[/bold green] [cyan]{comp.period1}[/cyan] ➔ [cyan]{comp.period2}[/cyan]")
    
    # Overview Table
    overview = Table(title="Macro Traffic & Network Delay Overview", header_style="bold magenta")
    overview.add_column("Metric", style="cyan")
    overview.add_column(f"{comp.period1} (Baseline)", style="white")
    overview.add_column(f"{comp.period2} (Comparison)", style="white")
    overview.add_column("Delta / Evolution", style="bold yellow")

    growth_str = f"+{comp.traffic_growth_pct:.1f}%" if comp.traffic_growth_pct >= 0 else f"{comp.traffic_growth_pct:.1f}%"
    delay_str = f"+{comp.delay_change_min:.2f} min" if comp.delay_change_min >= 0 else f"{comp.delay_change_min:.2f} min"

    overview.add_row("Total Flights", f"{comp.total_flights_p1:,}", f"{comp.total_flights_p2:,}", growth_str)
    overview.add_row("Mean Arrival Delay", f"{comp.avg_arr_delay_p1:.2f} min", f"{comp.avg_arr_delay_p2:.2f} min", delay_str)
    console.print(overview)

    # Growing Airlines Table
    if comp.top_growing_airlines:
        air_table = Table(title="Top Busiest & Growing Airlines (Monthly Flights)", header_style="bold cyan")
        air_table.add_column("Airline", style="bold")
        air_table.add_column(f"{comp.period1} Flights", justify="right")
        air_table.add_column(f"{comp.period2} Flights", justify="right")
        air_table.add_column("Absolute Growth", justify="right", style="green")
        air_table.add_column("Growth Rate", justify="right", style="bold green")

        for a in comp.top_growing_airlines[:8]:
            rate_str = f"+{a['growth_pct']:.1f}%" if a.get("growth_pct") is not None and not pd.isna(a['growth_pct']) else "NEW"
            air_table.add_row(
                str(a["airline"]),
                f"{int(a['flights_p1']):,}",
                f"{int(a['flights_p2']):,}",
                f"{int(a['growth_flights']):+,}",
                rate_str,
            )
        console.print(air_table)

    # Fleet Shifts Table
    if comp.fleet_modernization_shifts:
        fleet_table = Table(title="Top Aircraft Types & Fleet Shifts", header_style="bold green")
        fleet_table.add_column("Aircraft Type", style="bold")
        fleet_table.add_column(f"{comp.period1} Flights", justify="right")
        fleet_table.add_column(f"{comp.period2} Flights", justify="right", style="cyan")
        fleet_table.add_column("Delta Flights", justify="right", style="yellow")

        for f in comp.fleet_modernization_shifts[:8]:
            fleet_table.add_row(
                str(f["ac_type"]),
                f"{int(f['flights_p1']):,}",
                f"{int(f['flights_p2']):,}",
                f"{int(f['delta_flights']):+,}",
            )
        console.print(fleet_table)


@app.command("longitudinal-timeline")
def longitudinal_timeline_cmd() -> None:
    """Display European airspace timeline & multi-period trends across all ingested archives."""
    engine = LongitudinalEngine()
    with console.status("[cyan]Aggregating multi-period timeline across ingested archives..."):
        tl = engine.get_timeline_dataframe()

    console.print("\n[bold green]Longitudinal Multi-Period Airspace Timeline:[/bold green]")
    table = Table(title="European ATM Longitudinal Macro Evolution", header_style="bold magenta")
    table.add_column("Period", style="cyan")
    table.add_column("Season / Archetype", style="white")
    table.add_column("Days", justify="right", style="white")
    table.add_column("Total Flights", justify="right", style="bold white")
    table.add_column("Daily Flights", justify="right", style="cyan")
    table.add_column("Arr Delay", justify="right", style="yellow")
    table.add_column("OTP (≤15m)", justify="right", style="green")
    table.add_column("NewGen Share", justify="right", style="bold green")

    for _, row in tl.iterrows():
        table.add_row(
            str(row["period_id"]),
            str(row["season"]),
            str(int(row["days"])),
            f"{int(row['total_flights']):,}",
            f"{row['daily_flights']:.1f}",
            f"{row['avg_arr_delay_min']:.2f} min",
            f"{row['otp_15_pct']:.1f}%",
            f"{row['newgen_share_pct']:.1f}%",
        )
    console.print(table)


@app.command("seasonality")
def seasonality_cmd(
    year: int = typer.Option(2024, "--year", "-y", help="Analysis year (e.g. 2024, 2025)"),
) -> None:
    """Analyze 3-season annual decomposition (Winter Trough, Summer Peak, Autumn Shoulder) and delay elasticity."""
    engine = LongitudinalEngine()
    with console.status(f"[cyan]Decomposing annual seasonality for {year} (Feb ➔ Jun ➔ Oct)..."):
        decomp = engine.decompose_seasonality(year)

    console.print(f"\n[bold green]Annual Seasonal Network Decomposition ({decomp.year}):[/bold green]")
    console.print(
        f"Winter Daily: [cyan]{decomp.winter_daily_flights:.1f}[/cyan] | "
        f"Summer Daily: [bold cyan]{decomp.summer_daily_flights:.1f}[/bold cyan] ([bold yellow]+{decomp.summer_surge_pct:.1f}%[/bold yellow]) | "
        f"Autumn Daily: [cyan]{decomp.autumn_daily_flights:.1f}[/cyan] ({decomp.autumn_taper_pct:.1f}%)\n"
        f"Winter Delay: [white]{decomp.winter_avg_delay_min:.2f}m[/white] | "
        f"Summer Delay: [bold red]{decomp.summer_avg_delay_min:.2f}m[/bold red] ([bold red]+{decomp.summer_delay_surge_pct:.1f}%[/bold red]) | "
        f"Delay-to-Demand Elasticity: [bold magenta]{decomp.delay_demand_elasticity:.2f}x[/bold magenta]\n"
    )

    if decomp.top_surging_airports:
        apt_tab = Table(title=f"Top Surging Leisure Airports in Summer {year} (vs Winter)", header_style="bold magenta")
        apt_tab.add_column("Airport ICAO", style="cyan")
        apt_tab.add_column("Winter Flights", justify="right", style="white")
        apt_tab.add_column("Summer Flights", justify="right", style="white")
        apt_tab.add_column("Volume Delta", justify="right", style="green")
        apt_tab.add_column("Summer Surge (%)", justify="right", style="bold yellow")

        for a in decomp.top_surging_airports[:8]:
            apt_tab.add_row(
                str(a["icao"]),
                f"{int(a['winter_flights']):,}",
                f"{int(a['summer_flights']):,}",
                f"+{int(a['volume_increase']):,}",
                f"+{float(a['surge_pct']):.1f}%",
            )
        console.print(apt_tab)

    if decomp.top_surging_firs:
        fir_tab = Table(title=f"Top Surging FIRs in Summer {year} (vs Winter)", header_style="bold magenta")
        fir_tab.add_column("FIR ID", style="cyan")
        fir_tab.add_column("Winter Traversals", justify="right", style="white")
        fir_tab.add_column("Summer Traversals", justify="right", style="white")
        fir_tab.add_column("Traversals Delta", justify="right", style="green")
        fir_tab.add_column("Summer Surge (%)", justify="right", style="bold yellow")

        for f in decomp.top_surging_firs[:8]:
            fir_tab.add_row(
                str(f["fir_id"]),
                f"{int(f['winter_traversals']):,}",
                f"{int(f['summer_traversals']):,}",
                f"+{int(f['volume_increase']):,}",
                f"+{float(f['surge_pct']):.1f}%",
            )
        console.print(fir_tab)


@app.command("compare-yoy")
def compare_yoy_cmd(
    baseline: str = typer.Option("202410", "--baseline", "-b", help="Baseline period (e.g. 202410, 202406, 202402)"),
    target: str = typer.Option("202510", "--target", "-t", help="Target period (e.g. 202510, 202506, 202502)"),
) -> None:
    """Conduct controlled Year-over-Year (YoY) comparative analysis (volume, delays, fleet shifts, city-pairs)."""
    engine = LongitudinalEngine()
    with console.status(f"[cyan]Conducting YoY comparison: {baseline} ➔ {target}..."):
        yoy = engine.compare_yoy(baseline, target)

    console.print(f"\n[bold green]Year-Over-Year Network Evolution:[/bold green] [cyan]{yoy.period_baseline}[/cyan] ➔ [cyan]{yoy.period_target}[/cyan] ({yoy.season_label})")

    ov = Table(title="Macro Performance & Efficiency Comparison", header_style="bold magenta")
    ov.add_column("Indicator", style="cyan")
    ov.add_column(f"{yoy.period_baseline} (Baseline)", style="white")
    ov.add_column(f"{yoy.period_target} (Target)", style="white")
    ov.add_column("YoY Evolution", style="bold yellow")

    ov.add_row("Total Flights", f"{yoy.total_flights_baseline:,}", f"{yoy.total_flights_target:,}", f"{yoy.total_flights_delta:+,} ({yoy.total_flights_growth_pct:+.2f}%)")
    ov.add_row("Daily Flight Rate", f"{yoy.daily_flights_baseline:.1f}", f"{yoy.daily_flights_target:.1f}", f"{yoy.daily_flights_delta:+.1f} ({yoy.daily_flights_growth_pct:+.2f}%)")
    ov.add_row("Mean Arrival Delay", f"{yoy.avg_arr_delay_baseline_min:.2f} min", f"{yoy.avg_arr_delay_target_min:.2f} min", f"{yoy.arr_delay_delta_min:+.2f} min")
    ov.add_row("On-Time (OTP-15)", f"{yoy.otp_15_baseline_pct:.1f}%", f"{yoy.otp_15_target_pct:.1f}%", f"{yoy.otp_15_delta_pct:+.1f}%")
    ov.add_row("New-Gen Fleet Penetration", f"{yoy.newgen_share_baseline_pct:.2f}%", f"{yoy.newgen_share_target_pct:.2f}%", f"{yoy.newgen_share_delta_pct:+.2f}%")
    console.print(ov)

    if yoy.top_aircraft_type_shifts:
        ac_tab = Table(title="Aircraft Type Fleet Transitions (Top Shifts)", header_style="bold magenta")
        ac_tab.add_column("Aircraft Type", style="cyan")
        ac_tab.add_column(f"{yoy.period_baseline}", justify="right", style="white")
        ac_tab.add_column(f"{yoy.period_target}", justify="right", style="white")
        ac_tab.add_column("Delta Flights", justify="right", style="bold yellow")
        ac_tab.add_column("Growth (%)", justify="right", style="green")

        for ac in yoy.top_aircraft_type_shifts[:8]:
            ac_tab.add_row(
                str(ac["ac_type"]),
                f"{int(ac['flights_baseline']):,}",
                f"{int(ac['flights_target']):,}",
                f"{int(ac['delta_flights']):+,}",
                f"{float(ac['growth_pct']):+.1f}%" if ac.get("growth_pct") is not None else "—",
            )
        console.print(ac_tab)

    if yoy.top_city_pairs_evolution:
        route_tab = Table(title="Top European City-Pairs Route Evolution", header_style="bold magenta")
        route_tab.add_column("Route", style="cyan")
        route_tab.add_column(f"{yoy.period_baseline} Vol", justify="right", style="white")
        route_tab.add_column(f"{yoy.period_target} Vol", justify="right", style="white")
        route_tab.add_column("Delta Vol", justify="right", style="bold yellow")
        route_tab.add_column("Mean Dist (NM)", justify="right", style="white")
        route_tab.add_column("Dist Delta", justify="right", style="white")
        route_tab.add_column("NewGen Share", justify="right", style="green")

        for r in yoy.top_city_pairs_evolution[:8]:
            route_tab.add_row(
                str(r["route"]),
                f"{int(r['volume_base']):,}",
                f"{int(r['volume_targ']):,}",
                f"{int(r['volume_delta']):+,}",
                f"{float(r['mean_dist_targ_nm']):.1f}",
                f"{float(r['dist_delta_nm']):+.1f} NM",
                f"{float(r['newgen_share_targ_pct']):.1f}% ({float(r['newgen_share_delta_pct']):+.1f}%)",
            )
        console.print(route_tab)


@app.command("forecast-airspace")
def forecast_airspace_cmd(
    year: int = typer.Option(2026, "--year", "-y", help="Forecast horizon year (e.g. 2026, 2027)"),
    season: str = typer.Option("summer", "--season", "-s", help="Season archetype ('summer', 'winter', 'autumn')"),
    growth: float = typer.Option(3.5, "--growth", "-g", help="Projected traffic growth scenario (%)"),
    grid: float = typer.Option(1.0, "--grid", help="Variable spatial grid resolution in degrees (0.5 to 5.0)"),
) -> None:
    """Predict European airspace saturation, sector bottlenecks, and capacity breaches for upcoming seasons."""
    forecaster = AirspaceForecaster()
    with console.status(f"[cyan]Projecting {season.capitalize()} {year} European airspace saturation (+{growth:.1f}% growth)..."):
        rep = forecaster.generate_comprehensive_forecast(
            forecast_year=year,
            season=season,
            growth_scenario_pct=growth,
            grid_size_deg=grid,
        )

    console.print(f"\n[bold green]{rep.forecast_label}[/bold green]")
    console.print(
        f"Baseline Pair: [cyan]{rep.baseline_period}[/cyan] ➔ [cyan]{rep.target_period}[/cyan] | "
        f"Assumed Annual Growth: [bold yellow]+{rep.scenario_growth_rate_pct:.1f}%[/bold yellow] | "
        f"Network ATFM Risk Index: [bold red]{rep.network_atfm_risk_index:.1f} / 10.0[/bold red]\n"
        f"Sectors Analyzed: {rep.total_sectors_analyzed} | "
        f"Nominal: [green]{rep.nominal_sectors_count}[/green] | "
        f"Elevated: [yellow]{rep.elevated_sectors_count}[/yellow] | "
        f"Severe Congestion: [magenta]{rep.severe_sectors_count}[/magenta] | "
        f"Capacity Breaches: [bold red]{rep.breached_sectors_count}[/bold red]\n"
    )

    if rep.top_capacity_breaches:
        b_tab = Table(title=f"Projected Critical Airspace Sector Capacity Breaches ({rep.forecast_horizon_year})", header_style="bold magenta")
        b_tab.add_column("Sector / FIR ID", style="cyan")
        b_tab.add_column("Nominal Cap", justify="right", style="white")
        b_tab.add_column("Hist Peak", justify="right", style="white")
        b_tab.add_column("Proj Peak", justify="right", style="bold yellow")
        b_tab.add_column("Utilization (%)", justify="right", style="bold red")
        b_tab.add_column("Breach Level", justify="center")
        b_tab.add_column("Est. Daily ATFM Delay", justify="right", style="red")

        for b in rep.top_capacity_breaches[:10]:
            lvl_color = "bold red" if b.breach_level == "BREACH" else "magenta" if b.breach_level == "SEVERE" else "yellow"
            b_tab.add_row(
                str(b.sector_id),
                f"{b.nominal_capacity_hourly}/hr",
                f"{b.historical_peak_hourly_target}/hr",
                f"{b.projected_peak_hourly}/hr",
                f"{b.projected_saturation_pct:.1f}%",
                f"[{lvl_color}]{b.breach_level}[/{lvl_color}]",
                f"{b.estimated_daily_atfm_delay_min:,.0f} min",
            )
        console.print(b_tab)

    if rep.top_grid_hotspots:
        g_tab = Table(title=f"Projected Critical Spatial Density Hotspots ({grid:.1f}° × {grid:.1f}° Resolution)", header_style="bold magenta")
        g_tab.add_column("Coordinates (Lat, Lon)", style="cyan")
        g_tab.add_column("Hist Flights", justify="right", style="white")
        g_tab.add_column("Proj Flights", justify="right", style="bold yellow")
        g_tab.add_column("Historical Trend", justify="right", style="white")
        g_tab.add_column("Dynamic Complexity", justify="right", style="magenta")

        for g in rep.top_grid_hotspots[:8]:
            trend_str = f"+{g.historical_growth_pct:.1f}%" if g.historical_growth_pct >= 0 else f"{g.historical_growth_pct:.1f}%"
            g_tab.add_row(
                f"{g.cell_lat:.1f}°, {g.cell_lon:.1f}°",
                f"{g.flights_target:,}",
                f"{g.projected_flights:,.0f}",
                trend_str,
                f"{g.complexity_score:.1f}",
            )
        console.print(g_tab)


@app.command("flight-doc")
def flight_doc_cmd(
    ectrl_id: int = typer.Argument(..., help="ECTRL Flight ID (e.g. 291262109)"),
    period: str = typer.Option("202510", "--period", "-p", help="Eurocontrol period"),
    time_cost: float = typer.Option(850.0, "--time-cost", "-t", help="Cost of flight operational time (€/hour)"),
) -> None:
    """Evaluate Total Direct Operating Cost (DOC = Fuel € + Crew/Time € + CRCO Charges €) and fee avoidance ratio."""
    ds = FlightDataset(period=period)
    engine = AirlineEconomicsEngine(ds)
    with console.status(f"[cyan]Evaluating Direct Operating Cost (DOC) for Flight {ectrl_id}..."):
        doc = engine.evaluate_flight_doc(ectrl_id, cost_of_time_eur_per_hour=time_cost)

    if not doc:
        console.print(f"[bold red]Flight {ectrl_id} not found in period {period}[/bold red]")
        raise typer.Exit(code=1)

    console.print(f"\n[bold green]Flight Direct Operating Cost (DOC) Breakdown:[/bold green] ECTRL [cyan]{doc.ectrl_id}[/cyan]")
    console.print(
        f"Route: [cyan]{doc.route}[/cyan] | Aircraft: [white]{doc.ac_type}[/white] | Airline: [white]{doc.ac_operator}[/white] | "
        f"Flown: [white]{doc.distance_nm:.1f} NM[/white] ({doc.flight_duration_min:.0f} min)\n"
    )

    doc_table = Table(title="Direct Operating Cost (€ EUR) Allocation", header_style="bold magenta")
    doc_table.add_column("Cost Component", style="cyan")
    doc_table.add_column("Cost (€ EUR)", justify="right", style="bold yellow")
    doc_table.add_column("DOC Share (%)", justify="right", style="green")
    doc_table.add_column("Economic Operational Driver", style="white")

    doc_table.add_row("1. Jet-A Fuel Burn Cost", f"€{doc.fuel_cost_eur:,.2f}", f"{doc.fuel_cost_share_pct:.1f}%", f"{doc.fuel_burn_kg:,.1f} kg Jet-A burned")
    doc_table.add_row("2. Flight Time & Crew Cost", f"€{doc.time_crew_cost_eur:,.2f}", f"{doc.time_cost_share_pct:.1f}%", f"{doc.flight_duration_min / 60.0:.2f} flight hours @ €{time_cost:.0f}/hr")
    doc_table.add_row("3. Eurocontrol CRCO Route Charges", f"€{doc.crco_navigation_charges_eur:,.2f}", f"{doc.crco_cost_share_pct:.1f}%", "En-route navigation service charges")
    doc_table.add_row("[bold white]Total Direct Operating Cost[/bold white]", f"[bold yellow]€{doc.total_doc_eur:,.2f}[/bold yellow]", "[bold green]100.0%[/bold green]", f"Avoidance Incentive Ratio: €{doc.avoidance_incentive_ratio:.2f}/NM")
    console.print(doc_table)


@app.command("scan-avoidance")
def scan_avoidance_cmd(
    period: str = typer.Option("202510", "--period", "-p", help="Eurocontrol period"),
    min_flights: int = typer.Option(50, "--min-flights", "-m", help="Minimum corridor flight count"),
    detour_nm: float = typer.Option(15.0, "--detour-nm", "-d", help="Minimum detour distance threshold (NM)"),
    fee_saved: float = typer.Option(25.0, "--fee-saved", "-f", help="Minimum CRCO fee savings threshold (€)"),
    top_n: int = typer.Option(10, "--top", "-n", help="Number of corridors to display"),
) -> None:
    """Scan European network city pairs for systematic FIR route charge avoidance detours."""
    ds = FlightDataset(period=period)
    engine = AirlineEconomicsEngine(ds)
    with console.status(f"[cyan]Scanning network for route charge avoidance detours ({period})..."):
        avoid_list = engine.scan_network_route_charge_avoidance(
            min_corridor_flights=min_flights,
            detour_distance_threshold_nm=detour_nm,
            fee_savings_threshold_eur=fee_saved,
            top_n=top_n,
        )

    console.print(f"\n[bold green]European Network Route-Charge Avoidance Detours ({period}):[/bold green]")
    if not avoid_list:
        console.print("[yellow]No significant route charge avoidance corridors detected under given thresholds.[/yellow]")
        return

    av_tab = Table(title="Detected Route Charge Avoidance Corridors", header_style="bold magenta")
    av_tab.add_column("Corridor", style="cyan")
    av_tab.add_column("Analyzed", justify="right", style="white")
    av_tab.add_column("Detours", justify="right", style="bold yellow")
    av_tab.add_column("Share (%)", justify="right", style="yellow")
    av_tab.add_column("Extra Dist", justify="right", style="white")
    av_tab.add_column("Fee Saved", justify="right", style="green")
    av_tab.add_column("Extra CO₂", justify="right", style="red")
    av_tab.add_column("Avoided FIR", style="magenta")

    for a in avoid_list:
        av_tab.add_row(
            str(a.route),
            f"{a.total_flights_analyzed}",
            f"{a.avoidance_flights_count}",
            f"{a.avoidance_share_pct:.1f}%",
            f"+{a.mean_extra_distance_nm:.1f} NM",
            f"€{a.mean_crco_savings_eur:,.2f}",
            f"+{a.mean_extra_co2_kg:,.0f} kg",
            str(a.avoided_fir or "—"),
        )
    console.print(av_tab)


@app.command("simulate-harmonization")
def simulate_harmonization_cmd(
    period: str = typer.Option("202510", "--period", "-p", help="Eurocontrol period"),
    rate: float = typer.Option(72.50, "--rate", "-r", help="Harmonized CRCO unit rate (€/SU)"),
    sample: int = typer.Option(30, "--sample", "-s", help="Sample size for Monte Carlo flight scaling"),
) -> None:
    """Simulate Single European Sky (SES) unified CRCO en-route navigation rate policy impact."""
    ds = FlightDataset(period=period)
    engine = AirlineEconomicsEngine(ds)
    with console.status(f"[cyan]Simulating Harmonized European Navigation Rate (€{rate:.2f}/SU)..."):
        sim = engine.simulate_harmonized_eurocontrol_rate(harmonized_rate_eur=rate, sample_size=sample)

    console.print(f"\n[bold green]Single European Sky (SES) Harmonized Rate Policy Simulation:[/bold green]")
    console.print(
        f"Analyzed Period: [cyan]{sim.period}[/cyan] | Harmonized Unit Rate: [bold yellow]€{sim.harmonized_unit_rate_eur:.2f} / SU[/bold yellow]\n"
        f"Eliminated Detour Flights: [bold cyan]{sim.eliminated_detour_flights:,}[/bold cyan] | "
        f"Annual Fuel Saved: [bold green]{sim.estimated_annual_fuel_saved_tonnes:,.0f} tonnes Jet-A[/bold green] | "
        f"Annual CO₂ Mitigated: [bold green]{sim.estimated_annual_co2_saved_tonnes:,.0f} tonnes CO₂[/bold green]\n"
        f"Airline Net Direct Cost Benefit: [bold yellow]€{sim.estimated_annual_airline_cost_saved_eur:,.2f} EUR[/bold yellow]\n"
    )

    shift_tab = Table(title="Airspace Traffic Redistribution Under Harmonized Pricing", header_style="bold magenta")
    shift_tab.add_column("Airspace / FIR", style="cyan")
    shift_tab.add_column("Projected Traffic Alignment", style="green")

    for s in sim.airspace_traffic_shifts:
        shift_tab.add_row(s["fir"], s["shift"])
    console.print(shift_tab)


@app.command("delay-spreaders")
def delay_spreaders_cmd(
    period: str = typer.Option("202510", "--period", "-p", help="Eurocontrol period"),
    date: str = typer.Option("2025-10-15", "--date", "-d", help="Analysis date (YYYY-MM-DD)"),
    min_delay: float = typer.Option(20.0, "--min-delay", "-m", help="Minimum initial departure delay (min)"),
    top_n: int = typer.Option(10, "--top", "-n", help="Number of super-spreader flights to show"),
) -> None:
    """Identify super-spreader flights where morning departure delays infected downstream aircraft rotations."""
    ds = FlightDataset(period=period)
    engine = DelayContagionGraphEngine(ds)
    with console.status(f"[cyan]Identifying delay super-spreaders across airframe rotations ({date})..."):
        spreaders = engine.identify_super_spreaders(date_str=date, min_primary_delay_min=min_delay, top_n=top_n)

    console.print(f"\n[bold green]Top Network Delay Super-Spreader Flights ({date}, Period {period}):[/bold green]")
    if not spreaders:
        console.print("[yellow]No super-spreader flights found meeting delay threshold.[/yellow]")
        return

    sp_tab = Table(title="Flights Generating Severe Downstream Reactionary Delay Contagion", header_style="bold magenta")
    sp_tab.add_column("Flight ID", style="cyan")
    sp_tab.add_column("Tail / Airline", style="white")
    sp_tab.add_column("Origin Hub", style="white")
    sp_tab.add_column("Initial Delay", justify="right", style="bold red")
    sp_tab.add_column("Infected Legs", justify="right", style="bold yellow")
    sp_tab.add_column("Downstream Delay", justify="right", style="yellow")
    sp_tab.add_column("Economic Cost (€)", justify="right", style="bold yellow")
    sp_tab.add_column("Infected Destinations", style="green")

    for s in spreaders:
        sp_tab.add_row(
            str(s.ectrl_id),
            f"{s.ac_reg} ({s.operator})",
            f"{s.origin_hub} ➔ {s.destination}",
            f"+{s.primary_delay_min:.0f} min",
            f"{s.infected_downstream_legs} legs",
            f"{s.downstream_delay_hours:.1f} hrs",
            f"€{s.downstream_economic_cost_eur:,.0f}",
            ", ".join(s.infected_airports[:4]),
        )
    console.print(sp_tab)


@app.command("delay-offenders")
def delay_offenders_cmd(
    target_type: str = typer.Option("routes", "--type", "-t", help="Offender type: 'routes' (city pairs) or 'operators' (airlines)"),
    period: str = typer.Option("202510", "--period", "-p", help="Eurocontrol period"),
    min_delay: float = typer.Option(25.0, "--min-delay", "-m", help="Minimum initial departure delay (min)"),
    min_propagated: float = typer.Option(10.0, "--min-prop", help="Minimum propagated reactionary delay (min)"),
    top_n: int = typer.Option(15, "--top", "-n", help="Number of repeat offenders to show"),
) -> None:
    """Scan reporting period for chronic repeat offender routes and operators causing systemic delay contagion."""
    ds = FlightDataset(period=period)
    engine = DelayContagionGraphEngine(ds)
    start_date, end_date = get_dataset_date_bounds(ds)
    t_type = target_type.strip().lower()

    if "op" in t_type:
        with console.status(f"[cyan]Scanning period {period} ({start_date} to {end_date}) for repeat offender airline operators..."):
            operators = engine.scan_repeat_offender_operators(
                min_primary_delay_min=min_delay,
                min_propagated_delay_min=min_propagated,
                min_spreader_flights=5,
                top_n=top_n,
            )
        console.print(f"\n[bold green]Top Delay Contagion Offender Airline Operators (Period {period}, {start_date} to {end_date}):[/bold green]")
        if not operators:
            console.print(f"[yellow]No repeat offender operators found between {start_date} and {end_date} meeting threshold.[/yellow]")
            return

        op_tab = Table(title=f"Airline Operators Triggering Systemic Downstream Delay Cascades ({start_date} to {end_date})", header_style="bold magenta")
        op_tab.add_column("Airline", style="cyan")
        op_tab.add_column("Spreader Flights", justify="right", style="bold red")
        op_tab.add_column("Avg Initial Delay", justify="right", style="white")
        op_tab.add_column("Infected Legs", justify="right", style="bold yellow")
        op_tab.add_column("Infection Multiplier", justify="right", style="yellow")
        op_tab.add_column("Reactionary Delay", justify="right", style="yellow")
        op_tab.add_column("Reactionary Cost (€)", justify="right", style="bold green")

        for o in operators:
            op_tab.add_row(
                o.operator,
                f"{o.total_root_spreader_flights:,}",
                f"{o.avg_primary_dep_delay_min:.1f} min",
                f"{o.total_downstream_legs_infected:,} legs",
                f"{o.downstream_infection_multiplier:.2f}x",
                f"{o.total_reactionary_delay_hours:,.1f} hrs",
                f"€{o.total_reactionary_cost_eur:,.0f}",
            )
        console.print(op_tab)
    else:
        with console.status(f"[cyan]Scanning period {period} ({start_date} to {end_date}) for chronic repeat offender routes..."):
            routes = engine.scan_repeat_offender_routes(
                min_primary_delay_min=min_delay,
                min_propagated_delay_min=min_propagated,
                min_incidents=3,
                top_n=top_n,
            )
        console.print(f"\n[bold green]Top Delay Contagion Repeat Offender Routes (Period {period}, {start_date} to {end_date}):[/bold green]")
        if not routes:
            console.print(f"[yellow]No repeat offender routes found between {start_date} and {end_date} meeting threshold.[/yellow]")
            return

        rt_tab = Table(title=f"City-Pair Routes Triggering Systemic Downstream Reactionary Delay Contagion ({start_date} to {end_date})", header_style="bold magenta")
        rt_tab.add_column("Route", style="cyan")
        rt_tab.add_column("Contagion Incidents", justify="right", style="bold red")
        rt_tab.add_column("Avg Initial Delay", justify="right", style="white")
        rt_tab.add_column("Infected Downstream Legs", justify="right", style="bold yellow")
        rt_tab.add_column("Reactionary Delay", justify="right", style="yellow")
        rt_tab.add_column("Reactionary Cost (€)", justify="right", style="bold green")

        for r in routes:
            rt_tab.add_row(
                r.route,
                f"{r.incident_count} days",
                f"{r.avg_primary_dep_delay_min:.1f} min",
                f"{r.total_downstream_legs_infected} legs",
                f"{r.total_reactionary_delay_hours:.1f} hrs",
                f"€{r.total_reactionary_cost_eur:,.0f}",
            )
        console.print(rt_tab)


@app.command("simulate-shock")
def simulate_shock_cmd(
    target: str = typer.Argument("EGLL", help="Disruption target (Airport ICAO e.g. EGLL, EDDF or FIR e.g. EDUUUIR)"),
    target_type: str = typer.Option("AIRPORT", "--type", "-t", help="Target type ('AIRPORT' or 'FIR')"),
    duration: float = typer.Option(2.0, "--duration", "-d", help="Disruption duration in hours"),
    capacity_cut: float = typer.Option(50.0, "--cut", "-c", help="Capacity reduction percentage (0 to 100)"),
    date: str = typer.Option("2025-10-15", "--date", help="Simulation date (YYYY-MM-DD)"),
    period: str = typer.Option("202510", "--period", "-p", help="Eurocontrol period"),
) -> None:
    """Simulate systemic delay contagion from an airport runway or FIR capacity shock."""
    ds = FlightDataset(period=period)
    engine = DelayContagionGraphEngine(ds)
    with console.status(f"[cyan]Simulating {duration:.1f}h capacity shock ({capacity_cut:.0f}% cut) on {target.upper()}..."):
        shock = engine.simulate_network_shock(
            disruption_target=target,
            target_type=target_type,
            duration_hours=duration,
            capacity_cut_pct=capacity_cut,
            date_str=date,
        )

    console.print(f"\n[bold green]Network Shock & Systemic Delay Contagion Simulation:[/bold green] [cyan]{shock.target_id}[/cyan] ({shock.target_type})")
    console.print(
        f"Simulated Disruption: [bold yellow]{shock.disruption_duration_hours:.1f} hours @ {shock.capacity_reduction_pct:.0f}% capacity cut[/bold yellow] ({shock.simulated_date})\n"
        f"Directly Delayed Flights: [cyan]{shock.directly_delayed_flights:,}[/cyan] | "
        f"Reactionary Infected Rotations: [bold yellow]{shock.reactionary_infected_flights:,}[/bold yellow] | "
        f"Total Impacted: [bold red]{shock.total_impacted_flights:,} flights[/bold red]\n"
        f"Cumulative Delay: [bold red]{shock.total_delay_hours_incurred:,.1f} flight hours[/bold red] | "
        f"Economic Delay Cost: [bold yellow]€{shock.total_economic_delay_cost_eur:,.2f} EUR[/bold yellow]\n"
        f"Passenger Misconnections: [bold magenta]{shock.estimated_passenger_misconnections:,} passengers[/bold magenta] | "
        f"Cancellation Risk Flights: [red]{shock.estimated_cancellation_risk_flights:,} flights[/red]\n"
    )

    if shock.affected_downstream_airports:
        apt_tab = Table(title="Top Downstream Network Hubs Absorbing Reactionary Contagion", header_style="bold magenta")
        apt_tab.add_column("Hub Airport", style="cyan")
        apt_tab.add_column("Reactionary Delay Absorbed", justify="right", style="yellow")

        for a in shock.affected_downstream_airports:
            apt_tab.add_row(str(a["airport"]), f"{float(a['delay_absorbed_hours']):,.1f} hours")
        console.print(apt_tab)


@app.command("cdo-descent")
def cdo_descent_cmd(
    ectrl_id: int = typer.Argument(..., help="ECTRL Flight ID (e.g. 202007026)"),
    period: str = typer.Option("201611", "--period", "-p", help="Data period ID"),
) -> None:
    """Analyze Continuous Descent Operations (CDO), level-off staircases, and descent fuel waste."""
    ds = FlightDataset(period=period)
    with console.status(f"[cyan]Analyzing CDO descent profile for Flight {ectrl_id}..."):
        report = analyze_cdo_descent(ds, ectrl_id=ectrl_id)

    if not report:
        console.print(f"[bold red]Descent profile not found for flight {ectrl_id}[/bold red]")
        raise typer.Exit(code=1)

    console.print(f"\n[bold green]Continuous Descent Operations (CDO) Report:[/bold green] ECTRL [cyan]{report.ectrl_id}[/cyan]")
    console.print(f"Route: [cyan]{report.adep}[/cyan] ➔ [cyan]{report.ades}[/cyan] | Aircraft: [white]{report.ac_type}[/white] | Cruise FL: [white]{report.cruise_flight_level:.0f}[/white]")
    
    score_color = "green" if report.cdo_compliance_score >= 80 else "yellow" if report.cdo_compliance_score >= 50 else "red"
    console.print(f"CDO Compliance Score: [{score_color} bold]{report.cdo_compliance_score:.1f}%[/{score_color} bold] | Total Descent Time: {report.total_descent_duration_min:.1f} min")
    console.print(f"Level-Off Inefficiencies: [bold red]{report.inefficiency_events_count} events[/bold red] ({report.total_level_or_climb_min:.1f} min un-optimized level flight)")
    console.print(f"Excess Descent Fuel Burn: [bold yellow]{report.excess_fuel_burned_kg:.1f} kg Jet-A[/bold yellow] | Excess CO₂: [bold]{report.excess_co2_kg:.1f} kg[/bold]\n")

    if report.inefficiency_events:
        table = Table(title="Detected Descent Level-Off & Altitude Reversal Events", header_style="bold magenta")
        table.add_column("Event Type", style="bold red")
        table.add_column("Start Time (UTC)")
        table.add_column("End Time (UTC)")
        table.add_column("Duration", justify="right", style="yellow")
        table.add_column("Flight Level", justify="right", style="cyan")
        table.add_column("Approx Coordinates")

        for ev in report.inefficiency_events:
            table.add_row(
                ev.event_type,
                str(ev.start_time),
                str(ev.end_time),
                f"{ev.duration_min:.1f} min",
                f"FL{ev.flight_level:.0f}",
                f"{ev.latitude:.2f}°, {ev.longitude:.2f}°",
            )
        console.print(table)


@app.command("weather-impact")
def weather_impact_cmd(
    start: str = typer.Option("2016-11-01", "--start", "-s", help="Start date (YYYY-MM-DD)"),
    end: str = typer.Option("2016-11-10", "--end", "-e", help="End date (YYYY-MM-DD)"),
    period: str = typer.Option("201611", "--period", "-p", help="Data period ID"),
) -> None:
    """Analyze European macro weather history and direct statistical correlation with air traffic delays."""
    ds = FlightDataset(period=period)
    client = MetarClient()

    with console.status(f"[cyan]Correlating European weather history and flight delay trends ({start} to {end})..."):
        report = analyze_network_weather_impact(ds, client, start_date=start, end_date=end)

    console.print(f"\n[bold green]European Weather Disruption & Air Traffic Correlation Report[/bold green]")
    console.print(f"Time Window: [cyan]{report.start_date} to {report.end_date}[/cyan] | Analyzed Flights: [white]{report.total_flights_analyzed:,}[/white]")
    console.print(f"Monitored Gateways: {', '.join(report.analyzed_hubs)}\n")

    summary_table = Table(title="Statistical Weather Impact Metrics", header_style="bold magenta")
    summary_table.add_column("Metric", style="cyan")
    summary_table.add_column("Value", style="green")

    summary_table.add_row(
        "Pearson Corr (Arrival Delay vs IFR Hours)",
        f"{report.pearson_corr_delay_vs_ifr:+.3f}",
    )
    summary_table.add_row(
        "Pearson Corr (Severe Delays >30m vs Weather Severity)",
        f"{report.pearson_corr_severe_delays_vs_weather:+.3f}",
    )
    summary_table.add_row(
        "Weather Sensitivity (+Delay min per Severity Index Point)",
        f"+{report.delay_sensitivity_minutes_per_severity_point:.2f} min / pt",
    )
    summary_table.add_row(
        "Clear Sky Baseline Arrival Delay",
        f"{report.clear_sky_baseline_delay_min:.2f} min",
    )
    summary_table.add_row(
        "Peak Adverse Weather Day",
        f"{report.worst_weather_day['date']} (Severity {report.worst_weather_day['severity_index']}/10, {report.worst_weather_day['ifr_pct']}% IFR)",
    )
    console.print(summary_table)

    # Daily breakdown table
    trend_table = Table(title="Daily Traffic Delay & Weather Severity Trends", header_style="bold cyan")
    trend_table.add_column("Date", style="bold")
    trend_table.add_column("Daily Flights", justify="right")
    trend_table.add_column("Avg Arr Delay", justify="right", style="yellow")
    trend_table.add_column("Delayed >30m", justify="right", style="red")
    trend_table.add_column("IFR Hours %", justify="right", style="magenta")
    trend_table.add_column("Severity (0-10)", justify="right", style="bold green")

    for rec in report.daily_time_series:
        trend_table.add_row(
            rec.date_str,
            f"{rec.total_flights:,}",
            f"{rec.avg_arr_delay_min:.2f} min",
            f"{rec.pct_flights_delayed_30m:.1f}%",
            f"{rec.ifr_hours_pct:.1f}%",
            f"{rec.composite_weather_severity_index:.1f}",
        )
    console.print(trend_table)


@app.command("airac-diff")
def airac_diff_cmd(
    c1: str = typer.Option("2509", "--c1", help="First AIRAC cycle ID (e.g. 2509)"),
    c2: str = typer.Option("2510", "--c2", help="Second AIRAC cycle ID (e.g. 2510)"),
) -> None:
    """Compare contiguous AIRAC cycle aeronautical configurations (airway routes & FIR boundaries)."""
    with console.status(f"[cyan]Diffing aeronautical configurations: AIRAC {c1} ➔ AIRAC {c2}..."):
        report = compare_airac_cycles(cycle1=c1, cycle2=c2)

    console.print(f"\n[bold green]AIRAC Cycle Configuration Diff:[/bold green] [cyan]{c1}[/cyan] ➔ [cyan]{c2}[/cyan]\n")

    r_table = Table(title="Airway Route Segment Modifications", header_style="bold magenta")
    r_table.add_column("Metric", style="cyan")
    r_table.add_column(f"AIRAC {c1}", justify="right")
    r_table.add_column(f"AIRAC {c2}", justify="right")
    r_table.add_column("Net Evolution", justify="right", style="bold yellow")

    rc = report.route_changes
    r_table.add_row("Total Airway Segments", f"{rc.total_routes_c1:,}", f"{rc.total_routes_c2:,}", f"{rc.total_routes_c2 - rc.total_routes_c1:+,}")
    r_table.add_row("Newly Commissioned Airways", "-", f"{rc.added_routes_count:,}", f"+{rc.added_routes_count:,}")
    r_table.add_row("Decommissioned Airways", f"{rc.deleted_routes_count:,}", "-", f"-{rc.deleted_routes_count:,}")
    r_table.add_row("Modified Waypoint Sequences", "-", f"{rc.modified_routes_count:,}", f"~{rc.modified_routes_count:,}")
    console.print(r_table)

    if rc.sample_added_routes:
        console.print(f"[green]Sample Newly Commissioned Airways:[/green] {', '.join(rc.sample_added_routes)}")
    if rc.sample_deleted_routes:
        console.print(f"[red]Sample Decommissioned Airways:[/red] {', '.join(rc.sample_deleted_routes)}")

    console.print()
    f_table = Table(title="FIR Airspace Boundary & Stratum Modifications", header_style="bold cyan")
    f_table.add_column("Metric", style="cyan")
    f_table.add_column(f"AIRAC {c1}", justify="right")
    f_table.add_column(f"AIRAC {c2}", justify="right")
    f_table.add_column("Net Evolution", justify="right", style="bold yellow")

    fc = report.fir_changes
    f_table.add_row("Total FIR Airspaces", f"{fc.total_firs_c1:,}", f"{fc.total_firs_c2:,}", f"{fc.total_firs_c2 - fc.total_firs_c1:+,}")
    f_table.add_row("Boundary Re-sectorizations", "-", f"{fc.modified_boundaries_count:,}", f"~{fc.modified_boundaries_count:,}")
    console.print(f_table)

    if fc.sample_modified_firs:
        console.print(f"[yellow]Sectors with Re-profiled Boundary Coordinates:[/yellow] {', '.join(fc.sample_modified_firs)}\n")


@app.command("search-flights")
def search_flights_cmd(
    adep: str = typer.Option(None, "--adep", help="Departure airport ICAO (e.g. EGLL)"),
    ades: str = typer.Option(None, "--ades", help="Destination airport ICAO (e.g. KORD)"),
    operator: str = typer.Option(None, "--operator", "-op", help="Airline operator (e.g. BAW, RYR)"),
    ac_type: str = typer.Option(None, "--ac", help="Aircraft type (e.g. B77W, A320)"),
    tail: str = typer.Option(None, "--tail", help="Tail registration (e.g. G-STBA)"),
    time_of_day: str = typer.Option(None, "--tod", help="Time of day: Morning, Afternoon, Evening, Night"),
    date_from: str = typer.Option(None, "--from", help="Start date (YYYY-MM-DD)"),
    date_to: str = typer.Option(None, "--to", help="End date (YYYY-MM-DD)"),
    min_dist: float = typer.Option(None, "--min-dist", help="Minimum distance flown in nm"),
    max_dist: float = typer.Option(None, "--max-dist", help="Maximum distance flown in nm"),
    min_fl: float = typer.Option(None, "--min-fl", help="Minimum cruising flight level"),
    max_fl: float = typer.Option(None, "--max-fl", help="Maximum cruising flight level"),
    period: str = typer.Option("201611", "--period", "-p", help="Data period ID"),
    limit: int = typer.Option(15, "--limit", "-l", help="Max flights to return"),
) -> None:
    """Search and filter flights with human-readable labels across any historical period."""
    ds = FlightDataset(period=period)
    with console.status("[cyan]Searching flights matching specified criteria..."):
        df = ds.search_flights(
            adep=adep,
            ades=ades,
            ac_operator=operator,
            ac_type=ac_type,
            ac_reg=tail,
            time_of_day=time_of_day,
            date_from=date_from,
            date_to=date_to,
            min_distance_nm=min_dist,
            max_distance_nm=max_dist,
            min_fl=min_fl,
            max_fl=max_fl,
            limit=limit,
        )

    if df.empty:
        console.print("[yellow]No flights found matching the specified filter criteria.[/yellow]")
        return

    table = Table(title=f"Flight Search Results (Period: {period}, {len(df)} matches)", header_style="bold magenta")
    table.add_column("Flight Label & Metadata", style="cyan")
    table.add_column("Distance", justify="right", style="green")
    table.add_column("FL", justify="right", style="white")
    table.add_column("Dep Delay", justify="right")
    table.add_column("Arr Delay", justify="right")

    for _, row in df.iterrows():
        arr_d = float(row.get("arr_delay_min") or 0.0)
        dep_d = float(row.get("dep_delay_min") or 0.0)
        arr_color = "red" if arr_d > 15 else "yellow" if arr_d > 5 else "green"
        dep_color = "red" if dep_d > 15 else "yellow" if dep_d > 5 else "green"

        table.add_row(
            row["label"],
            f"{row.get('actual_distance_nm', 0):.0f} nm",
            f"FL{row.get('requested_fl', 0):.0f}",
            f"[{dep_color}]{dep_d:+.0f}m[/{dep_color}]",
            f"[{arr_color}]{arr_d:+.0f}m[/{arr_color}]",
        )
    console.print(table)


@app.command("recurring-series")
def recurring_series_cmd(
    adep: str = typer.Argument(..., help="Departure airport ICAO (e.g. EGLL)"),
    ades: str = typer.Argument(..., help="Destination airport ICAO (e.g. KORD)"),
    operator: str = typer.Option(None, "--operator", "-op", help="Filter airline operator"),
    ac_type: str = typer.Option(None, "--ac", help="Filter aircraft type"),
    time_of_day: str = typer.Option(None, "--tod", help="Filter time-of-day bank (Morning/Afternoon/Evening/Night)"),
    period: str = typer.Option("201611", "--period", "-p", help="Data period ID"),
    limit: int = typer.Option(200, "--limit", "-l", help="Max flights to inspect"),
) -> None:
    """Analyze recurring flights on a corridor day-by-day with diurnal time-of-day assessment."""
    ds = FlightDataset(period=period)
    with console.status(f"[cyan]Analyzing longitudinal recurring series for {adep} -> {ades}..."):
        rep = analyze_recurring_flight_series(
            ds,
            adep=adep,
            ades=ades,
            operator=operator,
            ac_type=ac_type,
            time_of_day=time_of_day,
            limit=limit,
        )

    if not rep:
        console.print(f"[yellow]Not enough recurring flights found for corridor {adep} -> {ades}[/yellow]")
        return

    console.print(f"\n[bold green]Recurring Flight Series & Diurnal Analysis:[/bold green] [cyan]{rep.route}[/cyan]")
    console.print(f"Total Occurrences: [white]{rep.total_flights}[/white] | Dates: [cyan]{rep.date_span}[/cyan]")
    console.print(f"Carrier: [yellow]{rep.filter_operator}[/yellow] | Fleet: [yellow]{rep.filter_ac_type}[/yellow]\n")

    # Overview Table
    ov_table = Table(title="Corridor Operational Variability & Dispersion", header_style="bold magenta")
    ov_table.add_column("Operational Metric", style="cyan")
    ov_table.add_column("Baseline Mean", justify="right", style="green")
    ov_table.add_column("Variability / Dispersion Span", justify="right", style="bold yellow")

    ov_table.add_row("Arrival Delay", f"{rep.mean_arr_delay_min:+.2f} min", f"±{rep.std_arr_delay_min:.2f} min (std)")
    ov_table.add_row("Departure Delay", f"{rep.mean_dep_delay_min:+.2f} min", "-")
    ov_table.add_row("Actual Air Time", f"{rep.mean_air_time_min:.1f} min", f"Δ{rep.air_time_span_min:.1f} min ({rep.min_air_time_min:.0f}m to {rep.max_air_time_min:.0f}m)")
    ov_table.add_row("Flown Distance", f"{rep.mean_distance_nm:.1f} nm", f"Δ{rep.distance_span_nm:.1f} nm detour span")
    console.print(ov_table)

    console.print(f"\n[bold green]Best Operational Day:[/bold green] {rep.best_performing_day['date']} ({rep.best_performing_day['flights']} flights, avg delay {rep.best_performing_day['avg_arr_delay_min']:+.1f} min)")
    console.print(f"[bold red]Worst Operational Day:[/bold red] {rep.worst_performing_day['date']} ({rep.worst_performing_day['flights']} flights, avg delay {rep.worst_performing_day['avg_arr_delay_min']:+.1f} min)\n")

    # Diurnal Banks Table
    diurnal_table = Table(title="Diurnal Time-of-Day Departure Bank Congestion Profile", header_style="bold cyan")
    diurnal_table.add_column("Time-of-Day Departure Bank", style="bold")
    diurnal_table.add_column("Flights", justify="right")
    diurnal_table.add_column("Avg Dep Delay", justify="right", style="yellow")
    diurnal_table.add_column("Avg Arr Delay", justify="right", style="bold red")
    diurnal_table.add_column("Avg Air Time", justify="right", style="green")

    for b in rep.diurnal_banks:
        arr_col = "red" if b.avg_arr_delay_min > 10 else "yellow" if b.avg_arr_delay_min > 0 else "green"
        diurnal_table.add_row(
            b.bank_name,
            f"{b.flight_count}",
            f"{b.avg_dep_delay_min:+.1f} min",
            f"[{arr_col}]{b.avg_arr_delay_min:+.1f} min[/{arr_col}]",
            f"{b.avg_air_time_min:.1f} min",
        )
    console.print(diurnal_table)


@app.command("fir-saturation")
def fir_saturation_cmd(
    period: str = typer.Option("202510", "--period", "-p", help="Eurocontrol period (e.g. 202510)"),
    fir_id: str | None = typer.Option(None, "--fir", help="Specific FIR ID to filter (e.g. LTBBFIR)"),
    date: str | None = typer.Option(None, "--date", "-d", help="Filter by specific date (YYYY-MM-DD)"),
    threshold: int = typer.Option(40, "--threshold", "-t", help="Hourly flight threshold for saturation"),
    top_n: int = typer.Option(10, "--limit", "-n", help="Top N saturated FIRs"),
) -> None:
    """Analyze hourly en-route FIR sector saturation and identify European airspace bottlenecks."""
    with console.status(f"[cyan]Calculating en-route FIR sector saturation for period {period}..."):
        ds = FlightDataset(period=period)
        res = calculate_fir_hourly_saturation(
            ds, fir_id=fir_id, date_str=date, threshold_flights_per_hr=threshold, top_n=top_n
        )

    if not res.get("has_data"):
        console.print(f"[yellow]{res.get('message')}[/yellow]")
        return

    table = Table(
        title=f"🌐 European FIR Sector Saturation (Period: {period}, Threshold: ≥{threshold} flt/hr)",
        header_style="bold magenta",
    )
    table.add_column("FIR ID", style="cyan", justify="left")
    table.add_column("Total Traversals", justify="right")
    table.add_column("Peak Flts/Hr", justify="right", style="bold red")
    table.add_column("Avg Flts/Hr", justify="right")
    table.add_column("Avg Dwell (min)", justify="right")
    table.add_column(f"Hours ≥{threshold}", justify="right", style="yellow")
    table.add_column("Saturation %", justify="right", style="bold green")

    for f in res["top_saturated_firs"]:
        sat_pct = f"{f['saturation_pct']:.1f}%"
        color = "red" if f["saturation_pct"] > 80 else "yellow" if f["saturation_pct"] > 50 else "green"
        table.add_row(
            str(f["fir_id"]),
            f"{int(f['total_traversals']):,}",
            str(f["peak_hourly_flights"]),
            f"{f['avg_hourly_flights']:.1f}",
            f"{f['avg_dwell_min']:.1f}",
            str(f["hours_over_capacity"]),
            f"[{color}]{sat_pct}[/{color}]",
        )
    console.print(table)


@app.command("flight-fir-dwell")
def flight_fir_dwell_cmd(
    ectrl_id: int = typer.Argument(..., help="Eurocontrol Flight ID (e.g. 291262109)"),
    period: str = typer.Option("202510", "--period", "-p", help="Eurocontrol period (e.g. 202510)"),
) -> None:
    """Analyze sector-by-sector en-route dwell efficiency, detecting airborne holding, vectoring, or shortcuts."""
    with console.status(f"[cyan]Evaluating en-route sector traversals for flight {ectrl_id}..."):
        ds = FlightDataset(period=period)
        res = calculate_flight_fir_dwell_inefficiency(ds, ectrl_id=ectrl_id)

    if not res.get("has_data"):
        console.print(f"[yellow]{res.get('message')}[/yellow]")
        return

    console.print(f"\n[bold green]En-Route Sector Traversal Analysis for Flight {ectrl_id} ({period})[/bold green]")
    console.print(f"Summary: [bold cyan]{res['verdict']}[/bold cyan]")
    console.print(
        f"Total Actual En-Route Dwell: {res['total_actual_dwell_min']} min | "
        f"Planned Filed Dwell: {res['total_filed_dwell_min']} min | "
        f"Net Sector Dwell Delta: [bold]{res['net_dwell_diff_min']:+.1f} min[/bold]\n"
    )

    table = Table(title="Traversed Airspace Sectors", header_style="bold magenta")
    table.add_column("Seq", justify="right", style="cyan")
    table.add_column("FIR ID", style="bold white")
    table.add_column("Actual Entry ➔ Exit", style="dim")
    table.add_column("Act Dwell", justify="right")
    table.add_column("Fld Dwell", justify="right")
    table.add_column("Delta (min)", justify="right")
    table.add_column("Status", justify="left")

    for s in res["sectors"]:
        delta_val = s["dwell_diff_min"]
        delta_str = f"{delta_val:+.1f}" if delta_val is not None else "N/A"
        color = "red" if s["status"] == "HOLDING/VECTORING" else "green" if s["status"] == "DIRECT_SHORTCUT" else "white"

        fld_d = f"{s['filed_dwell_min']:.1f}" if s["filed_dwell_min"] is not None else "N/A"
        entry_exit = f"{s['actual_entry'][11:16]} ➔ {s['actual_exit'][11:16]}"

        table.add_row(
            str(s["seq_num"]),
            s["fir_id"],
            entry_exit,
            f"{s['actual_dwell_min']:.1f}m",
            f"{fld_d}m",
            f"[{color}]{delta_str}[/{color}]",
            f"[{color}]{s['status']}[/{color}]",
        )
    console.print(table)


@app.command("external-data")
def external_data_cmd(
    rebuild: bool = typer.Option(False, "--rebuild", help="Force re-parsing and compiling of all external sources"),
) -> None:
    """Compile and audit all external navigation, OpenAP, ICAO EDB, and CRCO unit rate datasets."""
    from flightml.data.external_sources import compile_all_external_sources

    with console.status("[bold cyan]Compiling & verifying external aeronautical reference datasets..."):
        summary = compile_all_external_sources(force=rebuild)

    table = Table(
        title="🧭 Compiled External Reference Datasets (v2.0 Foundation)",
        header_style="bold magenta",
    )
    table.add_column("DuckDB View", style="bold cyan")
    table.add_column("Rows", justify="right", style="green")
    table.add_column("Source Path", style="white")
    table.add_column("Capabilities & KPI Support", style="yellow")

    for view_name, meta in summary.items():
        table.add_row(
            view_name,
            f"{meta['rows']:,}",
            meta["source"],
            meta.get("capabilities", meta.get("supports_sprints", "")),
        )
    console.print(table)


@app.command("nearest-waypoints")
def nearest_waypoints_cmd(
    lat: float = typer.Option(..., "--lat", help="Latitude in decimal degrees"),
    lon: float = typer.Option(..., "--lon", help="Longitude in decimal degrees"),
    radius: float = typer.Option(15.0, "--radius", "-r", help="Search radius in nautical miles"),
    limit: int = typer.Option(10, "--limit", "-l", help="Max waypoints/navaids to return"),
) -> None:
    """Find the closest global 5-letter RNAV waypoints (fix.dat) and radio navaids (nav.dat)."""
    ds = FlightDataset()
    df = ds.find_nearest_waypoints(lat=lat, lon=lon, radius_nm=radius, limit=limit)
    if df.empty:
        console.print(f"[yellow]No waypoints or navaids found within {radius} nm of ({lat}, {lon}).[/yellow]")
        return

    table = Table(
        title=f"Nearest Navigation Fixes & Navaids to ({lat:.4f}°, {lon:.4f}°)",
        header_style="bold magenta",
    )
    table.add_column("Ident", style="bold cyan")
    table.add_column("Type", style="yellow")
    table.add_column("Name", style="white")
    table.add_column("Coordinates", justify="right")
    table.add_column("Freq (MHz)", justify="right", style="green")
    table.add_column("Distance", justify="right", style="bold green")

    for _, r in df.iterrows():
        freq_str = f"{r['frequency_mhz']:.2f}" if r["frequency_mhz"] is not None and str(r["frequency_mhz"]) != "nan" else "—"
        table.add_row(
            str(r["ident"]),
            str(r["kind"]),
            str(r["name"]),
            f"{r['latitude']:.4f}°, {r['longitude']:.4f}°",
            freq_str,
            f"{r['distance_nm']:.2f} nm",
        )
    console.print(table)


@app.command("aua-saturation")
def aua_saturation_cmd(
    period: str = typer.Option("202510", "--period", "-p", help="Eurocontrol period (e.g. 202510)"),
    aua_type: str | None = typer.Option(None, "--type", "-k", help="Filter AUA type: TMA, CTA, UTA"),
    aua_id: str | None = typer.Option(None, "--aua", help="Specific AUA ID filter (e.g. EGTTCTA, EYVITMA)"),
    date: str | None = typer.Option(None, "--date", "-d", help="Filter by specific date (YYYY-MM-DD)"),
    threshold: int = typer.Option(30, "--threshold", "-t", help="Hourly flight saturation threshold"),
    top_n: int = typer.Option(15, "--limit", "-n", help="Top N saturated AUAs"),
) -> None:
    """Analyze hourly ATC Unit Airspace (TMA, CTA, UTA) saturation and sector congestion."""
    with console.status(f"[cyan]Calculating ATC Unit Airspace (AUA) saturation for period {period}..."):
        ds = FlightDataset(period=period)
        res = calculate_aua_hourly_saturation(
            ds,
            aua_type=aua_type,
            aua_id=aua_id,
            date_str=date,
            threshold_flights_per_hr=threshold,
            top_n=top_n,
        )

    if not res.get("has_data"):
        console.print(f"[yellow]{res.get('message')}[/yellow]")
        return

    type_label = f" [{aua_type.upper()}]" if aua_type else " [TMA/CTA/UTA]"
    table = Table(
        title=f"📡 European ATC Unit Airspace (AUA) Saturation{type_label} (Period: {period}, ≥{threshold} flt/hr)",
        header_style="bold magenta",
    )
    table.add_column("AUA ID", style="bold cyan", justify="left")
    table.add_column("Type", style="yellow", justify="center")
    table.add_column("Total Traversals", justify="right")
    table.add_column("Peak Flts/Hr", justify="right", style="bold red")
    table.add_column("Avg Flts/Hr", justify="right")
    table.add_column("Avg Dwell (min)", justify="right")
    table.add_column(f"Hours ≥{threshold}", justify="right", style="yellow")
    table.add_column("Saturation %", justify="right", style="bold green")

    for row in res["top_saturated_auas"]:
        sat_pct = f"{row['saturation_pct']:.1f}%"
        color = "red" if row["saturation_pct"] > 75 else "yellow" if row["saturation_pct"] > 40 else "green"
        table.add_row(
            str(row["aua_id"]),
            str(row["aua_type"]),
            f"{int(row['total_traversals']):,}",
            str(row["peak_hourly_flights"]),
            f"{row['avg_hourly_flights']:.1f}",
            f"{row['avg_dwell_min']:.1f}",
            str(row["hours_over_capacity"]),
            f"[{color}]{sat_pct}[/{color}]",
        )
    console.print(table)


@app.command("flight-aua-dwell")
def flight_aua_dwell_cmd(
    ectrl_id: int = typer.Argument(..., help="Eurocontrol Flight ID"),
    period: str = typer.Option("202510", "--period", "-p", help="Eurocontrol period (e.g. 202510)"),
) -> None:
    """Assess sector-by-sector ATC Unit Airspace (TMA, CTA, UTA) dwell efficiency for a single flight."""
    with console.status(f"[cyan]Evaluating AUA (TMA/CTA/UTA) traversals for flight {ectrl_id}..."):
        ds = FlightDataset(period=period)
        res = calculate_flight_aua_dwell_inefficiency(ds, ectrl_id=ectrl_id)

    if not res.get("has_data"):
        console.print(f"[yellow]{res.get('message')}[/yellow]")
        return

    console.print(
        f"\n[bold green]ATC Unit Airspace (AUA) Dwell Report:[/bold green] Flight {ectrl_id} "
        f"([cyan]{res.get('adep')}[/cyan] ➔ [cyan]{res.get('ades')}[/cyan], {res.get('ac_type')})"
    )
    console.print(
        f"Total Actual AUA Dwell: {res['total_actual_aua_min']:.1f} min | "
        f"Filed AUA Dwell: {res['total_filed_aua_min']:.1f} min | "
        f"Net Delta: [bold]{res['net_aua_dwell_delta_min']:+.1f} min[/bold]"
    )
    console.print(
        f"TMA (Terminal) Dwell Delta: [yellow]{res['tma_dwell_delta_min']:+.1f} min[/yellow] | "
        f"CTA/UTA (En-Route) Dwell Delta: [cyan]{res['enroute_cta_uta_dwell_delta_min']:+.1f} min[/cyan]\n"
    )

    table = Table(title="Traversed ATC Unit Airspaces (TMA / CTA / UTA)", header_style="bold magenta")
    table.add_column("Seq", justify="right", style="cyan")
    table.add_column("AUA ID", style="bold white")
    table.add_column("Type", style="yellow")
    table.add_column("Actual Entry ➔ Exit", style="dim")
    table.add_column("Act Dwell", justify="right")
    table.add_column("Fld Dwell", justify="right")
    table.add_column("Delta (min)", justify="right")
    table.add_column("Status", justify="left")

    for s in res["sectors"]:
        delta_val = s["dwell_diff_min"]
        delta_str = f"{delta_val:+.1f}" if delta_val is not None else "N/A"
        color = (
            "red"
            if s["status"] == "HOLDING_OR_VECTORING"
            else "green"
            if s["status"] == "DIRECT_SHORTCUT"
            else "white"
        )
        fld_d = f"{s['filed_dwell_min']:.1f}m" if s["filed_dwell_min"] is not None else "N/A"
        entry_exit = f"{s['actual_entry'][11:16]} ➔ {s['actual_exit'][11:16]}"
        table.add_row(
            str(s["seq_num"]),
            s["aua_id"],
            s["aua_type"],
            entry_exit,
            f"{s['actual_dwell_min']:.1f}m",
            fld_d,
            f"[{color}]{delta_str}[/{color}]",
            f"[{color}]{s['status']}[/{color}]",
        )
    console.print(table)


@app.command("taxi-out")
def taxi_out_cmd(
    airport: str | None = typer.Option(None, "--airport", "-a", help="Optional airport ICAO filter (e.g. EGLL, LFPG)"),
    date: str | None = typer.Option(None, "--date", "-d", help="Optional date filter (YYYY-MM-DD)"),
    period: str = typer.Option("202510", "--period", "-p", help="Eurocontrol period (e.g. 202510)"),
    min_flights: int = typer.Option(50, "--min-flights", help="Minimum departures required to include airport"),
    limit: int = typer.Option(15, "--limit", "-n", help="Top N airports by Additional Taxi-Out Time (ATOT)"),
) -> None:
    """Compute ICAO KPI02 Additional Taxi-Out Time (ATOT), UTOT baselines, and LTO idle emissions across airports."""
    with console.status(f"[cyan]Analyzing surface taxi-out performance & ICAO KPI02 ATOT (Period: {period})..."):
        ds = FlightDataset(period=period)
        res = analyze_airport_taxi_out_performance(
            ds, airport_icao=airport, date_str=date, min_flights=min_flights, top_n=limit
        )

    if not res.get("has_data"):
        console.print(f"[yellow]{res.get('message')}[/yellow]")
        return

    table = Table(
        title=f"🛞 Airport Surface Movement & ICAO KPI02 Additional Taxi-Out Time (ATOT) — Period {period}",
        header_style="bold magenta",
    )
    table.add_column("Airport", style="bold cyan")
    table.add_column("Deps", justify="right")
    table.add_column("UTOT (p20)", justify="right", style="green")
    table.add_column("Actual Taxi", justify="right")
    table.add_column("KPI02 ATOT", justify="right", style="bold red")
    table.add_column("p95 Taxi", justify="right", style="yellow")
    table.add_column("Excess Queue Hrs", justify="right")
    table.add_column("Excess Fuel (t)", justify="right", style="yellow")
    table.add_column("Excess CO₂ (t)", justify="right", style="bold red")
    table.add_column("NOx / CO (kg)", justify="right", style="dim")

    for r in res["airports"]:
        table.add_row(
            str(r["adep"]),
            f"{int(r['departures']):,}",
            f"{r['unimpeded_utot_min']:.1f}m",
            f"{r['avg_actual_taxi_min']:.1f}m",
            f"+{r['avg_additional_atot_min']:.1f}m",
            f"{r['p95_taxi_out_min']:.1f}m",
            f"{r['total_excess_taxi_hours']:,.1f}h",
            f"{r['excess_taxi_fuel_kg'] / 1000.0:,.1f}t",
            f"{r['excess_taxi_co2_kg'] / 1000.0:,.1f}t",
            f"{r['excess_nox_kg']:,.0f} / {r['excess_co_kg']:,.0f}",
        )
    console.print(table)


@app.command("flight-taxi-out")
def flight_taxi_out_cmd(
    ectrl_id: int = typer.Argument(..., help="Eurocontrol Flight ID"),
    period: str = typer.Option("202510", "--period", "-p", help="Eurocontrol period (e.g. 202510)"),
) -> None:
    """Evaluate single-flight surface taxi-out queue delay (ICAO KPI02 ATOT) and ICAO EDB v32B idle emissions."""
    with console.status(f"[cyan]Evaluating surface taxi-out & LTO idle emissions for flight {ectrl_id}..."):
        ds = FlightDataset(period=period)
        rep = analyze_flight_taxi_out(ds, ectrl_id=ectrl_id)

    if not rep:
        console.print(f"[yellow]No TAXI_OUT record found for flight {ectrl_id} in period {period}.[/yellow]")
        return

    table = Table(
        title=f"🛞 Single-Flight Surface Taxi-Out & ICAO EDB Idle Emissions — Flight {rep.ectrl_id} ({rep.adep} ➔ {rep.ades})",
        header_style="bold magenta",
    )
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Aircraft & Default Engine", f"{rep.ac_type} (Wake {rep.wake_category}) — {rep.default_engine}")
    table.add_row("Off-Block ➔ Takeoff (UTC)", f"{rep.off_block_time} ➔ {rep.takeoff_time}")
    table.add_row("Actual vs Filed Taxi-Out", f"{rep.actual_taxi_out_min:.1f} min (Filed: {rep.filed_taxi_out_min:.1f} min, Δ {rep.filed_vs_actual_delta_min:+.1f} min)")
    table.add_row("Unimpeded Baseline (UTOT p20)", f"{rep.unimpeded_utot_min:.1f} min at {rep.adep}")
    table.add_row("ICAO KPI02 Additional Taxi-Out (ATOT)", f"[bold red]+{rep.additional_atot_min:.1f} min[/bold red] ({rep.congestion_status})")
    table.add_row("7% Thrust Idle + APU Fuel Rate", f"{rep.idle_fuel_rate_kg_min:.2f} kg/min")
    table.add_row("Total Surface Taxi Fuel Burn", f"{rep.total_taxi_fuel_kg:,.1f} kg")
    table.add_row("Excess Queue Fuel & CO₂ (ATOT)", f"[bold yellow]{rep.excess_atot_fuel_kg:,.1f} kg Jet-A[/bold yellow] ({rep.excess_co2_kg:,.1f} kg CO₂)")
    table.add_row("Excess LTO Gaseous Emissions", f"NOx: {rep.excess_nox_g:,.1f} g | CO: {rep.excess_co_g:,.1f} g | HC: {rep.excess_hc_g:,.1f} g")
    table.add_row("Excess LTO nvPM Soot Mass", f"{rep.excess_nvpm_mg:,.1f} mg")
    table.add_row("Estimated Excess Queue Fuel Cost", f"[bold yellow]€{rep.excess_fuel_cost_eur:,.2f} EUR[/bold yellow] (@ €{rep.fuel_price_eur_per_gallon:.3f}/gal)")

    console.print(table)


@app.command("pru-scorecard")
def pru_scorecard_cmd(
    ectrl_id: int = typer.Argument(..., help="Eurocontrol Flight ID"),
    period: str = typer.Option("202510", "--period", "-p", help="Eurocontrol period (e.g. 201611, 202510)"),
) -> None:
    """Compute ICAO GANP & Eurocontrol PRU Scorecard (KPI04 KEP, KPI05 KEA, KPI08 ASMA, KPI19 Level-Capping)."""
    with console.status(f"[cyan]Computing ICAO GANP / Eurocontrol PRU Scorecard for flight {ectrl_id}..."):
        ds = FlightDataset(period=period)
        sc = compute_flight_pru_kpis(ds, ectrl_id=ectrl_id)

    if not sc:
        console.print(f"[red]Flight {ectrl_id} not found in period {period}[/red]")
        raise typer.Exit(code=1)

    table = Table(
        title=f"📏 ICAO GANP & Eurocontrol PRU Performance Scorecard — Flight {sc.ectrl_id} ({sc.adep} ➔ {sc.ades}, {sc.ac_type})",
        header_style="bold magenta",
    )
    table.add_column("PRU / ICAO KPI", style="cyan")
    table.add_column("Measured Value", style="bold green")
    table.add_column("Operational Interpretation", style="yellow")

    table.add_row(
        "Great-Circle O&D vs Achieved En-Route",
        f"{sc.great_circle_od_nm:.1f} nm O&D | {sc.enroute_achieved_dist_nm:.1f} nm (>40nm)",
        "40 nm origin/destination cylinders clipped",
    )
    table.add_row(
        "KPI04 (KEP — Filed En-Route Inefficiency)",
        f"{sc.kpi04_kep_pct:.2f}% ({sc.enroute_filed_dist_nm:.1f} nm)",
        "Flight plan route design vs achieved distance",
    )
    table.add_row(
        "KPI05 (KEA — Actual En-Route Inefficiency)",
        f"{sc.kpi05_kea_pct:.2f}% ({sc.enroute_actual_dist_nm:.1f} nm)",
        sc.enroute_routing_verdict,
    )
    table.add_row(
        "Tactical ATC Shortcut / Vectoring (KEA - KEP)",
        f"{sc.tactical_kea_minus_kep_pct:+.2f}% ({sc.tactical_distance_delta_nm:+.1f} nm)",
        "Direct shortcut (<0) vs tactical vectoring (>0)",
    )
    table.add_row(
        "KPI08 (ASMA 40nm Arrival Transit / Additional)",
        f"{sc.asma_40nm_actual_min:.1f} min (Add: +{sc.kpi08_asma_40nm_additional_min:.1f} min)",
        f"Unimpeded baseline: {sc.asma_40nm_unimpeded_min:.1f}m | 100nm: {sc.asma_100nm_actual_min:.1f}m",
    )
    table.add_row(
        "KPI19 (Cruise Level-Capping: Req vs Max FL)",
        f"FL{sc.requested_fl:.0f} req vs FL{sc.max_actual_fl:.0f} act (Δ -{sc.level_cap_delta_fl:.0f} FL)",
        f"Capped: {sc.is_level_capped} | Excess Fuel: +{sc.level_cap_excess_fuel_kg:.1f} kg",
    )
    table.add_row(
        "Lower FIR vs Upper UIR/UTA Dwell Split",
        f"Lower FIR: {sc.lower_fir_dwell_min:.1f}m | Upper UIR: {sc.upper_uir_dwell_min:.1f}m",
        f"Arrival TMA ({sc.arrival_tma_id or 'N/A'}): {sc.arrival_tma_dwell_min or 0.0:.1f}m",
    )
    console.print(table)


@app.command("cco-climb")
def cco_climb_cmd(
    ectrl_id: int = typer.Argument(..., help="Eurocontrol Flight ID"),
    period: str = typer.Option("202510", "--period", "-p", help="Eurocontrol period (e.g. 201611, 202510)"),
) -> None:
    """Analyze Continuous Climb Operations (KPI17 CCO), departure SID level-offs, and climb fuel penalty."""
    with console.status(f"[cyan]Analyzing CCO departure climb profile for Flight {ectrl_id}..."):
        ds = FlightDataset(period=period)
        rep = analyze_cco_climb(ds, ectrl_id=ectrl_id)

    if not rep:
        console.print(f"[red]Climb profile not found for flight {ectrl_id}[/red]")
        raise typer.Exit(code=1)

    score_color = "green" if rep.cco_compliance_score >= 85 else "yellow" if rep.cco_compliance_score >= 60 else "red"
    console.print(
        f"\n[bold green]Continuous Climb Operations (KPI17 CCO) Report:[/bold green] Flight [cyan]{rep.ectrl_id}[/cyan] "
        f"({rep.adep} ➔ {rep.ades}, {rep.ac_type})"
    )
    console.print(
        f"CCO Compliance Score: [{score_color} bold]{rep.cco_compliance_score:.1f}%[/{score_color} bold] | "
        f"Total Climb Time to FL{rep.cruise_flight_level:.0f}: {rep.total_climb_duration_min:.1f} min"
    )
    console.print(
        f"Climb Level-Offs: [bold red]{rep.inefficiency_events_count} events[/bold red] ({rep.total_level_off_min:.1f} min) | "
        f"Excess Climb Fuel: [bold yellow]{rep.excess_fuel_burned_kg:.1f} kg[/bold yellow] ({rep.excess_co2_kg:.1f} kg CO₂)\n"
    )

    if rep.inefficiency_events:
        table = Table(title="Detected Departure Climb Level-Off Events", header_style="bold magenta")
        table.add_column("Event Type", style="bold red")
        table.add_column("Start Time (UTC)")
        table.add_column("End Time (UTC)")
        table.add_column("Duration", justify="right", style="yellow")
        table.add_column("Flight Level", justify="right", style="cyan")
        table.add_column("Coordinates")
        for ev in rep.inefficiency_events:
            table.add_row(
                ev.event_type,
                ev.start_time,
                ev.end_time,
                f"{ev.duration_min:.1f} min",
                f"FL{ev.flight_level:.0f}",
                f"{ev.latitude:.2f}°, {ev.longitude:.2f}°",
            )
        console.print(table)


@app.command("level-capping")
def level_capping_cmd(
    period: str = typer.Option("202510", "--period", "-p", help="Eurocontrol period (e.g. 201611, 202510)"),
    operator: str | None = typer.Option(None, "--operator", "-op", help="Optional airline ICAO filter"),
    min_dist: float = typer.Option(250.0, "--min-dist", help="Minimum flight distance in nm"),
    limit: int = typer.Option(12, "--limit", "-n", help="Top N corridors by level-capped flights"),
) -> None:
    """Scan the network for KPI19 Cruise Flight-Level Capping (actual peak FL restricted ≥2,000 ft below Requested FL)."""
    with console.status(f"[cyan]Scanning period {period} for KPI19 Cruise Level-Capping..."):
        ds = FlightDataset(period=period)
        res = analyze_network_level_capping(ds, operator=operator, min_distance_nm=min_dist, top_n=limit)

    console.print(
        f"\n[bold green]KPI19 Cruise Flight-Level Capping Summary ({period}):[/bold green] "
        f"Analyzed: [white]{res['analyzed_flights']:,}[/white] | "
        f"Level-Capped (≥20 FL deficit): [bold red]{res['level_capped_flights']:,} ({res['level_capped_pct']:.2f}%)[/bold red] | "
        f"Mean FL Deficit: [yellow]-{res['mean_fl_deficit']:.1f} FL[/yellow]\n"
    )

    table = Table(title=f"Top Level-Capped Corridors (Period {period})", header_style="bold magenta")
    table.add_column("Corridor", style="bold cyan")
    table.add_column("Total Flts", justify="right")
    table.add_column("Capped Flts", justify="right", style="bold red")
    table.add_column("Capped %", justify="right", style="yellow")
    table.add_column("Avg Req FL", justify="right")
    table.add_column("Avg Act Max FL", justify="right", style="green")
    table.add_column("Avg Deficit", justify="right", style="red")

    for r in res["top_capped_corridors"]:
        table.add_row(
            str(r["corridor"]),
            f"{int(r['total_flights']):,}",
            f"{int(r['capped_flights']):,}",
            f"{r['level_capped_pct']:.1f}%",
            f"FL{r['avg_requested_fl']:.0f}",
            f"FL{r['avg_actual_max_fl']:.0f}",
            f"-{r['avg_fl_deficit']:.1f} FL",
        )
    console.print(table)


@app.command("fra-analysis")
def fra_analysis_cmd(
    ectrl_id: int = typer.Argument(..., help="Eurocontrol Flight ID"),
    period: str = typer.Option("202510", "--period", "-p", help="Eurocontrol period (e.g. 201611, 202510)"),
    tolerance: float = typer.Option(2.5, "--tolerance", "-t", help="Waypoint snap tolerance in nm"),
    min_fl: float = typer.Option(305.0, "--min-fl", help="Minimum flight level for mandated FRA stratum (default: FL305)"),
) -> None:
    """Snap 4D waypoints to ATS airways (raw_routes), RNAV fixes (fix.dat), and navaids (nav.dat) to measure Free Route Airspace (FRA) directness."""
    with console.status(f"[cyan]Snapping 4D waypoints & evaluating Free Route Airspace (FRA) adherence for flight {ectrl_id}..."):
        ds = FlightDataset(period=period)
        rep = analyze_flight_fra_adherence(ds, ectrl_id=ectrl_id, snap_tolerance_nm=tolerance, min_fl=min_fl)

    if not rep:
        console.print(f"[red]Flight {ectrl_id} not found in period {period}[/red]")
        raise typer.Exit(code=1)

    console.print(
        f"\n[bold green]Free Route Airspace (FRA) & Airway Snapping Report:[/bold green] Flight [cyan]{rep.ectrl_id}[/cyan] "
        f"({rep.adep} ➔ {rep.ades}, {rep.ac_type})"
    )
    console.print(
        f"Overall En-Route Directness: [bold cyan]{rep.fra_directness_index_pct:.1f}%[/bold cyan] ({rep.fra_direct_distance_nm:.1f} nm DCT) | "
        f"Structured ATS Airway Adherence: [yellow]{rep.ats_airway_adherence_pct:.1f}%[/yellow] ({rep.ats_airway_distance_nm:.1f} nm)"
    )
    if rep.fl305_enroute_distance_nm > 0:
        console.print(
            f"Upper Mandated FRA Stratum (≥FL{min_fl:.0f}) Directness: [bold green]{rep.fl305_fra_directness_index_pct:.1f}%[/bold green] "
            f"({rep.fl305_fra_direct_distance_nm:.1f} nm DCT of {rep.fl305_enroute_distance_nm:.1f} nm enroute)"
        )
    console.print(
        f"En-Route Waypoints: {rep.total_enroute_waypoints} "
        f"(Airway: {rep.airway_waypoints_count}, FRA Fix DCT: {rep.fra_fix_dct_waypoints_count}, Radar DCT: {rep.tactical_dct_waypoints_count})"
    )
    if rep.distinct_airways_used:
        console.print(f"[green]Snapped ATS Airways:[/green] {', '.join(rep.distinct_airways_used)}")
    if rep.sample_snapped_fixes:
        console.print(f"[cyan]Snapped 5-Letter Fixes / Navaids:[/cyan] {', '.join(rep.sample_snapped_fixes)}\n")


@app.command("radio-workload")
def radio_workload_cmd(
    airport: str = typer.Option("EGLL", "--airport", "-a", help="Airport ICAO code (e.g. EGLL, LFPG, EHAM)"),
    date: str | None = typer.Option(None, "--date", "-d", help="Optional date filter (YYYY-MM-DD)"),
    period: str = typer.Option("202510", "--period", "-p", help="Eurocontrol period (e.g. 202510)"),
) -> None:
    """Estimate ATC Controller-Pilot VHF radio frequency workload and voice channel occupancy (%)."""
    with console.status(f"[cyan]Estimating VHF radio frequency workload for {airport.upper()} ({period})..."):
        ds = FlightDataset(period=period)
        res = estimate_airport_and_sector_radio_workload(ds, airport_icao=airport, date_str=date)

    console.print(
        f"\n[bold green]VHF Radio Frequency Workload & Communications Occupancy:[/bold green] [cyan]{res['airport_icao']}[/cyan] (Period {period})"
    )
    console.print(
        f"Peak Hourly Movements: [bold white]{res['peak_hourly_movements']} mvts/hr[/bold white] (Avg: {res['avg_hourly_movements']} mvts/hr) | "
        f"Cataloged VHF Channels: {res['total_vhf_channels_cataloged']} | Terminal ILS/VOR/DME Navaids: {res['associated_ils_vor_dme_count']}"
    )
    console.print(
        f"Primary Communications Bottleneck: [bold red]{res['primary_comms_bottleneck']}[/bold red] "
        f"(Peak Voice Occupancy: {res['peak_voice_occupancy_pct']:.1f}%)\n"
    )

    table = Table(title=f"ATC Position VHF Channel Allocation & Peak Occupancy ({res['airport_icao']})", header_style="bold magenta")
    table.add_column("ATC Position", style="bold cyan")
    table.add_column("Effective VHF Ch", justify="right")
    table.add_column("Sample Frequencies (MHz)", style="dim")
    table.add_column("Peak Mvts / Ch", justify="right", style="yellow")
    table.add_column("Est. Voice Occupancy %", justify="right", style="bold red")
    table.add_column("Status", style="green")

    for p in res["positions"]:
        freqs_str = ", ".join(f"{f:.3f}" for f in p["sample_frequencies_mhz"]) or "Regional TRACON"
        table.add_row(
            p["atc_position"],
            str(p["effective_channels"]),
            freqs_str,
            f"{p['peak_movements_per_channel']:.1f}",
            f"{p['estimated_voice_occupancy_pct']:.1f}%",
            p["workload_status"],
        )
    console.print(table)


@app.command("crco-cost")
def crco_cost_cmd(
    ectrl_id: int = typer.Argument(..., help="Eurocontrol Flight ID"),
    period: str = typer.Option("202510", "--period", "-p", help="Eurocontrol period (e.g. 201611, 202510)"),
) -> None:
    """Compute Eurocontrol CRCO En-Route Navigation Charges (EUR) and Total Direct Operating Cost (Fuel EUR + Navigation EUR)."""
    with console.status(f"[cyan]Calculating Eurocontrol CRCO route charges & direct operating cost for flight {ectrl_id}..."):
        ds = FlightDataset(period=period)
        rep = compute_flight_crco_charges(ds, ectrl_id=ectrl_id)

    if not rep:
        console.print(f"[red]Flight {ectrl_id} not found in period {period}[/red]")
        raise typer.Exit(code=1)

    console.print(
        f"\n[bold green]Eurocontrol CRCO En-Route Charges & Direct Route Economics:[/bold green] "
        f"Flight [cyan]{rep.ectrl_id}[/cyan] ({rep.adep} ➔ {rep.ades}, {rep.ac_type})"
    )
    console.print(
        f"Aircraft MTOW: [white]{rep.mtow_tons:.1f} t[/white] (Weight Factor: [cyan]{rep.crco_weight_factor:.3f}[/cyan]) | "
        f"Distance: [white]{rep.actual_distance_nm:.1f} nm ({rep.actual_distance_km:.1f} km)[/white] | "
        f"Total Service Units: [yellow]{rep.total_service_units:.2f}[/yellow]"
    )
    console.print(
        f"Actual CRCO Route Charge: [bold cyan]€{rep.actual_crco_charge_eur:,.2f} EUR[/bold cyan] (Filed: €{rep.filed_crco_charge_eur:,.2f} EUR, Δ €{rep.crco_charge_delta_eur:+,.2f}) | "
        f"Est. Jet-A Fuel Cost: [bold yellow]€{rep.estimated_total_fuel_cost_eur:,.2f} EUR[/bold yellow]"
    )
    console.print(
        f"Total Direct Route Cost (Fuel + CRCO): [bold green]€{rep.total_direct_route_cost_eur:,.2f} EUR[/bold green] "
        f"(CRCO Share: {rep.crco_share_of_direct_cost_pct:.1f}%)\n"
    )

    table = Table(title="FIR Charging Zone Breakdown (Eurocontrol CRCO Unit Rates in EUR)", header_style="bold magenta")
    table.add_column("FIR ID", style="bold cyan")
    table.add_column("Zone", justify="center", style="yellow")
    table.add_column("State / Charging Zone", style="white")
    table.add_column("Dwell", justify="right")
    table.add_column("Est Dist (km)", justify="right")
    table.add_column("Service Units", justify="right")
    table.add_column("Unit Rate (€)", justify="right", style="cyan")
    table.add_column("Charge (€)", justify="right", style="bold green")

    for b in rep.fir_breakdown:
        table.add_row(
            b.fir_id,
            b.zone_code,
            b.country_name,
            f"{b.dwell_min:.1f}m",
            f"{b.estimated_distance_km:.1f}",
            f"{b.service_units:.2f}",
            f"€{b.unit_rate_eur:.2f}",
            f"€{b.charge_eur:,.2f}",
        )
    console.print(table)


@app.command("route-economics")
def route_economics_cmd(
    adep: str = typer.Option("EGLL", "--adep", help="Origin airport ICAO"),
    ades: str = typer.Option("LTFM", "--ades", help="Destination airport ICAO"),
    ac_type: str | None = typer.Option(None, "--ac", help="Optional aircraft type filter"),
    period: str = typer.Option("202510", "--period", "-p", help="Eurocontrol period"),
    limit: int = typer.Option(15, "--limit", "-n", help="Max flights to compare"),
) -> None:
    """Compare CRCO route charges vs. Jet-A fuel burn across a corridor (in EUR) to detect Route-Charge Avoidance detours."""
    with console.status(f"[cyan]Analyzing CRCO route charges vs. fuel burn on {adep} ➔ {ades} ({period})..."):
        ds = FlightDataset(period=period)
        res = detect_route_charge_avoidance(ds, adep=adep, ades=ades, ac_type=ac_type, limit=limit)

    console.print(
        f"\n[bold green]Corridor Route Economics (CRCO Navigation Charges vs. Fuel Burn in EUR):[/bold green] "
        f"[cyan]{res['corridor']}[/cyan] (Analyzed: {res['analyzed_flights']} flights, Avoidance Candidates: {res.get('avoidance_candidates_count', 0)})\n"
    )

    table = Table(title=f"Corridor Direct Cost Breakdown in Euros ({res['corridor']})", header_style="bold magenta")
    table.add_column("Flight ID", style="cyan")
    table.add_column("Operator", style="yellow")
    table.add_column("AC", style="white")
    table.add_column("Dist (nm)", justify="right")
    table.add_column("CRCO Fee (€)", justify="right", style="cyan")
    table.add_column("Fuel Cost (€)", justify="right", style="yellow")
    table.add_column("Total Direct (€)", justify="right", style="bold green")
    table.add_column("Top Cost FIR", style="dim")

    for f in res["flights"][:12]:
        table.add_row(
            str(f["ectrl_id"]),
            str(f["ac_operator"]),
            str(f["ac_type"]),
            f"{f['actual_distance_nm']:.1f}",
            f"€{f['crco_charge_eur']:,.2f}",
            f"€{f['fuel_cost_eur']:,.2f}",
            f"€{f['total_direct_cost_eur']:,.2f}",
            str(f["most_expensive_fir"] or "—"),
        )
    console.print(table)


@app.command("conflict-scan")
def conflict_scan_cmd(
    date: str | None = typer.Option(None, "--date", "-d", help="Date YYYY-MM-DD (defaults to first day of period)"),
    hour: int = typer.Option(10, "--hour", "-h", help="UTC hour (0-23)"),
    horiz_nm: float = typer.Option(5.0, "--horiz-nm", help="Horizontal separation threshold in nm"),
    vert_fl: float = typer.Option(10.0, "--vert-fl", help="Vertical separation threshold in Flight Levels (10 FL = 1,000 ft)"),
    period: str = typer.Option("202510", "--period", "-p", help="Eurocontrol period"),
    limit: int = typer.Option(15, "--limit", "-n", help="Max proximity events to display"),
) -> None:
    """Scan 4D trajectories for co-altitude aircraft proximity events (<5 nm, <=1,000 ft) and compute airspace complexity."""
    with console.status(f"[cyan]Scanning 4D airspace trajectories for co-altitude proximity events ({period}, {hour:02d}:00 UTC)..."):
        ds = FlightDataset(period=period)
        rep = scan_airspace_proximity_events(
            ds, date_str=date, hour=hour, horiz_sep_nm=horiz_nm, vert_sep_fl=vert_fl, limit=limit
        )
        comp = compute_sector_complexity_index(ds, date_str=rep.date_str, hour=hour)

    console.print(
        f"\n[bold green]4D Co-Altitude Airspace Proximity & Complexity Scan:[/bold green] "
        f"[cyan]{rep.date_str} @ {rep.hour_utc:02d}:00 UTC[/cyan] (Threshold: ≤{horiz_nm} nm / ≤{vert_fl*100:.0f} ft)"
    )
    console.print(
        f"Proximity Pairs Detected: [bold yellow]{rep.events_detected}[/bold yellow] | "
        f"Loss-of-Separation Alerts (<3nm/<1000ft): [bold red]{rep.loss_of_sep_alerts}[/bold red]\n"
    )

    if rep.events:
        table = Table(title="Detected Co-Altitude Aircraft Proximity Events", header_style="bold magenta")
        table.add_column("Flight 1 (Op/AC)", style="cyan")
        table.add_column("Flight 2 (Op/AC)", style="cyan")
        table.add_column("Time (UTC)", style="dim")
        table.add_column("Horiz Sep", justify="right", style="bold red")
        table.add_column("Vert Sep", justify="right", style="yellow")
        table.add_column("Flight Levels", justify="center")
        table.add_column("Severity", style="white")

        for e in rep.events[:12]:
            table.add_row(
                f"{e.flight_1_id} ({e.operator_1}/{e.ac_type_1})",
                f"{e.flight_2_id} ({e.operator_2}/{e.ac_type_2})",
                e.timestamp_utc[11:19],
                f"{e.horizontal_sep_nm:.2f} nm",
                f"{e.vertical_sep_ft:.0f} ft",
                f"FL{e.fl_1:.0f}/FL{e.fl_2:.0f}",
                e.severity,
            )
        console.print(table)

    if comp.get("sectors"):
        c_table = Table(title="Top Dynamic Complexity Grid Sectors (5°x5° Cells)", header_style="bold cyan")
        c_table.add_column("Grid Sector", style="bold white")
        c_table.add_column("Active Flights", justify="right")
        c_table.add_column("Vertical Climb/Desc %", justify="right", style="yellow")
        c_table.add_column("FL Dispersion", justify="right")
        c_table.add_column("Complexity Score", justify="right", style="bold green")
        for s in comp["sectors"][:6]:
            c_table.add_row(
                str(s["grid_sector"]),
                str(s["active_flights"]),
                f"{s['vertical_transition_pct']:.1f}%",
                f"±{s['fl_dispersion']:.1f} FL",
                f"{s['dynamic_complexity_score']:.1f}",
            )
        console.print(c_table)


@app.command("runway-safety")
def runway_safety_cmd(
    ectrl_id: int = typer.Argument(..., help="Eurocontrol Flight ID"),
    period: str = typer.Option("202510", "--period", "-p", help="Eurocontrol period"),
) -> None:
    """Assess arrival runway braking action, density altitude, crosswind limits, and landing distance safety margin."""
    with console.status(f"[cyan]Assessing arrival runway braking & landing distance safety margin for flight {ectrl_id}..."):
        ds = FlightDataset(period=period)
        rep = assess_flight_runway_safety(ds, metar_client=None, ectrl_id=ectrl_id, fetch_live_metar=False)

    if not rep:
        console.print(f"[red]Flight {ectrl_id} not found in period {period}[/red]")
        raise typer.Exit(code=1)

    table = Table(
        title=f"🛬 Arrival Runway Safety, Density Altitude & Braking Margin — Flight {rep.ectrl_id} (➔ {rep.ades})",
        header_style="bold magenta",
    )
    table.add_column("Safety Parameter", style="cyan")
    table.add_column("Measured / Computed Value", style="bold green")

    table.add_row("Aircraft & Wake Category", f"{rep.ac_type} (Wake {rep.wake_category}) — Operator: {rep.ac_operator}")
    table.add_row("Recommended Arrival Runway", f"RWY {rep.recommended_runway} (Hdg {rep.runway_heading_deg:.0f}°, Surface: {rep.runway_surface_type})")
    table.add_row("ILS Precision Category", rep.ils_precision_category)
    table.add_row("Field Elevation / Pressure / Density Alt", f"Elev: {rep.airport_elevation_ft:.0f} ft | PA: {rep.pressure_altitude_ft:.0f} ft | DA: {rep.density_altitude_ft:.0f} ft (ISA {rep.isa_temp_deviation_c:+.1f}°C)")
    table.add_row("Runway Surface & Braking Code", f"{rep.runway_surface_condition} — ICAO Code: {rep.braking_action_code}")
    table.add_row("Runway Wind Components", f"Headwind: {rep.headwind_kts:.1f} kts | Crosswind: {rep.crosswind_kts:.1f} kts | Tailwind: {rep.tailwind_kts:.1f} kts")
    table.add_row("Available Landing Distance (LDA)", f"{rep.available_lda_m:,.0f} m ({rep.available_lda_ft:,.0f} ft)")
    table.add_row("Required Factored Landing Distance", f"{rep.factored_required_landing_dist_m:,.0f} m (Unfactored: {rep.unfactored_landing_dist_m:,.0f} m)")
    table.add_row("Stopping Safety Margin & LDA Usage", f"+{rep.landing_distance_safety_margin_m:,.0f} m margin ({rep.lda_utilization_pct:.1f}% of LDA)")
    table.add_row("Overall Runway Safety Risk", f"[bold yellow]{rep.safety_risk_level}[/bold yellow]")
    console.print(table)


@app.command("contrail-impact")
def contrail_impact_cmd(
    ectrl_id: int = typer.Argument(..., help="Eurocontrol Flight ID"),
    period: str = typer.Option("202510", "--period", "-p", help="Eurocontrol period"),
) -> None:
    """Evaluate upper-air wind-optimal routing (TAS vs GS) and persistent contrail ISSR formation & avoidance."""
    with console.status(f"[cyan]Analyzing upper-air winds & Schmidt-Appleman contrail ISSR profile for flight {ectrl_id}..."):
        ds = FlightDataset(period=period)
        rep = analyze_flight_wind_and_contrails(ds, ectrl_id=ectrl_id)

    if not rep:
        console.print(f"[red]Flight {ectrl_id} not found in period {period}[/red]")
        raise typer.Exit(code=1)

    table = Table(
        title=f"🌬️ Upper-Air Winds & Persistent Contrail (ISSR) Climate Analysis — Flight {rep.ectrl_id} ({rep.adep} ➔ {rep.ades})",
        header_style="bold magenta",
    )
    table.add_column("Upper-Air / Climate Metric", style="cyan")
    table.add_column("Value & Tactical Guidance", style="bold green")

    table.add_row("Avg Groundspeed vs True Airspeed", f"GS: {rep.avg_groundspeed_kts:.1f} kts | TAS: {rep.avg_true_airspeed_kts:.1f} kts")
    table.add_row("Net Upper-Air Wind Component", f"{rep.avg_tailwind_component_kts:+.1f} kts ({rep.wind_routing_verdict})")
    table.add_row("Wind Time Savings vs Still Air", f"{rep.wind_time_savings_min:+.1f} min")
    table.add_row("Persistent Contrail (ISSR) Exposure", f"[bold yellow]{rep.persistent_contrail_distance_nm:.1f} nm ({rep.persistent_contrail_pct:.1f}% of cruise)[/bold yellow] ({rep.persistent_contrail_duration_min:.1f} min)")
    table.add_row("Direct CO₂ vs Contrail Cirrus CO₂e", f"Direct CO₂: {rep.direct_co2_tons:.2f} t | Contrail GWP100: +{rep.contrail_co2e_tons:.2f} t CO₂e ({rep.total_climate_co2e_multiplier:.2f}x total)")
    console.print(table)

    if rep.issr_segments:
        s_table = Table(title="Detected Ice Supersaturated Region (ISSR) Contrail Segments & ±2,000 ft Avoidance", header_style="bold cyan")
        s_table.add_column("Seq", style="cyan")
        s_table.add_column("Cruise FL", justify="right")
        s_table.add_column("Dist (nm)", justify="right")
        s_table.add_column("Temp (°C)", justify="right")
        s_table.add_column("RHi (%)", justify="right", style="bold red")
        s_table.add_column("Recommended Tactical Altitude Change", style="bold yellow")
        for seg in rep.issr_segments[:8]:
            s_table.add_row(
                f"{seg.seq_start}➔{seg.seq_end}",
                f"FL{seg.flight_level:.0f}",
                f"{seg.distance_nm:.1f}",
                f"{seg.temperature_c:.1f}°C",
                f"{seg.rh_ice_pct:.1f}%",
                seg.alt_deviation_note,
            )
        console.print(s_table)


@app.command("eco-route")
def eco_route_cmd(
    ectrl_id: int = typer.Argument(..., help="Eurocontrol Flight ID"),
    period: str = typer.Option("202510", "--period", "-p", help="Eurocontrol period"),
    json_output: bool = typer.Option(False, "--json", help="Output raw JSON comparison report"),
) -> None:
    """Synthesize an alternative eco-optimal trajectory balancing fuel burn, contrails, CO2, and cruise NOx emissions."""
    with console.status(f"[cyan]Optimizing multi-objective eco-trajectory for flight {ectrl_id}..."):
        ds = FlightDataset(period=period)
        rep = optimize_eco_minimal_contrail_trajectory(ds, ectrl_id=ectrl_id)

    if not rep:
        console.print(f"[red]Flight {ectrl_id} not found in period {period}[/red]")
        raise typer.Exit(code=1)

    if json_output:
        import json as _json
        console.print_json(_json.dumps(rep.to_dict(), default=str))
        return

    table = Table(
        title=f"🌿 Alternative Eco-Optimal Trajectory — Flight {rep.ectrl_id} ({rep.adep} ➔ {rep.ades})",
        header_style="bold green",
    )
    table.add_column("Environmental / Operational Metric", style="cyan")
    table.add_column("As-Flown Profile", style="magenta")
    table.add_column("Eco-Optimal Route", style="bold green")
    table.add_column("Trade-Off / Net Impact", style="bold yellow")

    table.add_row(
        "Persistent Contrail Exposure",
        f"{rep.as_flown_contrail_nm:.1f} nm",
        f"{rep.eco_contrail_nm:.1f} nm",
        f"-{rep.contrail_avoided_nm:.1f} nm ({rep.contrail_avoided_pct:.0f}% avoided)",
    )
    table.add_row(
        "Persistent Contrail Cirrus (CO₂e)",
        f"{rep.as_flown_contrail_co2e_kg:,.0f} kg",
        f"{rep.eco_contrail_co2e_kg:,.0f} kg",
        f"-{rep.as_flown_contrail_co2e_kg - rep.eco_contrail_co2e_kg:,.0f} kg CO₂e",
    )
    table.add_row(
        "Fuel Consumption (Jet-A)",
        f"{rep.as_flown_fuel_kg:,.0f} kg",
        f"{rep.eco_fuel_kg:,.0f} kg",
        f"{rep.fuel_delta_kg:+,.0f} kg ({rep.fuel_delta_pct:+.1f}%) | €{rep.fuel_cost_delta_eur:+,.2f}",
    )
    table.add_row(
        "Direct Engine CO₂",
        f"{rep.as_flown_co2_kg:,.0f} kg",
        f"{rep.eco_co2_kg:,.0f} kg",
        f"{rep.co2_delta_kg:+,.0f} kg CO₂",
    )
    table.add_row(
        "Cruise NOₓ Emissions",
        f"{rep.as_flown_nox_kg:.1f} kg",
        f"{rep.eco_nox_kg:.1f} kg",
        f"{rep.nox_delta_kg:+.1f} kg NOₓ",
    )
    table.add_row(
        "Total Net Climate Impact (CO₂e)",
        f"[bold]{rep.as_flown_total_climate_co2e_kg / 1000.0:.2f} t[/bold]",
        f"[bold green]{rep.eco_total_climate_co2e_kg / 1000.0:.2f} t[/bold green]",
        f"[bold yellow]{rep.net_climate_delta_kg / 1000.0:+.2f} t ({rep.net_climate_reduction_pct:-.1f}% reduction)[/bold yellow]",
    )
    console.print(table)
    console.print(f"[dim]{rep.operational_feasibility_summary}[/dim]")

    if rep.tactical_maneuvers_summary:
        m_table = Table(title="Tactical Altitude & Environmental Maneuvers", header_style="bold cyan")
        m_table.add_column("Maneuver & Operational Rationale", style="green")
        for m_note in rep.tactical_maneuvers_summary:
            m_table.add_row(m_note)
        console.print(m_table)


@app.command("optimize-tail-swaps")
def optimize_tail_swaps_cmd(
    operator: str = typer.Option("RYR", "--operator", "-op", help="Airline ICAO code (e.g. RYR, BAW, DLH, EZY)"),
    airport: str | None = typer.Option(None, "--airport", "-a", help="Optional hub airport ICAO (or auto-detect top base)"),
    date: str | None = typer.Option(None, "--date", "-d", help="Date YYYY-MM-DD"),
    period: str = typer.Option("202510", "--period", "-p", help="Eurocontrol period"),
) -> None:
    """Prescriptive AI optimizer recommending same-type aircraft tail swaps at hubs to absorb reactionary delays."""
    with console.status(f"[cyan]Solving prescriptive tail-swap recovery schedule for {operator.upper()} ({period})..."):
        ds = FlightDataset(period=period)
        res = optimize_hub_tail_swaps(ds, operator=operator, hub_airport=airport, date_str=date)

    console.print(
        f"\n[bold green]Prescriptive Hub Tail-Swap Recovery Optimizer:[/bold green] "
        f"[cyan]{res.operator}[/cyan] ({res.date_str}, Period {res.period})"
    )
    console.print(
        f"Rotations Analyzed: {res.candidate_rotations_analyzed} | "
        f"Recommended Tail Swaps: [bold cyan]{res.recommended_swaps_count}[/bold cyan] | "
        f"Reactionary Delay Saved: [bold green]{res.total_delay_minutes_saved:.1f} min[/bold green] | "
        f"Est. Cost Saved: [bold yellow]€{res.estimated_cost_saved_eur:,.2f} EUR[/bold yellow]\n"
    )

    if res.swaps:
        table = Table(title="Recommended Same-Type Aircraft Tail Swaps", header_style="bold magenta")
        table.add_column("Hub", style="cyan")
        table.add_column("AC", style="white")
        table.add_column("Delayed Tail ⇄ Donor Tail", style="bold yellow")
        table.add_column("Protected Leg (STD)", style="white")
        table.add_column("Base Delay", justify="right", style="red")
        table.add_column("Post-Swap", justify="right", style="green")
        table.add_column("Net Saved", justify="right", style="bold green")
        table.add_column("Cost Saved (€)", justify="right", style="yellow")

        for s in res.swaps[:12]:
            table.add_row(
                s.hub_airport,
                s.ac_type,
                f"{s.delayed_tail_reg} ⇄ {s.donor_tail_reg}",
                f"➔{s.delayed_outbound_ades} ({s.delayed_outbound_std[11:16]})",
                f"+{s.baseline_reactionary_delay_min:.0f}m",
                f"+{s.post_swap_reactionary_delay_min:.0f}m",
                f"-{s.net_delay_saved_min:.0f}m",
                f"€{s.estimated_cost_saved_eur:,.0f}",
            )
        console.print(table)


@app.command("vectorize-flights")
def vectorize_flights_cmd(
    period: str = typer.Option("202510", "--period", "-p", help="Eurocontrol dataset period"),
    limit: int = typer.Option(25000, "--limit", "-l", help="Number of flights to vectorize in batch"),
    all_flights: bool = typer.Option(False, "--all", "-a", help="Vectorize all flights in the database"),
) -> None:
    """Pre-vectorize flights into 128D Flight2Vec embeddings and persist to disk cache."""
    from flightml.models.flight2vec import Flight2VecEngine
    effective_limit = None if all_flights else limit
    target_lbl = "all flights" if all_flights else f"{limit:,} flights"
    console.print(f"[bold cyan]🧬 Initializing Flight2Vec batch neural vectorization for period {period} ({target_lbl})...[/bold cyan]")
    ds = FlightDataset(period=period)
    engine = Flight2VecEngine(ds, period=period)
    count = engine.build_vector_cache(limit=effective_limit)
    console.print(f"[bold green]✓ Successfully vectorized and cached {count:,} flights into 128D latent space![/bold green]")
    meta_p, vec_p = engine._get_cache_paths()
    console.print(f"  • Metadata: [dim]{meta_p}[/dim]")
    console.print(f"  • Latent Vectors: [dim]{vec_p}[/dim]")


@app.command("find-twins")
def find_twins_cmd(
    flight_id: int = typer.Argument(..., help="Target flight ECTRL ID"),
    period: str = typer.Option("202510", "--period", "-p", help="Eurocontrol dataset period"),
    top_k: int = typer.Option(5, "--top-k", "-k", help="Number of nearest twins to retrieve"),
) -> None:
    """Find operational twin flights in 128D latent space with similarity explanations."""
    from flightml.models.flight2vec import Flight2VecEngine
    ds = FlightDataset(period=period)
    engine = Flight2VecEngine(ds, period=period)
    twins = engine.find_operational_twins(flight_id, top_k=top_k)
    if not twins:
        console.print(f"[red]No operational twins found for flight #{flight_id}.[/red]")
        return
    table = Table(title=f"🧬 Flight2Vec Operational Twins for #{flight_id}")
    table.add_column("Rank", style="bold")
    table.add_column("Flight ID", style="cyan")
    table.add_column("Route")
    table.add_column("Operator")
    table.add_column("Aircraft")
    table.add_column("Distance")
    table.add_column("Arr Delay")
    table.add_column("Cosine Sim")
    table.add_column("Match %")
    table.add_column("Why Similar", style="green")
    for idx, t in enumerate(twins, 1):
        table.add_row(
            f"#{idx}",
            str(t.ectrl_id),
            t.route,
            t.operator,
            t.ac_type,
            f"{t.flown_distance_nm:.0f} nm",
            f"{t.arr_delay_min:+.1f} min",
            f"{t.cosine_similarity:.4f}",
            f"{t.similarity_pct:.1f}%",
            t.explanation,
        )
    console.print(table)


@app.command("trip-risk")
@app.command("passenger-itinerary")
def trip_risk_cmd(
    origin: str = typer.Option("EINN", "--origin", "-o", help="Departure airport ICAO code"),
    dest: str = typer.Option("EBBR", "--dest", "-d", help="Destination airport ICAO code"),
    hub: str = typer.Option(None, "--hub", help="Optional transfer connection hub ICAO code (leave empty for direct flights)"),
    day: str = typer.Option("tuesday", "--day", help="Day of the week (e.g. tuesday, monday)"),
    time: str = typer.Option("morning", "--time", help="Departure wave ('morning', 'midday', 'afternoon', 'evening')"),
    layover: int = typer.Option(75, "--layover", "-l", help="Scheduled connection layover at hub in minutes"),
    date: str = typer.Option(None, "--date", help="Target flight date YYYY-MM-DD (defaults to upcoming date/7-day forecast)"),
    period: str = typer.Option("auto", "--period", help="Eurocontrol baseline data period (default: 'auto' to select the best fitting archive for the flight date)"),
    debug: bool = typer.Option(False, "--debug", help="Print detailed diagnostic accounting of all historical records, weather API origins, and buffer formulas"),
) -> None:
    """Assess flight journey delay risk, missed connection probability, weather impact, and EU261 compensation for the travelling public."""
    from flightml.eval.passenger_journey import PassengerJourneyEngine
    from rich.panel import Panel

    clean_hub = hub.strip().upper() if hub and hub.strip().upper() not in (origin.strip().upper(), dest.strip().upper(), "NONE") else None

    # Resolve target flight date and optimal baseline period
    parsed_date, _ = FlightDataset.parse_flight_date(date, day)
    resolved_date_str = parsed_date.isoformat()

    if str(period).lower().strip() in ("auto", "none", ""):
        resolved_period, period_reason = FlightDataset.find_best_period(target_date=resolved_date_str, day_of_week=day)
    else:
        resolved_period = str(period).strip()
        period_reason = f"Explicitly requested by user: {resolved_period}"

    dataset = FlightDataset(period=resolved_period)
    engine = PassengerJourneyEngine(dataset)

    console.print(Panel(
        f"[bold cyan]🧳 Passenger Journey & Delay Risk Copilot[/bold cyan]\n"
        f"Route: [bold yellow]{origin.upper()}[/bold yellow] ➔ "
        f"{'[bold yellow]' + clean_hub + '[/bold yellow] (Hub) ➔ ' if clean_hub else ''}"
        f"[bold yellow]{dest.upper()}[/bold yellow] | "
        f"Flight Date: [bold green]{resolved_date_str}[/bold green] ({day.capitalize()}) | Wave: [green]{time.capitalize()}[/green]\n"
        f"Data Period: [magenta]{resolved_period}[/magenta] [dim]({period_reason})[/dim]"
        f"{' | [bold red][DEBUG MODE ON][/bold red]' if debug else ''}",
        title="FlightML Public Travel Advisory",
        border_style="cyan",
    ))

    with console.status("[bold green]Evaluating historical distributions, live weather forecast & connection tightness...[/bold green]"):
        res = engine.assess_itinerary(
            origin=origin,
            destination=dest,
            hub=clean_hub,
            day_of_week=day,
            time_window=time,
            scheduled_layover_min=layover,
            target_date=resolved_date_str,
            period=resolved_period,
            debug=debug,
        )

    # 1. Legs Breakdown Table
    t_legs = Table(title=f"✈️ Flight Legs & Delay Risk ({res.day_of_week} {res.time_window})", border_style="blue")
    t_legs.add_column("Leg", style="bold cyan")
    t_legs.add_column("Operator", style="green")
    t_legs.add_column("Aircraft", style="magenta")
    t_legs.add_column("Avg / Med Delay", justify="right")
    t_legs.add_column("P90 Delay", justify="right", style="yellow")
    t_legs.add_column("Delay > 15m", justify="right")
    t_legs.add_column("Weather Forecast", style="white")
    t_legs.add_column("Adjusted Delay Risk", justify="right", style="bold red")

    for i, leg in enumerate(res.legs):
        wx = f"{leg.origin_weather.weather_description} (G{leg.origin_weather.wind_gusts_kts:.0f}kt, {leg.origin_weather.precipitation_probability_pct:.0f}% rain)"
        t_legs.add_row(
            f"{leg.origin} ➔ {leg.destination}",
            leg.dominant_operator,
            leg.typical_aircraft,
            f"{leg.mean_arr_delay_min:+.1f}m / {leg.median_arr_delay_min:+.1f}m",
            f"{leg.p90_arr_delay_min:+.1f}m",
            f"{leg.prob_delay_gt_15m_pct:.1f}%",
            wx,
            f"{leg.weather_adjusted_prob_delay_pct:.1f}%",
        )
    console.print(t_legs)

    # 2. Connection Risk Table
    if res.connection:
        c = res.connection
        t_conn = Table(title=f"⏳ Connection Hub & Missed Flight Risk ({c.hub_name})", border_style="yellow")
        t_conn.add_column("Transfer Hub", style="bold")
        t_conn.add_column("Layover", justify="right")
        t_conn.add_column("Nominal / Eff. MCT", justify="right")
        t_conn.add_column("Effective Slack", justify="right")
        t_conn.add_column("Arr. Holding", justify="right", style="cyan")
        t_conn.add_column("Dep. Taxi Queue", justify="right", style="magenta")
        t_conn.add_column("Missed Flight Risk", justify="right", style="bold red")
        t_conn.add_column("Luggage Risk", justify="right")
        t_conn.add_column("Connection Status", style="bold")

        slack_style = "[green]" if c.effective_slack_buffer_min >= 15 else "[red]"
        risk_color = "[red]" if c.misconnect_probability_pct > 30 else "[yellow]" if c.misconnect_probability_pct > 15 else "[green]"

        t_conn.add_row(
            f"{c.hub} ({c.hub_name})",
            f"{c.scheduled_layover_min} min",
            f"{c.minimum_connection_time_min}m / {c.effective_mct_min:.0f}m",
            f"{slack_style}{c.effective_slack_buffer_min:+.0f} min[/]",
            f"+{c.hub_arrival_flow_penalty_min:.0f} min",
            f"+{c.hub_departure_taxi_penalty_min:.0f} min",
            f"{risk_color}{c.misconnect_probability_pct:.1f}%[/]",
            f"{c.luggage_transfer_risk_pct:.0f}% ({c.luggage_status})",
            f"{risk_color}{c.misconnect_risk_level}[/]",
        )
        console.print(t_conn)
        console.print(f"[dim italic]{c.terminal_transfer_note}[/dim italic]")
        if c.weather_compound_guidance:
            console.print(f"[dim yellow]🌧️ Hub Weather Impact: {c.weather_compound_guidance}[/dim yellow]\n")

    # 3. Passenger Rights (EU261 / UK261)
    pr = res.passenger_rights
    t_rights = Table(title="💶 Passenger Rights & Statutory Compensation (EU261 / UK261)", border_style="green")
    t_rights.add_column("Route Distance", justify="right")
    t_rights.add_column("Distance Tier")
    t_rights.add_column("Statutory Compensation", justify="right", style="bold green")
    t_rights.add_column("Delay Threshold", justify="right")
    t_rights.add_column("Duty of Care (Meals/Drinks)", justify="right")

    t_rights.add_row(
        f"{pr.total_journey_distance_km:.0f} km",
        pr.compensation_bracket,
        f"€{pr.statutory_compensation_amount_eur:.0f}",
        f"≥ {pr.delay_threshold_hours:.0f} hours at destination",
        f"After {pr.right_to_care_hours:.0f} hours delay",
    )
    console.print(t_rights)

    # 4. Departure Waves Comparison
    t_waves = Table(title=f"🕒 When Should I Fly? ({origin.upper()} ➔ {res.legs[0].destination})", border_style="cyan")
    t_waves.add_column("Departure Wave", style="bold")
    t_waves.add_column("Time Window", style="dim")
    t_waves.add_column("Avg Delay", justify="right")
    t_waves.add_column("P90 Delay", justify="right")
    t_waves.add_column("On-Time Rate", justify="right", style="green")
    t_waves.add_column("Recommendation", style="bold")

    for w in res.departure_waves:
        t_waves.add_row(
            w.wave_name,
            w.hours_range,
            f"{w.avg_arr_delay_min:+.1f} min",
            f"{w.p90_delay_min:+.1f} min",
            f"{w.on_time_pct:.1f}%",
            w.recommendation_badge,
        )
    console.print(t_waves)

    # 5. Actionable Advice
    console.print("\n[bold yellow]💡 Actionable Travel Recommendations:[/bold yellow]")
    for rec in res.actionable_recommendations:
        console.print(f"  • {rec}")
    console.print("")

    # 6. Detailed Debug Audit (when --debug is enabled)
    if debug and res.debug_audit:
        dbg = res.debug_audit
        console.print("\n" + "=" * 80)
        console.print("[bold red]🛠️ DETAILED FLIGHTML DIAGNOSTIC & DATA PROVENANCE AUDIT (--debug)[/bold red]")
        console.print("=" * 80 + "\n")

        # Period Selection Audit Table
        p_sec = dbg.get("period_selection", {})
        candidates = p_sec.get("candidates", [])
        if candidates:
            t_cand = Table(title="🗄️ Eurocontrol Period Selection Scoring Audit", border_style="magenta")
            t_cand.add_column("Period", style="bold")
            t_cand.add_column("Year / Month")
            t_cand.add_column("Season")
            t_cand.add_column("Δ Month", justify="right")
            t_cand.add_column("Δ Year", justify="right")
            t_cand.add_column("Legacy Penalty", justify="right")
            t_cand.add_column("Total Score", justify="right", style="bold")
            t_cand.add_column("Status", style="bold")

            for c in candidates:
                is_win = c.get("is_winner", False)
                status = "[bold green]🏆 WINNER[/bold green]" if is_win else "[dim]Candidate[/dim]"
                score_style = "[bold green]" if is_win else "[white]"
                t_cand.add_row(
                    str(c.get("period")),
                    f"{c.get('year')} / {c.get('month_name')}",
                    str(c.get("season")),
                    f"{c.get('seasonal_dist_months')}m",
                    f"{c.get('year_dist')}y",
                    f"+{c.get('legacy_penalty')}",
                    f"{score_style}{c.get('total_score')}[/]",
                    status,
                )
            console.print(t_cand)
            console.print(f"[dim]Rationale: {p_sec.get('period_reason')}[/dim]\n")

        # Historical Flight Records Audit
        legs_dbg = dbg.get("legs_audit", [])
        for i, l_dbg in enumerate(legs_dbg, 1):
            console.print(Panel(
                f"[bold cyan]Leg {i}: {l_dbg.get('origin')} ➔ {l_dbg.get('destination')}[/bold cyan] "
                f"({l_dbg.get('origin_name')} to {l_dbg.get('destination_name')})\n"
                f"Sampling Stage: [yellow]{l_dbg.get('sampling_stage')}[/yellow] | Matched Records: [bold green]{l_dbg.get('sample_size_flights')}[/bold green]\n"
                f"DuckDB SQL: [dim]{l_dbg.get('query_executed')}[/dim]",
                title=f"✈️ Historical Records Audit: Leg {i}",
                border_style="blue",
            ))

            samples = l_dbg.get("sample_records", [])
            if samples:
                t_samp = Table(title=f"Sample Historical Flight Executions ({l_dbg.get('origin')} ➔ {l_dbg.get('destination')})", border_style="blue")
                t_samp.add_column("ECTRL ID", style="bold")
                t_samp.add_column("Off-Block (UTC)")
                t_samp.add_column("Arrival (UTC)")
                t_samp.add_column("Operator")
                t_samp.add_column("Type")
                t_samp.add_column("Reg")
                t_samp.add_column("Dep Delay", justify="right")
                t_samp.add_column("Arr Delay", justify="right")

                for s in samples:
                    arr_del = s.get("arr_delay_min", 0.0)
                    arr_style = "[red]" if arr_del > 15 else "[green]" if arr_del <= 0 else "[yellow]"
                    t_samp.add_row(
                        str(s.get("ectrl_id")),
                        str(s.get("off_block_time")),
                        str(s.get("arrival_time")),
                        f"{s.get('operator')} ({s.get('operator_name')[:14]})",
                        str(s.get("aircraft_type")),
                        str(s.get("registration")),
                        f"{s.get('dep_delay_min'):+.1f}m",
                        f"{arr_style}{arr_del:+.1f}m[/]",
                    )
                console.print(t_samp)

            pcts = l_dbg.get("delay_percentiles", {})
            t_pct = Table(title=f"Delay Distribution Quantiles ({l_dbg.get('origin')} ➔ {l_dbg.get('destination')})", border_style="cyan")
            t_pct.add_column("Min", justify="right")
            t_pct.add_column("P10", justify="right")
            t_pct.add_column("P25", justify="right")
            t_pct.add_column("Median (P50)", justify="right", style="bold green")
            t_pct.add_column("Mean", justify="right")
            t_pct.add_column("P75", justify="right")
            t_pct.add_column("P80", justify="right")
            t_pct.add_column("P90", justify="right", style="bold yellow")
            t_pct.add_column("P99", justify="right", style="red")
            t_pct.add_column("Max", justify="right", style="bold red")

            t_pct.add_row(
                f"{pcts.get('min_arr_delay_min'):+.1f}m",
                f"{pcts.get('p10_arr_delay_min'):+.1f}m",
                f"{pcts.get('p25_arr_delay_min'):+.1f}m",
                f"{pcts.get('median_arr_delay_min'):+.1f}m",
                f"{pcts.get('mean_arr_delay_min'):+.1f}m",
                f"{pcts.get('p75_arr_delay_min'):+.1f}m",
                f"{pcts.get('p80_arr_delay_min'):+.1f}m",
                f"{pcts.get('p90_arr_delay_min'):+.1f}m",
                f"{pcts.get('p99_arr_delay_min'):+.1f}m",
                f"{pcts.get('max_arr_delay_min'):+.1f}m",
            )
            console.print(t_pct)

            ops = l_dbg.get("operator_breakdown", [])
            if ops:
                t_ops = Table(title=f"Airline Operator Share & Fleets ({l_dbg.get('origin')} ➔ {l_dbg.get('destination')})", border_style="green")
                t_ops.add_column("Operator", style="bold")
                t_ops.add_column("Airline Name")
                t_ops.add_column("Flights Count", justify="right")
                t_ops.add_column("Route Share %", justify="right")
                for o in ops:
                    t_ops.add_row(
                        o.get("operator"),
                        o.get("name"),
                        str(o.get("count")),
                        f"{o.get('share_pct'):.1f}%",
                    )
                console.print(t_ops)
            console.print("")

        # Weather Forecast API & NWP Model Observations Audit
        wx_audit = dbg.get("weather_audit", [])
        if wx_audit:
            t_wx = Table(title="🌦️ Live NWP Weather Observation & API Provenance Audit", border_style="yellow")
            t_wx.add_column("Airport", style="bold")
            t_wx.add_column("Role")
            t_wx.add_column("Coordinates")
            t_wx.add_column("NWP Provider / Endpoint")
            t_wx.add_column("Matched Valid UTC")
            t_wx.add_column("Live/Fallback")
            t_wx.add_column("Temp", justify="right")
            t_wx.add_column("Winds (kts)", justify="right")
            t_wx.add_column("Rain %", justify="right")
            t_wx.add_column("Conditions")

            for w in wx_audit:
                live_badge = "[bold green]LIVE API[/bold green]" if w.get("is_live_api") else "[yellow]Climatology[/yellow]"
                t_wx.add_row(
                    f"{w.get('airport')} ({w.get('airport_name')[:14]})",
                    str(w.get("role")),
                    f"{w.get('latitude'):.2f}°, {w.get('longitude'):.2f}°",
                    str(w.get("api_endpoint")),
                    str(w.get("forecast_time_matched")),
                    live_badge,
                    f"{w.get('temperature_c'):.1f}°C",
                    f"{w.get('wind_dir_deg'):.0f}° @ {w.get('wind_speed_kts'):.0f}kt (G{w.get('wind_gusts_kts'):.0f})",
                    f"{w.get('precipitation_prob_pct'):.0f}%",
                    str(w.get("weather_description")),
                )
            console.print(t_wx)
            console.print("")

        # Connection MCT & Buffer Dynamics Audit
        conn_dbg = dbg.get("connection_audit")
        if conn_dbg:
            t_cb = Table(title=f"⏳ Connection MCT & Buffer Accounting Audit ({conn_dbg.get('hub')})", border_style="red")
            t_cb.add_column("Connection Parameter", style="bold")
            t_cb.add_column("Value", justify="right", style="cyan")
            t_cb.add_column("Operational Context & Formula")

            t_cb.add_row("Scheduled Layover", f"{conn_dbg.get('scheduled_layover_min')} min", "Passenger scheduled time between inbound touchdown and outbound off-blocks")
            t_cb.add_row("Nominal Hub MCT", f"{conn_dbg.get('nominal_mct_min')} min", "Published Minimum Connection Time database standard")
            t_cb.add_row("Transit Weather Penalty", f"+{conn_dbg.get('transit_weather_penalty_min'):.0f} min", "Tarmac shuttle bus & airside transit delay due to wind/rain")
            t_cb.add_row("Effective MCT", f"{conn_dbg.get('effective_mct_min'):.0f} min", "Nominal MCT + Weather Transit delay")
            t_cb.add_row("Inbound Holding Delay", f"+{conn_dbg.get('hub_arrival_flow_penalty_min'):.0f} min", "ATC flow management runway arrival delay into hub")
            t_cb.add_row("Outbound Taxiway Queue", f"+{conn_dbg.get('hub_departure_taxi_penalty_min'):.0f} min", "Taxiway delay before takeoff (does NOT extend boarding cutoff)")
            t_cb.add_row("Boarding Conformance Cutoff", f"{conn_dbg.get('boarding_conformance_cutoff_min')} min", "Minutes before departure when flight connections gate strictly closes")
            t_cb.add_row("Effective Slack Buffer", f"{conn_dbg.get('effective_slack_buffer_min'):+.0f} min", "Layover - Effective MCT - Inbound Delay - Holding Delay")
            t_cb.add_row("Misconnect Probability", f"{conn_dbg.get('misconnect_probability_pct'):.1f}%", "Calculated via Gaussian CDF against empirical arrival distribution")
            t_cb.add_row("Luggage Transfer Risk", f"{conn_dbg.get('luggage_transfer_risk_pct'):.1f}%", f"Baggage system sortation risk ({conn_dbg.get('luggage_status')})")

            console.print(t_cb)
            console.print(f"[dim]Transfer Details: {conn_dbg.get('terminal_transfer_note')}[/dim]\n")

        # Statutory Rights Geodesic Audit
        pr_dbg = dbg.get("passenger_rights_audit")
        if pr_dbg:
            t_pr = Table(title="⚖️ Statutory Passenger Rights & Geodesic Calculation Audit", border_style="green")
            t_pr.add_column("Legal Metric", style="bold")
            t_pr.add_column("Value", style="cyan")
            t_pr.add_column("Statutory Basis")

            t_pr.add_row("Great Circle Distance", f"{pr_dbg.get('total_journey_distance_km'):.1f} km ({pr_dbg.get('total_journey_distance_nm'):.1f} nm)", "Geodesic Haversine calculation between origin and final destination")
            t_pr.add_row("Legal Framework", str(pr_dbg.get("statutory_framework")), "Applicable consumer law based on departure/carrier jurisdiction")
            t_pr.add_row("Distance Tier", str(pr_dbg.get("compensation_bracket")), "Tier determines mandatory statutory compensation under Article 7")
            t_pr.add_row("Statutory Compensation", f"€{pr_dbg.get('statutory_compensation_amount_eur'):.0f}", "Fixed indemnity payable for non-extraordinary delays")
            t_pr.add_row("Delay Threshold", f"≥ {pr_dbg.get('delay_threshold_hours'):.0f} hours", "Threshold at destination gate arrival for financial compensation")
            t_pr.add_row("Duty of Care Threshold", f"≥ {pr_dbg.get('right_to_care_hours'):.0f} hours", "Free meals, refreshments, and communication under Article 9")

            console.print(t_pr)
            console.print(f"[dim]Legal Guidance: {pr_dbg.get('claimability_guidance')}[/dim]\n")


@app.command("dashboard")
def dashboard_cmd(
    port: int = typer.Option(8501, "--port", "-p", help="Port for the Streamlit dashboard"),
    host: str = typer.Option("localhost", "--host", "-h", help="Host address"),
) -> None:
    """Launch the interactive FlightML Simulation & Analytics Dashboard."""
    import subprocess
    import sys
    dashboard_path = Path(__file__).resolve().parent / "dashboard" / "app.py"
    console.print(f"[bold green]🚀 Launching FlightML Simulation Dashboard on http://{host}:{port}[/bold green]")
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(dashboard_path),
        "--server.port",
        str(port),
        "--server.address",
        host,
    ]
    subprocess.run(cmd)


@app.command("serve")
def serve_cmd(
    host: str = typer.Option("127.0.0.1", "--host", "-h"),
    port: int = typer.Option(8000, "--port", "-p"),
) -> None:
    """Launch the FlightML FastAPI REST service."""
    console.print(f"[bold green]Starting FlightML API at http://{host}:{port}[/bold green]")
    console.print(f"API Docs available at: [cyan]http://{host}:{port}/docs[/cyan]")
    uvicorn.run("flightml.api.app:app", host=host, port=port, reload=False)


@app.command("mcp")
def mcp_cmd(
    transport: str = typer.Option("stdio", "--transport", "-t", help="MCP transport mechanism (stdio, sse, streamable-http)"),
    port: int = typer.Option(8000, "--port", "-p", help="Port for SSE transport"),
) -> None:
    """Launch the FlightML Model Context Protocol (MCP) server for local LLMs (LM Studio, Claude Desktop, Cursor)."""
    from flightml.mcp.server import create_mcp_server
    server = create_mcp_server()
    console.print(f"[bold green]Starting FlightML MCP Server[/bold green] (transport={transport})...")
    server.run(transport=transport)


@app.command("generate-corpus")
def generate_corpus_cmd(
    output_dir: str = typer.Option("data/llm_corpus", "--output-dir", "-o", help="Target output directory for JSONL datasets"),
    samples: int = typer.Option(1000, "--samples", "-n", help="Total number of SFT training samples to synthesize"),
    tracks: str = typer.Option("all", "--tracks", "-t", help="Tracks to include: pru_physics, crco_fuel, delay_contagion, simulations, passenger_copilot, or all"),
    formats: str = typer.Option("chatml,dpo,tools", "--formats", "-f", help="Output formats: comma-separated chatml, alpaca, dpo, tools"),
    period: str = typer.Option("auto", "--period", help="Historical Eurocontrol dataset period or auto"),
    seed: int = typer.Option(42, "--seed", help="Random seed for reproducibility"),
) -> None:
    """Synthesize structured European aviation training data for fine-tuning 4B-8B parameter LLMs."""
    from flightml.corpus.engine import CorpusGenerator

    console.print(Panel(
        f"[bold cyan]🧠 FlightML-Instruct: Synthetic LLM Training Corpus Generator[/bold cyan]\n"
        f"Target Samples: [green]{samples:,}[/green] | Tracks: [yellow]{tracks}[/yellow] | Formats: [magenta]{formats}[/magenta]\n"
        f"Output Directory: [blue]{output_dir}[/blue] | Baseline Period: [white]{period}[/white]",
        expand=False,
    ))

    generator = CorpusGenerator(period=period, seed=seed)
    fmt_list = [f.strip() for f in formats.split(",") if f.strip()]

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold cyan]{task.description}"),
        BarColumn(bar_width=35),
        MofNCompleteColumn(),
        TaskProgressColumn(),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task("[bold cyan]Synthesizing European ATM training data...", total=samples)

        def on_progress(completed: int, total: int, current_track: str) -> None:
            progress.update(
                task_id,
                completed=completed,
                description=f"[bold cyan]Synthesizing {current_track.replace('_', ' ').title()}",
            )

        result = generator.generate_corpus(
            total_samples=samples,
            tracks=tracks,
            output_dir=output_dir,
            formats=fmt_list,
            progress_callback=on_progress,
        )

    table = Table(title="📁 Generated Training Corpora Summary", show_header=True, header_style="bold green")
    table.add_column("Dataset Type", style="cyan")
    table.add_column("Train Samples", justify="right", style="green")
    table.add_column("Validation Samples", justify="right", style="yellow")
    table.add_column("Estimated Tokens", justify="right", style="magenta")
    table.add_column("Output File Path", style="dim")

    summary = result.get("export_summary", {})
    if "chatml" in summary:
        c = summary["chatml"]
        table.add_row("SFT (ChatML / OpenAI)", f"{c['train_samples']:,}", f"{c['val_samples']:,}", f"~{c['estimated_tokens']:,}", c["train_path"])
    if "alpaca" in summary:
        a = summary["alpaca"]
        table.add_row("SFT (Alpaca)", f"{a['train_samples']:,}", f"{a['val_samples']:,}", f"~{a['estimated_tokens']:,}", a["train_path"])
    if "dpo" in summary:
        d = summary["dpo"]
        table.add_row("DPO Preference Pairs", f"{d['train_pairs']:,}", f"{d['val_pairs']:,}", "-", d["train_path"])
    if "tools" in summary:
        t = summary["tools"]
        table.add_row("FastMCP Tool Calling", f"{t['total_samples']:,}", "-", "-", t["output_path"])

    console.print(table)
    console.print(f"[bold green]✓ Successfully generated {result['total_sft_generated']} SFT samples and {result['total_dpo_generated']} DPO preference pairs.[/bold green]\n")


@app.command(name="fra-boundaries")
def cmd_fra_boundaries(
    period: str = typer.Option("202510", "--period", "-p", help="Eurocontrol archive period month (e.g. '202510' or '202410')"),
    min_flights: int = typer.Option(1000, "--min-flights", "-m", help="Minimum boundary crossing flight volume threshold"),
    limit: int = typer.Option(25, "--limit", "-l", help="Number of boundaries to display"),
    cross_border_only: bool = typer.Option(True, "--cross-border-only/--all-boundaries", help="Filter strictly to cross-border international boundaries"),
    json_output: bool = typer.Option(False, "--json", help="Output machine-readable JSON"),
) -> None:
    """Analyze Free Route Airspace (FRA) FIR boundary inefficiencies, detect existing FRA, and rank priority candidates."""
    try:
        ds = FlightDataset(period=period)
    except Exception as exc:
        console.print(f"[bold red]❌ Failed to load dataset period {period}: {exc}[/bold red]")
        raise typer.Exit(1)

    with console.status(f"[cyan]Analyzing FIR boundary crossings & routing inefficiencies for period {period}..."):
        report = analyze_fir_boundary_inefficiencies(
            dataset=ds,
            min_flights=min_flights,
            limit=limit,
            cross_border_only=cross_border_only,
        )

    if json_output:
        _output_json(report)
        return

    console.print(Panel(
        f"[bold cyan]Free Route Airspace (FRA) FIR Boundary Inefficiency & Priority Analysis[/bold cyan]\n"
        f"Period: [yellow]{period}[/yellow] | Min Crossings Threshold: [yellow]{min_flights:,}[/yellow] | Boundaries Analyzed: [yellow]{report.total_boundaries_analyzed}[/yellow]\n"
        f"Cross-Border Interfaces: [green]{report.cross_border_boundaries_count}[/green] | Operating Likely FRA: [green]{report.likely_fra_boundaries_count}[/green] | "
        f"Prime Implementation Candidates: [bold red]{report.prime_candidate_count}[/bold red]\n"
        f"Total Detour Fuel Penalty: [bold red]{report.total_network_excess_fuel_tonnes:,.1f} tonnes Jet-A[/bold red] "
        f"([bold red]€{report.total_network_excess_cost_eur:,.0f} EUR[/bold red]) | Excess CO2: [bold yellow]{report.total_network_excess_co2_tonnes:,.1f} tonnes[/bold yellow]",
        title="✈️ Eurocontrol FRA Boundary Intelligence",
    ))

    table = Table(
        title=f"European FIR Boundary Priority League Table ({period}, Ranked by Need for FRA)",
        header_style="bold green",
        show_lines=True,
    )
    table.add_column("Rank", justify="right", style="cyan", width=5)
    table.add_column("Boundary Pair", style="bold white", width=24)
    table.add_column("Countries", style="white", width=22)
    table.add_column("Classification", width=34)
    table.add_column("Crossings", justify="right", style="white", width=10)
    table.add_column("Directness", justify="right", style="green", width=10)
    table.add_column("Mean Detour", justify="right", style="yellow", width=12)
    table.add_column("Cost Waste (€)", justify="right", style="bold red", width=15)
    table.add_column("Priority (0-100)", justify="right", style="bold magenta", width=16)

    for b in report.boundaries:
        table.add_row(
            str(b.priority_rank),
            b.boundary_pair,
            f"{b.country_a} ↔ {b.country_b}",
            b.fra_classification,
            f"{b.total_crossings:,}",
            f"{b.directness_index_pct:.1f}%",
            f"+{b.mean_detour_nm:.1f} NM",
            f"€{b.excess_cost_eur:,.0f}",
            f"{b.fra_priority_score:.1f}",
        )

    console.print(table)


@app.command(name="fra-worst-flights")
def cmd_fra_worst_flights(
    boundary: str = typer.Argument("EGTTUIR <-> LFFFUIR", help="Boundary pair (e.g. 'EGTTUIR <-> LFFFUIR')"),
    period: str = typer.Option("202510", "--period", "-p", help="Eurocontrol archive period month"),
    limit: int = typer.Option(10, "--limit", "-l", help="Number of worst detoured flights to return"),
    min_fl: float | None = typer.Option(305.0, "--min-fl", help="Minimum cruising flight level (default: 305 per CP1 mandate)"),
    json_output: bool = typer.Option(False, "--json", help="Output machine-readable JSON"),
) -> None:
    """List the worst flights (highest lateral detour vs direct Free Route Airspace) crossing a FIR boundary."""
    try:
        ds = FlightDataset(period=period)
    except Exception as exc:
        console.print(f"[bold red]❌ Failed to load dataset period {period}: {exc}[/bold red]")
        raise typer.Exit(1)

    fl_desc = f" (≥FL{min_fl:.0f})" if min_fl is not None else ""
    with console.status(f"[cyan]Analyzing radar trajectories for worst flights{fl_desc} across {boundary}..."):
        worst = get_worst_flights_for_boundary(
            dataset=ds,
            boundary_pair=boundary,
            limit=limit,
            include_trajectories=False,
            min_fl=min_fl,
        )

    if json_output:
        _output_json(worst)
        return

    if not worst:
        console.print(f"[yellow]No flight crossings found for boundary '{boundary}' in period {period}.[/yellow]")
        return

    console.print(Panel(
        f"[bold cyan]Worst Flights vs. Direct Free Route Airspace (FRA) Benchmark[/bold cyan]\n"
        f"Boundary: [yellow]{boundary}[/yellow] | Period: [yellow]{period}[/yellow] | "
        f"Stratum: [green]{'≥FL' + str(int(min_fl)) if min_fl else 'All Altitudes'}[/green] | Limit: [yellow]{limit}[/yellow]",
        title="✈️ Flight Detour Intelligence",
    ))

    table = Table(
        title=f"Top {len(worst)} Detoured Flights Across {boundary} ({period})",
        header_style="bold green",
        show_lines=True,
    )
    table.add_column("Rank", justify="right", style="cyan", width=5)
    table.add_column("Flight ID", style="bold white", width=11)
    table.add_column("Operator", style="yellow", width=8)
    table.add_column("Type", style="magenta", width=6)
    table.add_column("Max FL", style="blue", width=7)
    table.add_column("Route", style="white", width=14)
    table.add_column("Actual (NM)", justify="right", style="white", width=11)
    table.add_column("Direct (NM)", justify="right", style="green", width=11)
    table.add_column("Detour", justify="right", style="bold red", width=12)
    table.add_column("Excess Fuel", justify="right", style="red", width=13)
    table.add_column("Cost Penalty (€)", justify="right", style="bold red", width=16)

    for f in worst:
        table.add_row(
            f"#{f['rank']}",
            str(f["ectrl_id"]),
            f["ac_operator"],
            f["ac_type"],
            f"FL{int(f.get('max_cruise_fl', 0))}" if f.get("max_cruise_fl") else "—",
            f"{f['adep']} ➔ {f['ades']}",
            f"{f['actual_distance_nm']:,.0f}",
            f"{f['great_circle_nm']:,.0f}",
            f"+{f['detour_nm']:.1f} NM (+{f['detour_pct']:.0f}%)",
            f"{f['excess_fuel_tonnes']:.2f} t",
            f"€{f['excess_cost_eur']:,.2f}",
        )

    console.print(table)


@app.command(name="fra-forecast")
def cmd_fra_forecast(
    period: str = typer.Option("202510", "--period", "-p", help="Eurocontrol archive period month"),
    year: str = typer.Option("2025", "--year", "-y", help="Baseline archive year for seasonal synthesis (e.g. '2025' or '2024')"),
    baseline_mode: str = typer.Option("full_year", "--baseline-mode", "-b", help="Baseline mode: 'full_year' (12 contiguous empirical months), 'seasonal_synthesis', or 'single_period'"),
    growth: float = typer.Option(2.0, "--growth", "-g", help="Annual traffic growth rate (%/year)"),
    realization: float = typer.Option(85.0, "--realization", "-r", help="Directness realization rate (%)"),
    scope: str = typer.Option("prime_only", "--scope", "-s", help="Scope ('prime_only', 'prime_and_medium', 'all_cross_border', 'top_10', 'top_25')"),
    fuel_price: float = typer.Option(0.6421, "--fuel-price", help="Baseline Jet-A fuel price in €/kg"),
    fuel_opt: float = typer.Option(1.5, "--fuel-opt", help="Optimistic fuel price growth rate (%/yr)"),
    fuel_med: float = typer.Option(3.5, "--fuel-med", help="Median expected fuel price growth rate (%/yr)"),
    fuel_shock: float = typer.Option(6.5, "--fuel-shock", help="Geopolitical shock fuel price growth rate (%/yr)"),
    seasonal: bool = typer.Option(True, "--seasonal/--single-period", help="Enable multi-season empirical synthesis across Spring, Summer, Autumn"),
    json_output: bool = typer.Option(False, "--json", help="Output machine-readable JSON"),
) -> None:
    """Forecast 1-year, 5-year, and 20-year accumulated benefits of Free Route Airspace (FRA) deployment."""
    try:
        ds = FlightDataset(period=period)
    except Exception as exc:
        console.print(f"[bold red]❌ Failed to load dataset period {period}: {exc}[/bold red]")
        raise typer.Exit(1)

    with console.status(f"[cyan]Synthesizing empirical baseline profiles ({baseline_mode}) & fuel price pathways..."):
        report = analyze_fir_boundary_inefficiencies(ds, min_flights=500, cross_border_only=True)
        forecast = calculate_fra_long_term_forecast(
            boundary_metrics=report.boundaries,
            dataset=ds,
            year_baseline=year,
            baseline_mode=baseline_mode,
            use_seasonal_synthesis=seasonal,
            annual_growth_rate=growth / 100.0,
            realization_rate=realization / 100.0,
            horizons=[1, 5, 20],
            jet_a_eur_per_kg=fuel_price,
            fuel_growth_optimistic=fuel_opt / 100.0,
            fuel_growth_median=fuel_med / 100.0,
            fuel_growth_shock=fuel_shock / 100.0,
            scope=scope,
        )

    if json_output:
        _output_json(forecast)
        return

    h = forecast["horizons"]
    sb = forecast.get("seasonal_breakdown", {})
    mb = forecast.get("monthly_breakdown", [])
    b_mode_name = forecast.get("baseline_mode", "full_year").replace("_", " ").title()

    console.print(Panel(
        f"[bold cyan]Free Route Airspace (FRA) Multi-Horizon Benefit Forecast[/bold cyan]\n"
        f"Scope: [yellow]{scope}[/yellow] ({forecast['total_boundaries_evaluated']} boundaries) | "
        f"Baseline Mode: [green]{b_mode_name}[/green] | "
        f"Traffic Growth: [yellow]{growth:.1f}%/yr[/yellow] | Realization: [yellow]{realization:.0f}%[/yellow] | "
        f"Base Fuel Price: [yellow]€{fuel_price:.4f}/kg[/yellow]\n"
        f"Fuel Price Pathways: Optimistic: [green]+{fuel_opt:.1f}%/yr[/green] | "
        f"Median Expected: [yellow]+{fuel_med:.1f}%/yr[/yellow] | Shock: [bold red]+{fuel_shock:.1f}%/yr[/bold red]",
        title="💰 Long-Term FRA Economics & Energy Scenarios",
    ))

    # 12-Month empirical breakdown table
    if mb:
        t_mb = Table(title="🗓️ Contiguous 12-Month Empirical Monthly Baseline (Nov 2024 – Oct 2025)", header_style="bold cyan", show_lines=True)
        t_mb.add_column("Period", style="bold white", width=10)
        t_mb.add_column("Month", style="white", width=12)
        t_mb.add_column("Season", style="dim white", width=10)
        t_mb.add_column("European Flights", justify="right", style="cyan", width=18)
        t_mb.add_column("Scoped Crossings", justify="right", style="green", width=18)
        t_mb.add_column("Fuel Saved (t)", justify="right", style="green", width=15)
        t_mb.add_column("CO₂ Mitigated (t)", justify="right", style="yellow", width=17)
        t_mb.add_column("Monthly Value (€ EUR)", justify="right", style="bold green", width=22)

        for m in mb:
            t_mb.add_row(
                m["period"],
                m["month_name"],
                m["season_cluster"].title(),
                f"{m['flights_eurocontrol']:,}",
                f"{m['crossings_scaled']:,}",
                f"{m['fuel_saved_tonnes']:,.1f} t",
                f"{m['co2_mitigated_tonnes']:,.1f} t",
                f"€{m['cost_saved_eur']:,.2f}",
            )
        console.print(t_mb)

    # Seasonal synthesis breakdown table
    if sb and "annual_blended" in sb:
        t_sea = Table(title="🌸 Seasonal Realization Profiles (Spring vs. Summer Peak vs. Autumn)", header_style="bold magenta", show_lines=True)
        t_sea.add_column("Seasonal Archetype", style="bold white", width=34)
        t_sea.add_column("Seasonal Crossings", justify="right", style="cyan", width=19)
        t_sea.add_column("Fuel Saved (t)", justify="right", style="green", width=15)
        t_sea.add_column("CO₂ Mitigated (t)", justify="right", style="yellow", width=17)
        t_sea.add_column("Baseline Value (€ EUR)", justify="right", style="bold green", width=22)

        for s_key in ["spring", "summer", "autumn"]:
            if s_key in sb:
                s_data = sb[s_key]
                t_sea.add_row(
                    s_data.get("name", s_key.title()),
                    f"{s_data.get('seasonal_crossings', 0):,}",
                    f"{s_data.get('seasonal_fuel_saved_tonnes', 0):,.1f} t",
                    f"{s_data.get('seasonal_co2_mitigated_tonnes', 0):,.1f} t",
                    f"€{s_data.get('seasonal_cost_saved_eur', 0):,.2f}",
                )

        ann = sb["annual_blended"]
        t_sea.add_row(
            "[bold white]🌐 Synthesized Annual Baseline[/bold white]",
            f"[bold cyan]{ann.get('annual_crossings', 0):,}[/bold cyan]",
            f"[bold green]{ann.get('annual_fuel_saved_tonnes', 0):,.1f} t[/bold green]",
            f"[bold yellow]{ann.get('annual_co2_mitigated_tonnes', 0):,.1f} t[/bold yellow]",
            f"[bold green]€{ann.get('annual_cost_saved_eur', 0):,.2f}[/bold green]",
        )
        console.print(t_sea)

    # Multi-horizon and fuel price scenario table
    table = Table(title="Accumulated Benefits Across Horizons & Fuel Price Pathways", header_style="bold green", show_lines=True)
    table.add_column("Horizon", style="bold cyan", width=13)
    table.add_column("Crossings", justify="right", style="white", width=12)
    table.add_column("Fuel Saved", justify="right", style="green", width=13)
    table.add_column("CO₂ (t)", justify="right", style="yellow", width=12)
    table.add_column("🟢 Optimistic (+1.5%)", justify="right", style="green", width=20)
    table.add_column("🟡 Median (+3.5%)", justify="right", style="bold yellow", width=20)
    table.add_column("🔴 Shock (+6.5%)", justify="right", style="bold red", width=20)

    for horiz_key, name in [(1, "1 Year"), (5, "5 Years"), (20, "20 Years")]:
        item = h.get(horiz_key, {})
        table.add_row(
            name,
            f"{item.get('cumulative_crossings', 0):,}",
            f"{item.get('cumulative_fuel_saved_tonnes', 0):,.0f} t",
            f"{item.get('cumulative_co2_mitigated_tonnes', 0):,.0f} t",
            f"€{item.get('savings_optimistic_eur', 0):,.2f}",
            f"€{item.get('savings_median_eur', 0):,.2f}",
            f"€{item.get('savings_shock_eur', 0):,.2f}",
        )

    console.print(table)


# =============================================================================
# Flight Operational Notes & Anomaly Explanations
# =============================================================================
@app.command(name="flight-notes-list")
def cli_flight_notes_list(
    category: str | None = typer.Option(None, "--category", "-c", help="Filter by anomaly category"),
    search: str | None = typer.Option(None, "--search", "-s", help="Search keyword across title, notes, and tags"),
    json_output: bool = typer.Option(False, "--json", help="Output as JSON"),
) -> None:
    """List persistent operational notes and anomaly explanations attached to Flight IDs."""
    from flightml.eval.flight_notes import get_notes_manager

    mgr = get_notes_manager()
    notes = mgr.list_notes(category=category, search_query=search)

    if json_output:
        import json
        console.print_json(json.dumps([n.to_dict() for n in notes]))
        return

    table = Table(
        title="📝 Persistent Flight Operational Notes & Anomaly Explanations",
        header_style="bold cyan",
        show_lines=True,
    )
    table.add_column("Flight ID", style="bold yellow", width=12)
    table.add_column("Category", style="cyan", width=26)
    table.add_column("Title / Summary", style="bold white", width=38)
    table.add_column("Route", style="green", width=14)
    table.add_column("Author", style="dim white", width=14)
    table.add_column("Updated", style="dim", width=12)

    for n in notes:
        m = n.cached_metadata or {}
        route = f"{m.get('adep', '—')} ➔ {m.get('ades', '—')}"
        table.add_row(
            str(n.ectrl_id),
            n.category,
            n.title,
            route,
            n.author,
            n.updated_at[:10],
        )

    console.print(table)


@app.command(name="flight-notes-get")
def cli_flight_notes_get(
    ectrl_id: int = typer.Argument(..., help="Eurocontrol Flight ID"),
    json_output: bool = typer.Option(False, "--json", help="Output as JSON"),
) -> None:
    """Retrieve persistent operational notes, anomaly context, and citations for a Flight ID."""
    from flightml.eval.flight_notes import get_notes_manager

    mgr = get_notes_manager()
    note = mgr.get_note(ectrl_id)

    if not note:
        console.print(f"[yellow]No notes found for Flight ID {ectrl_id}.[/yellow]")
        return

    if json_output:
        import json
        console.print_json(json.dumps(note.to_dict()))
        return

    console.print(Panel(
        f"[bold cyan]Category:[/bold cyan] {note.category}\n"
        f"[bold cyan]Author:[/bold cyan] {note.author} | [bold cyan]Updated:[/bold cyan] {note.updated_at[:19]} UTC\n"
        f"[bold cyan]Source URL:[/bold cyan] {note.source_url or 'None'}\n"
        f"[bold cyan]Tags:[/bold cyan] {', '.join(note.tags) if note.tags else 'None'}\n\n"
        f"[bold white]Detailed Explanation & Notes:[/bold white]\n{note.note}",
        title=f"📝 Flight Note: {note.title} (Flight ID: {note.ectrl_id})",
        border_style="green",
    ))


@app.command(name="flight-notes-set")
def cli_flight_notes_set(
    ectrl_id: int = typer.Argument(..., help="Eurocontrol Flight ID"),
    title: str = typer.Option(..., "--title", "-t", help="Headline / summary of the note"),
    note: str = typer.Option(..., "--note", "-n", help="Detailed markdown explanation / quotes"),
    category: str = typer.Option("Operational Oddity / Unknown", "--category", "-c", help="Anomaly category"),
    author: str = typer.Option("Analyst", "--author", "-a", help="Author of the note"),
    source_url: str | None = typer.Option(None, "--source", "-u", help="URL reference or article citation"),
    tags: str | None = typer.Option(None, "--tags", help="Comma-separated tags"),
    period: str = typer.Option("202510", "--period", "-p", help="Eurocontrol archive period to resolve metadata"),
) -> None:
    """Add or update a persistent operational note for a Flight ID."""
    from flightml.eval.flight_notes import get_notes_manager

    mgr = get_notes_manager()
    ds = None
    try:
        ds = FlightDataset(period=period)
    except Exception:
        pass

    tag_list = [t.strip() for t in tags.split(",") if t.strip()] if tags else []
    saved = mgr.save_note(
        ectrl_id=ectrl_id,
        title=title,
        note=note,
        category=category,
        author=author,
        tags=tag_list,
        source_url=source_url,
        dataset=ds,
    )
    console.print(f"[bold green]✓ Flight note successfully saved for Flight ID {ectrl_id}:[/bold green] {saved.title}")


@app.command(name="flight-notes-delete")
def cli_flight_notes_delete(
    ectrl_id: int = typer.Argument(..., help="Eurocontrol Flight ID to delete note for"),
) -> None:
    """Delete a persistent operational note for a Flight ID."""
    from flightml.eval.flight_notes import get_notes_manager

    mgr = get_notes_manager()
    if mgr.delete_note(ectrl_id):
        console.print(f"[bold green]✓ Note for Flight ID {ectrl_id} deleted successfully.[/bold green]")
    else:
        console.print(f"[yellow]No note found for Flight ID {ectrl_id}.[/yellow]")


@app.command(name="gnss-scan")
def cli_gnss_scan(
    period: str = typer.Option("202510", "--period", "-p", help="Eurocontrol archive period"),
    limit: int = typer.Option(None, "--limit", "-l", help="Number of candidate flights to pre-screen (default: scan all flights in period)"),
    min_score: float = typer.Option(75.0, "--min-score", "-s", help="Minimum anomaly score for confirmed spoofing (default: 75.0)"),
    hotspot: str = typer.Option(None, "--hotspot", help="Filter by electronic warfare hotspot key"),
    output_json: bool = typer.Option(False, "--json", help="Output results in JSON format"),
) -> None:
    """Scan network flights for GNSS (GPS) jamming and spoofing anomalies."""
    from flightml.data.dataset import FlightDataset
    from flightml.eval.gnss_jamming_spoofing import scan_network_gnss_interference

    ds = FlightDataset(period=period)
    rep = scan_network_gnss_interference(
        ds,
        sample_limit=limit,
        min_score=min_score,
        hotspot_filter=hotspot,
    )

    if output_json:
        console.print_json(data=rep.to_dict())
        return

    console.print(
        Panel.fit(
            f"[bold cyan]🛰️ GNSS Jamming & Spoofing Network Anomaly Scan[/bold cyan]\n"
            f"[dim]Period: {period} | Scanned: {rep.total_flights_scanned:,} flights | "
            f"Flagged: {rep.flagged_flights_count:,}[/dim]\n"
            f"[red]Confirmed Spoofing: {rep.spoofing_confirmed_count}[/red] | "
            f"[yellow]Suspected Spoofing: {rep.spoofing_suspected_count}[/yellow] | "
            f"[magenta]Approach / Jitter Anomalies: {rep.jamming_probable_count}[/magenta]",
            border_style="cyan",
        )
    )

    if not rep.flagged_flights:
        console.print("[green]✓ No threshold-breaching GNSS anomalies detected under current filters.[/green]")
        return

    table = Table(
        title=f"Flagged Flights Exhibiting GNSS Interference ({len(rep.flagged_flights)} total)",
        border_style="bright_black",
        header_style="bold cyan",
    )
    table.add_column("Flight ID", style="bold white", width=11)
    table.add_column("Status", width=20)
    table.add_column("Score", justify="right", width=7)
    table.add_column("Route", width=12)
    table.add_column("Operator", width=10)
    table.add_column("A/C", width=6)
    table.add_column("Max Speed", justify="right", width=12)
    table.add_column("Max VS", justify="right", width=12)
    table.add_column("Track Jitter", justify="right", width=12)
    table.add_column("Hotspots", style="dim", width=24)

    for f in rep.flagged_flights[:25]:
        st_style = "bold red" if f.gnss_status == "CONFIRMED_SPOOFING" else "bold yellow" if f.gnss_status == "SUSPECTED_SPOOFING" else "bold magenta"
        table.add_row(
            str(f.ectrl_id),
            f"[{st_style}]{f.gnss_status}[/{st_style}]",
            f"{f.anomaly_score:.0f}",
            f"{f.adep}➔{f.ades}",
            f.ac_operator,
            f.ac_type,
            f"{f.max_groundspeed_kts:,.0f} kts",
            f"{f.max_vertical_speed_fpm:,.0f} fpm",
            f"{f.max_track_jitter_deg:.0f}°",
            ", ".join(f.hotspots_traversed) if f.hotspots_traversed else "Open Airspace",
        )

    console.print(table)


@app.command(name="gnss-inspect")
def cli_gnss_inspect(
    ectrl_id: int = typer.Argument(..., help="Eurocontrol Flight ID to inspect"),
    period: str = typer.Option("202510", "--period", "-p", help="Eurocontrol archive period"),
    output_json: bool = typer.Option(False, "--json", help="Output results in JSON format"),
) -> None:
    """Inspect a specific flight's actual radar track for GNSS jamming and spoofing trigger events."""
    from flightml.data.dataset import FlightDataset
    from flightml.eval.gnss_jamming_spoofing import analyze_flight_gnss_interference

    ds = FlightDataset(period=period)
    rep = analyze_flight_gnss_interference(ds, ectrl_id)
    if not rep:
        console.print(f"[red]Flight #{ectrl_id} not found in period {period}.[/red]")
        return

    if output_json:
        console.print_json(data=rep.to_dict())
        return

    status_color = "red" if rep.gnss_status == "CONFIRMED_SPOOFING" else "yellow" if rep.gnss_status == "SUSPECTED_SPOOFING" else "magenta"
    console.print(
        Panel.fit(
            f"[bold cyan]🔍 GNSS Anomaly Inspection: Flight #{ectrl_id}[/bold cyan]\n"
            f"[dim]Route: {rep.adep} ➔ {rep.ades} | Operator: {rep.ac_operator} | Airframe: {rep.ac_type} (Reg: {rep.ac_reg})[/dim]\n"
            f"Classification: [{status_color} bold]{rep.gnss_status}[/{status_color} bold] &nbsp;|&nbsp; "
            f"Anomaly Score: [bold white]{rep.anomaly_score:.1f} / 100[/bold white]\n"
            f"[italic]{rep.summary_verdict}[/italic]",
            border_style=status_color,
        )
    )

    t_metrics = Table(title="Kinematic Violation Metrics", border_style="bright_black")
    t_metrics.add_column("Metric Dimension", style="bold white")
    t_metrics.add_column("Observed Value", justify="right")
    t_metrics.add_column("Operational Airframe Envelope", style="dim")

    t_metrics.add_row("Max Kinematic Speed", f"{rep.max_groundspeed_kts:,.0f} kts", "Nominal: 300–620 kts (Breach > 750 kts)")
    t_metrics.add_row("Max Vertical Velocity", f"{rep.max_vertical_speed_fpm:,.0f} fpm", "Nominal: 1,000–3,500 fpm (Breach > 6,000 fpm)")
    t_metrics.add_row("Track Angle Jitter", f"{rep.max_track_jitter_deg:.0f}°", "Nominal: < 45° standard turns (Breach > 65°)")
    t_metrics.add_row("Highlighted Anomaly Segments", f"{len(rep.anomalous_segments)}", "Identified kinematic & aerodynamic violation segments")
    console.print(t_metrics)

    if rep.events:
        t_events = Table(title="Chronological Telemetry Anomaly Triggers", border_style="bright_black", header_style="bold cyan")
        t_events.add_column("Seq #", justify="right", width=6)
        t_events.add_column("Time UTC", width=20)
        t_events.add_column("FL", justify="right", width=6)
        t_events.add_column("Trigger Type", width=22)
        t_events.add_column("Value", justify="right", width=12)
        t_events.add_column("Severity", justify="right", width=8)
        t_events.add_column("Operational Diagnosis", style="dim")

        for ev in rep.events:
            t_events.add_row(
                str(ev.seq_num),
                ev.time_utc,
                f"FL{ev.flight_level:.0f}",
                ev.anomaly_type,
                f"{ev.metric_value:,.1f} {ev.metric_unit}",
                f"{ev.severity_score:.0f}",
                ev.description,
            )
        console.print(t_events)


@app.command(name="generate-demo")
def cli_generate_demo(
    count: int = typer.Option(1_000_000, "--count", "-n", help="Number of flights to generate (default: 1,000,000)"),
    periods: str = typer.Option("202510,202506", "--periods", "-p", help="Comma-separated source periods"),
    name: str = typer.Option("demo_1m", "--name", help="Name of the demo period directory (default: demo_1m)"),
    tail_prefix: str = typer.Option("SYNTH-", "--tail-prefix", help="Prefix for synthetic tail numbers"),
    max_shift: int = typer.Option(45, "--max-shift", help="Max time shift in minutes (same-day guaranteed)"),
    seed: int = typer.Option(42, "--seed", help="Random seed for reproducibility"),
) -> None:
    """Generate an anonymized, production-grade synthetic 1M flight demo dataset."""
    from flightml.data.synthetic_generator import generate_synthetic_demo_dataset

    period_list = [p.strip() for p in periods.split(",") if p.strip()]
    generate_synthetic_demo_dataset(
        target_flights=count,
        source_periods=period_list,
        period_name=name,
        tail_prefix=tail_prefix,
        max_time_shift_minutes=max_shift,
        seed=seed,
    )


@app.command(name="dme-resilience")
def cli_dme_resilience(
    fir: str = typer.Option("EGTTFIR", "--fir", "-f", help="Target ECAC FIR identifier (e.g. EGTTFIR, LFFFFIR, EDGGFIR, etc.)"),
    period: str = typer.Option("202507", "--period", "-p", help="Eurocontrol dataset traffic period (default: 202507 peak summer stress test)"),
    standard: str = typer.Option("RNAV_5", "--standard", "-s", help="Target Navigation Standard: RNAV_5, RNAV_2, RNAV_1, or RNP_1"),
    max_permutations: int = typer.Option(15, "--max-permutations", "-n", help="Maximum permutations to evaluate"),
    output_dir: str = typer.Option("data/reports/dme_resilience", "--output-dir", "-o", help="Directory where HTML reports are saved"),
) -> None:
    """
    Simulate terrestrial DME navigation resilience across an FIR.
    Evaluates permutations of active/disabled DMEs against RNAV/RNP performance standards,
    validates against real traffic, quantifies delays & operational costs for 1h, 6h, and 1day windows,
    and exports a robust standalone HTML report with interactive Leaflet maps.
    """
    from flightml.eval.dme_permutations import (
        simulate_dme_permutations,
        generate_dme_resilience_html_report,
    )

    std_clean = standard.upper().replace("-", "_").replace(" ", "_")
    if std_clean not in ("RNAV_5", "RNAV_2", "RNAV_1", "RNP_1"):
        console.print(f"[bold yellow]Standard '{standard}' normalized to RNAV_5. Valid options: RNAV_5, RNAV_2, RNAV_1, RNP_1.[/bold yellow]")
        std_clean = "RNAV_5"

    fir_clean = fir.strip().upper()

    console.print(
        Panel(
            f"[bold cyan]FIR:[/bold cyan] {fir_clean}  |  "
            f"[bold cyan]Performance Standard:[/bold cyan] {std_clean}  |  "
            f"[bold cyan]Traffic Period:[/bold cyan] {period}\n"
            f"[bold cyan]Max Permutations:[/bold cyan] {max_permutations}  |  "
            f"[bold cyan]Target Storage:[/bold cyan] {output_dir}",
            title="📡 [bold]FlightML DME Resilience & Navigation Permutations Engine[/bold]",
            border_style="cyan",
        )
    )

    with console.status("[bold green]Running DME permutation engine & validating historical traffic...[/bold green]"):
        dataset = FlightDataset(period=period)
        analysis = simulate_dme_permutations(
            dataset=dataset,
            fir_id=fir_clean,
            period=period,
            target_standard=std_clean,
            max_permutations=max_permutations,
        )

        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        report_file = out_path / f"dme_resilience_{fir_clean}_{std_clean}_{period}.html"
        generated_report = generate_dme_resilience_html_report(analysis, output_path=report_file, dataset=dataset)

    opt = analysis.optimal_permutation or analysis.permutations[0]

    # 1. Executive KPI Summary Table
    t_summary = Table(title=f"🏆 Optimal Rationalization Posture — {analysis.fir_name}", border_style="green")
    t_summary.add_column("Key Performance Indicator", style="bold cyan")
    t_summary.add_column("Baseline Network", style="dim")
    t_summary.add_column("Optimal Permutation Posture", style="bold green")
    t_summary.add_column("Net Variance / Benefit", style="bold")

    day_benefit = opt.windows["24h"].net_economic_impact_eur
    day_str = f"-€{abs(day_benefit):,.0f} / day (Net Savings)" if day_benefit <= 0 else f"+€{day_benefit:,.0f} / day (Net Penalty)"
    h1_benefit = opt.windows["1h"].net_economic_impact_eur
    h1_str = f"-€{abs(h1_benefit):,.0f} / h (Net Savings)" if h1_benefit <= 0 else f"+€{h1_benefit:,.0f} / h (Net Penalty)"
    h6_benefit = opt.windows["6h"].net_economic_impact_eur
    h6_str = f"-€{abs(h6_benefit):,.0f} / 6h (Net Savings)" if h6_benefit <= 0 else f"+€{h6_benefit:,.0f} / 6h (Net Penalty)"

    annual_savings = opt.disabled_count * 45000.0

    t_summary.add_row(
        "Active Ground Transponders",
        f"{analysis.baseline_station_count} DMEs",
        f"{opt.active_count} DMEs",
        f"-{opt.disabled_count} DMEs decommissioned ({round(opt.disabled_count/max(1, analysis.baseline_station_count)*100)}% cut)",
    )
    t_summary.add_row(
        f"{std_clean} Airspace Coverage Compliance",
        f"{analysis.permutations[0].coverage_coverable_pct:.1f}% coverable cells",
        f"{opt.coverage_coverable_pct:.1f}% coverable cells",
        f"{opt.cells_met} of {opt.total_cells - opt.cells_uncoverable} cells satisfied",
    )
    t_summary.add_row(
        "Airport Terminal FL10 Redundancy",
        f"0 of {len(opt.degraded_airports_idents)} degraded",
        f"{opt.degraded_airports_count} degraded airports",
        "[green]Fully Maintained[/green]" if opt.degraded_airports_count == 0 else f"[red]{opt.degraded_airports_count} Degraded[/red]",
    )
    t_summary.add_row("1-Hour Peak Net Economic Balance", "€0 (Status Quo Datum)", f"€{opt.windows['1h'].equipment_opex_savings_eur:,.0f} savings", h1_str)
    t_summary.add_row("6-Hour Shift Net Economic Balance", "€0 (Status Quo Datum)", f"€{opt.windows['6h'].equipment_opex_savings_eur:,.0f} savings", h6_str)
    t_summary.add_row("1-Day (24h) Net Economic Balance", "€0 (Status Quo Datum)", f"€{opt.windows['24h'].equipment_opex_savings_eur:,.0f} savings", day_str)
    t_summary.add_row("Annualized ANSP OPEX Savings", "€0", f"€{annual_savings:,.0f} / year", f"€{annual_savings:,.0f} / yr net")

    console.print(t_summary)

    # 2. Permutations Comparison Table
    t_perms = Table(title="📊 Evaluated Permutations & Multi-Window Economic Balances", border_style="blue")
    t_perms.add_column("ID", style="dim", width=14)
    t_perms.add_column("Configuration Name", style="bold")
    t_perms.add_column("Active", justify="right")
    t_perms.add_column("Coverage Met", justify="right")
    t_perms.add_column("Degraded Apt", justify="center")
    t_perms.add_column("1h Net (€)", justify="right")
    t_perms.add_column("6h Net (€)", justify="right")
    t_perms.add_column("24h Net (€)", justify="right")
    t_perms.add_column("Status", justify="center")

    for p in analysis.permutations:
        is_best = (opt and p.permutation_id == opt.permutation_id)
        name_styled = f"[bold green]★ {p.name}[/bold green]" if is_best else p.name

        def _fmt_net_cli(val: float) -> str:
            if val < 0:
                return f"[green]-€{abs(val):,.0f}[/green]"
            elif val > 0:
                return f"[red]+€{val:,.0f}[/red]"
            return "[dim]€0[/dim]"

        if p.classification == "OPTIMAL_RATIONALIZATION":
            st_badge = "[green]OPTIMAL[/green]"
        elif p.classification == "ACCEPTABLE_DEGRADATION":
            st_badge = "[yellow]ACCEPTABLE[/yellow]"
        else:
            st_badge = "[red]DEFICIT[/red]"

        deg_str = f"[red]{p.degraded_airports_count}[/red]" if p.degraded_airports_count > 0 else "[green]0[/green]"

        t_perms.add_row(
            p.permutation_id,
            name_styled,
            f"{p.active_count}/{analysis.baseline_station_count}",
            f"{p.coverage_coverable_pct:.1f}%",
            deg_str,
            _fmt_net_cli(p.windows["1h"].net_economic_impact_eur),
            _fmt_net_cli(p.windows["6h"].net_economic_impact_eur),
            _fmt_net_cli(p.windows["24h"].net_economic_impact_eur),
            st_badge,
        )

    console.print(t_perms)

    # 3. Critical Stations Table (if any)
    if analysis.critical_stations:
        target_name = analysis.optimal_permutation.name if analysis.optimal_permutation else "Chosen Scenario"
        t_crit = Table(title=f"🚨 Top Critical Single Point of Failure DMEs (Chosen Scenario: {target_name})", border_style="red")
        t_crit.add_column("Station Ident & Name", style="bold red")
        t_crit.add_column("Vicinity / Terminal", style="dim")
        t_crit.add_column("Location", style="dim")
        t_crit.add_column("N-1 Coverage Loss", justify="center", style="yellow")
        t_crit.add_column("Hourly Delay Penalty", justify="right", style="bold red")
        t_crit.add_column("Daily Delay Impact", justify="right", style="bold red")

        for cs in analysis.critical_stations:
            cov_loss = f"-{cs.get('newly_degraded_cells', 0)} cells"
            if cs.get("newly_degraded_airports"):
                cov_loss += f" ({len(cs['newly_degraded_airports'])} apts)"
            t_crit.add_row(
                f"{cs['name']} [{cs['id']}]",
                cs["near_airport"],
                f"{cs['latitude']:.2f}°N, {cs['longitude']:.2f}°E",
                cov_loss,
                f"+€{cs['outage_hourly_delay_cost_eur']:,.0f} / h",
                f"+€{cs['outage_daily_delay_cost_eur']:,.0f} / day",
            )
        console.print(t_crit)

    # 4. Self-Reinforcing Machine Learning Diagnostics
    if getattr(analysis, "ml_diagnostics", None):
        diag = analysis.ml_diagnostics
        t_ml = Table(title="🧠 Self-Reinforcing Multi-FIR Machine Learning Status", border_style="cyan")
        t_ml.add_column("Diagnostic Metric", style="bold cyan")
        t_ml.add_column("Value / State", style="white")
        t_ml.add_row("Experience Samples Learned", f"{diag.get('total_samples_learned', 0):,} station evaluations")
        unique_firs = diag.get("unique_firs_evaluated", [])
        t_ml.add_row("Unique Sovereign FIRs Evaluated", f"{len(unique_firs)} ({', '.join(unique_firs) if unique_firs else analysis.fir_id})")
        t_ml.add_row("Cross-FIR Harmonized Beacons", f"{diag.get('cross_fir_harmonized_stations', 0):,} stations in network registry")
        t_ml.add_row("Pan-European Standby Candidates", f"{diag.get('pan_european_standby_candidates', 0):,} candidates identified")
        t_ml.add_row(
            "Gradient-Boosted Meta-Model",
            "[bold green]TRAINED & ACTIVE[/bold green]" if diag.get("is_trained") else "[yellow]INITIALIZING (COLLECTING SAMPLES)[/yellow]",
        )
        t_ml.add_row("Learning Architecture", str(diag.get("learning_paradigm", "Multi-Task Gradient Boosting")))
        console.print(t_ml)

    # 5. Air Traffic Knock-On & Downstream Delay Simulation
    if getattr(analysis, "traffic_simulation", None):
        sim = analysis.traffic_simulation
        t_sim = Table(title="✈️ Air Traffic Micro-Simulation: Separation Delays & Rotational Knock-On", border_style="magenta")
        t_sim.add_column("Simulation Metric", style="bold magenta")
        t_sim.add_column("Value / Operational Outcome", style="white")
        t_sim.add_row("Simulated Flight Trajectories", f"{sim.total_flights_simulated:,} traversals in {analysis.fir_id}")
        t_sim.add_row("Directly Impacted by Spacing/Detours", f"{sim.directly_impacted_flights:,} flights (Radar separation expanded to {sim.separation_standard_nm:.1f} NM)")
        t_sim.add_row("Total Primary Airborne & Terminal Delay", f"+{sim.total_primary_delay_min:,.0f} minutes")
        t_sim.add_row("Tactical Detour Jet-A Fuel & Emissions", f"+{sim.total_extra_fuel_kg:,.0f} kg fuel (+{sim.total_extra_co2_kg/1000.0:,.1f} tonnes CO2 across {sim.total_detour_distance_nm:,.0f} NM)")
        t_sim.add_row("Downstream Rotational Legs Delayed", f"{sim.downstream_flights_delayed:,} flights (+{sim.total_reactionary_delay_min:,.0f} min reactionary delay)")
        t_sim.add_row("Reactionary Knock-On Multiplier", f"×{sim.reactionary_multiplier:.2f} (downstream minutes per primary tactical minute)")
        canc_style = "[bold red]" if sim.cancellation_risk_count > 0 else "[green]"
        t_sim.add_row("Downstream Flight Disruption Risks", f"{canc_style}{sim.cancellation_risk_count} flights[/] ({sim.crew_fdp_timeouts_count} crew FDP duty limits, {sim.cancellation_risk_count - sim.crew_fdp_timeouts_count} slot/rotational forfeitures)")
        console.print(t_sim)

    # 5b. RNAV Operational Impact Scoring Breakdown
    rnav_sum = getattr(analysis, "rnav_scoring_summary", None) or (getattr(analysis.traffic_simulation, "rnav_scoring_summary", None) if getattr(analysis, "traffic_simulation", None) else None)
    if rnav_sum and "category_totals" in rnav_sum:
        t_rnav = Table(title="📊 RNAV Operational Impact Scoring (ICAO Doc 9613 Transition Matrix)", border_style="cyan")
        t_rnav.add_column("Operational Impact Dimension", style="bold cyan")
        t_rnav.add_column("RNAV 1", justify="center", style="green")
        t_rnav.add_column("RNAV 2", justify="center", style="blue")
        t_rnav.add_column("RNAV 5", justify="center", style="yellow")
        t_rnav.add_column("RNAV 10", justify="center", style="red")
        t_rnav.add_column("Total Fleet Points", justify="right", style="bold white")
        t_rnav.add_column("Avg / Traversal", justify="right", style="dim white")

        matrix = rnav_sum.get("scoring_matrix", {})
        for cat, c_info in rnav_sum["category_totals"].items():
            t_rnav.add_row(
                cat,
                str(matrix.get("RNAV 1", {}).get(cat, 0)),
                str(matrix.get("RNAV 2", {}).get(cat, 1)),
                str(matrix.get("RNAV 5", {}).get(cat, 2)),
                str(matrix.get("RNAV 10", {}).get(cat, 4)),
                f"{c_info['total_points']:,} pts",
                f"{c_info['avg_points_per_flight']:.2f} pts/fl",
            )
        console.print(t_rnav)
        cap_cnts = rnav_sum.get("capability_counts", {})
        cap_pcts = rnav_sum.get("capability_percentages", {})
        console.print(
            f"[dim]Fleet Transition Profile: "
            f"[green]RNAV 1:[/] {cap_cnts.get('RNAV 1', 0):,} ({cap_pcts.get('RNAV 1', 0.0)}%) | "
            f"[blue]RNAV 2:[/] {cap_cnts.get('RNAV 2', 0):,} ({cap_pcts.get('RNAV 2', 0.0)}%) | "
            f"[yellow]RNAV 5:[/] {cap_cnts.get('RNAV 5', 0):,} ({cap_pcts.get('RNAV 5', 0.0)}%) | "
            f"[red]RNAV 10:[/] {cap_cnts.get('RNAV 10', 0):,} ({cap_pcts.get('RNAV 10', 0.0)}%) — "
            f"Aggregate Fleet Score: [bold]{rnav_sum['total_fleet_score']:,} pts[/bold] (Avg {rnav_sum['avg_flight_score']:.1f} pts/fl)[/dim]\n"
        )

    # 6. DME Station Utilization Table
    if getattr(analysis, "station_utilization", None):
        t_util = Table(title="📡 Top Utilized DMEs (Average Flights Using Beacon as Part of Journey)", border_style="blue")
        t_util.add_column("Station Ident & Name", style="bold cyan")
        t_util.add_column("Airspace Role", style="yellow")
        t_util.add_column("Daily Flights", justify="right", style="bold green")
        t_util.add_column("Hourly Avg", justify="right", style="cyan")
        t_util.add_column("Peak Hour", justify="right", style="magenta")
        t_util.add_column("Fleet Util.", justify="right", style="bold")
        t_util.add_column("Status", justify="center")

        opt_act_ids = set(opt.active_station_ids) if opt else set()
        for u in analysis.station_utilization[:8]:
            is_active = u.station_id in opt_act_ids
            st_badge = "[green]ACTIVE CORE[/green]" if is_active else "[red]STANDBY[/red]"
            t_util.add_row(
                f"{u.station_name} [{u.station_id}]",
                u.airspace_role,
                f"{u.daily_flights_using:,.1f} / day",
                f"{u.hourly_flights_using:,.1f} / h",
                f"{u.peak_hourly_flights_using:,.1f} / h",
                f"{u.utilization_pct:.1f}%",
                st_badge,
            )
        console.print(t_util)

    # 7. Planned Outage & Maintenance Reliability Assessment (0.5% Outage Rate)
    if getattr(analysis, "maintenance_impact", None):
        maint = analysis.maintenance_impact
        t_maint = Table(title="🛠️ Maintenance & Planned Outage Reliability Assessment (0.5% Station Outage Rate)", border_style="yellow")
        t_maint.add_column("Reliability / Outage Metric", style="bold yellow")
        t_maint.add_column("Value / Operational Outcome", style="white")
        t_maint.add_row("Planned Station Outage Rate", f"{maint.outage_rate_pct:.1f}% annual downtime (43.8 h/year per transponder)")
        spof_style = "[bold red]" if maint.spof_cells_count > 0 else "[green]"
        t_maint.add_row("Single Point of Failure (SPOF) Cells", f"{spof_style}{maint.spof_cells_count:,}[/] of {maint.total_cells:,} cells (Cells where all valid pairs rely on 1 station)")
        t_maint.add_row("Fully Redundant Multi-Pair Cells", f"[green]{maint.redundant_cells_count:,}[/green] cells (Resilient to N-1 outages)")
        t_maint.add_row("Permanent Deficit Cells (Excluded)", f"{maint.permanently_degraded_cells_count:,} cells (Double-counting strictly avoided)")
        t_maint.add_row("Cumulative Reduced Capability Time", f"{maint.annual_cell_hours_reduced_rnav:,.1f} cell-hours / year")
        t_maint.add_row("Flights Impacted during Maintenance", f"{maint.annual_flights_impacted:,} flights/year ({maint.monthly_flights_impacted:,} flights/month)")
        t_maint.add_row("Annual Outage Disruption Cost", f"[bold red]€{maint.annual_outage_cost_eur:,.0f} / year[/bold red] (€{maint.daily_outage_cost_eur:,.0f} / day)")
        console.print(t_maint)

    console.print(
        Panel(
            f"[bold green]✓ Standalone HTML Report Successfully Generated:[/bold green]\n"
            f"[link=file:///{generated_report.as_posix()}]{generated_report.as_posix()}[/link]\n\n"
            f"[dim]The report contains full interactive Leaflet map layers, Pareto frontier diagnostics,\n"
            f"and Eurocontrol CBA mathematical appendices. Accessible in the Streamlit Dashboard under\n"
            f"Navigation > DME Resilience Reports.[/dim]",
            title="📄 [bold]Resilience Report Artifact Stored[/bold]",
            border_style="green",
        )
    )


@app.command(name="dme-ecac-pipeline")
def dme_ecac_pipeline_cmd(
    period: str = typer.Option("202507", help="Data cycle period to evaluate (default: 202507 peak summer stress test)"),
    standard: str = typer.Option("RNAV_5", help="Target navigation specification (RNAV_5, RNAV_2, RNAV_1, RNP_1)"),
    max_firs: Optional[int] = typer.Option(None, help="Limit number of top ECAC FIRs to evaluate in traffic-descending order"),
    max_permutations: int = typer.Option(5, help="Number of permutations per FIR (default: 5)"),
) -> None:
    """
    Execute the Pan-European ECAC DME resilience evaluation pipeline across sovereign FIRs
    in descending order of traffic density, transferring learned knowledge across borders
    and generating individual FIR reports plus a unified Pan-European summary report.
    """
    from flightml.eval.dme_ecac_pipeline import run_ecac_dme_pipeline, get_ranked_ecac_firs, OUTCOMES_JSONL_PATH

    console.print(
        Panel(
            f"[bold blue]🇪🇺 FlightML Pan-European ECAC Resilience & Rationalization Pipeline[/bold blue]\n\n"
            f"[dim]Target Standard:[/dim] [bold yellow]{standard}[/bold yellow]  |  "
            f"[dim]Data Cycle:[/dim] [bold cyan]{period}[/bold cyan]  |  "
            f"[dim]Max FIRs Limit:[/dim] [bold]{max_firs if max_firs else 'All Sovereign ECAC FIRs'}[/bold]\n"
            f"[dim]Sequencing:[/dim] Busiest FIR &rarr; Descending Traffic Order with Cross-Border DME Cascading & ML Self-Reinforcement",
            title="🌐 [bold]Multi-FIR Continental Navigation Optimization[/bold]",
            border_style="blue",
        )
    )

    with console.status("[bold green]Loading Eurocontrol flight datasets and ranking ECAC FIRs by traffic...", spinner="dots"):
        dataset = FlightDataset(period=period)
        ranked = get_ranked_ecac_firs(dataset, period=period)

    target_firs = ranked[:max_firs] if max_firs and max_firs > 0 else ranked

    t_rank = Table(title="📋 ECAC Sovereign FIRs Sequenced by Traffic Density", border_style="cyan")
    t_rank.add_column("Rank", justify="center", style="bold")
    t_rank.add_column("FIR Code", style="bold cyan")
    t_rank.add_column("FIR Name", style="white")
    t_rank.add_column("Monthly Flight Moves", justify="right", style="green")
    t_rank.add_column("High-Power DMEs", justify="right", style="yellow")

    for idx, f_item in enumerate(target_firs, start=1):
        t_rank.add_row(
            f"#{idx}",
            f_item["fir_id"],
            f_item["fir_name"],
            f"{f_item['traffic_moves']:,}",
            f"{f_item['dme_count']} stations",
        )
    console.print(t_rank)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("[bold cyan]Evaluating ECAC FIRs...", total=len(target_firs))

        def _on_progress(curr: int, tot: int, fir_label: str) -> None:
            progress.update(task, completed=curr - 1, description=f"[bold cyan]Evaluating FIR #{curr}/{tot}: {fir_label}")

        pipeline_res = run_ecac_dme_pipeline(
            dataset=dataset,
            period=period,
            target_standard=standard,
            max_firs=max_firs,
            max_permutations_per_fir=max_permutations,
            progress_callback=_on_progress,
        )
        progress.update(task, completed=len(target_firs), description="[bold green]✓ Pan-European Evaluation Complete!")

    fir_analyses = pipeline_res["fir_analyses"]
    summary_report = pipeline_res["summary_report_path"]

    # Comparative Table
    t_summary = Table(title=f"📊 Pan-European Rationalization & Resilience Summary ({standard} - Period {period})", border_style="green")
    t_summary.add_column("Rank", justify="center")
    t_summary.add_column("FIR", style="bold")
    t_summary.add_column("Traffic", justify="right", style="dim")
    t_summary.add_column("DME Count", justify="right")
    t_summary.add_column("Cascaded Infill", justify="center", style="cyan")
    t_summary.add_column("Reduction", justify="right", style="bold green")
    t_summary.add_column("Compliance", justify="right")
    t_summary.add_column("Annual Savings", justify="right", style="bold green")
    t_summary.add_column("Primary Del.", justify="right", style="yellow")
    t_summary.add_column("Knock-On Del.", justify="right", style="red")
    t_summary.add_column("Canc. Risk", justify="center")

    total_sav = 0.0
    for idx, a in enumerate(fir_analyses, start=1):
        opt = a.optimal_permutation
        act_cnt = opt.active_count if opt else a.baseline_station_count
        dis_cnt = a.baseline_station_count - act_cnt
        red_pct = round((dis_cnt / max(1, a.baseline_station_count)) * 100.0, 1)
        cov_pct = opt.coverage_coverable_pct if opt else 100.0
        ann_sav = dis_cnt * 45000.0
        total_sav += ann_sav
        sim = a.traffic_simulation
        pri_d = f"+{sim.total_primary_delay_min:,.0f}m" if sim else "0m"
        react_d = f"+{sim.total_reactionary_delay_min:,.0f}m" if sim else "0m"
        canc_str = f"[bold red]{sim.cancellation_risk_count}[/bold red]" if sim and sim.cancellation_risk_count > 0 else "[green]0[/green]"
        casc_cnt = len(a.cascaded_adjacent_stations) if getattr(a, "cascaded_adjacent_stations", None) else 0
        casc_str = f"[cyan]+{casc_cnt}[/cyan]" if casc_cnt > 0 else "[dim]0[/dim]"

        t_summary.add_row(
            f"#{idx}",
            a.fir_id,
            f"{a.traffic_month_total:,}",
            f"{act_cnt}/{a.baseline_station_count}",
            casc_str,
            f"{red_pct:.1f}%",
            f"{cov_pct:.1f}%",
            f"€{ann_sav:,.0f}/yr",
            pri_d,
            react_d,
            canc_str,
        )

    console.print(t_summary)

    console.print(
        Panel(
            f"[bold green]✓ Pan-European ECAC Summary Report Successfully Stored:[/bold green]\n"
            f"[link=file:///{summary_report.as_posix()}]{summary_report.as_posix()}[/link]\n\n"
            f"[dim]Total Evaluated FIRs: [bold]{len(fir_analyses)}[/bold]  |  "
            f"Aggregated Annualized ANSP Savings: [bold green]€{total_sav/1e6:,.2f}M / year[/bold green]\n"
            f"Persistent Outcomes Dataset Updated: [bold]{OUTCOMES_JSONL_PATH.as_posix()}[/bold]\n"
            f"Viewable and downloadable directly in the Streamlit Dashboard under Navigation > DME Resilience Reports.[/dim]",
            title="🇪🇺 [bold]ECAC Resilience Pipeline Execution Complete[/bold]",
            border_style="green",
        )
    )


@app.command(name="radar-resilience")
def cli_radar_resilience(
    fir: str = typer.Option("EDUUUIR", "--fir", "-f", help="Target ECAC FIR identifier (e.g. EDUUUIR, LECMFIR, EDWWFIR, EGTTFIR, etc.)"),
    period: str = typer.Option("202507", "--period", "-p", help="Eurocontrol dataset traffic period (default: 202507 peak summer stress test)"),
    standard: str = typer.Option("VIEW_3", "--standard", "-s", help="Surveillance View Target: VIEW_3 (FL50 Infill & Terminal FL10), VIEW_1 (FL200 Baseline), VIEW_2 (FL200 Dual Redundant)"),
    max_permutations: int = typer.Option(15, "--max-permutations", "-n", help="Maximum permutations to evaluate"),
    output_dir: str = typer.Option("data/reports/radar_resilience", "--output-dir", "-o", help="Directory where HTML reports are saved"),
) -> None:
    """
    Simulate primary and secondary radar surveillance network resilience across an FIR.
    Evaluates permutations of active/disabled radar stations against operational surveillance standards,
    quantifies non-radar procedural separation expansions (5 NM -> 10-20 NM MIT), 
    vectoring delays, tactical reroutes, and terminal holding stack delays,
    and exports a robust standalone HTML report with interactive Leaflet maps.
    Only FIRs with disclosed radar stations in data/radars.json are eligible for assessment.
    """
    from flightml.eval.radar_permutations import (
        simulate_radar_permutations,
        generate_radar_resilience_html_report,
        RADAR_ANNUAL_COST_SAVINGS_EUR,
    )
    from flightml.eval.radar_ecac_pipeline import get_ranked_radar_firs

    std_clean = standard.upper().replace("-", "_").replace(" ", "_")
    if std_clean not in ("VIEW_1", "VIEW_2", "VIEW_3"):
        console.print(f"[bold yellow]Standard '{standard}' normalized to VIEW_3. Valid options: VIEW_3 (FL50), VIEW_1 (FL200), VIEW_2 (Dual FL200).[/bold yellow]")
        std_clean = "VIEW_3"

    fir_clean = fir.strip().upper()
    dataset = FlightDataset(period=period)

    # Scoping constraint: only FIRs with disclosed radar stations
    ranked_radars = get_ranked_radar_firs(dataset, period=period)
    valid_fir_map = {r["fir_id"]: r["radar_count"] for r in ranked_radars}

    if fir_clean not in valid_fir_map:
        console.print(
            Panel(
                f"[bold red]Airspace Disclosed Radar Restriction:[/bold red] FIR [bold yellow]{fir_clean}[/bold yellow] has no disclosed radar stations in the dataset (data/radars.json).\n\n"
                f"[dim]Radar installations for this sovereign airspace have not been disclosed and cannot be assessed yet.[/dim]\n"
                f"[bold green]Eligible FIRs with disclosed radar stations ({len(valid_fir_map)} total):[/bold green]\n"
                f"{', '.join(sorted(valid_fir_map.keys()))}",
                title="⚠️ [bold]Undisclosed Radar Airspace[/bold]",
                border_style="red",
            )
        )
        return

    radar_count = valid_fir_map[fir_clean]
    console.print(
        Panel(
            f"[bold cyan]FIR:[/bold cyan] {fir_clean} ({radar_count} disclosed radar stations)  |  "
            f"[bold cyan]Surveillance Standard:[/bold cyan] {std_clean}  |  "
            f"[bold cyan]Traffic Period:[/bold cyan] {period}\n"
            f"[bold cyan]Max Permutations:[/bold cyan] {max_permutations}  |  "
            f"[bold cyan]Target Storage:[/bold cyan] {output_dir}",
            title="🛰️ [bold]FlightML Radar Surveillance Resilience Engine[/bold]",
            border_style="cyan",
        )
    )

    with console.status("[bold green]Running radar surveillance permutation engine & simulating traffic...[/bold green]"):
        analysis = simulate_radar_permutations(
            dataset=dataset,
            fir_id=fir_clean,
            period=period,
            target_standard=std_clean,
            max_permutations=max_permutations,
        )

        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        report_file = out_path / f"radar_resilience_{fir_clean}_{std_clean}_{period}.html"
        generated_report = generate_radar_resilience_html_report(analysis, output_path=report_file, dataset=dataset)

    opt = analysis.optimal_permutation or analysis.permutations[0]

    # 1. Executive KPI Summary Table
    t_summary = Table(title=f"🏆 Optimal Rationalization Posture — {analysis.fir_name}", border_style="green")
    t_summary.add_column("Key Performance Indicator", style="bold cyan")
    t_summary.add_column("Baseline Network", style="dim")
    t_summary.add_column("Optimal Permutation Posture", style="bold green")
    t_summary.add_column("Net Variance / Benefit", style="bold")

    day_benefit = opt.windows["24h"].net_economic_impact_eur
    day_str = f"-€{abs(day_benefit):,.0f} / day (Net Savings)" if day_benefit <= 0 else f"+€{day_benefit:,.0f} / day (Net Penalty)"
    h1_benefit = opt.windows["1h"].net_economic_impact_eur
    h1_str = f"-€{abs(h1_benefit):,.0f} / h (Net Savings)" if h1_benefit <= 0 else f"+€{h1_benefit:,.0f} / h (Net Penalty)"
    h6_benefit = opt.windows["6h"].net_economic_impact_eur
    h6_str = f"-€{abs(h6_benefit):,.0f} / 6h (Net Savings)" if h6_benefit <= 0 else f"+€{h6_benefit:,.0f} / 6h (Net Penalty)"

    annual_savings = opt.disabled_count * RADAR_ANNUAL_COST_SAVINGS_EUR

    t_summary.add_row(
        "Active Radar Heads (SSR/Mode S)",
        f"{analysis.baseline_station_count} Radars",
        f"{opt.active_count} Radars",
        f"-{opt.disabled_count} Radars decommissioned ({round(opt.disabled_count/max(1, analysis.baseline_station_count)*100)}% cut)",
    )
    t_summary.add_row(
        f"{std_clean} Airspace Surveillance Compliance",
        f"{analysis.permutations[0].coverage_coverable_pct:.1f}% coverable cells",
        f"{opt.coverage_coverable_pct:.1f}% coverable cells",
        f"{opt.cells_met} of {opt.total_cells - opt.cells_uncoverable} cells satisfied",
    )
    t_summary.add_row(
        "Airport Terminal FL50 Redundancy",
        f"0 of {len(opt.degraded_airports_idents)} degraded",
        f"{opt.degraded_airports_count} degraded hubs",
        "[green]Fully Maintained[/green]" if opt.degraded_airports_count == 0 else f"[red]{opt.degraded_airports_count} Degraded[/red]",
    )
    t_summary.add_row("1-Hour Peak Net Economic Balance", "€0 (Status Quo Datum)", f"€{opt.windows['1h'].equipment_opex_savings_eur:,.0f} savings", h1_str)
    t_summary.add_row("6-Hour Shift Net Economic Balance", "€0 (Status Quo Datum)", f"€{opt.windows['6h'].equipment_opex_savings_eur:,.0f} savings", h6_str)
    t_summary.add_row("1-Day (24h) Net Economic Balance", "€0 (Status Quo Datum)", f"€{opt.windows['24h'].equipment_opex_savings_eur:,.0f} savings", day_str)
    t_summary.add_row("Annualized ANSP OPEX Savings", "€0", f"€{annual_savings:,.0f} / year", f"€{annual_savings:,.0f} / yr net")

    console.print(t_summary)

    # 2. Permutations Comparison Table
    t_perms = Table(title="📊 Evaluated Permutations & Multi-Window Economic Balances", border_style="blue")
    t_perms.add_column("ID", style="dim", width=14)
    t_perms.add_column("Configuration Name", style="bold")
    t_perms.add_column("Active", justify="right")
    t_perms.add_column("Coverage Met", justify="right")
    t_perms.add_column("Degraded Hubs", justify="center")
    t_perms.add_column("1h Net (€)", justify="right")
    t_perms.add_column("6h Net (€)", justify="right")
    t_perms.add_column("24h Net (€)", justify="right")
    t_perms.add_column("Status", justify="center")

    for p in analysis.permutations:
        is_best = (opt and p.permutation_id == opt.permutation_id)
        name_styled = f"[bold green]★ {p.name}[/bold green]" if is_best else p.name

        def _fmt_net_cli(val: float) -> str:
            if val < 0:
                return f"[green]-€{abs(val):,.0f}[/green]"
            elif val > 0:
                return f"[red]+€{val:,.0f}[/red]"
            return "[dim]€0[/dim]"

        if p.classification == "OPTIMAL_RATIONALIZATION":
            st_badge = "[green]OPTIMAL[/green]"
        elif p.classification == "ACCEPTABLE_DEGRADATION":
            st_badge = "[yellow]ACCEPTABLE[/yellow]"
        else:
            st_badge = "[red]DEFICIT[/red]"

        deg_str = f"[red]{p.degraded_airports_count}[/red]" if p.degraded_airports_count > 0 else "[green]0[/green]"

        t_perms.add_row(
            p.permutation_id,
            name_styled,
            f"{p.active_count}/{analysis.baseline_station_count}",
            f"{p.coverage_coverable_pct:.1f}%",
            deg_str,
            _fmt_net_cli(p.windows["1h"].net_economic_impact_eur),
            _fmt_net_cli(p.windows["6h"].net_economic_impact_eur),
            _fmt_net_cli(p.windows["24h"].net_economic_impact_eur),
            st_badge,
        )

    console.print(t_perms)

    # 3. Critical Radar Stations Table
    if analysis.critical_stations:
        target_name = analysis.optimal_permutation.name if analysis.optimal_permutation else "Chosen Scenario"
        t_crit = Table(title=f"🚨 Top Critical Single Point of Failure Radars (Chosen Scenario: {target_name})", border_style="red")
        t_crit.add_column("Radar Ident & Name", style="bold red")
        t_crit.add_column("Vicinity / Location", style="dim")
        t_crit.add_column("N-1 Surveillance Loss", justify="center", style="yellow")
        t_crit.add_column("Hourly Delay Penalty", justify="right", style="bold red")
        t_crit.add_column("Daily Delay Impact", justify="right", style="bold red")

        for cs in analysis.critical_stations:
            cov_loss = f"-{cs.get('newly_degraded_cells', 0)} cells"
            if cs.get("newly_degraded_airports"):
                cov_loss += f" ({len(cs['newly_degraded_airports'])} apts)"
            t_crit.add_row(
                f"{cs['name']} [{cs['id']}]",
                f"{cs['latitude']:.2f}°N, {cs['longitude']:.2f}°E ({cs['near_airport']})",
                cov_loss,
                f"+€{cs['outage_hourly_delay_cost_eur']:,.0f} / h",
                f"+€{cs['outage_daily_delay_cost_eur']:,.0f} / day",
            )
        console.print(t_crit)

    # 4. Air Traffic Knock-On & Downstream Delay Simulation
    if getattr(analysis, "traffic_simulation", None):
        sim = analysis.traffic_simulation
        t_sim = Table(title="✈️ Air Traffic Micro-Simulation: Separation Delays & Rotational Knock-On", border_style="magenta")
        t_sim.add_column("Simulation Metric", style="bold magenta")
        t_sim.add_column("Value / Operational Outcome", style="white")
        t_sim.add_row("Simulated Flight Trajectories", f"{sim.total_flights_simulated:,} traversals in {analysis.fir_id}")
        t_sim.add_row("Directly Impacted by Procedural Spacing", f"{sim.directly_impacted_flights:,} flights (Radar separation expanded to {sim.separation_standard_nm:.1f} NM)")
        t_sim.add_row("Total Primary Airborne & Terminal Delay", f"+{sim.total_primary_delay_min:,.0f} minutes")
        t_sim.add_row("Tactical Detour Jet-A Fuel & Emissions", f"+{sim.total_extra_fuel_kg:,.0f} kg fuel (+{sim.total_extra_co2_kg/1000.0:,.1f} tonnes CO2 across {sim.total_detour_distance_nm:,.0f} NM)")
        t_sim.add_row("Downstream Rotational Legs Delayed", f"{sim.downstream_flights_delayed:,} flights (+{sim.total_reactionary_delay_min:,.0f} min reactionary delay)")
        t_sim.add_row("Reactionary Knock-On Multiplier", f"×{sim.reactionary_multiplier:.2f} (downstream minutes per primary tactical minute)")
        canc_style = "[bold red]" if sim.cancellation_risk_count > 0 else "[green]"
        t_sim.add_row("Downstream Flight Disruption Risks", f"{canc_style}{sim.cancellation_risk_count} flights[/] ({sim.crew_fdp_timeouts_count} crew FDP duty limits, {sim.cancellation_risk_count - sim.crew_fdp_timeouts_count} slot/rotational forfeitures)")
        console.print(t_sim)

    # 5b. Joint CNS Navigation-Surveillance Compensation & Deficit Regimes
    cns_sum = getattr(analysis, "cns_joint_summary", None)
    if cns_sum and "regimes" in cns_sum:
        t_cns = Table(title="🛰️ Joint CNS Navigation-Surveillance Compensation & Deficit Regimes", border_style="green")
        t_cns.add_column("CNS Airspace Regime", style="bold green")
        t_cns.add_column("10 NM Cells", justify="right", style="cyan")
        t_cns.add_column("Airspace %", justify="right", style="bold white")
        t_cns.add_column("Daily Flights", justify="right", style="bold yellow")
        t_cns.add_column("Operational Airspace Status", style="white")

        reg = cns_sum["regimes"]
        reg_styles = {
            "optimal_cns": "[green]Optimal CNS[/green] (RNAV 1/2 + Radar Active)",
            "surveillance_compensated": "[bold blue]Surveillance Compensated[/bold blue] (Radar Mitigates RNAV 5/10)",
            "autonomous_pbn": "[yellow]Autonomous PBN[/yellow] (RNAV 1/2 across Radar Gap)",
            "compound_deficit": "[bold red]Compound CNS Deficit[/bold red] (Double Navaid + Radar Gap)",
        }
        for r_key, r_label in reg_styles.items():
            r_info = reg.get(r_key, {})
            t_cns.add_row(
                r_label,
                f"{r_info.get('cell_count', 0):,} cells",
                f"{r_info.get('cell_pct', 0.0):.1f}%",
                f"{r_info.get('daily_flights', 0.0):,.0f} fl/day",
                r_info.get("operational_status", ""),
            )
        console.print(t_cns)

    # 5. Radar Station Utilization Table
    if getattr(analysis, "station_utilization", None):
        t_util = Table(title="📡 Top Utilized Radars (Average Daily/Hourly Flights Tracked)", border_style="blue")
        t_util.add_column("Radar Ident & Name", style="bold cyan")
        t_util.add_column("Airspace Role", style="yellow")
        t_util.add_column("Daily Flights Tracked", justify="right", style="bold green")
        t_util.add_column("Hourly Avg", justify="right", style="cyan")
        t_util.add_column("Peak Hour", justify="right", style="magenta")
        t_util.add_column("Airspace Share", justify="right", style="bold")
        t_util.add_column("Status", justify="center")

        opt_act_ids = set(opt.active_station_ids) if opt else set()
        for u in analysis.station_utilization[:8]:
            is_active = u.station_id in opt_act_ids
            st_badge = "[green]ACTIVE CORE[/green]" if is_active else "[red]STANDBY[/red]"
            t_util.add_row(
                f"{u.station_name} [{u.station_id}]",
                u.airspace_role,
                f"{u.daily_flights_using:,.1f} / day",
                f"{u.hourly_flights_using:,.1f} / h",
                f"{u.peak_hourly_flights_using:,.1f} / h",
                f"{u.utilization_pct:.1f}%",
                st_badge,
            )
        console.print(t_util)

    # 6. Planned Outage & Maintenance Reliability Assessment (0.5% Outage Rate)
    if getattr(analysis, "maintenance_impact", None):
        maint = analysis.maintenance_impact
        t_maint = Table(title="🛠️ Maintenance & Planned Outage Reliability Assessment (0.5% Station Outage Rate)", border_style="yellow")
        t_maint.add_column("Reliability / Outage Metric", style="bold yellow")
        t_maint.add_column("Value / Operational Outcome", style="white")
        t_maint.add_row("Planned Station Outage Rate", f"{maint.outage_rate_pct:.1f}% annual downtime (43.8 h/year per radar head)")
        spof_style = "[bold red]" if maint.spof_cells_count > 0 else "[green]"
        t_maint.add_row("Single Radar Head (SPOF) Cells", f"{spof_style}{maint.spof_cells_count:,}[/] of {maint.total_cells:,} cells (Cells relying on exactly 1 radar)")
        t_maint.add_row("Fully Redundant Multi-Head Cells", f"[green]{maint.redundant_cells_count:,}[/green] cells (Dual/Triple radar overlap)")
        t_maint.add_row("Permanent Deficit Cells (Excluded)", f"{maint.permanently_degraded_cells_count:,} cells (Double-counting strictly avoided)")
        t_maint.add_row("Cumulative Reduced Capability Time", f"{maint.annual_cell_hours_reduced_rnav:,.1f} cell-hours / year")
        t_maint.add_row("Flights Impacted during Maintenance", f"{maint.annual_flights_impacted:,} flights/year ({maint.monthly_flights_impacted:,} flights/month)")
        t_maint.add_row("Annual Outage Disruption Cost", f"[bold red]€{maint.annual_outage_cost_eur:,.0f} / year[/bold red] (€{maint.daily_outage_cost_eur:,.0f} / day)")
        console.print(t_maint)

    console.print(
        Panel(
            f"[bold green]✓ Standalone Radar HTML Report Successfully Generated:[/bold green]\n"
            f"[link=file:///{generated_report.as_posix()}]{generated_report.as_posix()}[/link]\n\n"
            f"[dim]The report contains full interactive Leaflet map layers, Pareto frontier diagnostics,\n"
            f"and non-radar procedural spacing mathematical appendices. Accessible in the Streamlit Dashboard under\n"
            f"Navigation > Radar Surveillance Resilience Reports.[/dim]",
            title="📄 [bold]Radar Resilience Report Artifact Stored[/bold]",
            border_style="green",
        )
    )


@app.command(name="radar-ecac-pipeline")
def radar_ecac_pipeline_cmd(
    period: str = typer.Option("202507", help="Data cycle period to evaluate (default: 202507 peak summer stress test)"),
    standard: str = typer.Option("VIEW_3", help="Target surveillance specification (VIEW_3: FL50 Infill & Terminal FL10, VIEW_1: FL200 Baseline, VIEW_2: FL200 Dual Redundant)"),
    max_firs: Optional[int] = typer.Option(None, help="Limit number of top ECAC FIRs with disclosed radars to evaluate in traffic-descending order"),
    max_permutations: int = typer.Option(5, help="Number of permutations per FIR (default: 5)"),
) -> None:
    """
    Execute the Pan-European ECAC Radar Surveillance resilience evaluation pipeline across sovereign FIRs
    in descending order of traffic density, transferring confirmed active radar coverage across borders.
    NOTE: Only FIRs with disclosed radar infrastructure in the dataset are included in the pipeline.
    """
    from flightml.eval.radar_ecac_pipeline import (
        run_ecac_radar_pipeline,
        get_ranked_radar_firs,
        RADAR_OUTCOMES_JSONL_PATH,
    )
    from flightml.eval.radar_permutations import RADAR_ANNUAL_COST_SAVINGS_EUR

    console.print(
        Panel(
            f"[bold blue]🇪🇺 FlightML Pan-European ECAC Radar Surveillance Rationalization Pipeline[/bold blue]\n\n"
            f"[dim]Target Standard:[/dim] [bold yellow]{standard}[/bold yellow]  |  "
            f"[dim]Data Cycle:[/dim] [bold cyan]{period}[/bold cyan]  |  "
            f"[dim]Max FIRs Limit:[/dim] [bold]{max_firs if max_firs else 'All Disclosed Radar FIRs'}[/bold]\n"
            f"[dim]Scoping Rule:[/dim] Strictly restricted to FIRs with disclosed radar stations in data/radars.json\n"
            f"[dim]Sequencing:[/dim] Busiest FIR &rarr; Descending Traffic Order with Cross-Border Line-of-Sight Cascading",
            title="🛰️ [bold]Multi-FIR Continental Radar Surveillance Optimization[/bold]",
            border_style="blue",
        )
    )

    with console.status("[bold green]Filtering sovereign FIRs by disclosed radar infrastructure and ranking by traffic...", spinner="dots"):
        dataset = FlightDataset(period=period)
        ranked = get_ranked_radar_firs(dataset, period=period)

    target_firs = ranked[:max_firs] if max_firs and max_firs > 0 else ranked

    t_rank = Table(title="📋 ECAC Sovereign FIRs with Disclosed Radar Infrastructure (Sequenced by Traffic)", border_style="cyan")
    t_rank.add_column("Rank", justify="center", style="bold")
    t_rank.add_column("FIR Code", style="bold cyan")
    t_rank.add_column("FIR Name", style="white")
    t_rank.add_column("Monthly Flight Moves", justify="right", style="green")
    t_rank.add_column("Disclosed Radars", justify="right", style="yellow")

    for idx, f_item in enumerate(target_firs, start=1):
        t_rank.add_row(
            f"#{idx}",
            f_item["fir_id"],
            f_item["fir_name"],
            f"{f_item['traffic_moves']:,}",
            f"{f_item['radar_count']} radars",
        )
    console.print(t_rank)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("[bold cyan]Evaluating Disclosed Radar FIRs...", total=len(target_firs))

        def _on_progress(curr: int, tot: int, fir_label: str) -> None:
            progress.update(task, completed=curr - 1, description=f"[bold cyan]Evaluating Radar FIR #{curr}/{tot}: {fir_label}")

        pipeline_res = run_ecac_radar_pipeline(
            dataset=dataset,
            period=period,
            target_standard=standard,
            max_firs=max_firs,
            max_permutations_per_fir=max_permutations,
            progress_callback=_on_progress,
        )
        progress.update(task, completed=len(target_firs), description="[bold green]✓ Pan-European Radar Evaluation Complete!")

    fir_analyses = pipeline_res["fir_analyses"]
    summary_report = pipeline_res["summary_report_path"]

    # Comparative Table
    t_summary = Table(title=f"📊 Pan-European Radar Surveillance Resilience Summary ({standard} - Period {period})", border_style="green")
    t_summary.add_column("Rank", justify="center")
    t_summary.add_column("FIR", style="bold")
    t_summary.add_column("Traffic", justify="right", style="dim")
    t_summary.add_column("Radars", justify="right")
    t_summary.add_column("Cascaded Infill", justify="center", style="cyan")
    t_summary.add_column("Reduction", justify="right", style="bold green")
    t_summary.add_column("Compliance", justify="right")
    t_summary.add_column("Annual Savings", justify="right", style="bold green")
    t_summary.add_column("Primary Del.", justify="right", style="yellow")
    t_summary.add_column("Knock-On Del.", justify="right", style="red")
    t_summary.add_column("Canc. Risk", justify="center")

    total_sav = 0.0
    for idx, a in enumerate(fir_analyses, start=1):
        opt = a.optimal_permutation
        act_cnt = opt.active_count if opt else a.baseline_station_count
        dis_cnt = a.baseline_station_count - act_cnt
        red_pct = round((dis_cnt / max(1, a.baseline_station_count)) * 100.0, 1)
        cov_pct = opt.coverage_coverable_pct if opt else 100.0
        ann_sav = dis_cnt * RADAR_ANNUAL_COST_SAVINGS_EUR
        total_sav += ann_sav
        sim = a.traffic_simulation
        pri_d = f"+{sim.total_primary_delay_min:,.0f}m" if sim else "0m"
        react_d = f"+{sim.total_reactionary_delay_min:,.0f}m" if sim else "0m"
        canc_str = f"[bold red]{sim.cancellation_risk_count}[/bold red]" if sim and sim.cancellation_risk_count > 0 else "[green]0[/green]"
        casc_cnt = len(a.cascaded_adjacent_stations) if getattr(a, "cascaded_adjacent_stations", None) else 0
        casc_str = f"[cyan]+{casc_cnt}[/cyan]" if casc_cnt > 0 else "[dim]0[/dim]"

        t_summary.add_row(
            f"#{idx}",
            a.fir_id,
            f"{a.traffic_month_total:,}",
            f"{act_cnt}/{a.baseline_station_count}",
            casc_str,
            f"{red_pct:.1f}%",
            f"{cov_pct:.1f}%",
            f"€{ann_sav:,.0f}/yr",
            pri_d,
            react_d,
            canc_str,
        )

    console.print(t_summary)

    console.print(
        Panel(
            f"[bold green]✓ Pan-European ECAC Radar Summary Report Successfully Stored:[/bold green]\n"
            f"[link=file:///{summary_report.as_posix()}]{summary_report.as_posix()}[/link]\n\n"
            f"[dim]Total Evaluated FIRs: [bold]{len(fir_analyses)}[/bold]  |  "
            f"Aggregated Annualized ANSP Savings: [bold green]€{total_sav/1e6:,.2f}M / year[/bold green]\n"
            f"Persistent Outcomes Dataset Updated: [bold]{RADAR_OUTCOMES_JSONL_PATH.as_posix()}[/bold]\n"
            f"Viewable and downloadable directly in the Streamlit Dashboard under Navigation > Radar Resilience Reports.[/dim]",
            title="🇪🇺 [bold]ECAC Radar Resilience Pipeline Execution Complete[/bold]",
            border_style="green",
        )
    )


@app.command(name="batch-resilience")
def cli_batch_resilience(
    system: str = typer.Option("all", "--system", "-s", help="Target system: 'all', 'dme', or 'radar'"),
    period: str = typer.Option("202507", "--period", "-p", help="Eurocontrol traffic cycle period (default: 202507 peak summer)"),
    firs: Optional[str] = typer.Option(None, "--firs", "-f", help="Comma-separated FIR codes to evaluate (e.g. EGTTFIR,EDUUUIR,LFFFFIR). Default: all"),
    max_firs: Optional[int] = typer.Option(None, "--max-firs", "-m", help="Limit number of FIRs to process (ranked by traffic)"),
    max_permutations: int = typer.Option(10, "--max-permutations", help="Maximum permutations evaluated per FIR"),
    force: bool = typer.Option(False, "--force", help="Force recomputation even if cached on disk"),
) -> None:
    """
    Batch pre-generate DME and Radar network resilience analyses for all ECAC FIRs.
    Generates high-performance pickle caches for instant dashboard loading (<10ms),
    standalone HTML reports, configuration JSONs, and persistent JSONL records.
    """
    from flightml.eval.batch_resilience import run_full_batch_precompute
    from flightml.data.dataset import FlightDataset

    fir_list = [f.strip().upper() for f in firs.split(",") if f.strip()] if firs else None

    console.print(
        Panel(
            f"[bold cyan]Traffic Cycle:[/bold cyan] {period} (Eurocontrol Archive)\n"
            f"[bold cyan]System Scope:[/bold cyan] {system.upper()}\n"
            f"[bold cyan]FIR Filter:[/bold cyan] {', '.join(fir_list) if fir_list else 'All Sovereign ECAC FIRs'}\n"
            f"[bold cyan]Max Permutations / FIR:[/bold cyan] {max_permutations}\n"
            f"[bold cyan]Force Recompute:[/bold cyan] {force}",
            title="⚡ [bold]FlightML Batch Resilience Pre-Generation Engine[/bold]",
            border_style="cyan",
        )
    )

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("[bold cyan]Running batch precomputation...", total=None)

        def _on_progress(curr: int, tot: int, label: str) -> None:
            progress.update(task, completed=curr, total=tot, description=f"[bold cyan]Precomputing #{curr}/{tot}: {label}")

        dataset = FlightDataset(period=period)
        res = run_full_batch_precompute(
            dataset=dataset,
            period=period,
            systems=system,
            firs=fir_list,
            max_firs=max_firs,
            max_permutations=max_permutations,
            force=force,
            progress_callback=_on_progress,
        )

    t_res = Table(title="📊 Batch Pre-Generation Execution Summary", border_style="green")
    t_res.add_column("System", style="bold")
    t_res.add_column("Total Tasks", justify="right")
    t_res.add_column("Computed", justify="right", style="green")
    t_res.add_column("Skipped (Cached)", justify="right", style="cyan")
    t_res.add_column("Errors", justify="right", style="red")
    t_res.add_column("Elapsed Time", justify="right")

    for sys_key, s_data in res.items():
        t_res.add_row(
            s_data.get("system", sys_key.upper()),
            str(s_data.get("total_tasks", 0)),
            str(s_data.get("computed_count", 0)),
            str(s_data.get("skipped_count", 0)),
            str(s_data.get("error_count", 0)),
            f"{s_data.get('elapsed_seconds', 0.0):.1f}s",
        )
    console.print(t_res)

    console.print(
        Panel(
            "[bold green]✓ Batch resilience datasets precomputed and cached on disk.[/bold green]\n\n"
            "[dim]The Streamlit Dashboard now loads these configurations and maps instantly on request (<10ms).\n"
            "Custom what-if simulated outages are dynamically evaluated in real-time in the Sandbox.[/dim]",
            title="⚡ [bold]Batch Pre-Generation Complete[/bold]",
            border_style="green",
        )
    )


@app.command(name="atc-twin")
def atc_twin_cmd(
    period: str = typer.Option("202507", help="Eurocontrol traffic cycle period to evaluate (default: 202507 peak summer)"),
    max_flights: Optional[int] = typer.Option(None, help="Maximum number of flights to rebuild (default: all flights in period)"),
    date: Optional[str] = typer.Option(None, help="Filter to specific date (YYYY-MM-DD)"),
    summary_only: bool = typer.Option(False, "--summary", help="Display existing precomputed ATC Digital Twin summary without re-running"),
) -> None:
    """
    Execute the Pan-European ATC Digital Twin optimization pipeline.
    Rebuilds commercial flights in fully safe 4D trajectories, optimizing delays, route, FL, and holding,
    inferring airport weather and capacity from delay clustering (>5 delays/hr = weather; <20 moves/hr = unconstrained).
    """
    from flightml.sim.atc_digital_twin import (
        run_digital_twin_simulation,
        load_digital_twin_dataset,
        DIGITAL_TWIN_DIR,
    )

    console.print(
        Panel(
            f"[bold blue]✈️ FlightML ATC Digital Twin: 4D Trajectory Rebuild & Network Optimization[/bold blue]\n\n"
            f"[dim]Data Cycle:[/dim] [bold cyan]{period}[/bold cyan]  |  "
            f"[dim]Date Filter:[/dim] [bold yellow]{date if date else 'Full Cycle Period'}[/bold yellow]  |  "
            f"[dim]Max Flights:[/dim] [bold]{max_flights if max_flights else 'All Traffic'}[/bold]\n"
            f"[dim]Axioms:[/dim] Airport movements < 20/hr &rarr; [green]Unconstrained Headroom[/green]  |  "
            f"Hourly delays > 5 &rarr; [red]Weather Capacity Cap[/red] (Zero external API dependencies)",
            title="🌐 [bold]Autonomous Prescriptive Airspace Simulator[/bold]",
            border_style="blue",
        )
    )

    if summary_only:
        m_df, sum_obj = load_digital_twin_dataset(period=period, date=date)
        if sum_obj is None or m_df is None:
            console.print(f"[bold red]No precomputed ATC Digital Twin dataset found for period {period}. Run without --summary first.[/bold red]")
            raise typer.Exit(code=1)

        t_stats = Table(title=f"📊 ATC Digital Twin Network Optimization Summary ({period})", border_style="green")
        t_stats.add_column("Key Performance Indicator", style="bold")
        t_stats.add_column("Achieved Improvement", justify="right", style="bold green")

        t_stats.add_row("Total Flights Rebuilt & Deconflicted", f"{sum_obj.total_flights_evaluated:,} flights")
        t_stats.add_row("Total Flight Air Time Saved", f"-{sum_obj.total_air_time_saved_min:,.0f} minutes")
        t_stats.add_row("Total Delay Minutes Eliminated", f"-{sum_obj.total_delay_minutes_saved:,.0f} minutes")
        t_stats.add_row("Airborne Holding Stacks Eliminated", f"-{sum_obj.total_holding_minutes_eliminated:,.0f} holding minutes (100% eliminated)")
        t_stats.add_row("Aviation Jet Fuel Saved", f"-{sum_obj.total_fuel_saved_kg:,.0f} kg ({sum_obj.total_fuel_saved_kg/1000.0:,.1f} tonnes)")
        t_stats.add_row("CO₂ Emissions Avoided", f"-{sum_obj.total_co2_saved_tonnes:,.1f} tonnes CO₂")
        t_stats.add_row("Fuel Cost Savings", f"€{sum_obj.total_fuel_cost_saved_eur:,.2f}")
        t_stats.add_row("EU261 Passenger Delay Compensation Saved", f"€{sum_obj.total_eu261_saved_eur:,.2f}")
        t_stats.add_row("Turnaround & Reactionary Delay Costs Saved", f"€{sum_obj.total_operational_cost_saved_eur:,.2f}")
        t_stats.add_row("Total Economic Value Unlocked", f"€{sum_obj.total_economic_benefit_eur:,.2f}")
        console.print(t_stats)
        return

    dataset = FlightDataset(period=period)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("[bold cyan]Reconstructing ideal trajectories...", total=100)

        def _on_progress(curr: int, tot: int, msg: str) -> None:
            pct = int((curr / max(1, tot)) * 100)
            progress.update(task, completed=pct, description=f"[bold cyan]ATC Digital Twin: {msg}")

        metrics_df, trajs_df, summary = run_digital_twin_simulation(
            dataset=dataset,
            period=period,
            max_flights=max_flights,
            date=date,
            progress_callback=_on_progress,
        )
        progress.update(task, completed=100, description="[bold green]✓ Network Rebuild Complete!")

    # Summary table
    t_res = Table(title=f"🚀 ATC Digital Twin Optimization Outcomes ({period})", border_style="green")
    t_res.add_column("Metric", style="bold")
    t_res.add_column("Baseline Actual Flown", justify="right", style="dim")
    t_res.add_column("ATC Digital Twin Ideal", justify="right", style="bold cyan")
    t_res.add_column("Net Improvement", justify="right", style="bold green")

    t_res.add_row(
        "Total Flight Air Time",
        f"{metrics_df['actual_air_time_min'].sum():,.0f} min",
        f"{metrics_df['ideal_air_time_min'].sum():,.0f} min",
        f"-{summary.total_air_time_saved_min:,.0f} min ({round((summary.total_air_time_saved_min / max(1, metrics_df['actual_air_time_min'].sum()))*100, 1)}%)",
    )
    t_res.add_row(
        "Arrival Delay Minutes",
        f"{metrics_df['arr_delay_actual_min'].sum():,.0f} min",
        f"{metrics_df['arr_delay_ideal_min'].sum():,.0f} min",
        f"-{summary.total_delay_minutes_saved:,.0f} min ({round((summary.total_delay_minutes_saved / max(1, metrics_df['arr_delay_actual_min'].sum()))*100, 1)}%)",
    )
    t_res.add_row(
        "Airborne Holding Stacks",
        f"{summary.total_holding_minutes_eliminated:,.0f} min",
        "0.0 min",
        "-100.0% (Holding Stacks Eliminated)",
    )
    t_res.add_row(
        "Jet Fuel Consumption",
        f"{metrics_df['actual_fuel_kg'].sum():,.0f} kg",
        f"{metrics_df['ideal_fuel_kg'].sum():,.0f} kg",
        f"-{summary.total_fuel_saved_kg:,.0f} kg (-{summary.total_co2_saved_tonnes:,.1f} t CO₂)",
    )
    t_res.add_row(
        "Total Economic Cost",
        "—",
        "—",
        f"€{summary.total_economic_benefit_eur:,.2f} Saved",
    )
    console.print(t_res)

    out_prefix = f"{period}_{date}" if date else period
    parquet_path = DIGITAL_TWIN_DIR / f"atc_twin_{out_prefix}.parquet"
    summary_path = DIGITAL_TWIN_DIR / f"atc_twin_summary_{out_prefix}.json"

    console.print(
        Panel(
            f"[bold green]✓ ATC Digital Twin Dataset Successfully Stored:[/bold green]\n"
            f"[link=file:///{parquet_path.as_posix()}]{parquet_path.as_posix()}[/link]\n"
            f"[link=file:///{summary_path.as_posix()}]{summary_path.as_posix()}[/link]\n\n"
            f"[dim]Weather-Restricted Hub Hours Identified: [bold red]{summary.total_weather_impacted_airport_hours:,}[/bold red]  |  "
            f"Unconstrained Small Airport Hours: [bold green]{summary.total_unconstrained_airport_hours:,}[/bold green]\n"
            f"Integrated into Streamlit Dashboard: [bold]4D Trajectory Tab[/bold] (Single Flight) and [bold]Network Level Tab[/bold] (Network Scorecard).[/dim]",
            title="✈️ [bold]ATC Digital Twin Execution Complete[/bold]",
            border_style="green",
        )
    )


if __name__ == "__main__":
    app()
