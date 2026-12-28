"""Tool search functionality for aerospace-mcp.

Implements a tool search tool following Anthropic's guide for dynamic tool discovery.
Supports both regex and text-based search patterns for finding relevant tools from
the full registry of available aerospace tools without loading all definitions
upfront (see ``TOOL_REGISTRY`` for the authoritative list).

The search returns ``tool_reference`` blocks compatible with Anthropic's deferred
tool loading protocol, enabling clients to selectively load only the tools
that match a user's query.

WARNING: This module is for educational and research purposes only.
Do NOT use for real flight planning, navigation, or aircraft operations.
"""

import json
import re
from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass
class ToolMetadata:
    """Metadata for a searchable aerospace tool.

    Each entry in the tool registry is represented as a ToolMetadata instance,
    capturing the tool's name, description, category, parameter schema, and
    search keywords. The ``searchable_text()`` method concatenates all fields
    into a single lowercase string used for both regex and text-based matching.

    Attributes:
        name: Unique tool function name (e.g., ``"plan_flight"``).
        description: Human-readable description of the tool's purpose.
        category: Tool category for grouping (e.g., ``"core"``, ``"orbits"``).
        parameters: Mapping of parameter names to their descriptions.
        keywords: Additional search terms for improved discoverability.
    """

    name: str
    description: str
    category: str
    parameters: dict[str, str] = field(default_factory=dict)
    keywords: list[str] = field(default_factory=list)

    def searchable_text(self) -> str:
        """Return all searchable text concatenated into a single lowercase string."""
        parts = [
            self.name,
            self.description,
            self.category,
            " ".join(self.parameters.keys()),
            " ".join(self.parameters.values()),
            " ".join(self.keywords),
        ]
        return " ".join(parts).lower()


# ---------------------------------------------------------------------------
# Comprehensive Tool Registry
# ---------------------------------------------------------------------------
# All aerospace-mcp tools are registered below, organized by category.
# Each entry provides metadata used for search/discovery. Categories:
#   core         - Flight planning, airport search, distance, system status
#   atmosphere   - ISA model, wind profiles
#   frames       - Coordinate frame transformations (ECEF, ECI, geodetic)
#   aerodynamics - VLM, airfoil polars, stability derivatives
#   propellers   - BEMT analysis, UAV energy estimation
#   rockets      - 3DOF trajectory, sizing, launch optimization
#   orbits       - Lambert solver, Hohmann, propagation, ground track
#   optimization - GA, PSO, Monte Carlo, porkchop plots, sensitivity
#   agents       - LLM-assisted tool selection and data formatting
#   gnc          - Kalman filter, LQR controller design
#   performance  - Density altitude, airspeed, stall, W&B, takeoff/landing, fuel
# ---------------------------------------------------------------------------
TOOL_REGISTRY: list[ToolMetadata] = [
    # ===== Core Flight Planning Tools =====
    ToolMetadata(
        name="search_airports",
        description="Search for airports by IATA code or city name",
        category="core",
        parameters={
            "query": "IATA code (e.g., 'SJC') or city name (e.g., 'San Jose')",
            "country": "Optional ISO country code filter (e.g., 'US', 'JP')",
            "query_type": "Type of query - 'iata', 'city', or 'auto'",
        },
        keywords=["airport", "flight", "iata", "icao", "city", "lookup", "find"],
    ),
    ToolMetadata(
        name="plan_flight",
        description="Plan a flight route between two airports with performance estimates",
        category="core",
        parameters={
            "departure": "Departure airport info (city, country, iata)",
            "arrival": "Arrival airport info (city, country, iata)",
            "aircraft": "Aircraft config (ac_type, cruise_alt_ft, mass_kg, route_step_km)",
            "route_options": "Route options (step_km)",
            "wind": "Optional constant-wind model for cruise estimates, as a dict with wind_speed_kts (float) and wind_direction_deg (float, meteorological convention: direction the wind blows FROM, 0 = north). The headwind component along the route's initial bearing adjusts cruise ground speed, time, and fuel. Omit for the default zero-wind baseline.",
        },
        keywords=[
            "flight",
            "route",
            "planning",
            "aircraft",
            "fuel",
            "distance",
            "navigation",
            "wind",
            "headwind",
        ],
    ),
    ToolMetadata(
        name="plan_multi_leg_flight",
        description="Plan a multi-leg journey through 2-10 waypoints with aggregated totals",
        category="core",
        parameters={
            "waypoints": "Ordered list of waypoint dicts (city, country, iata)",
            "aircraft": "Aircraft config (ac_type, cruise_alt_ft, mass_kg, route_step_km)",
        },
        keywords=[
            "multi-leg",
            "multi-city",
            "journey",
            "waypoints",
            "itinerary",
            "route",
            "legs",
            "totals",
        ],
    ),
    ToolMetadata(
        name="get_aircraft_database",
        description="Browse or search the OpenAP aircraft performance database",
        category="core",
        parameters={
            "search": "Optional substring filter or exact ICAO type (e.g. 'A320')",
        },
        keywords=[
            "aircraft",
            "database",
            "types",
            "mtow",
            "openap",
            "browse",
            "lookup",
            "properties",
        ],
    ),
    ToolMetadata(
        name="convert_units",
        description="Convert values between aerospace units (length, speed, mass, pressure, temperature, angle)",
        category="core",
        parameters={
            "value": "Numeric value to convert",
            "from_unit": "Source unit symbol (e.g. kts, ft, kg). nm means nautical miles. Mach assumes ISA sea level.",
            "to_unit": "Target unit symbol (e.g. 'mps', 'm', 'lb')",
        },
        keywords=[
            "units",
            "conversion",
            "knots",
            "feet",
            "meters",
            "celsius",
            "fahrenheit",
            "pressure",
            "temperature",
            "angle",
        ],
    ),
    ToolMetadata(
        name="calculate_distance",
        description="Calculate WGS84 geodesic distance and bearings between two coordinates",
        category="core",
        parameters={
            "lat1": "Latitude of first point in degrees",
            "lon1": "Longitude of first point in degrees",
            "lat2": "Latitude of second point in degrees",
            "lon2": "Longitude of second point in degrees",
        },
        keywords=[
            "distance",
            "great-circle",
            "geodesic",
            "route",
            "kilometers",
            "nautical miles",
        ],
    ),
    ToolMetadata(
        name="get_aircraft_performance",
        description="Get performance estimates for aircraft using OpenAP",
        category="core",
        parameters={
            "aircraft_type": "Aircraft type code (e.g., 'A320', 'B737', 'B777')",
            "distance_km": "Flight distance in kilometers",
            "cruise_altitude_ft": "Cruise altitude in feet",
        },
        keywords=[
            "performance",
            "aircraft",
            "fuel",
            "consumption",
            "climb",
            "cruise",
            "descent",
        ],
    ),
    ToolMetadata(
        name="get_system_status",
        description="Get current system capabilities and status",
        category="core",
        parameters={},
        keywords=["status", "health", "capabilities", "system", "info"],
    ),
    # ===== Atmospheric Tools =====
    ToolMetadata(
        name="get_atmosphere_profile",
        description="Compute temperature, pressure, density and speed of sound at geometric altitudes",
        category="atmosphere",
        parameters={
            "altitudes_m": "List of geometric altitudes in meters (0-86000)",
            "model_type": "Atmospheric model type - 'ISA' or 'COESA' (US Standard Atmosphere 1976)",
        },
        keywords=[
            "atmosphere",
            "pressure",
            "temperature",
            "density",
            "altitude",
            "isa",
            "standard",
        ],
    ),
    ToolMetadata(
        name="wind_model_simple",
        description="Calculate wind profiles at various altitudes using logarithmic or power-law models",
        category="atmosphere",
        parameters={
            "altitudes_m": "List of altitudes in meters",
            "surface_wind_speed_ms": "Wind speed at 10m reference height in m/s",
            "surface_wind_direction_deg": "Wind direction at surface in degrees (0=North, 90=East)",
            "model_type": "Wind model type ('logarithmic' or 'power_law')",
            "roughness_length_m": "Surface roughness length in meters (logarithmic model only; must be between 0 and the 10 m reference height)",
        },
        keywords=["wind", "profile", "altitude", "speed", "meteorology"],
    ),
    # ===== Coordinate Frame Tools =====
    ToolMetadata(
        name="transform_frames",
        description="Transform coordinates between reference frames (ECEF, ECI, ITRF, GCRS, GEODETIC)",
        category="frames",
        parameters={
            "coordinates": "Position {x, y, z} in meters (or {latitude_deg, longitude_deg, altitude_m} for GEODETIC)",
            "from_frame": "Source reference frame",
            "to_frame": "Target reference frame",
            "epoch_utc": "Optional UTC epoch for ECI/GCRS transformations (default J2000.0)",
        },
        keywords=[
            "coordinate",
            "transform",
            "frame",
            "ecef",
            "eci",
            "geodetic",
            "reference",
        ],
    ),
    ToolMetadata(
        name="geodetic_to_ecef",
        description="Convert geodetic coordinates (lat/lon/alt) to ECEF",
        category="frames",
        parameters={
            "latitude_deg": "Latitude in degrees",
            "longitude_deg": "Longitude in degrees",
            "altitude_m": "Altitude above ellipsoid in meters",
        },
        keywords=["geodetic", "ecef", "latitude", "longitude", "altitude", "convert"],
    ),
    ToolMetadata(
        name="ecef_to_geodetic",
        description="Convert ECEF coordinates to geodetic (lat/lon/alt)",
        category="frames",
        parameters={
            "x_m": "ECEF X coordinate in meters",
            "y_m": "ECEF Y coordinate in meters",
            "z_m": "ECEF Z coordinate in meters",
        },
        keywords=["ecef", "geodetic", "latitude", "longitude", "altitude", "convert"],
    ),
    # ===== Aerodynamics Tools =====
    ToolMetadata(
        name="wing_vlm_analysis",
        description="Estimate wing aerodynamics with VLM or the fallback wing model",
        category="aerodynamics",
        parameters={
            "wing_config": "Wing configuration with keys: - span_m: Wing span in meters (projected span, tip to tip) - chord_root_m: Root chord in meters - chord_tip_m: Tip chord in meters (optional, defaults to chord_root_m) - sweep_deg: Quarter-chord sweep in degrees (optional, default 0) - dihedral_deg: Dihedral angle in degrees (optional, default 0) - twist_deg: Tip twist in degrees, negative = washout (optional, default 0) - airfoil_root: Root airfoil name (optional, default 'NACA2412'; database names or any NACA 4-digit, case-insensitive; unknown names are an error) - airfoil_tip: Tip airfoil name (optional, default matches root)",
            "flight_conditions": "Flight conditions with keys: - alpha_deg_list: List of angles of attack to analyze (required) - mach: Mach number (optional, default 0.2; must be below 0.9) - reynolds: Reynolds number (optional) - x_ref_mac: Moment reference as a fraction of the MAC from its leading edge (optional, default 0.25 = MAC quarter chord)",
            "analysis_options": "Optional analysis settings (currently unused)",
        },
        keywords=[
            "vlm",
            "vortex",
            "lattice",
            "wing",
            "lift",
            "aerodynamic",
            "analysis",
        ],
    ),
    ToolMetadata(
        name="airfoil_polar_analysis",
        description="Generate airfoil polar data (CL, CD, CM vs alpha)",
        category="aerodynamics",
        parameters={
            "airfoil_name": "Airfoil name (e.g., 'NACA0012', 'NACA2412')",
            "reynolds_number": "Reynolds number",
            "mach_number": "Mach number (< 0.9)",
            "alpha_range_deg": "List of the angles of attack to evaluate (deg)",
        },
        keywords=[
            "airfoil",
            "polar",
            "lift",
            "drag",
            "coefficient",
            "cl",
            "cd",
            "cm",
            "alpha",
        ],
    ),
    ToolMetadata(
        name="calculate_stability_derivatives",
        description="Calculate wing-alone longitudinal stability derivatives (CL_alpha, CM_alpha)",
        category="aerodynamics",
        parameters={
            "wing_config": "Wing geometry: span_m, chord_root_m, chord_tip_m, sweep_deg, dihedral_deg, twist_deg, airfoil_root, airfoil_tip",
            "flight_conditions": "alpha_deg (single angle), mach, x_ref_mac (moment reference, fraction of MAC)",
        },
        keywords=[
            "stability",
            "derivatives",
            "longitudinal",
            "control",
            "dynamics",
            "aircraft",
        ],
    ),
    ToolMetadata(
        name="get_airfoil_database",
        description="Look up airfoil data from database",
        category="aerodynamics",
        parameters={},
        keywords=["airfoil", "database", "lookup", "naca", "profile"],
    ),
    # ===== Propeller / UAV Tools =====
    ToolMetadata(
        name="propeller_bemt_analysis",
        description="Perform Blade Element Momentum Theory analysis on a propeller",
        category="propellers",
        parameters={
            "propeller_geometry": "Propeller geometry (diameter_m, pitch_m, num_blades, and optionally hub_radius_m, activity_factor, cl_design, cd_design)",
            "operating_conditions": "Operating conditions (rpm_list with each rpm > 0, velocity_ms >= 0, altitude_m)",
            "analysis_options": "Optional analysis settings: n_elements (number of radial annuli, default 40)",
        },
        keywords=[
            "propeller",
            "bemt",
            "blade",
            "element",
            "momentum",
            "thrust",
            "torque",
        ],
    ),
    ToolMetadata(
        name="uav_energy_estimate",
        description="Estimate flight time and energy consumption for a UAV",
        category="propellers",
        parameters={
            "uav_config": "UAV configuration parameters (mass_kg; wing_area_m2 for a fixed-wing, disk_area_m2 for a multirotor, both for a VTOL; cd0, cl_cruise, num_motors, motor_efficiency, esc_efficiency, and optionally drag_area_m2, avionics_power_w). An optional propeller_geometry dict (diameter_m, pitch_m, num_blades, ...) makes the BEMT solver supply the propeller efficiency / rotor figure of merit instead of the defaults (0.8 / 0.7).",
            "battery_config": "Battery configuration parameters",
            "mission_profile": "Optional mission profile parameters (velocity_ms, altitude_m)",
        },
        keywords=[
            "uav",
            "drone",
            "energy",
            "battery",
            "flight time",
            "endurance",
            "consumption",
        ],
    ),
    ToolMetadata(
        name="get_propeller_database",
        description="Look up propeller data from database",
        category="propellers",
        parameters={},
        keywords=["propeller", "database", "lookup", "apc", "specs"],
    ),
    # ===== Rocket Tools =====
    ToolMetadata(
        name="rocket_3dof_trajectory",
        description="Simulate 3DOF rocket trajectory with atmospheric effects",
        category="rockets",
        parameters={
            "rocket_geometry": "Rocket geometry parameters (dry_mass_kg, propellant_mass_kg, diameter_m, length_m, optional cd and thrust_curve as [[time_s, thrust_n], ...])",
            "launch_conditions": "Launch conditions (launch_angle_deg, default 90)",
            "simulation_options": "Optional simulation settings (dt_s, default 0.1, 0.001-10; max_time_s, default 300, at most 3600). Raise max_time_s for flights that are still climbing after 300 s.",
        },
        keywords=[
            "rocket",
            "trajectory",
            "3dof",
            "simulation",
            "ballistic",
            "launch",
            "thrust",
        ],
    ),
    ToolMetadata(
        name="estimate_rocket_sizing",
        description="Estimate rocket sizing for target altitude and payload",
        category="rockets",
        parameters={
            "target_altitude_m": "Target altitude in meters",
            "payload_mass_kg": "Payload mass in kg",
            "propellant_type": "Type of propellant ('solid' or 'liquid')",
            "design_margin": "Multiplier (>= 1) on the delta-V requirement, default 1.2",
        },
        keywords=[
            "rocket",
            "sizing",
            "design",
            "payload",
            "altitude",
            "mass",
            "propellant",
        ],
    ),
    ToolMetadata(
        name="optimize_launch_angle",
        description="Optimize rocket launch angle for maximum range or altitude",
        category="rockets",
        parameters={
            "rocket_geometry": "Rocket geometry parameters",
            "target_range_m": "Optional target range in meters. With optimize_for='range' the result reports whether the maximum achievable range reaches it; the search itself always maximizes range.",
            "optimize_for": "Optimization objective ('altitude' or 'range')",
            "angle_bounds_deg": "Launch angle bounds in degrees",
        },
        keywords=[
            "rocket",
            "launch",
            "angle",
            "optimize",
            "range",
            "altitude",
            "trajectory",
        ],
    ),
    # ===== Orbital Mechanics Tools =====
    ToolMetadata(
        name="elements_to_state_vector",
        description="Convert orbital elements to state vector (position and velocity)",
        category="orbits",
        parameters={
            "orbital_elements": "Keplerian elements: semi_major_axis_m, eccentricity, inclination_deg, raan_deg, arg_periapsis_deg, true_anomaly_deg, epoch_utc (ISO 8601)"
        },
        keywords=[
            "orbital",
            "elements",
            "state",
            "vector",
            "kepler",
            "position",
            "velocity",
        ],
    ),
    ToolMetadata(
        name="state_vector_to_elements",
        description="Convert state vector to orbital elements",
        category="orbits",
        parameters={"state_vector": "Dict with position_m and velocity_ms arrays"},
        keywords=[
            "orbital",
            "elements",
            "state",
            "vector",
            "kepler",
            "convert",
            "classical",
        ],
    ),
    ToolMetadata(
        name="propagate_orbit_j2",
        description="Propagate satellite orbit with J2 perturbations",
        category="orbits",
        parameters={
            "initial_state": "Initial orbital elements or state vector",
            "propagation_time_s": "Propagation time span in seconds",
            "time_step_s": "Time step for propagation in seconds",
            "max_points": "Maximum states returned (2-5000, default 200), evenly spaced",
        },
        keywords=[
            "orbit",
            "propagate",
            "j2",
            "perturbation",
            "satellite",
            "trajectory",
            "prediction",
        ],
    ),
    ToolMetadata(
        name="calculate_ground_track",
        description="Calculate satellite ground track from orbital state",
        category="orbits",
        parameters={
            "orbital_state": "Orbital state (elements or state vector)",
            "duration_s": "Duration for ground track calculation",
            "time_step_s": "Time step for ground track points",
            "max_points": "Maximum points returned (2-5000, default 200), evenly spaced",
        },
        keywords=[
            "ground",
            "track",
            "satellite",
            "orbit",
            "latitude",
            "longitude",
            "path",
        ],
    ),
    ToolMetadata(
        name="hohmann_transfer",
        description="Compute delta-v and transfer time between two circular Earth orbits",
        category="orbits",
        parameters={
            "r1_m": "Initial orbit radius in meters from Earth’s center",
            "r2_m": "Final orbit radius in meters from Earth’s center",
        },
        keywords=[
            "hohmann",
            "transfer",
            "orbit",
            "delta-v",
            "maneuver",
            "circular",
            "leo",
            "geo",
        ],
    ),
    ToolMetadata(
        name="orbital_rendezvous_planning",
        description="Plan spacecraft rendezvous maneuvers",
        category="orbits",
        parameters={
            "chaser_elements": "Chaser spacecraft orbital elements",
            "target_elements": "Target spacecraft orbital elements",
            "rendezvous_options": "Reserved for future planning parameters (currently unused)",
        },
        keywords=[
            "rendezvous",
            "docking",
            "spacecraft",
            "approach",
            "maneuver",
            "relative",
            "motion",
        ],
    ),
    # ===== Optimization Tools =====
    ToolMetadata(
        name="optimize_thrust_profile",
        description="Optimize rocket thrust profile for efficiency",
        category="optimization",
        parameters={
            "rocket_geometry": "Rocket geometry parameters",
            "burn_time_s": "Burn time in seconds",
            "total_impulse_target": "Target total impulse in N⋅s",
            "n_segments": "Number of thrust segments",
            "objective": "Optimization objective function",
        },
        keywords=[
            "thrust",
            "profile",
            "optimize",
            "efficiency",
            "rocket",
            "propulsion",
        ],
    ),
    ToolMetadata(
        name="trajectory_sensitivity_analysis",
        description="Perform sensitivity analysis on trajectory parameters",
        category="optimization",
        parameters={
            "rocket_geometry": "Baseline rocket geometry",
            "parameter_variations": "Parameters to vary (dry_mass_kg, propellant_mass_kg, diameter_m, cd) mapped to lists of values",
            "analysis_options": 'Optional analysis settings: objective is one of "max_altitude" (default), "max_velocity", "specific_impulse"',
        },
        keywords=[
            "sensitivity",
            "analysis",
            "trajectory",
            "variation",
            "uncertainty",
            "parameter",
        ],
    ),
    ToolMetadata(
        name="genetic_algorithm_optimization",
        description="Perform genetic algorithm-based trajectory optimization",
        category="optimization",
        parameters={
            "optimization_problem": "{trajectory: [waypoints], objective, constraints}",
            "ga_parameters": "Optional {population_size, generations, mutation_rate, crossover_rate, elite_size, seed}",
        },
        keywords=[
            "genetic",
            "algorithm",
            "ga",
            "optimization",
            "evolutionary",
            "trajectory",
        ],
    ),
    ToolMetadata(
        name="particle_swarm_optimization",
        description="Perform particle swarm optimization for trajectory design",
        category="optimization",
        parameters={
            "optimization_problem": "{trajectory: [waypoints], objective, constraints}",
            "pso_parameters": "Optional {num_particles, max_iterations, w, c1, c2, convergence_tolerance, seed}",
        },
        keywords=["particle", "swarm", "pso", "optimization", "trajectory", "global"],
    ),
    ToolMetadata(
        name="porkchop_plot_analysis",
        description="Generate porkchop plot for interplanetary transfer opportunities",
        category="optimization",
        parameters={
            "departure_body": "Departure celestial body",
            "arrival_body": "Arrival celestial body",
            "departure_date_range": "Range of departure dates",
            "arrival_date_range": "Range of arrival dates",
            "analysis_options": "Optional analysis settings: min_tof_days (default 100) and max_tof_days (default 400)",
        },
        keywords=[
            "porkchop",
            "interplanetary",
            "transfer",
            "launch",
            "window",
            "delta-v",
            "mars",
        ],
    ),
    ToolMetadata(
        name="monte_carlo_uncertainty_analysis",
        description="Perform Monte Carlo uncertainty quantification on trajectories",
        category="optimization",
        parameters={
            "nominal_trajectory": "{trajectory: [waypoints]}",
            "uncertainty_parameters": "1-sigma errors {position_m: {std}, velocity_ms: {std}, thrust_n: {std}}",
            "n_samples": "Number of Monte Carlo samples (2-50,000)",
            "analysis_options": "Optional {seed}",
        },
        keywords=[
            "monte",
            "carlo",
            "uncertainty",
            "quantification",
            "statistical",
            "dispersion",
        ],
    ),
    # ===== Agent Tools (LLM-powered) =====
    ToolMetadata(
        name="format_data_for_tool",
        description="Help format data in the correct format for a specific aerospace-mcp tool using LLM",
        category="agents",
        parameters={
            "tool_name": "Name of the aerospace-mcp tool to format data for",
            "user_requirements": "Description of what the user wants to accomplish",
            "raw_data": "Any raw data that needs to be formatted",
        },
        keywords=["format", "data", "helper", "llm", "assistant", "convert"],
    ),
    ToolMetadata(
        name="select_aerospace_tool",
        description="Help select the most appropriate aerospace-mcp tool for a given task using LLM",
        category="agents",
        parameters={
            "user_task": "Description of what the user wants to accomplish",
            "user_context": "Additional context about the user's situation",
        },
        keywords=["select", "recommend", "tool", "llm", "assistant", "help"],
    ),
    # ===== GNC (Guidance, Navigation, Control) Tools =====
    ToolMetadata(
        name="kalman_filter_state_estimation",
        description="Kalman filter for aircraft/spacecraft state estimation from noisy sensor measurements (linear models; extended Kalman filter for the two-body orbital model)",
        category="gnc",
        parameters={
            "initial_state": "Initial state vector estimate",
            "initial_covariance": "Initial state covariance matrix (P0)",
            "process_noise": "Process noise covariance matrix (Q)",
            "measurement_noise": "Measurement noise covariance matrix (R)",
            "measurements": "Time-series of measurements {z, time?, H?}; H (m x n) required when len(z) != n",
            "dynamics_model": "Dynamics model type: constant_velocity, constant_acceleration, orbital, static",
            "dt": "Default time step (s) for measurements without a time",
            "initial_time": "Optional time of the initial state (default: dt before the first measurement)",
        },
        keywords=[
            "kalman",
            "filter",
            "estimation",
            "sensor",
            "fusion",
            "navigation",
            "ekf",
            "tracking",
        ],
    ),
    ToolMetadata(
        name="lqr_controller_design",
        description="Design Linear Quadratic Regulator (LQR) optimal controller for state-space systems",
        category="gnc",
        parameters={
            "A_matrix": "State matrix (n x n) - system dynamics",
            "B_matrix": "Input matrix (n x m) - control influence",
            "Q_matrix": "State weighting matrix (n x n)",
            "R_matrix": "Input weighting matrix (m x m)",
            "state_names": "Optional names for states",
            "input_names": "Optional names for control inputs",
        },
        keywords=[
            "lqr",
            "controller",
            "optimal",
            "control",
            "gain",
            "stability",
            "feedback",
            "design",
        ],
    ),
    # ===== Performance Tools =====
    ToolMetadata(
        name="density_altitude_calculator",
        description="Calculate density altitude from pressure altitude and temperature for performance planning",
        category="performance",
        parameters={
            "pressure_altitude_ft": "Pressure altitude in feet",
            "temperature_c": "Outside air temperature in Celsius",
            "dewpoint_c": "Optional dewpoint for humidity correction",
        },
        keywords=[
            "density",
            "altitude",
            "pressure",
            "temperature",
            "performance",
            "isa",
            "atmosphere",
        ],
    ),
    ToolMetadata(
        name="true_airspeed_converter",
        description="Convert between IAS, CAS, EAS, TAS, and Mach number at different altitudes",
        category="performance",
        parameters={
            "speed_value": "Input speed value (knots or Mach)",
            "speed_type": "Input type: IAS, CAS, EAS, TAS, or MACH",
            "altitude_ft": "Pressure altitude in feet",
            "temperature_c": "Outside air temperature (optional, uses ISA if not provided)",
            "position_error_kts": "Position error correction in knots",
        },
        keywords=[
            "airspeed",
            "true",
            "indicated",
            "calibrated",
            "equivalent",
            "mach",
            "conversion",
            "tas",
            "ias",
            "cas",
            "eas",
        ],
    ),
    ToolMetadata(
        name="stall_speed_calculator",
        description="Calculate stall speeds for different aircraft configurations (clean, takeoff, landing)",
        category="performance",
        parameters={
            "weight_kg": "Aircraft weight in kg",
            "wing_area_m2": "Wing reference area in m²",
            "cl_max_clean": "Maximum lift coefficient in clean configuration",
            "cl_max_takeoff": "Max CL with takeoff flaps (optional)",
            "cl_max_landing": "Max CL with landing flaps (optional)",
            "altitude_ft": "Pressure altitude in feet",
            "load_factor": "Load factor (default 1.0)",
        },
        keywords=[
            "stall",
            "speed",
            "vs0",
            "vs1",
            "vref",
            "lift",
            "flaps",
            "configuration",
        ],
    ),
    ToolMetadata(
        name="weight_and_balance",
        description="Calculate aircraft center of gravity and verify within limits for loading",
        category="performance",
        parameters={
            "basic_empty_weight_kg": "Basic empty weight in kg",
            "basic_empty_arm_m": "Basic empty weight CG arm in meters",
            "fuel_kg": "Fuel load in kg",
            "fuel_arm_m": "Fuel tank CG arm in meters",
            "payload_items": "List of payload items with weight_kg, arm_m, name",
            "forward_cg_limit_m": "Forward CG limit (optional)",
            "aft_cg_limit_m": "Aft CG limit (optional)",
            "max_takeoff_weight_kg": "Maximum takeoff weight (optional)",
            "mac_m": "Mean aerodynamic chord length (optional, for %MAC calculation)",
            "lemac_m": "Leading edge of MAC position (optional, for %MAC calculation)",
        },
        keywords=[
            "weight",
            "balance",
            "cg",
            "center",
            "gravity",
            "loading",
            "moment",
            "arm",
        ],
    ),
    ToolMetadata(
        name="takeoff_performance",
        description="Calculate takeoff field length, V-speeds, and climb gradient",
        category="performance",
        parameters={
            "weight_kg": "Takeoff weight in kg",
            "pressure_altitude_ft": "Airport pressure altitude",
            "temperature_c": "Outside air temperature",
            "wind_kts": "Headwind (+) or tailwind (-) in knots",
            "runway_slope_pct": "Runway slope in percent",
            "runway_condition": "dry, wet, or contaminated",
            "thrust_to_weight": "Thrust-to-weight ratio",
            "cl_max_takeoff": "Maximum lift coefficient in takeoff config",
            "wing_area_m2": "Wing reference area in m²",
            "cd0": "Zero-lift drag coefficient",
            "oswald_e": "Oswald efficiency factor",
            "aspect_ratio": "Wing aspect ratio",
        },
        keywords=[
            "takeoff",
            "distance",
            "v1",
            "vr",
            "v2",
            "ground",
            "roll",
            "climb",
            "performance",
        ],
    ),
    ToolMetadata(
        name="landing_performance",
        description="Calculate landing distance including approach speed and runway factors",
        category="performance",
        parameters={
            "weight_kg": "Landing weight in kg",
            "pressure_altitude_ft": "Airport pressure altitude",
            "temperature_c": "Outside air temperature",
            "wind_kts": "Headwind (+) or tailwind (-) in knots",
            "runway_slope_pct": "Runway slope in percent",
            "runway_condition": "dry, wet, or contaminated",
            "cl_max_landing": "Maximum lift coefficient in landing config",
            "wing_area_m2": "Wing reference area in m²",
            "vref_factor": "Approach speed factor (typically 1.3)",
            "approach_angle_deg": "Approach angle in degrees",
        },
        keywords=[
            "landing",
            "distance",
            "vref",
            "approach",
            "ground",
            "roll",
            "braking",
            "performance",
        ],
    ),
    ToolMetadata(
        name="fuel_reserve_calculator",
        description="Calculate required fuel reserves per aviation regulations (FAR/JAR/ICAO)",
        category="performance",
        parameters={
            "regulation": "Regulatory framework: FAR_91_IFR, FAR_91_VFR_DAY, FAR_91_VFR_NIGHT, FAR_121_DOMESTIC, FAR_121_FLAG, JAR_OPS, or ICAO (FAR_91 = FAR_91_IFR, FAR_121 = FAR_121_DOMESTIC)",
            "trip_fuel_kg": "Planned trip fuel in kg",
            "cruise_fuel_flow_kg_hr": "Cruise fuel flow rate in kg/hr",
            "flight_time_min": "Planned flight time in minutes",
            "alternate_fuel_kg": "Fuel to fly to alternate airport in kg",
            "holding_altitude_ft": "Expected holding altitude (informational only)",
        },
        keywords=[
            "fuel",
            "reserve",
            "contingency",
            "far",
            "jar",
            "icao",
            "regulation",
            "planning",
        ],
    ),
    ToolMetadata(
        name="lambert_problem_solver",
        description="Solve Lambert's orbital boundary value problem for transfer trajectories",
        category="orbits",
        parameters={
            "r1_m": "Initial position vector [x, y, z] in meters",
            "r2_m": "Final position vector [x, y, z] in meters",
            "tof_s": "Time of flight in seconds",
            "direction": "Transfer direction: prograde or retrograde",
            "num_revolutions": "Number of complete revolutions (default 0)",
            "central_body": "Central body for gravitational parameter",
        },
        keywords=[
            "lambert",
            "transfer",
            "trajectory",
            "orbit",
            "interplanetary",
            "rendezvous",
            "boundary",
            "value",
        ],
    ),
]

# ---------------------------------------------------------------------------
# Search Infrastructure
# ---------------------------------------------------------------------------

# Build a sorted set of unique category names for validation and display.
CATEGORIES = sorted({tool.category for tool in TOOL_REGISTRY})

# Maximum regex pattern length to prevent ReDoS (Regular Expression Denial of
# Service) attacks against user-supplied patterns.
MAX_PATTERN_LENGTH = 100

# Complexity limits for user-supplied regex patterns.  Length alone does not
# prevent catastrophic backtracking (e.g. ``(a+)+$``), so patterns are also
# scanned for nested quantifiers and excessive repetition before compilation.
MAX_QUANTIFIERS = 10
MAX_BOUNDED_REPEAT = 50


def _is_safe_pattern(pattern: str) -> bool:
    """Check a regex pattern for catastrophic-backtracking risk.

    Rejects patterns that apply a quantifier to a group which itself
    contains a quantifier or alternation (the classic ReDoS shape, e.g.
    ``(a+)+`` or ``(a|aa)+``), patterns with more than ``MAX_QUANTIFIERS``
    quantifiers, and bounded repeats larger than ``MAX_BOUNDED_REPEAT``.

    This is a conservative lexical scan, not a full regex parser: some safe
    patterns may be rejected, in which case callers fall back to a literal
    (escaped) search.

    Args:
        pattern: The raw user-supplied regex pattern.

    Returns:
        True if the pattern appears safe to compile and execute.
    """
    quantifier_count = 0
    # Stack of booleans: does the currently-open group (at each nesting
    # level) contain a quantifier or alternation?
    group_stack: list[bool] = []
    # Set True right after a group closes whose contents were "complex"
    # (contained a quantifier/alternation); a quantifier in this state is
    # a nested quantifier -> unsafe.
    closed_group_was_complex = False
    in_class = False  # inside [...] character class

    i = 0
    n = len(pattern)
    while i < n:
        ch = pattern[i]
        if ch == "\\":
            i += 2  # skip escaped character
            closed_group_was_complex = False
            continue

        if in_class:
            if ch == "]":
                in_class = False
            i += 1
            continue

        if ch == "[":
            in_class = True
            closed_group_was_complex = False
            i += 1
            continue

        if ch == "(":
            group_stack.append(False)
            closed_group_was_complex = False
            i += 1
            continue

        if ch == ")":
            was_complex = group_stack.pop() if group_stack else False
            closed_group_was_complex = was_complex
            i += 1
            continue

        if ch == "|":
            if group_stack:
                group_stack[-1] = True
            closed_group_was_complex = False
            i += 1
            continue

        if ch in "*+?" or ch == "{":
            quantifier_count += 1
            if quantifier_count > MAX_QUANTIFIERS:
                return False
            if closed_group_was_complex:
                return False  # quantifier applied to a complex group
            if group_stack:
                group_stack[-1] = True
            if ch == "{":
                # Parse {m}, {m,}, {m,n} and bound-check the counts.
                j = pattern.find("}", i)
                if j != -1:
                    body = pattern[i + 1 : j]
                    for part in body.split(","):
                        part = part.strip()
                        if part.isdigit() and int(part) > MAX_BOUNDED_REPEAT:
                            return False
                    i = j + 1
                    closed_group_was_complex = False
                    continue
            closed_group_was_complex = False
            i += 1
            continue

        closed_group_was_complex = False
        i += 1

    return True


def _score_text_match(query_terms: list[str], tool: ToolMetadata) -> float:
    """Score a tool based on text query match using weighted field matching.

    The scoring heuristic assigns higher weights to matches in more specific
    fields (name > description > keywords > category > parameters) to ensure
    the most relevant tools appear first in search results.

    Args:
        query_terms: Lowercase search terms extracted from the user query.
        tool: ToolMetadata instance to score against.

    Returns:
        Cumulative relevance score (higher = more relevant). Zero means no match.

    Scoring weights:
    - Name match: 10 points per term (most specific identifier)
    - Description match: 5 points per term (functional description)
    - Category match: 3 points per term (broad grouping)
    - Parameter match: 2 points per term (parameter names/descriptions)
    - Keyword match: 4 points per term (curated search tags)
    """
    score = 0.0
    name_lower = tool.name.lower()
    desc_lower = tool.description.lower()
    category_lower = tool.category.lower()
    params_text = " ".join(tool.parameters.keys()).lower()
    params_desc = " ".join(tool.parameters.values()).lower()
    keywords_text = " ".join(tool.keywords).lower()

    # Accumulate score across all fields for each query term.
    # Uses substring matching (not exact word matching) for flexibility.
    for term in query_terms:
        term = term.lower()
        if term in name_lower:
            score += 10  # Name match is highest value (most specific)
        if term in desc_lower:
            score += 5  # Description captures functional intent
        if term in category_lower:
            score += 3  # Category is a broad grouping signal
        if term in params_text or term in params_desc:
            score += 2  # Parameter names/descriptions are less specific
        if term in keywords_text:
            score += 4  # Curated keywords bridge vocabulary gaps

    return score


def search_tools_regex(
    pattern: str,
    max_results: int = 5,
    category: str | None = None,
) -> list[ToolMetadata]:
    """Search tools using regex pattern against all searchable text.

    The regex is matched against the concatenation of each tool's name,
    description, category, parameter info, and keywords (all lowercased).

    Args:
        pattern: Regex pattern to search (max 200 chars).
        max_results: Maximum number of results to return.
        category: Optional category filter (case-insensitive).

    Patterns that fail the ReDoS safety scan (``_is_safe_pattern``) are
    downgraded to a literal (escaped) substring search rather than rejected,
    so callers still get results.

    Returns:
        List of matching ToolMetadata objects (up to max_results).

    Raises:
        ValueError: If pattern exceeds MAX_PATTERN_LENGTH or is invalid regex.
    """
    if len(pattern) > MAX_PATTERN_LENGTH:
        raise ValueError(f"Pattern exceeds maximum length of {MAX_PATTERN_LENGTH}")

    if not _is_safe_pattern(pattern):
        # Potential catastrophic backtracking: search for the literal text.
        pattern = re.escape(pattern)

    # Compile the regex upfront; re.error is caught and re-raised as ValueError.
    try:
        regex = re.compile(pattern)
    except re.error as e:
        raise ValueError(f"Invalid regex pattern: {e}")

    results = []
    for tool in TOOL_REGISTRY:
        # Apply category filter
        if category and tool.category.lower() != category.lower():
            continue

        # Search in all searchable text
        searchable = tool.searchable_text()
        if regex.search(searchable):
            results.append(tool)

    return results[:max_results]


def search_tools_text(
    query: str,
    max_results: int = 5,
    category: str | None = None,
) -> list[ToolMetadata]:
    """Search tools using natural language query with weighted scoring.

    Tokenizes the query into individual terms and scores each tool based on
    how many terms match across its various metadata fields. Results are
    returned sorted by descending relevance score.

    Args:
        query: Natural language search query (e.g., "orbit transfer delta-v").
        max_results: Maximum number of results to return.
        category: Optional category filter (case-insensitive).

    Returns:
        List of matching ToolMetadata objects, sorted by relevance score.
    """
    # Tokenize query into lowercase terms, filtering out empty strings.
    query_terms = [term.strip() for term in query.lower().split() if term.strip()]

    if not query_terms:
        return []

    # Score all tools
    scored_tools = []
    for tool in TOOL_REGISTRY:
        # Apply category filter
        if category and tool.category.lower() != category.lower():
            continue

        score = _score_text_match(query_terms, tool)
        if score > 0:
            scored_tools.append((score, tool))

    # Sort by score (descending) and return top results
    scored_tools.sort(key=lambda x: x[0], reverse=True)
    return [tool for _, tool in scored_tools[:max_results]]


def search_aerospace_tools(
    query: str,
    search_type: Literal["regex", "text", "auto"] = "auto",
    max_results: int = 5,
    category: str | None = None,
) -> str:
    """Search for aerospace-mcp tools by name, description, or functionality.

    This tool enables dynamic tool discovery, allowing Claude to find relevant
    tools from the full aerospace tool registry without loading all definitions
    upfront. Returns tool references matching the search query.

    Args:
        query: Search query - regex pattern (for regex mode) or natural language (for text mode)
        search_type: Search mode - 'regex' for pattern matching, 'text' for natural language,
                     'auto' to detect based on query characteristics
        max_results: Maximum number of tools to return (default 5, max 10)
        category: Optional category filter (core, atmosphere, frames, aerodynamics,
                  propellers, rockets, orbits, optimization, agents, performance, gnc)

    Returns:
        JSON string with tool references matching the query, including both
        machine-readable ``tool_reference`` blocks and human-readable details.

    Raises:
        No exceptions are raised directly; errors are returned in JSON format.
    """
    # Clamp max_results to [1, 10] to prevent excessive output.
    max_results = min(max(1, max_results), 10)

    if category and category.lower() not in [c.lower() for c in CATEGORIES]:
        return json.dumps(
            {
                "error": f"Invalid category '{category}'. Valid categories: {', '.join(CATEGORIES)}",
                "tool_references": [],
            }
        )

    # Auto-detect search type by checking for regex metacharacters.
    # If the query contains characters like *, ?, [], etc., assume the user
    # intends a regex search; otherwise default to natural language text search.
    if search_type == "auto":
        regex_chars = r".*+?^${}[]|()\\"
        if any(c in query for c in regex_chars):
            search_type = "regex"
        else:
            search_type = "text"

    # Perform search
    regex_downgraded = False
    try:
        if search_type == "regex":
            regex_downgraded = not _is_safe_pattern(query)
            results = search_tools_regex(query, max_results, category)
        else:
            results = search_tools_text(query, max_results, category)
    except ValueError as e:
        return json.dumps(
            {
                "error": str(e),
                "tool_references": [],
            }
        )

    # Format response matching Anthropic's tool_reference pattern
    # The tool_reference blocks enable deferred tool loading when clients
    # configure aerospace-mcp with defer_loading: true
    tool_references = [
        {"type": "tool_reference", "tool_name": tool.name} for tool in results
    ]

    # Include metadata for human readability alongside the machine-readable references
    tool_details = [
        {
            "name": tool.name,
            "description": tool.description,
            "category": tool.category,
        }
        for tool in results
    ]

    response: dict[str, Any] = {
        "tool_references": tool_references,
        "tool_details": tool_details,
        "total_matches": len(results),
        "query": query,
        "search_type": search_type,
        "available_categories": CATEGORIES,
    }
    if regex_downgraded:
        # The pattern failed the ReDoS safety scan and was searched as
        # literal text instead.
        response["regex_downgraded"] = True

    return json.dumps(response, indent=2)


def list_tool_categories() -> str:
    """List all available tool categories with tool counts.

    Returns:
        JSON string with an array of categories (name and tool_count) and
        the total number of registered tools.
    """
    category_counts = {}
    for tool in TOOL_REGISTRY:
        category_counts[tool.category] = category_counts.get(tool.category, 0) + 1

    return json.dumps(
        {
            "categories": [
                {"name": cat, "tool_count": category_counts.get(cat, 0)}
                for cat in CATEGORIES
            ],
            "total_tools": len(TOOL_REGISTRY),
        },
        indent=2,
    )
