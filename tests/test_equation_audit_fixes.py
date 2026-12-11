"""Regression tests for the equation/solution audit of every tool.

Each test pins a defect that returned a wrong answer (or a mislabeled one)
without any warning, against an independent closed form or reference value.
The comments give the value the tool used to return.
"""

from __future__ import annotations

import json
import math

import pytest

G0 = 9.80665


def _json_tail(text: str) -> dict:
    """Parse the JSON object that ends a formatted tool response."""
    return json.loads(text[text.index("{") :])


# ---------------------------------------------------------------------------
# Rockets
# ---------------------------------------------------------------------------

ROCKET = {
    "length_m": 2.0,
    "diameter_m": 0.18,
    "dry_mass_kg": 15,
    "propellant_mass_kg": 60,
    "cd": 0.35,
}


def _trajectory(geometry: dict, options: dict | None = None) -> dict:
    from aerospace_mcp.tools.rockets import rocket_3dof_trajectory

    return _json_tail(rocket_3dof_trajectory(geometry, {}, options))


def test_thrust_curve_starting_at_zero_flies():
    """A motor curve ramping up from zero used to return an all-zero flight."""
    ramp = {**ROCKET, "thrust_curve": [[0, 0], [0.5, 3000], [6, 3000], [6.5, 0]]}
    step = {**ROCKET, "thrust_curve": [[0, 3000], [6, 3000], [6.5, 0]]}
    ramped, stepped = _trajectory(ramp), _trajectory(step)

    assert ramped["lifted_off"] and ramped["apogee_reached"]
    assert ramped["warnings"] == []
    # The ramp removes 750 of 18 750 N s; the apogee drops a little, not to 0.
    ratio = (
        ramped["performance"]["max_altitude_m"]
        / stepped["performance"]["max_altitude_m"]
    )
    assert 0.9 < ratio < 1.0
    assert ramped["performance"]["total_impulse_ns"] == pytest.approx(18000.0)
    # Finer steps agree (it used to be 0 m at every step size).
    fine = _trajectory(ramp, {"dt_s": 0.01})
    assert fine["performance"]["max_altitude_m"] == pytest.approx(
        ramped["performance"]["max_altitude_m"], rel=0.03
    )


def test_motor_below_weight_reports_no_liftoff():
    from aerospace_mcp.tools.rockets import rocket_3dof_trajectory

    weak = {**ROCKET, "thrust_curve": [[0, 100], [6, 100], [6.1, 0]]}
    text = rocket_3dof_trajectory(weak, {})
    out = _json_tail(text)
    assert out["lifted_off"] is False
    assert out["performance"]["max_altitude_m"] == 0.0
    assert "never left the pad" in text


def test_burnout_of_a_small_motor_is_the_end_of_thrust():
    """60 N for 2 s reported burnout at 12.1 s, after apogee (100 N threshold)."""
    small = {
        "length_m": 0.6,
        "diameter_m": 0.05,
        "dry_mass_kg": 0.4,
        "propellant_mass_kg": 0.1,
        "cd": 0.5,
        "thrust_curve": [[0, 60], [2, 60], [2.05, 0]],
    }
    perf = _trajectory(small)["performance"]
    assert perf["burnout_time_s"] == pytest.approx(2.1)
    assert perf["burnout_time_s"] < perf["apogee_time_s"]


def test_flight_cut_off_by_max_time_is_flagged():
    """A sounding rocket still climbing at 300 s reported 819 km as its apogee."""
    from aerospace_mcp.tools.rockets import rocket_3dof_trajectory

    propellant, thrust = 605.2, 28550.0
    burn = propellant * 300.0 * G0 / thrust
    sounding = {
        "length_m": 4.75,
        "diameter_m": 0.4746,
        "dry_mass_kg": 122.6,
        "propellant_mass_kg": propellant,
        "cd": 0.3,
        "thrust_curve": [[0, thrust], [burn, thrust], [burn + 0.1, 0]],
    }
    text = rocket_3dof_trajectory(sounding, {})
    cut = _json_tail(text)
    assert cut["apogee_reached"] is False
    assert "not the apogee" in text
    assert cut["performance"]["apogee_time_s"] == pytest.approx(300.0, abs=0.2)

    full = _trajectory(sounding, {"max_time_s": 3000})
    assert full["apogee_reached"] is True and full["warnings"] == []
    assert (
        full["performance"]["max_altitude_m"]
        > 1.2 * cut["performance"]["max_altitude_m"]
    )

    # The optimizer reports the real apogee, not the altitude at 300 s.
    from aerospace_mcp.tools.rockets import optimize_launch_angle

    best = json.loads(optimize_launch_angle(sounding, None, "altitude", (85.0, 90.0)))
    assert best["optimal_objective"] == pytest.approx(
        full["performance"]["max_altitude_m"], rel=1e-3
    )


def test_downrange_matches_the_no_drag_closed_form():
    """Range used to be a constant zero; check it against projectile motion.

    Without drag and with a burn shorter than the 5 s guided phase the
    flight is a constant-acceleration burn along the launch angle followed
    by a ballistic arc, both of which have closed forms.
    """
    from aerospace_mcp.integrations.rockets import RocketGeometry, simulate_rocket

    thrust, burn, mass = 2000.0, 2.0, 50.0
    angle = math.radians(60.0)
    # Negligible propellant keeps the mass constant.
    geometry = RocketGeometry(
        dry_mass_kg=mass,
        propellant_mass_kg=1e-9,
        diameter_m=0.1,
        length_m=1.0,
        cd=0.0,
        thrust_curve=[[0.0, thrust], [burn, thrust]],
    )
    _, flight = simulate_rocket(
        geometry,
        dt_s=0.001,
        max_time_s=120.0,
        launch_angle_deg=60.0,
        run_to_impact=True,
    )
    assert flight.landed()

    ax = thrust * math.cos(angle) / mass
    az = thrust * math.sin(angle) / mass - G0
    vx, vz = ax * burn, az * burn
    x0, z0 = 0.5 * ax * burn**2, 0.5 * az * burn**2
    coast = (vz + math.sqrt(vz**2 + 2 * G0 * z0)) / G0
    expected = x0 + vx * coast
    assert flight.downrange_m() == pytest.approx(expected, rel=2e-3)


def test_launch_angle_for_range_is_the_range_optimum():
    """'range' returned 89.97 deg (straight up) with objective 0."""
    from aerospace_mcp.integrations.rockets import RocketGeometry, simulate_rocket
    from aerospace_mcp.tools.rockets import optimize_launch_angle

    geometry = {**ROCKET, "thrust_curve": [[0, 3000], [6, 3000], [6.5, 0]]}
    out = json.loads(optimize_launch_angle(geometry, None, "range", (45.0, 90.0)))
    assert out["optimal_launch_angle_deg"] == pytest.approx(45.0, abs=0.1)

    def downrange(angle: float) -> float:
        _, flight = simulate_rocket(
            RocketGeometry(**geometry),
            max_time_s=3600.0,
            launch_angle_deg=angle,
            run_to_impact=True,
        )
        return flight.downrange_m()

    assert out["optimal_range_m"] == pytest.approx(downrange(45.033), rel=1e-3)
    assert all(downrange(a) < out["optimal_range_m"] for a in (50, 60, 75, 89))


def test_thrust_multipliers_are_relative_to_average_thrust():
    """Reported 2.03 for a segment whose thrust was 2.40 x the average."""
    from aerospace_mcp.tools.optimization import optimize_thrust_profile

    out = json.loads(optimize_thrust_profile(ROCKET, 6.0, 10800.0, n_segments=3))
    params = out["optimal_parameters"]
    average = 10800.0 / 6.0
    for i in range(3):
        assert params["thrust_curve"][2 * i][1] == pytest.approx(
            params[f"thrust_mult_seg_{i + 1}"] * average
        )


def test_sensitivity_of_an_unchanged_parameter_is_undefined():
    from aerospace_mcp.integrations.rockets import RocketGeometry
    from aerospace_mcp.integrations.trajopt import trajectory_sensitivity_analysis

    geometry = RocketGeometry(
        **{**ROCKET, "thrust_curve": [[0, 3000], [6, 3000], [6.5, 0]]}
    )
    result = trajectory_sensitivity_analysis(geometry, {"cd": [0.35, 0.385]})
    same, changed = result["parameter_sensitivities"]["cd"]
    assert same["sensitivity"] is None  # 0 / 0, used to be reported as 0
    assert changed["sensitivity"] < 0


# ---------------------------------------------------------------------------
# Orbits
# ---------------------------------------------------------------------------

MU_EARTH = 3.986004418e14


def _circular(a_m: float, inc: float = 0.0, nu: float = 0.0, raan: float = 0.0):
    return {
        "semi_major_axis_m": a_m,
        "eccentricity": 0.0,
        "inclination_deg": inc,
        "raan_deg": raan,
        "arg_periapsis_deg": 0.0,
        "true_anomaly_deg": nu,
        "epoch_utc": "2026-01-01T00:00:00Z",
    }


def _hohmann(r1: float, r2: float) -> tuple[float, float]:
    """Closed-form Hohmann total delta-V (m/s) and transfer time (s)."""
    a = (r1 + r2) / 2
    dv1 = math.sqrt(MU_EARTH * (2 / r1 - 1 / a)) - math.sqrt(MU_EARTH / r1)
    dv2 = math.sqrt(MU_EARTH / r2) - math.sqrt(MU_EARTH * (2 / r2 - 1 / a))
    return abs(dv1) + abs(dv2), math.pi * math.sqrt(a**3 / MU_EARTH)


def _rendezvous(chaser: dict, target: dict) -> dict:
    from aerospace_mcp.tools.orbits import orbital_rendezvous_planning

    return json.loads(orbital_rendezvous_planning(chaser, target))


def test_ground_track_longitude_is_geographic():
    """Longitude ignored sidereal time: 0 deg for every epoch.

    A satellite on the inertial x-axis is over longitude -GMST. GMST at
    0h UT on 2026-01-01 is 6h 42m 38.6s = 100.661 deg (Meeus, eq. 12.4).
    """
    from aerospace_mcp.tools.orbits import calculate_ground_track

    def first_longitude(epoch: str) -> float:
        out = json.loads(
            calculate_ground_track(_circular(6793e3) | {"epoch_utc": epoch}, 600, 60)
        )
        return out["ground_track"][0]["longitude_deg"]

    assert first_longitude("2026-01-01T00:00:00Z") == pytest.approx(-100.661, abs=2e-3)
    # Six hours later the Earth has turned a further 90.246 deg.
    assert first_longitude("2026-01-01T06:00:00Z") == pytest.approx(
        -100.661 - 90.2464 + 360.0, abs=2e-3
    )
    # Half a year later GMST at 0h has advanced by about 12 hours.
    assert first_longitude("2026-07-01T00:00:00Z") == pytest.approx(80.93, abs=0.05)


def test_rendezvous_delta_v_is_the_hohmann_value():
    """Any altitude change cost a fixed 50 m/s (LEO to GEO: 50 vs 3854)."""
    for r1, r2 in ((6778e3, 42164e3), (6778e3, 6780e3), (7200e3, 6900e3)):
        plan = _rendezvous(_circular(r1), _circular(r2))
        dv, transfer_time = _hohmann(r1, r2)
        assert plan["total_delta_v_ms"] == pytest.approx(dv, rel=1e-9)
        assert plan["transfer_time_s"] == pytest.approx(transfer_time, rel=1e-9)
        assert plan["time_to_rendezvous_s"] == pytest.approx(
            plan["phasing_time_s"] + transfer_time
        )
    leo_geo = _rendezvous(_circular(6778e3), _circular(42164e3))
    assert leo_geo["total_delta_v_ms"] == pytest.approx(3854.0, abs=0.5)


def test_rendezvous_phasing_depends_on_which_craft_leads():
    """A target 30 deg behind was planned like one 30 deg ahead (11x off).

    The wait ends when the target leads by pi - n_t * t_transfer; check the
    planned instant by flying both craft: after the wait and the transfer
    the chaser (half a revolution later) and the target are at the same
    angle.
    """
    r1, r2 = 6778e3, 6798e3
    n1, n2 = math.sqrt(MU_EARTH / r1**3), math.sqrt(MU_EARTH / r2**3)
    _, transfer_time = _hohmann(r1, r2)
    waits = {}
    for lead in (30.0, 330.0):
        plan = _rendezvous(_circular(r1), _circular(r2, nu=lead))
        assert plan["phase_angle_deg"] == pytest.approx(lead)
        wait = plan["phasing_time_s"]
        chaser_angle = n1 * wait + math.pi
        target_angle = math.radians(lead) + n2 * (wait + transfer_time)
        miss = math.remainder(target_angle - chaser_angle, 2 * math.pi)
        assert abs(miss) < 1e-9
        # It is the first opportunity: one synodic period earlier is in the past.
        assert 0 <= wait < 2 * math.pi / (n1 - n2)
        waits[lead] = wait
    assert waits[330.0] > 10 * waits[30.0]


def test_rendezvous_counts_the_plane_change():
    """A 3.4 deg inclination change at the same radius cost 0 m/s."""
    r = 6778e3
    plan = _rendezvous(_circular(r, inc=51.6), _circular(r, inc=55.0))
    expected = 2 * math.sqrt(MU_EARTH / r) * math.sin(math.radians(3.4) / 2)
    assert plan["plane_change_angle_deg"] == pytest.approx(3.4)
    assert plan["total_delta_v_ms"] == pytest.approx(expected, rel=1e-9)
    # A RAAN difference rotates the plane as well: at 90 deg inclination
    # the angle between the planes equals the RAAN difference.
    polar = _rendezvous(_circular(r, inc=90.0), _circular(r, inc=90.0, raan=10.0))
    assert polar["plane_change_angle_deg"] == pytest.approx(10.0)


def test_rendezvous_on_the_same_orbit_uses_a_phasing_orbit():
    """Same orbit, target 10 deg ahead: was 0 m/s with no way to catch up."""
    r = 7.0e6
    period = 2 * math.pi * math.sqrt(r**3 / MU_EARTH)
    plan = _rendezvous(_circular(r), _circular(r, nu=10.0))
    phasing_period = period * (1 - 10.0 / 360.0)
    a = (MU_EARTH * (phasing_period / (2 * math.pi)) ** 2) ** (1 / 3)
    burn = abs(math.sqrt(MU_EARTH * (2 / r - 1 / a)) - math.sqrt(MU_EARTH / r))
    assert plan["time_to_rendezvous_s"] == pytest.approx(phasing_period)
    assert plan["total_delta_v_ms"] == pytest.approx(2 * burn, rel=1e-9)
    assert plan["phasing_time_s"] is None  # nothing drifts on its own


def test_planet_positions_match_jpl_horizons_at_j2000():
    """Both planets used to start at longitude 0 at J2000.

    Reference: JPL Horizons heliocentric ecliptic J2000 positions at
    2000-01-01 12:00 TDB (AU).
    """
    from aerospace_mcp.integrations.orbits import AU_M, planet_heliocentric_state

    horizons = {
        "Earth": (-0.1771351, 0.9672417, -0.0000041),
        "Mars": (1.3907159, -0.0134163, -0.0344677),
    }
    for body, expected in horizons.items():
        position, velocity = planet_heliocentric_state(body, "2000-01-01T12:00:00")
        assert math.dist([x / AU_M for x in position], expected) < 2e-4
        # Moving counter-clockwise seen from the ecliptic north pole.
        assert position[0] * velocity[1] - position[1] * velocity[0] > 0


def test_porkchop_finds_the_2026_mars_launch_window():
    """The 2026 window scored C3 = 279 km^2/s^2 ("infeasible").

    Earth-Mars windows open every ~26 months; the late-2026 one has a
    minimum C3 of about 9 km^2/s^2 for arrival in August/September 2027.
    """
    from aerospace_mcp.tools.optimization import porkchop_plot_analysis

    out = json.loads(
        porkchop_plot_analysis(
            "Earth", "Mars", ["2026-11-01T00:00:00"], ["2027-09-01T00:00:00Z"]
        )
    )
    cell = out["transfer_grid"][0]
    assert cell["transfer_feasible"] is True
    assert cell["c3_km2_s2"] == pytest.approx(9.2, abs=0.5)
    # C3 is the square of the hyperbolic excess speed ...
    assert cell["c3_km2_s2"] == pytest.approx(
        (cell["departure_v_infinity_ms"] / 1000) ** 2
    )
    # ... and delta_v_ms is the injection burn from a 200 km parking orbit,
    # not the excess speed it used to duplicate.
    r_park = 6378137.0 + 200e3
    injection = math.sqrt(
        cell["departure_v_infinity_ms"] ** 2 + 2 * MU_EARTH / r_park
    ) - math.sqrt(MU_EARTH / r_park)
    assert cell["delta_v_ms"] == pytest.approx(injection)
    assert 3500 < cell["delta_v_ms"] < 3800

    # Half a synodic period away from a window the transfer is expensive.
    off = json.loads(
        porkchop_plot_analysis(
            "Earth", "Mars", ["2025-11-01T00:00:00"], ["2026-09-01T00:00:00"]
        )
    )
    assert off["transfer_grid"][0]["c3_km2_s2"] > 5 * cell["c3_km2_s2"]


def test_lambert_rejects_an_unknown_central_body():
    """'saturn' returned the Earth solution labelled Saturn."""
    from aerospace_mcp.tools.orbits import lambert_problem_solver

    args = ([7.0e6, 0, 0], [0, 7.0e6, 0], 3600)
    out = lambert_problem_solver(*args, central_body="saturn")
    assert '"success": false' in out and "saturn" in out
    assert "Saturn (" not in out
    assert '"success": true' in lambert_problem_solver(*args, central_body="Earth")


def test_lambert_altitudes_use_the_central_body_radius():
    """Altitudes always subtracted the Earth's radius."""
    from aerospace_mcp.tools.orbits import lambert_problem_solver

    out = lambert_problem_solver(
        [2.0e6, 0, 0], [0, 2.5e6, 0], 3000, central_body="moon"
    )
    data = _json_tail(out)
    assert data["positions"]["r1_altitude_km"] == pytest.approx(
        (2.0e6 - 1.7374e6) / 1000, abs=0.1
    )
    assert data["positions"]["r2_altitude_km"] == pytest.approx(
        (2.5e6 - 1.7374e6) / 1000, abs=0.1
    )


# ---------------------------------------------------------------------------
# GA / PSO trajectory cost
# ---------------------------------------------------------------------------


def _waypoints(thrusts, masses=None, times=None):
    from aerospace_mcp.integrations.gnc import TrajectoryWaypoint

    n = len(thrusts)
    masses = masses or [1000.0] * n
    times = times or [100.0 * i for i in range(n)]
    return [
        TrajectoryWaypoint(
            time_s=times[i],
            position_m=[7.0e6, 0.0, 0.0],
            velocity_ms=[0.0, 7500.0, 0.0],
            thrust_n=list(thrusts[i]),
            mass_kg=masses[i],
        )
        for i in range(n)
    ]


def test_first_waypoint_thrust_is_costed():
    """Thrust at waypoint 0 had no delta-V, fuel or limit penalty.

    Trapezoid rule by hand: 500 N at t=0 falling to 0 at t=100 s on 1000 kg
    is 25 m/s; the same burn at the last waypoint costs the same.
    """
    from aerospace_mcp.integrations.gnc import (
        OptimizationConstraints,
        OptimizationObjective,
        evaluate_trajectory_cost,
        trajectory_delta_v_and_fuel,
    )

    first = _waypoints([(500, 0, 0), (0, 0, 0), (0, 0, 0)])
    last = _waypoints([(0, 0, 0), (0, 0, 0), (500, 0, 0)])
    for trajectory in (first, last):
        delta_v, fuel = trajectory_delta_v_and_fuel(trajectory)
        assert delta_v == pytest.approx(25.0)
        assert fuel == pytest.approx(0.5 * 500 * 100 / (300.0 * G0))

    # A thrust over the limit is penalised wherever it is (1e-3 per N^2).
    objective = OptimizationObjective(type="minimize_delta_v")
    limit = OptimizationConstraints(max_thrust_n=400.0)
    assert evaluate_trajectory_cost(first, objective, limit) == pytest.approx(
        25.0 + 1e-3 * 100.0**2
    )


def test_acceleration_and_time_constraints_are_enforced():
    """max_acceleration_ms2 and time_bounds_s were accepted but ignored."""
    from aerospace_mcp.integrations.gnc import (
        OptimizationConstraints,
        OptimizationObjective,
        evaluate_trajectory_cost,
    )

    trajectory = _waypoints([(0, 0, 0), (300, 400, 0), (0, 0, 0)])  # 0.5 m/s^2
    objective = OptimizationObjective(type="minimize_delta_v")
    free = evaluate_trajectory_cost(trajectory, objective, OptimizationConstraints())

    tight = OptimizationConstraints(max_acceleration_ms2=0.3)
    assert evaluate_trajectory_cost(trajectory, objective, tight) == pytest.approx(
        free + 10.0 * (0.5 - 0.3) ** 2
    )
    short = OptimizationConstraints(time_bounds_s=(0.0, 150.0))
    assert evaluate_trajectory_cost(trajectory, objective, short) == pytest.approx(
        free + 1e-3 * 50.0**2
    )


def test_ga_thrust_never_exceeds_its_magnitude():
    """Random and mutated thrust vectors were up to 12% above the limit."""
    import random

    from aerospace_mcp.integrations.gnc import (
        GeneticAlgorithm,
        GeneticAlgorithmParams,
        OptimizationConstraints,
    )

    ga = GeneticAlgorithm(GeneticAlgorithmParams(mutation_rate=1.0), random.Random(3))
    draws = [math.hypot(*ga._random_thrust(1000.0)) for _ in range(2000)]
    assert max(draws) <= 1000.0 * (1 + 1e-12)

    limit = OptimizationConstraints(max_thrust_n=1000.0)
    trajectory = _waypoints([(1000.0, 0, 0)] * 50)
    for _ in range(40):
        trajectory = ga.mutate(trajectory, limit)
        assert all(
            math.hypot(*wp.thrust_n) <= 1000.0 * (1 + 1e-12) for wp in trajectory
        )


# ---------------------------------------------------------------------------
# Flight planning and aircraft performance
# ---------------------------------------------------------------------------


def test_low_cruise_altitude_uses_a_short_climb_and_cas_limited_cruise():
    """A320 at 10,000 ft cruised at 498 KTAS (437 KCAS; VMO is 350).

    Every cruise altitude below the CAS/Mach crossover also reported the
    same 18.8 min / 207 km climb to the crossover altitude.
    """
    from aerospace_mcp.core import OPENAP_AVAILABLE

    if not OPENAP_AVAILABLE:
        pytest.skip("OpenAP not installed")
    from aerospace_mcp.tools.core import get_aircraft_performance

    def perf(alt_ft: int) -> dict:
        return json.loads(get_aircraft_performance("A320", 1500, alt_ft))["performance"]

    low, mid, high = perf(10000), perf(20000), perf(35000)
    # 151 m/s (293.5 kt) CAS at 10,000 ft ISA is 338 KTAS.
    assert low["cruise"]["avg_gs_kts"] == pytest.approx(338.0, abs=3.0)
    assert low["assumptions"]["top_of_climb_ft"] == 10000
    assert (
        low["climb"]["time_min"] < mid["climb"]["time_min"] < high["climb"]["time_min"]
    )
    assert low["climb"]["distance_km"] < 0.3 * high["climb"]["distance_km"]
    # Lower and slower: the block time is longer, not 13% shorter.
    assert low["block"]["time_min"] > high["block"]["time_min"]
    segments = sum(low[k]["distance_km"] for k in ("climb", "cruise", "descent"))
    assert segments == pytest.approx(1500.0)


def test_aircraft_performance_rejects_impossible_inputs():
    """A negative distance returned negative time and fuel."""
    from aerospace_mcp.core import OPENAP_AVAILABLE

    if not OPENAP_AVAILABLE:
        pytest.skip("OpenAP not installed")
    from aerospace_mcp.tools.core import get_aircraft_performance

    assert "distance_km must be >= 0" in get_aircraft_performance("A320", -100)
    for altitude in (500, 60000):
        assert "between 8000 and 45000" in get_aircraft_performance(
            "A320", 1500, altitude
        )


def test_bearings_are_compass_bearings():
    """SJC to NRT returned -56.6 and -125.2 degrees."""
    from aerospace_mcp.tools.core import calculate_distance

    out = json.loads(calculate_distance(37.36, -121.93, 35.76, 140.39))
    assert out["initial_bearing_deg"] == pytest.approx(303.43, abs=0.01)
    assert out["final_bearing_deg"] == pytest.approx(234.84, abs=0.01)
    east = json.loads(calculate_distance(0.0, 0.0, 0.0, 10.0))
    assert east["initial_bearing_deg"] == pytest.approx(90.0)


def test_negative_pressure_altitude_is_not_clamped_to_sea_level():
    """Four tools treated PA = -1000 ft as sea level.

    ISA at -1000 ft: p = 101325 (1 + 0.0065 * 304.8 / 288.15)^5.2559
    = 105,041 Pa, so 250 KCAS is 246.5 KTAS there, not 250.0.
    """
    from aerospace_mcp.tools.performance import (
        takeoff_performance,
        true_airspeed_converter,
    )

    out = _json_tail(true_airspeed_converter(250, "CAS", -1000))
    assert out["atmospheric_conditions"]["pressure_pa"] == pytest.approx(105041, abs=5)
    assert out["TAS_kts"] == pytest.approx(246.5, abs=0.1)

    below = _json_tail(takeoff_performance(70000, -1000, 15))
    sea_level = _json_tail(takeoff_performance(70000, 0, 15))
    assert below["distances_m"]["ground_roll"] < sea_level["distances_m"]["ground_roll"]
    # Denser than sea-level ISA, as density_altitude_calculator reports.
    assert below["performance"]["density_altitude_ft"] == pytest.approx(-1236, abs=5)


def test_isa_above_the_isothermal_layer():
    """The model stayed isothermal above 20 km (-56.5 C at 80,000 ft).

    US Standard Atmosphere 1976 at 30 km geopotential: 226.65 K, 1171.9 Pa.
    """
    from aerospace_mcp.tools.performance import _get_isa_conditions

    isa = _get_isa_conditions(30000.0)
    assert isa["temperature_k"] == pytest.approx(226.65)
    assert isa["pressure_pa"] == pytest.approx(1171.9, rel=1e-3)
    # Unchanged below 20 km.
    assert _get_isa_conditions(11000.0)["pressure_pa"] == pytest.approx(22632, rel=1e-3)


def test_stall_v_speeds_are_calibrated_airspeed():
    """At FL350 'VS1' was 252 kt: a true airspeed under a V-speed label.

    The stall equivalent airspeed does not depend on altitude; calibrated
    airspeed differs from it only by the small compressibility correction.
    """
    from aerospace_mcp.tools.performance import stall_speed_calculator

    sea_level = _json_tail(stall_speed_calculator(60000, 122.6, 1.5))
    cruise = _json_tail(stall_speed_calculator(60000, 122.6, 1.5, altitude_ft=35000))

    eas_kts = math.sqrt(2 * 60000 * G0 / (1.225 * 122.6 * 1.5)) * 3600 / 1852
    assert sea_level["stall_speeds"]["VS1_clean_kts"] == pytest.approx(eas_kts, abs=0.1)
    assert cruise["stall_speeds"]["VS1_clean_kts"] == pytest.approx(143.0, abs=0.3)
    assert cruise["stall_speeds"]["VS1_clean_kts"] < 1.03 * eas_kts
    # The true airspeed is what grows with altitude: sqrt(rho0 / rho).
    assert cruise["true_airspeeds"]["VS1_clean_ktas"] == pytest.approx(
        eas_kts / math.sqrt(cruise["atmospheric"]["density_ratio"]), rel=1e-3
    )
    assert cruise["reference_speeds"]["VREF_kts"] == pytest.approx(
        1.3 * cruise["stall_speeds"]["VS0_landing_kts"], abs=0.2
    )


# ---------------------------------------------------------------------------
# GNC: Kalman filter and LQR
# ---------------------------------------------------------------------------


def _lqr(A, B, Q, R) -> dict:
    from aerospace_mcp.tools.gnc import lqr_controller_design

    out = lqr_controller_design(A, B, Q, R)
    return json.loads(out) if out.lstrip().startswith("{") else _json_tail(out)


DOUBLE_INTEGRATOR = ([[0, 1], [0, 0]], [[0], [1]])


def test_lqr_reports_small_gains():
    """K = [1e-7, 4.47e-4] was reported as [0.0, 0.000447].

    For the double integrator with Q = diag(q, 0), R = r the optimal gain
    is K = [sqrt(q/r), sqrt(2 sqrt(q/r))]. The rounded matrix dropped the
    position gain, leaving a closed loop with a pole at the origin while
    the tool reported it stable.
    """
    import numpy as np

    A, B = DOUBLE_INTEGRATOR
    data = _lqr(A, B, [[1e-14, 0], [0, 0]], [[1]])
    gain = np.array(data["lqr_solution"]["gain_matrix_K"])
    assert gain[0] == pytest.approx([1e-7, math.sqrt(2e-7)], rel=1e-8)
    # The reported gain itself stabilizes the plant.
    assert np.all(np.linalg.eigvals(np.array(A) - np.array(B) @ gain).real < 0)
    pole = data["stability_analysis"]["poles_info"][0]
    assert pole["natural_freq_rad_s"] == pytest.approx(math.sqrt(1e-7), rel=1e-8)
    assert pole["damping_ratio"] == pytest.approx(math.sqrt(0.5), rel=1e-8)


def test_lqr_gain_depends_only_on_the_ratio_of_q_to_r():
    """Q = 0.01, R = 1e12 failed with 'no stabilizing solution'.

    Scaling Q and R together must not change K (it scales S), so this is
    the same design as Q = 1e-14, R = 1.
    """
    A, B = DOUBLE_INTEGRATOR
    small = _lqr(A, B, [[1e-14, 0], [0, 0]], [[1]])
    large = _lqr(A, B, [[0.01, 0], [0, 0]], [[1e12]])
    assert "error" not in large
    assert large["lqr_solution"]["gain_matrix_K"][0] == pytest.approx(
        small["lqr_solution"]["gain_matrix_K"][0], rel=1e-8
    )
    assert large["lqr_solution"]["cost_matrix_S_diagonal"] == pytest.approx(
        [1e12 * s for s in small["lqr_solution"]["cost_matrix_S_diagonal"]], rel=1e-8
    )


def test_lqr_controllability_does_not_depend_on_state_units():
    """Badly scaled but controllable systems were called uncontrollable."""
    # Clohessy-Wiltshire in-plane motion with tangential thrust at a
    # heliocentric mean motion: controllable, whatever the time scale.
    n = 2e-7
    A = [[0, 0, 1, 0], [0, 0, 0, 1], [3 * n * n, 0, 0, 2 * n], [0, 0, -2 * n, 0]]
    eye = [[float(i == j) for j in range(4)] for i in range(4)]
    slow = _lqr(A, [[0], [0], [0], [1]], eye, [[1e6]])
    assert slow["controllability"]["is_controllable"] is True
    assert slow["stability_analysis"]["closed_loop_stable"] is True
    assert slow["warnings"] == []

    # States nine decades apart.
    scaled = _lqr([[1, 1e9], [0, 2]], [[0], [1e-8]], [[1, 0], [0, 1]], [[1]])
    assert "error" not in scaled
    assert scaled["controllability"]["is_controllable"] is True

    # Genuinely unstabilizable systems are still rejected: radial thrust
    # alone cannot control the along-track drift mode.
    n = 1.13e-3
    A = [[0, 0, 1, 0], [0, 0, 0, 1], [3 * n * n, 0, 0, 2 * n], [0, 0, -2 * n, 0]]
    radial = _lqr(A, [[0], [0], [1], [0]], eye, [[1]])
    assert "not stabilizable" in radial["error"]


def test_kalman_reports_small_states():
    """A 2.3e-6 state was reported as 2e-06 with sigma 0.0."""
    from aerospace_mcp.tools.gnc import kalman_filter_state_estimation

    out = _json_tail(
        kalman_filter_state_estimation(
            initial_state=[0.0],
            initial_covariance=[[1e-10]],
            process_noise=[[1e-16]],
            measurement_noise=[[1e-12]],
            measurements=[{"z": [2.3456e-6]}] * 50,
            dynamics_model="static",
        )
    )["output"]
    assert out["final_state"][0] == pytest.approx(2.3456e-6, rel=1e-3)
    assert 1e-8 < out["final_state_std"][0] < 1e-6


def test_kalman_orbital_model_survives_long_measurement_gaps():
    """A one-week gap put a 6778 km circular orbit at 5574 km radius.

    With an uninformative measurement the estimate is the propagated
    state, which for a circular two-body orbit is known in closed form.
    """
    from aerospace_mcp.tools.gnc import kalman_filter_state_estimation

    radius = 6778e3
    speed = math.sqrt(MU_EARTH / radius)
    rate = speed / radius
    identity6 = [[float(i == j) for j in range(6)] for i in range(6)]
    identity3 = [[float(i == j) for j in range(3)] for i in range(3)]
    observe_position = [row[:] for row in identity6[:3]]
    for gap in (86400.0, 7 * 86400.0):
        out = _json_tail(
            kalman_filter_state_estimation(
                initial_state=[radius, 0, 0, 0, speed, 0],
                initial_covariance=[[1e-6 * v for v in row] for row in identity6],
                process_noise=[[0.0] * 6 for _ in range(6)],
                measurement_noise=[[1e30 * v for v in row] for row in identity3],
                measurements=[{"z": [0, 0, 0], "H": observe_position, "time": gap}],
                dynamics_model="orbital",
                initial_time=0.0,
            )
        )["output"]
        x, y, z = out["final_state"][:3]
        assert math.hypot(x, y, z) == pytest.approx(radius, abs=1.0)
        expected = (radius * math.cos(rate * gap), radius * math.sin(rate * gap), 0.0)
        assert math.dist((x, y, z), expected) < 5.0

    # Gaps beyond the supported span are refused instead of extrapolated.
    refused = kalman_filter_state_estimation(
        initial_state=[radius, 0, 0, 0, speed, 0],
        initial_covariance=identity6,
        process_noise=identity6,
        measurement_noise=identity3,
        measurements=[
            {"z": [radius, 0, 0], "H": observe_position, "time": 40 * 86400.0}
        ],
        dynamics_model="orbital",
        initial_time=0.0,
    )
    assert "30 day" in refused


# ---------------------------------------------------------------------------
# Aerodynamics and propellers
# ---------------------------------------------------------------------------


def _thin_airfoil_naca4(camber: float, position: float) -> tuple[float, float]:
    """(cl at zero alpha, cm about c/4) of a NACA 4-digit mean line.

    Thin-airfoil theory (Anderson, Fundamentals of Aerodynamics, Sec. 4.8),
    integrated independently of the package with scipy.
    """
    from scipy.integrate import quad

    def slope(theta: float) -> float:
        x = 0.5 * (1.0 - math.cos(theta))
        if x < position:
            return 2 * camber / position**2 * (position - x)
        return 2 * camber / (1 - position) ** 2 * (position - x)

    kink = math.acos(1 - 2 * position)

    def integral(f) -> float:
        return quad(f, 0, kink)[0] + quad(f, kink, math.pi)[0]

    alpha_l0 = -integral(lambda t: slope(t) * (math.cos(t) - 1)) / math.pi
    a1 = 2 / math.pi * integral(lambda t: slope(t) * math.cos(t))
    a2 = 2 / math.pi * integral(lambda t: slope(t) * math.cos(2 * t))
    return -6.28 * alpha_l0, math.pi / 4 * (a2 - a1)


@pytest.mark.parametrize(
    ("name", "camber"), [("NACA2412", 0.02), ("NACA4412", 0.04), ("NACA6412", 0.06)]
)
def test_naca_database_entries_match_thin_airfoil_theory(name, camber):
    """NACA4412 / NACA6412 cl0 and cm0 were 12-28% low (0.40 / -0.08, 0.55 / -0.12)."""
    from aerospace_mcp.integrations.aero import AIRFOIL_DATABASE

    cl0, cm0 = _thin_airfoil_naca4(camber, 0.4)
    assert AIRFOIL_DATABASE[name]["cl0"] == pytest.approx(cl0, abs=2e-3)
    assert AIRFOIL_DATABASE[name]["cm0"] == pytest.approx(cm0, abs=2e-3)


def test_neighbouring_naca_airfoils_are_consistent():
    """NACA6412 (database) and NACA6413 (formula) differed by 24% in lift."""
    from aerospace_mcp.integrations.aero import airfoil_polar_analysis

    for family in ("44", "64"):
        database = airfoil_polar_analysis(f"NACA{family}12", [0.0], 1e6, 0.0)[0]
        formula = airfoil_polar_analysis(f"NACA{family}13", [0.0], 1e6, 0.0)[0]
        assert database.cl == pytest.approx(formula.cl, rel=0.01)
        assert database.cm == pytest.approx(formula.cm, rel=0.01)


def test_half_chord_sweep_conversion_uses_tangents():
    """The 'MAC sweep' subtracted angles: 26.15 deg instead of 27.03."""
    from aerospace_mcp.integrations.aero import WingGeometry, estimate_wing_area

    wing = WingGeometry(
        span_m=8.0, chord_root_m=1.538, chord_tip_m=0.462, sweep_deg=30.0
    )
    props = estimate_wing_area(wing)
    # Geometry by hand: quarter-chord line swept 30 deg, half-chord points
    # a further quarter chord aft at the root and at the tip.
    x_root, x_tip = 0.25 * 1.538, 4.0 * math.tan(math.radians(30.0)) + 0.25 * 0.462
    expected = math.degrees(math.atan((x_tip - x_root) / 4.0))
    assert props["sweep_half_chord_deg"] == pytest.approx(expected, abs=1e-9)
    assert props["sweep_half_chord_deg"] == pytest.approx(27.03, abs=0.01)


def test_propeller_database_efficiency_matches_the_bemt_model():
    """efficiency_max was 6-10 points above what the tool's BEMT gives."""
    from aerospace_mcp.integrations.propellers import (
        PROPELLER_DATABASE,
        PropellerGeometry,
        propeller_bemt_analysis,
    )

    for name, entry in PROPELLER_DATABASE.items():
        geometry = PropellerGeometry(
            **{k: v for k, v in entry.items() if k in PropellerGeometry.model_fields}
        )
        revs_per_s = 6000 / 60
        peak = max(
            propeller_bemt_analysis(
                geometry, [6000], 0.02 * j * revs_per_s * geometry.diameter_m
            )[0].efficiency
            for j in range(10, 55)
        )
        assert entry["efficiency_max"] == pytest.approx(peak, abs=0.01), name


def test_aerodynamics_tools_reject_unknown_config_keys():
    """Misspelt keys silently fell back to defaults.

    The skill's own stability example passed ``alpha_deg_list`` to a tool
    that reads ``alpha_deg``, so it evaluated at the default 2 degrees
    instead of the 5 it asked for.
    """
    from aerospace_mcp.tools.aerodynamics import (
        calculate_stability_derivatives,
        wing_vlm_analysis,
    )

    wing = {"span_m": 10, "chord_root_m": 2, "chord_tip_m": 1}
    wrong = calculate_stability_derivatives(wing, {"alpha_deg_list": [5], "mach": 0.2})
    assert "alpha_deg_list" in wrong and "Unknown flight_conditions" in wrong

    right = json.loads(calculate_stability_derivatives(wing, {"alpha_deg": 5}))
    assert right["alpha_deg"] == 5.0

    misspelt = wing_vlm_analysis({"span": 10}, {"alpha_deg_list": [3]})
    assert "Unknown wing_config" in misspelt and "'span'" in misspelt


def test_airfoil_alpha_list_is_a_list_of_angles():
    """Documented as [start, end, step]; it is the list of angles itself."""
    from aerospace_mcp.tools.aerodynamics import airfoil_polar_analysis

    out = airfoil_polar_analysis("NACA0012", alpha_range_deg=[-5, 15, 1])
    angles = [point["alpha_deg"] for point in json.loads(out[out.index("[") :])]
    assert angles == [-5.0, 15.0, 1.0]
    assert (
        "not a\n            [start, end, step] triple" in airfoil_polar_analysis.__doc__
    )
