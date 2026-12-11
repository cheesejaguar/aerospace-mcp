"""Orbital mechanics and spacecraft trajectory analysis tools for aerospace MCP.

Provides orbital mechanics calculations including:
    - Classical orbital element conversions (Keplerian elements <-> state vectors)
    - Kepler equation solver (Newton-Raphson iteration for eccentric anomaly)
    - Orbit propagation with J2 secular perturbations (RAAN and argument of
      periapsis drift rates)
    - Hohmann transfer orbit delta-V computation (vis-viva equation)
    - Lambert problem solver (Izzo, 2015) for two-body trajectory design
    - Ground track calculation with Earth rotation correction
    - Orbital rendezvous planning (phasing orbits, circularization)
    - Porkchop plot analysis for interplanetary transfer windows
    - Ephemeris position lookup (simplified circular orbits or SPICE kernels)

The numerical kernels (Kepler's equation, element/state conversions, J2
propagation, ground tracks, Hohmann and Lambert) run in the native Rust core
(``aerospace_mcp._native``, sources in ``rust/src/orbit.rs`` and
``rust/src/lambert.rs``); this module keeps the Python data model, epoch
handling, and the higher-level planning functions. SPICE ephemerides are used
when ``spiceypy`` is installed.

References:
    - Bate, Mueller, White, "Fundamentals of Astrodynamics" (1971)
    - Vallado, "Fundamentals of Astrodynamics and Applications" (4th ed., 2013)
    - Curtis, "Orbital Mechanics for Engineering Students" (4th ed., 2020)

WARNING: This module is for educational and research purposes only.
Do NOT use for real flight planning, navigation, or spacecraft operations.
"""

import math
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from .. import _native

# ===========================================================================
# Physical Constants
# ===========================================================================

# Earth's standard gravitational parameter (mu = G * M_Earth).
# Source: IERS Conventions (2010), Table 1.1.
# Units: m^3 / s^2
MU_EARTH = 3.986004418e14

# Earth's equatorial radius per WGS-84 ellipsoid.
# Source: NIMA Technical Report TR8350.2, "Department of Defense World
# Geodetic System 1984" (3rd ed., 2000).
# Units: meters
R_EARTH = 6378137.0

# Earth's second zonal harmonic (oblateness) coefficient.
# Captures the dominant gravitational perturbation due to the equatorial
# bulge.  Causes secular drift in RAAN and argument of periapsis.
# Source: EGM-96 / JGM-3 gravity model.
# Dimensionless.
J2_EARTH = 1.08262668e-3

# Earth's mean sidereal rotation rate.
# Source: IERS Conventions.
# Units: rad / s
OMEGA_EARTH = 7.2921159e-5


# ===========================================================================
# Data Classes -- Orbital State Representations
# ===========================================================================


@dataclass
class OrbitElements:
    """Classical (Keplerian) orbital elements.

    The six classical orbital elements uniquely define a two-body conic
    orbit and the position of a body along that orbit at a given epoch.

    Attributes:
        semi_major_axis_m: Semi-major axis *a* (m). Defines orbit size.
        eccentricity: Eccentricity *e* (dimensionless, 0 = circle, <1 = ellipse).
        inclination_deg: Inclination *i* (degrees). Angle between the
            orbital plane and the equatorial plane.
        raan_deg: Right ascension of ascending node *Omega* (degrees).
            Angle in the equatorial plane from the vernal equinox to the
            ascending node.
        arg_periapsis_deg: Argument of periapsis *omega* (degrees). Angle
            in the orbital plane from the ascending node to periapsis.
        true_anomaly_deg: True anomaly *nu* (degrees). Angle in the
            orbital plane from periapsis to the current position.
        epoch_utc: Reference epoch in ISO-8601 UTC format.
    """

    semi_major_axis_m: float  # Semi-major axis (m)
    eccentricity: float  # Eccentricity (dimensionless)
    inclination_deg: float  # Inclination (degrees)
    raan_deg: float  # Right ascension of ascending node (degrees)
    arg_periapsis_deg: float  # Argument of periapsis (degrees)
    true_anomaly_deg: float  # True anomaly (degrees)
    epoch_utc: str  # Epoch in UTC ISO format


@dataclass
class StateVector:
    """Cartesian position and velocity state vector in an inertial frame.

    Attributes:
        position_m: Position vector [x, y, z] in meters.
        velocity_ms: Velocity vector [vx, vy, vz] in m/s.
        epoch_utc: Reference epoch in ISO-8601 UTC format.
        frame: Reference frame identifier (default ``"J2000"``).
    """

    position_m: list[float]  # Position vector [x, y, z] in meters
    velocity_ms: list[float]  # Velocity vector [vx, vy, vz] in m/s
    epoch_utc: str  # Epoch in UTC ISO format
    frame: str = "J2000"  # Reference frame


@dataclass
class OrbitProperties:
    """Derived physical properties of a two-body orbit.

    Attributes:
        period_s: Orbital period T = 2*pi*sqrt(a^3/mu) in seconds.
        apoapsis_m: Apoapsis altitude above Earth surface (m).
        periapsis_m: Periapsis altitude above Earth surface (m).
        energy_j_kg: Specific orbital energy epsilon = -mu/(2a) in J/kg.
        angular_momentum_m2s: Specific angular momentum magnitude
            h = sqrt(mu*a*(1-e^2)) in m^2/s.
    """

    period_s: float  # Orbital period (seconds)
    apoapsis_m: float  # Apoapsis altitude above Earth surface (m)
    periapsis_m: float  # Periapsis altitude above Earth surface (m)
    energy_j_kg: float  # Specific orbital energy (J/kg)
    angular_momentum_m2s: float  # Specific angular momentum magnitude (m²/s)


@dataclass
class GroundTrack:
    """Sub-satellite ground track point (latitude, longitude, altitude).

    Attributes:
        latitude_deg: Geocentric latitude in degrees (-90 to +90).
        longitude_deg: Geographic longitude east of Greenwich in degrees
            (-180 to +180).
        altitude_m: Height above the equatorial radius in meters
            (spherical Earth).
        time_utc: UTC timestamp in ISO-8601 format.
    """

    latitude_deg: float
    longitude_deg: float
    altitude_m: float
    time_utc: str


@dataclass
class Maneuver:
    """Impulsive orbital maneuver definition.

    Attributes:
        delta_v_ms: Impulsive delta-V vector [dvx, dvy, dvz] in m/s.
        time_utc: Maneuver execution epoch in ISO-8601 UTC.
        description: Human-readable description of the maneuver.
    """

    delta_v_ms: list[float]  # Delta-V vector [x, y, z] in m/s
    time_utc: str  # Maneuver execution time
    description: str = ""  # Optional description


# ===========================================================================
# Vector Utility Functions
# ===========================================================================


def deg_to_rad(deg: float) -> float:
    """Convert degrees to radians.

    Args:
        deg: Angle in degrees.

    Returns:
        Angle in radians.
    """
    return deg * math.pi / 180.0


def rad_to_deg(rad: float) -> float:
    """Convert radians to degrees.

    Args:
        rad: Angle in radians.

    Returns:
        Angle in degrees.
    """
    return rad * 180.0 / math.pi


def vector_magnitude(vec: list[float]) -> float:
    """Calculate the Euclidean (L2) norm of a vector.

    Args:
        vec: Input vector of arbitrary dimension.

    Returns:
        Scalar magnitude ||vec||.
    """
    return math.sqrt(sum(x**2 for x in vec))


def vector_dot(a: list[float], b: list[float]) -> float:
    """Calculate the dot (inner) product of two vectors.

    Args:
        a: First vector.
        b: Second vector (same length as *a*).

    Returns:
        Scalar dot product a . b.
    """
    return sum(a[i] * b[i] for i in range(len(a)))


def vector_cross(a: list[float], b: list[float]) -> list[float]:
    """Calculate the cross product of two 3-D vectors.

    Args:
        a: First 3-D vector.
        b: Second 3-D vector.

    Returns:
        Cross product vector a x b.
    """
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def vector_normalize(vec: list[float]) -> list[float]:
    """Return the unit vector in the direction of *vec*.

    Args:
        vec: Input 3-D vector.

    Returns:
        Unit vector (or zero vector if magnitude is zero).
    """
    mag = vector_magnitude(vec)
    if mag == 0:
        return [0.0, 0.0, 0.0]
    return [x / mag for x in vec]


# ===========================================================================
# Kepler Equation Solver
# ===========================================================================


def kepler_equation_solver(
    mean_anomaly_rad: float,
    eccentricity: float,
    tolerance: float = 1e-8,
    max_iterations: int = 50,
) -> float:
    """Solve Kepler's equation for eccentric anomaly via Newton-Raphson.

    Kepler's equation relates mean anomaly *M* and eccentric anomaly *E*
    for an elliptical orbit::

        M = E - e * sin(E)

    This transcendental equation has no closed-form solution and must be
    solved iteratively.  The Newton-Raphson update is::

        E_{n+1} = E_n - f(E_n) / f'(E_n)

    where:
        f(E)  = E - e*sin(E) - M
        f'(E) = 1 - e*cos(E)

    Convergence is typically achieved in 3-6 iterations for e < 0.9.

    Args:
        mean_anomaly_rad: Mean anomaly *M* in radians.
        eccentricity: Orbital eccentricity *e* (0 <= e < 1 for ellipses).
        tolerance: Convergence tolerance on |E_{n+1} - E_n|.
        max_iterations: Maximum number of Newton-Raphson iterations.

    Returns:
        Eccentric anomaly *E* in radians.
    """
    return _native.kepler_solve(
        mean_anomaly_rad, eccentricity, tolerance, max_iterations
    )


# ===========================================================================
# Orbital Element <-> State Vector Conversions
# ===========================================================================


def elements_to_state_vector(
    elements: OrbitElements, mu: float = MU_EARTH
) -> StateVector:
    """Convert classical orbital elements to a Cartesian state vector.

    Algorithm (Vallado, 4th ed., Algorithm 10):
        1. Compute the orbital radius from the conic equation.
        2. Express position and velocity in the perifocal (PQW) frame.
        3. Rotate from PQW to the J2000 inertial frame using the
           3-1-3 Euler angle rotation sequence (RAAN, inclination,
           argument of periapsis).

    Args:
        elements: Classical (Keplerian) orbital elements.
        mu: Gravitational parameter of the central body (m^3/s^2).

    Returns:
        State vector in the J2000 Earth-centered inertial frame.
    """
    position, velocity = _native.elements_to_state(
        elements.semi_major_axis_m,
        elements.eccentricity,
        elements.inclination_deg,
        elements.raan_deg,
        elements.arg_periapsis_deg,
        elements.true_anomaly_deg,
        mu,
    )
    return StateVector(
        position_m=position,
        velocity_ms=velocity,
        epoch_utc=elements.epoch_utc,
        frame="J2000",
    )


def state_vector_to_elements(state: StateVector, mu: float = MU_EARTH) -> OrbitElements:
    """Convert a Cartesian state vector to classical orbital elements.

    Algorithm (Vallado, 4th ed., Algorithm 9):
        1. Compute specific angular momentum h = r x v.
        2. Compute specific orbital energy to get semi-major axis.
        3. Compute eccentricity vector from the vector identity.
        4. Determine inclination from h_z / |h|.
        5. Compute node vector n = K x h to find RAAN.
        6. Derive argument of periapsis and true anomaly using
           dot-product formulas with quadrant checks.

    Undefined angles are reported as zero (RAAN for equatorial orbits, the
    argument of periapsis for circular ones). For equatorial orbits the
    argument of periapsis holds the longitude of periapsis, and circular
    orbits measure the true anomaly from the node (or the x-axis when also
    equatorial), so the elements always round-trip through
    :func:`elements_to_state_vector`.

    Args:
        state: State vector in J2000 inertial frame.
        mu: Gravitational parameter of the central body (m^3/s^2).

    Returns:
        Classical (Keplerian) orbital elements.

    Raises:
        ValueError: For degenerate states (zero position, zero angular
            momentum, or exactly parabolic energy).
    """
    a, e, i, raan, arg_pe, nu = _native.state_to_elements(
        state.position_m, state.velocity_ms, mu
    )
    return OrbitElements(
        semi_major_axis_m=a,
        eccentricity=e,
        inclination_deg=i,
        raan_deg=raan,
        arg_periapsis_deg=arg_pe,
        true_anomaly_deg=nu,
        epoch_utc=state.epoch_utc,
    )


# ===========================================================================
# Orbit Property Calculations
# ===========================================================================


def calculate_orbit_properties(elements: OrbitElements) -> OrbitProperties:
    """Calculate derived physical properties of an orbit.

    Uses the vis-viva equation and Kepler's third law to compute
    period, apsides, energy, and angular momentum.

    Args:
        elements: Classical orbital elements.

    Returns:
        Computed orbital properties.
    """
    period, apoapsis, periapsis, energy, h = _native.orbit_properties(
        elements.semi_major_axis_m, elements.eccentricity, MU_EARTH, R_EARTH
    )
    return OrbitProperties(
        period_s=period,
        apoapsis_m=apoapsis,
        periapsis_m=periapsis,
        energy_j_kg=energy,
        angular_momentum_m2s=h,
    )


# ===========================================================================
# Orbit Propagation with J2 Perturbations
# ===========================================================================


def propagate_orbit_j2(
    initial_state: StateVector, time_span_s: float, time_step_s: float = 60.0
) -> list[StateVector]:
    """Propagate an orbit numerically with J2 oblateness perturbations.

    Uses a 4th-order Runge-Kutta (RK4) integrator with the equations
    of motion including the central body gravitational acceleration and
    the J2 zonal harmonic perturbation.

    The J2 perturbation acceleration in Cartesian coordinates is::

        a_J2_x = -(3/2) * J2 * mu * R_E^2 / r^5 * x * (1 - 5*(z/r)^2)
        a_J2_y = -(3/2) * J2 * mu * R_E^2 / r^5 * y * (1 - 5*(z/r)^2)
        a_J2_z = -(3/2) * J2 * mu * R_E^2 / r^5 * z * (3 - 5*(z/r)^2)

    This produces secular drift rates in RAAN and argument of periapsis:
        dOmega/dt = -(3/2) * n * J2 * (R_E/p)^2 * cos(i)
        domega/dt = -(3/2) * n * J2 * (R_E/p)^2 * (5/2 * sin^2(i) - 2)

    Integration runs natively (``rust/src/orbit.rs``). The final step is
    shortened so the last state lands exactly on ``time_span_s``.

    Args:
        initial_state: Initial state vector in the J2000 frame.
        time_span_s: Total propagation duration in seconds.
        time_step_s: Fixed integration time step in seconds.

    Returns:
        List of state vectors sampled at each time step, starting with
        ``initial_state``.

    Raises:
        ValueError: If the time step or span is out of bounds, or the
            resulting step count exceeds the safety cap.
    """
    samples, epoch = _propagate_samples(initial_state, time_span_s, time_step_s)
    return [initial_state] + [
        _sample_state(sample, epoch, initial_state.frame) for sample in samples[1:]
    ]


def _propagate_samples(
    initial_state: StateVector, time_span_s: float, time_step_s: float
) -> tuple[list[tuple[float, list[float], list[float]]], datetime]:
    """Native ``(t_s, position, velocity)`` samples and the parsed start epoch."""
    samples = _native.propagate_j2(
        initial_state.position_m,
        initial_state.velocity_ms,
        time_span_s,
        time_step_s,
    )
    try:
        epoch = datetime.fromisoformat(initial_state.epoch_utc.replace("Z", "+00:00"))
    except (ValueError, TypeError, AttributeError):
        epoch = datetime.now(UTC)
    return samples, epoch


def _sample_state(
    sample: tuple[float, list[float], list[float]], epoch: datetime, frame: str
) -> StateVector:
    t, position, velocity = sample
    return StateVector(
        position_m=position,
        velocity_ms=velocity,
        epoch_utc=(epoch + timedelta(seconds=t)).isoformat(),
        frame=frame,
    )


def evenly_spaced_indices(n: int, max_points: int) -> list[int]:
    """At most ``max_points`` indices spread evenly over ``range(n)``.

    The first and last index are always included; all of ``range(n)`` is
    returned when it already fits.
    """
    if max_points < 2:
        raise ValueError("max_points must be >= 2")
    if n <= max_points:
        return list(range(n))
    return [round(k * (n - 1) / (max_points - 1)) for k in range(max_points)]


def propagate_orbit_j2_sampled(
    initial_state: StateVector,
    time_span_s: float,
    time_step_s: float = 60.0,
    max_points: int = 200,
) -> tuple[int, list[tuple[float, StateVector]]]:
    """Like :func:`propagate_orbit_j2`, keeping only evenly spaced states.

    Propagation uses every step; only the returned states are thinned
    (first and last always kept), so long, fine-step runs don't build
    hundreds of thousands of objects.

    Returns:
        ``(num_states, samples)``: the number of states the full propagation
        produced, and up to ``max_points`` ``(elapsed_s, state)`` pairs.

    Raises:
        ValueError: As :func:`propagate_orbit_j2`, or if ``max_points < 2``.
    """
    samples, epoch = _propagate_samples(initial_state, time_span_s, time_step_s)
    picked = []
    for i in evenly_spaced_indices(len(samples), max_points):
        state = (
            initial_state
            if i == 0
            else _sample_state(samples[i], epoch, initial_state.frame)
        )
        picked.append((samples[i][0], state))
    return len(samples), picked


def ground_track_sampled(
    initial_state: StateVector,
    duration_s: float,
    time_step_s: float = 60.0,
    max_points: int = 200,
) -> tuple[int, dict[str, dict[str, float]], list[tuple[float, GroundTrack]]]:
    """Propagate with J2 and return a thinned ground track with its extents.

    Equivalent to :func:`calculate_ground_track` on the states of
    :func:`propagate_orbit_j2` (times since the first state come from the
    propagator, and longitudes are geographic: Greenwich sidereal time at
    the initial epoch is accounted for), but the latitude/longitude/altitude extents are taken over
    every point while only up to ``max_points`` evenly spaced points
    (first and last always kept) are returned.

    Returns:
        ``(num_points, extents, samples)``: the full point count;
        ``{"latitude_deg" | "longitude_deg" | "altitude_m": {"min", "max"}}``;
        and ``(elapsed_s, GroundTrack)`` pairs.

    Raises:
        ValueError: As :func:`propagate_orbit_j2` and
            :func:`calculate_ground_track`, or if ``max_points < 2``.
    """
    if time_step_s < 0.1:
        raise ValueError("time_step_s must be >= 0.1 s")
    samples, epoch = _propagate_samples(initial_state, duration_s, time_step_s)
    if len(samples) > 100_001:
        raise ValueError("too many orbit states (max 100001)")
    elapsed = [s[0] for s in samples]
    track = _native.ground_track(
        [s[1] for s in samples], elapsed, _gmst_at(initial_state.epoch_utc)
    )

    extents = {}
    for k, key in enumerate(("latitude_deg", "longitude_deg", "altitude_m")):
        values = [p[k] for p in track]
        extents[key] = {"min": min(values), "max": max(values)}

    picked = []
    for i in evenly_spaced_indices(len(track), max_points):
        lat, lon, alt = track[i]
        time_utc = (
            initial_state.epoch_utc
            if i == 0
            else (epoch + timedelta(seconds=elapsed[i])).isoformat()
        )
        picked.append((elapsed[i], GroundTrack(lat, lon, alt, time_utc)))
    return len(track), extents, picked


# ===========================================================================
# Ground Track Computation
# ===========================================================================


def _gmst_at(epoch_utc: str | None) -> float:
    """Greenwich Mean Sidereal Time (rad) at an ISO-8601 UTC epoch.

    Ground-track longitude is measured from Greenwich, which at the epoch
    is rotated GMST east of the inertial x-axis. Returns 0 when the epoch
    is missing or does not parse; the longitudes are then relative to the
    inertial x-axis at the first sample rather than geographic.
    """
    from .frames import _gmst_rad

    try:
        return _gmst_rad(epoch_utc)
    except (ValueError, TypeError, AttributeError):
        return 0.0


def _elapsed_seconds(
    orbit_states: list[StateVector], time_step_s: float
) -> list[float]:
    """Seconds since the first state, from epochs if usable, else index * step."""
    try:
        epochs = [
            datetime.fromisoformat(s.epoch_utc.replace("Z", "+00:00"))
            for s in orbit_states
        ]
        elapsed = [(e - epochs[0]).total_seconds() for e in epochs]
    except (ValueError, TypeError, AttributeError):
        elapsed = []
    if elapsed and all(b > a for a, b in zip(elapsed, elapsed[1:], strict=False)):
        return elapsed
    return [i * time_step_s for i in range(len(orbit_states))]


def calculate_ground_track(
    orbit_states: list[StateVector], time_step_s: float = 60.0
) -> list[GroundTrack]:
    """Calculate the sub-satellite ground track from orbit state vectors.

    Converts ECI position to latitude/longitude (spherical Earth) by
    accounting for Earth's rotation.  Geographic longitude is the right
    ascension minus the Greenwich sidereal angle,
    ``lon = atan2(y, x) - (GMST(epoch_0) + OMEGA_EARTH * t)``, with
    ``epoch_0`` the first state's epoch and ``t`` the time since it
    (IAU-1982 GMST; precession/nutation ignored), wrapped into
    [-180, 180).  If the first state's epoch does not parse, GMST is taken
    as 0 and the longitudes are relative to the inertial x-axis at the
    first state instead of to Greenwich.  Latitude is geocentric and
    altitude is above the equatorial radius (spherical Earth).

    ``t`` comes from the states' epochs when they parse and strictly
    increase (as states from :func:`propagate_orbit_j2` do, including its
    shortened final step); otherwise state ``i`` is taken to be at
    ``i * time_step_s``.

    Args:
        orbit_states: List of state vectors in the J2000 frame.
        time_step_s: Time step between consecutive states (seconds), used
            when the epochs can't provide the timing.

    Returns:
        List of ground track points with lat/lon/alt.

    Raises:
        ValueError: If the time step is below the minimum or the state
            list exceeds the safety cap.
    """
    if time_step_s < 0.1:
        raise ValueError("time_step_s must be >= 0.1 s")
    if len(orbit_states) > 100_001:
        raise ValueError("too many orbit states (max 100001)")
    track = _native.ground_track(
        [s.position_m for s in orbit_states],
        _elapsed_seconds(orbit_states, time_step_s),
        _gmst_at(orbit_states[0].epoch_utc) if orbit_states else 0.0,
    )
    return [
        GroundTrack(
            latitude_deg=lat,
            longitude_deg=lon,
            altitude_m=alt,
            time_utc=state.epoch_utc,
        )
        for (lat, lon, alt), state in zip(track, orbit_states, strict=True)
    ]


# ===========================================================================
# Orbital Maneuver Calculations
# ===========================================================================


def hohmann_transfer(
    r1_m: float, r2_m: float, mu: float = MU_EARTH
) -> dict[str, float]:
    """Calculate a Hohmann transfer between two circular orbits.

    The Hohmann transfer is the minimum-energy two-impulse transfer
    between coplanar circular orbits.  It uses an elliptical transfer
    orbit that is tangent to both the initial and final circular orbits.

    Delta-V derivation (vis-viva equation: v^2 = mu*(2/r - 1/a)):
        1. Transfer orbit semi-major axis: a_t = (r1 + r2) / 2
        2. At periapsis (r = r1):
           v_t1 = sqrt(mu * (2/r1 - 1/a_t))
           dv1 = v_t1 - v_circ1
        3. At apoapsis (r = r2):
           v_t2 = sqrt(mu * (2/r2 - 1/a_t))
           dv2 = v_circ2 - v_t2

    Args:
        r1_m: Initial circular orbit radius (m) -- measured from Earth center.
        r2_m: Final circular orbit radius (m) -- measured from Earth center.
        mu: Gravitational parameter of the central body (m^3/s^2).

    Returns:
        Dictionary with delta-V values, transfer time, and transfer
        semi-major axis.

    Raises:
        ValueError: If either radius is not positive.
    """
    dv1, dv2, dv_total, transfer_time, a_transfer = _native.hohmann_transfer(
        r1_m, r2_m, mu
    )
    return {
        "delta_v1_ms": dv1,
        "delta_v2_ms": dv2,
        "total_delta_v_ms": dv_total,
        "transfer_time_s": transfer_time,
        "transfer_time_h": transfer_time / 3600,
        "transfer_semi_major_axis_m": a_transfer,
    }


# ===========================================================================
# Lambert Problem Solver
# ===========================================================================


def solve_lambert(
    r1_vec: list[float],
    r2_vec: list[float],
    time_flight_s: float,
    mu: float = MU_EARTH,
    prograde: bool = True,
    revolutions: int = 0,
    low_path: bool = True,
) -> dict[str, Any]:
    """Solve Lambert's problem with Izzo's algorithm.

    Finds the two-body orbit connecting two position vectors in a given
    time of flight (D. Izzo, "Revisiting Lambert's problem", CMDA 2015).
    The solver runs natively (``rust/src/lambert.rs``) and replaces the
    archived poliastro implementation.

    Args:
        r1_vec: Departure position vector (m).
        r2_vec: Arrival position vector (m).
        time_flight_s: Time of flight (s), > 0.
        mu: Gravitational parameter of the central body (m^3/s^2).
        prograde: Counter-clockwise motion about +z if True.
        revolutions: Complete revolutions before arrival (0 = direct).
        low_path: For multi-revolution transfers, which of the two solutions
            to return (poliastro's ``lowpath`` convention; this selects a
            branch, it does not guarantee the lower-energy one). Ignored
            when ``revolutions == 0``.

    Returns:
        Dictionary with ``v1_ms`` / ``v2_ms`` (velocity vectors at departure
        and arrival) and ``transfer_angle_deg`` (0-360, the angle the
        solution actually traverses in the direction of motion).

    Raises:
        ValueError: Invalid input, collinear position vectors (0 or 180
            degree transfers have no unique plane), or more revolutions than
            the time of flight allows.
        RuntimeError: If the iteration fails to converge.
    """
    if not isinstance(revolutions, int) or revolutions < 0:
        raise ValueError("revolutions must be a non-negative integer")
    v1, v2, transfer_angle_rad = _native.lambert_izzo(
        mu, r1_vec, r2_vec, time_flight_s, revolutions, prograde, low_path
    )

    return {
        "v1_ms": v1,
        "v2_ms": v2,
        "transfer_angle_deg": rad_to_deg(transfer_angle_rad),
        "revolutions": revolutions,
        "prograde": prograde,
    }


# ===========================================================================
# Orbital Rendezvous Planning
# ===========================================================================


#: Lowest perigee altitude accepted for a phasing orbit (m).
_MIN_PHASING_PERIGEE_ALT_M = 100e3

#: Radii closer than this are treated as the same orbit (m).
_SAME_RADIUS_TOL_M = 1.0


def _wrap_two_pi(angle_rad: float) -> float:
    """Wrap an angle into ``[0, 2*pi)``."""
    wrapped = math.fmod(angle_rad, 2.0 * math.pi)
    return wrapped + 2.0 * math.pi if wrapped < 0.0 else wrapped


def orbital_rendezvous_planning(
    chaser_elements: OrbitElements, target_elements: OrbitElements
) -> dict[str, Any]:
    """Plan an impulsive rendezvous between two spacecraft (Earth orbits).

    The plan is the classical circular-orbit rendezvous (Vallado, 4th ed.,
    Sec. 6.6; Curtis, 3rd ed., Sec. 6.5-6.6):

    1. **Circularize** an eccentric chaser (e > 0.01) at its apoapsis,
       ``dv = v_circ(r_a) - v_apoapsis``.
    2. **Wait** on the circular orbit until the target leads the chaser by
       the Hohmann lead angle ``pi - n_t * t_transfer`` (``n`` = mean
       motion). The lead angle closes at the relative rate ``n_t - n_c``,
       so the wait is the angle still to close divided by that rate. The
       lead angle is *signed*: it is measured from the chaser to the target
       in the direction of orbital motion (0-360 deg), because a target 30
       deg behind takes far longer to catch than one 30 deg ahead.
    3. **Hohmann transfer** to the target's radius (two tangential burns).
    4. **Plane change** by the angle between the two orbit planes,
       ``dv = 2 v sin(theta / 2)``, at the higher of the two radii, where
       the speed is lowest. ``theta`` comes from both the inclination and
       the RAAN difference: ``cos(theta) = cos(i1) cos(i2) + sin(i1)
       sin(i2) cos(dRAAN)``.

    When both orbits already have the same radius there is no relative
    drift, so the phase is closed with a **phasing orbit** instead: two
    equal and opposite burns at the same point, on an orbit whose period is
    ``T (1 - phase / (2 pi k))`` (target ahead, faster inner orbit, the
    smallest ``k`` revolutions that keep perigee above 100 km) or ``T (1 +
    (2 pi - phase) / (2 pi))`` (target more than half a revolution ahead,
    slower outer orbit).

    Simplifications: two-body motion; the target is taken to be on a
    circular orbit at its apoapsis radius (a warning is added when its
    eccentricity exceeds 0.01); the phase is taken from the current
    positions, so the coast to apoapsis before circularizing is not
    accounted for; the plane change is a separate burn, not combined with
    a transfer burn; no terminal (proximity) phase.

    Args:
        chaser_elements: Chaser spacecraft orbital elements.
        target_elements: Target spacecraft orbital elements.

    Returns:
        Rendezvous plan: relative geometry, ``phase_angle_deg`` (signed lead
        of the target, 0-360), ``required_lead_angle_deg``,
        ``phasing_time_s`` (the wait before the transfer; ``None`` when the
        orbits have the same period and nothing drifts), ``transfer_time_s``,
        ``time_to_rendezvous_s`` (wait + transfer, or the phasing-orbit
        duration), ``plane_change_angle_deg``, the maneuver list with each
        burn's delta-V, their sum ``total_delta_v_ms``, ``assumptions`` and
        ``warnings``.
    """
    # Convert to state vectors for analysis
    chaser_state = elements_to_state_vector(chaser_elements)
    target_state = elements_to_state_vector(target_elements)

    # Calculate relative position
    rel_pos = [
        target_state.position_m[i] - chaser_state.position_m[i] for i in range(3)
    ]
    rel_distance = vector_magnitude(rel_pos)

    # Orbital properties
    chaser_props = calculate_orbit_properties(chaser_elements)
    target_props = calculate_orbit_properties(target_elements)

    warnings: list[str] = []

    # Signed phase: angle from the chaser to the target, measured in the
    # chaser's direction of motion (about its angular momentum vector).
    h_hat = vector_normalize(
        vector_cross(chaser_state.position_m, chaser_state.velocity_ms)
    )
    phase_angle_rad = _wrap_two_pi(
        math.atan2(
            vector_dot(
                vector_cross(chaser_state.position_m, target_state.position_m), h_hat
            ),
            vector_dot(chaser_state.position_m, target_state.position_m),
        )
    )

    # Angle between the orbit planes (inclination and RAAN both count).
    i_c = deg_to_rad(chaser_elements.inclination_deg)
    i_t = deg_to_rad(target_elements.inclination_deg)
    d_raan = deg_to_rad(target_elements.raan_deg - chaser_elements.raan_deg)
    cos_plane = math.cos(i_c) * math.cos(i_t) + math.sin(i_c) * math.sin(
        i_t
    ) * math.cos(d_raan)
    plane_angle_rad = math.acos(max(-1.0, min(1.0, cos_plane)))

    maneuvers: list[dict[str, Any]] = []

    # 1. Circularize an eccentric chaser at apoapsis.
    chaser_circ_dv = 0.0
    if chaser_elements.eccentricity > 0.01:
        r_chaser = chaser_elements.semi_major_axis_m * (
            1 + chaser_elements.eccentricity
        )
        v_ap = math.sqrt(
            MU_EARTH * (2 / r_chaser - 1 / chaser_elements.semi_major_axis_m)
        )
        chaser_circ_dv = abs(math.sqrt(MU_EARTH / r_chaser) - v_ap)
        maneuvers.append(
            {
                "delta_v_ms": chaser_circ_dv,
                "type": "circularization",
                "description": "Circularize chaser orbit at its apoapsis",
            }
        )
    else:
        r_chaser = chaser_elements.semi_major_axis_m

    if target_elements.eccentricity > 0.01:
        r_target = target_elements.semi_major_axis_m * (
            1 + target_elements.eccentricity
        )
        warnings.append(
            "Target orbit is eccentric; the plan treats it as circular at its "
            "apoapsis radius, so delta-V and timing are approximate."
        )
    else:
        r_target = target_elements.semi_major_axis_m

    n_chaser = math.sqrt(MU_EARTH / r_chaser**3)
    n_target = math.sqrt(MU_EARTH / r_target**3)

    phasing_time_s: float | None = None
    transfer_time_s = 0.0
    required_lead_rad: float | None = None
    time_to_rendezvous_s: float | None

    if abs(r_chaser - r_target) > _SAME_RADIUS_TOL_M:
        # 2-3. Wait for the Hohmann lead angle, then transfer.
        transfer = hohmann_transfer(r_chaser, r_target)
        transfer_time_s = transfer["transfer_time_s"]
        required_lead_rad = _wrap_two_pi(math.pi - n_target * transfer_time_s)
        relative_rate = n_target - n_chaser  # d(phase)/dt
        if relative_rate < 0:
            # Chaser is lower and faster: the lead shrinks.
            to_close = _wrap_two_pi(phase_angle_rad - required_lead_rad)
        else:
            to_close = _wrap_two_pi(required_lead_rad - phase_angle_rad)
        phasing_time_s = to_close / abs(relative_rate)
        time_to_rendezvous_s = phasing_time_s + transfer_time_s
        maneuvers.append(
            {
                "delta_v_ms": abs(transfer["delta_v1_ms"]),
                "type": "hohmann_departure",
                "description": "Enter the Hohmann transfer ellipse",
                "time_from_start_s": phasing_time_s,
            }
        )
        maneuvers.append(
            {
                "delta_v_ms": abs(transfer["delta_v2_ms"]),
                "type": "hohmann_arrival",
                "description": "Circularize at the target radius",
                "time_from_start_s": time_to_rendezvous_s,
            }
        )
    elif min(phase_angle_rad, 2.0 * math.pi - phase_angle_rad) > 1e-9:
        # Same orbit radius, different position: phasing orbit.
        period = 2.0 * math.pi / n_target
        v_circ = math.sqrt(MU_EARTH / r_target)
        revolutions = 1
        if phase_angle_rad <= math.pi:
            # Target ahead: a shorter (inner) orbit catches up. Use more
            # revolutions if one would dip the perigee into the atmosphere.
            while True:
                phasing_period = period * (
                    1.0 - phase_angle_rad / (2.0 * math.pi * revolutions)
                )
                a_phasing = (MU_EARTH * (phasing_period / (2.0 * math.pi)) ** 2) ** (
                    1.0 / 3.0
                )
                perigee = 2.0 * a_phasing - r_target
                if perigee >= R_EARTH + _MIN_PHASING_PERIGEE_ALT_M or revolutions >= 50:
                    break
                revolutions += 1
            if perigee < R_EARTH + _MIN_PHASING_PERIGEE_ALT_M:
                warnings.append(
                    "Phasing orbit perigee is below 100 km altitude even with "
                    "50 revolutions; the orbit is too low for this plan."
                )
        else:
            # Target effectively behind: a longer (outer) orbit lets it catch up.
            phasing_period = period * (
                1.0 + (2.0 * math.pi - phase_angle_rad) / (2.0 * math.pi)
            )
            a_phasing = (MU_EARTH * (phasing_period / (2.0 * math.pi)) ** 2) ** (
                1.0 / 3.0
            )
        v_phasing = math.sqrt(MU_EARTH * (2.0 / r_target - 1.0 / a_phasing))
        burn = abs(v_phasing - v_circ)
        time_to_rendezvous_s = revolutions * phasing_period
        maneuvers.append(
            {
                "delta_v_ms": burn,
                "type": "phasing_entry",
                "description": (
                    f"Enter a phasing orbit ({revolutions} revolution(s), "
                    f"period {phasing_period:.1f} s)"
                ),
                "time_from_start_s": 0.0,
            }
        )
        maneuvers.append(
            {
                "delta_v_ms": burn,
                "type": "phasing_exit",
                "description": "Return to the target orbit at the same point",
                "time_from_start_s": time_to_rendezvous_s,
            }
        )
    else:
        # Same radius and same position along the orbit.
        time_to_rendezvous_s = 0.0

    # 4. Plane change at the higher radius, where the speed is lowest.
    if plane_angle_rad > 1e-9:
        v_plane = math.sqrt(MU_EARTH / max(r_chaser, r_target))
        maneuvers.append(
            {
                "delta_v_ms": 2.0 * v_plane * math.sin(plane_angle_rad / 2.0),
                "type": "plane_change",
                "description": (
                    f"Rotate the orbit plane by {rad_to_deg(plane_angle_rad):.3f} deg"
                ),
            }
        )

    # Calculate total delta-V
    total_dv = sum(m["delta_v_ms"] for m in maneuvers)

    return {
        "relative_distance_m": rel_distance,
        "relative_distance_km": rel_distance / 1000,
        "phase_angle_deg": rad_to_deg(phase_angle_rad),
        "required_lead_angle_deg": (
            rad_to_deg(required_lead_rad) if required_lead_rad is not None else None
        ),
        "plane_change_angle_deg": rad_to_deg(plane_angle_rad),
        "phasing_time_s": phasing_time_s,
        "phasing_time_h": (
            phasing_time_s / 3600 if phasing_time_s is not None else None
        ),
        "transfer_time_s": transfer_time_s,
        "time_to_rendezvous_s": time_to_rendezvous_s,
        "chaser_period_s": chaser_props.period_s,
        "target_period_s": target_props.period_s,
        "period_difference_s": abs(chaser_props.period_s - target_props.period_s),
        "altitude_difference_m": abs(r_chaser - r_target),
        "estimated_circularization_dv_ms": chaser_circ_dv,
        "total_delta_v_ms": total_dv,
        "maneuvers": maneuvers,
        "feasibility": (
            "Good"
            if total_dv < 500.0 and rad_to_deg(plane_angle_rad) < 5.0
            else "Challenging"
        ),
        "assumptions": [
            "Two-body motion about the Earth, impulsive burns",
            "Target on a circular orbit (its apoapsis radius if eccentric)",
            "Phase taken from the current positions",
            "Plane change performed separately at the higher radius",
            "feasibility is 'Good' below 500 m/s total and 5 deg of plane change",
        ],
        "warnings": warnings,
    }


# ===========================================================================
# Approximate Planetary Ephemeris (Keplerian elements)
# ===========================================================================

#: Astronomical unit (IAU 2012), m.
AU_M = 1.495978707e11

#: Heliocentric gravitational parameter, m^3/s^2.
MU_SUN = 1.32712440018e20

#: Keplerian elements at J2000 and their rates per Julian century, mean
#: ecliptic and equinox of J2000, valid 1800-2050 (Standish, "Keplerian
#: Elements for Approximate Positions of the Major Planets", JPL Solar
#: System Dynamics, Table 1). Columns: semi-major axis (AU), eccentricity,
#: inclination (deg), mean longitude (deg), longitude of perihelion (deg),
#: longitude of the ascending node (deg). "earth" is the Earth-Moon
#: barycenter.
_PLANET_ELEMENTS: dict[str, tuple[tuple[float, float], ...]] = {
    "venus": (
        (0.72333566, 0.00000390),
        (0.00677672, -0.00004107),
        (3.39467605, -0.00078890),
        (181.97909950, 58517.81538729),
        (131.60246718, 0.00268329),
        (76.67984255, -0.27769418),
    ),
    "earth": (
        (1.00000261, 0.00000562),
        (0.01671123, -0.00004392),
        (-0.00001531, -0.01294668),
        (100.46457166, 35999.37244981),
        (102.93768193, 0.32327364),
        (0.0, 0.0),
    ),
    "mars": (
        (1.52371034, 0.00001847),
        (0.09339410, 0.00007882),
        (1.84969142, -0.00813131),
        (-4.55343205, 19140.30268499),
        (-23.94362959, 0.44441088),
        (49.55953891, -0.29257343),
    ),
    "jupiter": (
        (5.20288700, -0.00011607),
        (0.04838624, -0.00013253),
        (1.30439695, -0.00183714),
        (34.39644051, 3034.74612775),
        (14.72847983, 0.21252668),
        (100.47390909, 0.20469106),
    ),
}

#: Gravitational parameter (m^3/s^2) and equatorial radius (m) of the bodies
#: a transfer can depart from, for the parking-orbit injection delta-V.
_DEPARTURE_BODIES = {
    "earth": (MU_EARTH, R_EARTH),
    "mars": (4.282837e13, 3396.2e3),
}

#: Altitude of the circular parking orbit assumed for injection delta-V (m).
PARKING_ORBIT_ALTITUDE_M = 200e3


def _days_since_j2000(epoch_iso: str) -> float:
    """Days from J2000.0 (2000-01-01 12:00) to an ISO-8601 epoch.

    A trailing "Z" is accepted and naive timestamps are taken as UTC, so
    aware and naive epochs can be mixed.
    """
    dt = datetime.fromisoformat(str(epoch_iso).replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return (dt - datetime(2000, 1, 1, 12, 0, 0, tzinfo=UTC)).total_seconds() / 86400.0


def planet_heliocentric_state(
    body: str, epoch_iso: str
) -> tuple[list[float], list[float]]:
    """Heliocentric position (m) and velocity (m/s) of a planet.

    Evaluates the JPL approximate Keplerian elements (see
    ``_PLANET_ELEMENTS``) at the epoch, solves Kepler's equation and rotates
    the perifocal state into the mean ecliptic and equinox of J2000::

        M = L - varpi,  E - e sin E = M,  omega = varpi - Omega
        r_pf = a [cos E - e, sqrt(1 - e^2) sin E, 0]
        v_pf = a n / (1 - e cos E) [-sin E, sqrt(1 - e^2) cos E, 0]
        r = R3(-Omega) R1(-I) R3(-omega) r_pf

    Accuracy is a few times 1e-4 AU in position for 1800-2050, which
    places launch windows to within a day or two. UTC is used for the
    dynamical time scale (a ~70 s difference, far below the model error).

    Raises:
        ValueError: For a body without elements.
    """
    key = body.lower()
    if key not in _PLANET_ELEMENTS:
        raise ValueError(
            f"Unsupported body '{body}': elements are available for "
            + ", ".join(sorted(_PLANET_ELEMENTS))
        )
    centuries = _days_since_j2000(epoch_iso) / 36525.0
    a_au, ecc, inc, mean_lon, lon_peri, lon_node = (
        value + rate * centuries for value, rate in _PLANET_ELEMENTS[key]
    )
    a = a_au * AU_M
    inc, lon_node = math.radians(inc), math.radians(lon_node)
    arg_peri = math.radians(lon_peri) - lon_node
    mean_anomaly = math.remainder(math.radians(mean_lon - lon_peri), 2.0 * math.pi)

    # Kepler's equation by Newton iteration (e < 0.1 here: converges fast).
    ecc_anomaly = mean_anomaly + ecc * math.sin(mean_anomaly)
    for _ in range(20):
        step = (ecc_anomaly - ecc * math.sin(ecc_anomaly) - mean_anomaly) / (
            1.0 - ecc * math.cos(ecc_anomaly)
        )
        ecc_anomaly -= step
        if abs(step) < 1e-14:
            break

    cos_e, sin_e = math.cos(ecc_anomaly), math.sin(ecc_anomaly)
    semi_minor_factor = math.sqrt(1.0 - ecc * ecc)
    x_pf = a * (cos_e - ecc)
    y_pf = a * semi_minor_factor * sin_e
    e_dot = math.sqrt(MU_SUN / a**3) / (1.0 - ecc * cos_e)
    vx_pf = -a * sin_e * e_dot
    vy_pf = a * semi_minor_factor * cos_e * e_dot

    cw, sw = math.cos(arg_peri), math.sin(arg_peri)
    co, so = math.cos(lon_node), math.sin(lon_node)
    ci, si = math.cos(inc), math.sin(inc)
    # Columns of R3(-Omega) R1(-I) R3(-omega) that multiply x_pf and y_pf.
    px, py, pz = cw * co - sw * so * ci, cw * so + sw * co * ci, sw * si
    qx, qy, qz = -sw * co - cw * so * ci, -sw * so + cw * co * ci, cw * si

    position = [x_pf * px + y_pf * qx, x_pf * py + y_pf * qy, x_pf * pz + y_pf * qz]
    velocity = [
        vx_pf * px + vy_pf * qx,
        vx_pf * py + vy_pf * qy,
        vx_pf * pz + vy_pf * qz,
    ]
    return position, velocity


# ===========================================================================
# Interplanetary Porkchop Plot Analysis
# ===========================================================================


def porkchop_plot_analysis(
    departure_body: str = "Earth",
    arrival_body: str = "Mars",
    departure_dates: list[str] = None,
    arrival_dates: list[str] = None,
    min_tof_days: int = 100,
    max_tof_days: int = 400,
) -> dict[str, Any]:
    """Generate porkchop plot data for interplanetary transfer windows.

    A porkchop plot maps departure date vs. arrival date (or time of
    flight) with contours of characteristic energy C3 or delta-V.
    Each cell solves Lambert's problem (Izzo) between the planets'
    heliocentric positions and reports, at departure,

    * ``departure_v_infinity_ms`` = ``|v1 - v_planet|`` and
      ``c3_km2_s2`` = its square;
    * ``delta_v_ms``: the injection burn from a circular parking orbit at
      ``PARKING_ORBIT_ALTITUDE_M`` (200 km) around the departure body,
      ``sqrt(v_inf^2 + 2 mu / r_p) - sqrt(mu / r_p)``;

    and at arrival ``arrival_v_infinity_ms`` = ``|v2 - v_planet|``.

    Planet positions come from :func:`planet_heliocentric_state` (JPL
    approximate Keplerian elements: elliptical, inclined orbits at their
    real phases), good to a day or two in the launch window. Production
    applications should use JPL SPICE ephemerides.

    Args:
        departure_body: Name of the departure celestial body.
        arrival_body: Name of the arrival celestial body.
        departure_dates: List of departure epoch strings (ISO-8601).
        arrival_dates: List of arrival epoch strings (ISO-8601).
        min_tof_days: Minimum allowed time of flight in days.
        max_tof_days: Maximum allowed time of flight in days.

    Returns:
        Dictionary containing the transfer grid, optimal transfer (minimum
        departure C3 among cells with C3 < 100 km^2/s^2), and summary
        statistics.

    Raises:
        ValueError: If a body other than Earth or Mars is requested.
    """
    # Only Earth and Mars orbits are modelled; any other name used to fall
    # back to Earth silently, yielding a meaningless Earth-to-Earth grid.
    for body in (departure_body, arrival_body):
        if body.lower() not in ("earth", "mars"):
            raise ValueError(
                f"Unsupported body '{body}': only 'Earth' and 'Mars' are modelled"
            )

    # Default date ranges if not provided
    if departure_dates is None:
        # Around the late-2026 Earth-Mars launch window
        departure_dates = [
            "2026-08-01T00:00:00",
            "2026-09-01T00:00:00",
            "2026-10-01T00:00:00",
            "2026-10-15T00:00:00",
            "2026-11-01T00:00:00",
            "2026-11-15T00:00:00",
            "2026-12-01T00:00:00",
            "2026-12-15T00:00:00",
            "2027-01-01T00:00:00",
        ]

    if arrival_dates is None:
        arrival_dates = [
            "2027-05-01T00:00:00",
            "2027-06-01T00:00:00",
            "2027-07-01T00:00:00",
            "2027-08-01T00:00:00",
            "2027-09-01T00:00:00",
            "2027-10-01T00:00:00",
            "2027-11-01T00:00:00",
            "2027-12-01T00:00:00",
        ]

    mu_sun = MU_SUN
    mu_departure, radius_departure = _DEPARTURE_BODIES[departure_body.lower()]
    r_park = radius_departure + PARKING_ORBIT_ALTITUDE_M

    def get_planet_state(body: str, date_iso: str) -> tuple[list[float], list[float]]:
        """Heliocentric ecliptic position/velocity from Keplerian elements."""
        return planet_heliocentric_state(body, date_iso)

    # Generate porkchop data grid
    porkchop_data = []

    for dep_date in departure_dates:
        for arr_date in arrival_dates:
            # Naive and "Z"/offset timestamps may be mixed (both taken as UTC).
            tof_days = _days_since_j2000(arr_date) - _days_since_j2000(dep_date)

            # Filter by TOF constraints
            if tof_days < min_tof_days or tof_days > max_tof_days:
                continue

            r1, v_dep_planet = get_planet_state(departure_body, dep_date)
            r2, v_arr_planet = get_planet_state(arrival_body, arr_date)

            try:
                lambert_result = solve_lambert(r1, r2, tof_days * 86400, mu_sun)

                # Hyperbolic excess velocity relative to the departure planet
                v1 = lambert_result["v1_ms"]
                v_inf_mag = vector_magnitude(
                    [v1[i] - v_dep_planet[i] for i in range(3)]
                )

                # Characteristic energy C3 = v_inf^2 (km^2/s^2)
                c3 = (v_inf_mag / 1000) ** 2

                v2 = lambert_result["v2_ms"]
                v_inf_arrival = vector_magnitude(
                    [v2[i] - v_arr_planet[i] for i in range(3)]
                )
                # Injection burn from the circular parking orbit (patched
                # conic): hyperbola periapsis speed minus circular speed.
                injection_dv = math.sqrt(
                    v_inf_mag**2 + 2.0 * mu_departure / r_park
                ) - math.sqrt(mu_departure / r_park)

                porkchop_data.append(
                    {
                        "departure_date": dep_date,
                        "arrival_date": arr_date,
                        "time_of_flight_days": tof_days,
                        "c3_km2_s2": c3,
                        "departure_v_infinity_ms": v_inf_mag,
                        "arrival_v_infinity_ms": v_inf_arrival,
                        "delta_v_ms": injection_dv,
                        "departure_position_m": r1,
                        "arrival_position_m": r2,
                        "transfer_feasible": c3 < 100.0,  # Reasonable C3 limit
                    }
                )

            except (ValueError, RuntimeError) as e:
                # No Lambert solution (e.g. exactly 180-degree geometry)
                porkchop_data.append(
                    {
                        "departure_date": dep_date,
                        "arrival_date": arr_date,
                        "time_of_flight_days": tof_days,
                        "c3_km2_s2": None,
                        "departure_v_infinity_ms": None,
                        "arrival_v_infinity_ms": None,
                        "delta_v_ms": None,
                        "departure_position_m": r1,
                        "arrival_position_m": r2,
                        "transfer_feasible": False,
                        "error": str(e),
                    }
                )

    # Find optimal transfer
    feasible_transfers = [t for t in porkchop_data if t["transfer_feasible"]]

    optimal_transfer = None
    if feasible_transfers:
        # Find minimum C3 transfer
        optimal_transfer = min(feasible_transfers, key=lambda x: x["c3_km2_s2"])

    # Generate summary statistics
    if feasible_transfers:
        c3_values = [t["c3_km2_s2"] for t in feasible_transfers]
        tof_values = [t["time_of_flight_days"] for t in feasible_transfers]

        summary_stats = {
            "feasible_transfers": len(feasible_transfers),
            "total_transfers_computed": len(porkchop_data),
            "min_c3_km2_s2": min(c3_values),
            "max_c3_km2_s2": max(c3_values),
            "mean_c3_km2_s2": sum(c3_values) / len(c3_values),
            "min_tof_days": min(tof_values),
            "max_tof_days": max(tof_values),
            "mean_tof_days": sum(tof_values) / len(tof_values),
        }
    else:
        summary_stats = {
            "feasible_transfers": 0,
            "total_transfers_computed": len(porkchop_data),
            "min_c3_km2_s2": None,
            "max_c3_km2_s2": None,
            "mean_c3_km2_s2": None,
            "min_tof_days": min_tof_days,
            "max_tof_days": max_tof_days,
            "mean_tof_days": (min_tof_days + max_tof_days) / 2,
        }

    return {
        "departure_body": departure_body,
        "arrival_body": arrival_body,
        "transfer_grid": porkchop_data,
        "optimal_transfer": optimal_transfer,
        "summary_statistics": summary_stats,
        "constraints": {
            "min_tof_days": min_tof_days,
            "max_tof_days": max_tof_days,
            "max_feasible_c3_km2_s2": 100.0,
        },
        "delta_v_definition": (
            "delta_v_ms is the injection burn from a "
            f"{PARKING_ORBIT_ALTITUDE_M / 1000:.0f} km circular parking orbit "
            f"around {departure_body}; departure_v_infinity_ms is the "
            "hyperbolic excess speed (C3 is its square)."
        ),
        "note": (
            "Planet positions from JPL approximate Keplerian elements "
            "(heliocentric ecliptic J2000, valid 1800-2050). Use SPICE "
            "kernels for production applications."
        ),
    }


# ===========================================================================
# Ephemeris Position Lookup
# ===========================================================================


def get_ephemeris_position(
    body: str, epoch_utc: str, frame: str = "J2000"
) -> dict[str, Any]:
    """Get the heliocentric position and velocity of a planet.

    Uses :func:`planet_heliocentric_state`: JPL approximate Keplerian
    elements (elliptical, inclined orbits; a few 1e-4 AU for 1800-2050) in
    the mean ecliptic and equinox of J2000.  For production mission design,
    use SPICE kernels via ``spiceypy``.

    Args:
        body: Celestial body name (``"Earth"``, ``"Mars"``, ``"Venus"``,
            or ``"Jupiter"``).
        epoch_utc: UTC epoch in ISO-8601 format.
        frame: Reference frame identifier echoed in the result (the
            vectors are always heliocentric ecliptic J2000).

    Returns:
        Dictionary with position (m), velocity (m/s), accuracy level,
        and SPICE recommendations.
    """
    if body.lower() not in _PLANET_ELEMENTS:
        return {
            "error": f"Body '{body}' not supported in simplified ephemeris",
            "supported_bodies": sorted(_PLANET_ELEMENTS),
            "recommendation": "Use SPICE kernels with spiceypy for accurate ephemeris data",
        }

    position_m, velocity_ms = planet_heliocentric_state(body, epoch_utc)

    return {
        "body": body,
        "epoch_utc": epoch_utc,
        "frame": frame,
        "reference_plane": "heliocentric mean ecliptic and equinox of J2000",
        "position_m": position_m,
        "velocity_ms": velocity_ms,
        "accuracy": "low",
        "model": "jpl_approximate_keplerian_elements",
        "warning": "This is a simplified model. Use SPICE kernels for mission-critical applications.",
        "spice_recommendation": {
            "kernels_needed": ["de430.bsp", "pck00010.tpc", "naif0012.tls"],
            "library": "spiceypy",
            "installation": "pip install spiceypy",
        },
    }


# ===========================================================================
# Optional SPICE Integration
# ===========================================================================

SPICE_AVAILABLE = False
try:
    import spiceypy as spice

    SPICE_AVAILABLE = True

    def get_ephemeris_position_spice(
        body: str, epoch_utc: str, frame: str = "J2000"
    ) -> dict[str, Any]:
        """
        Get accurate ephemeris position using SPICE kernels (if loaded).

        Args:
            body: SPICE body name or ID
            epoch_utc: UTC epoch in ISO format
            frame: SPICE reference frame

        Returns:
            High-accuracy position and velocity vectors
        """
        try:
            # Convert ISO time to ET (Ephemeris Time)
            et = spice.str2et(epoch_utc)

            # Get state vector (position and velocity)
            state, light_time = spice.spkezr(body, et, frame, "NONE", "SUN")

            # Convert km to m, km/s to m/s
            position_m = [state[i] * 1000 for i in range(3)]
            velocity_ms = [state[i + 3] * 1000 for i in range(3)]

            return {
                "body": body,
                "epoch_utc": epoch_utc,
                "frame": frame,
                "position_m": position_m,
                "velocity_ms": velocity_ms,
                "light_time_s": light_time,
                "accuracy": "high",
                "model": "SPICE_kernels",
                "source": "JPL_ephemeris",
            }

        except Exception as e:
            return {
                "error": f"SPICE error: {str(e)}",
                "fallback_available": True,
                "recommendation": "Check SPICE kernel loading and body names",
            }

except ImportError:

    def get_ephemeris_position_spice(
        body: str, epoch_utc: str, frame: str = "J2000"
    ) -> dict[str, Any]:
        """Placeholder when SPICE is not available."""
        return {
            "error": "SPICE not available",
            "install_command": "pip install spiceypy",
            "kernel_sources": [
                "https://naif.jpl.nasa.gov/naif/data_generic.html",
                "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/",
            ],
        }


try:
    from . import update_availability

    update_availability("orbits", True, {"spice_available": SPICE_AVAILABLE})
except ImportError:
    pass
