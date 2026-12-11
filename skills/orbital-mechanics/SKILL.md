---
name: orbital-mechanics
description: Orbital mechanics calculations including transfers, propagation, and rendezvous planning
---

# Orbital Mechanics

Tools for orbital mechanics calculations: Keplerian element conversions, orbit propagation with J2 perturbations, Hohmann transfers, Lambert problem solving, ground track calculation, and rendezvous planning.

## Setup

The examples below call `aerospace-mcp-cli`. If that command is not on `PATH`,
run each one through [uv](https://docs.astral.sh/uv/) instead, which downloads a
prebuilt package (Linux and macOS, x86_64 and arm64; no Rust or C compiler
needed) and caches it after the first run:

```bash
uvx --from aerospace-mcp aerospace-mcp-cli list
```

Install uv with `curl -LsSf https://astral.sh/uv/install.sh | sh` (Linux/macOS);
it fetches Python 3.11+ itself if the system has none. `uv tool install
aerospace-mcp` puts `aerospace-mcp-cli` on `PATH` permanently. When the
aerospace MCP server is connected, the same tools are also available as MCP
tools with the same names and parameters.

## Available Tools

| Tool | Description |
|------|-------------|
| `hohmann_transfer` | Calculate Hohmann transfer between two circular orbits |
| `lambert_problem_solver` | Solve Lambert's boundary value problem for transfer trajectories |
| `elements_to_state_vector` | Convert classical orbital elements to position/velocity state vector |
| `state_vector_to_elements` | Convert state vector to classical orbital elements |
| `propagate_orbit_j2` | Propagate orbit with J2 Earth oblateness perturbations |
| `calculate_ground_track` | Calculate satellite ground track (lat/lon path) |
| `orbital_rendezvous_planning` | Plan rendezvous maneuvers between spacecraft |

## CLI Examples

```bash
# Hohmann transfer from LEO (400km) to GEO
aerospace-mcp-cli run hohmann_transfer --r1_m 6778000 --r2_m 42164000

# Lambert problem: find transfer orbit between two positions in 1 hour
aerospace-mcp-cli run lambert_problem_solver \
  --r1_m '[7000000,0,0]' \
  --r2_m '[0,7000000,0]' \
  --tof_s 3600

# Convert orbital elements (ISS-like orbit) to state vector
aerospace-mcp-cli run elements_to_state_vector \
  --orbital_elements '{"semi_major_axis_m":6793000,"eccentricity":0.0001,"inclination_deg":51.6,"raan_deg":0,"arg_periapsis_deg":0,"true_anomaly_deg":0,"epoch_utc":"2026-01-01T00:00:00Z"}'

# Propagate for one orbit period (5572 s = 92.9 min for a = 6793 km)
aerospace-mcp-cli run propagate_orbit_j2 \
  --initial_state '{"semi_major_axis_m":6793000,"eccentricity":0.0001,"inclination_deg":51.6,"raan_deg":0,"arg_periapsis_deg":0,"true_anomaly_deg":0,"epoch_utc":"2026-01-01T00:00:00Z"}' \
  --propagation_time_s 5572 \
  --time_step_s 10

# Calculate ground track for 2 hours (longitudes are geographic: the epoch
# sets where the track lies over the Earth)
aerospace-mcp-cli run calculate_ground_track \
  --orbital_state '{"semi_major_axis_m":6793000,"eccentricity":0.0001,"inclination_deg":51.6,"raan_deg":0,"arg_periapsis_deg":0,"true_anomaly_deg":0,"epoch_utc":"2026-01-01T00:00:00Z"}' \
  --duration_s 7200 \
  --time_step_s 30
```

## Programmatic Usage

```python
from aerospace_mcp.tools.orbits import (
    hohmann_transfer,
    lambert_problem_solver,
    elements_to_state_vector,
    propagate_orbit_j2,
)

# Hohmann transfer LEO -> GEO
result = hohmann_transfer(r1_m=6778000, r2_m=42164000)
print(result)

# Lambert problem
result = lambert_problem_solver(
    r1_m=[7000000, 0, 0],
    r2_m=[0, 7000000, 0],
    tof_s=3600,
)
print(result)

# Orbital elements to state vector
result = elements_to_state_vector(orbital_elements={
    "semi_major_axis_m": 6793000,
    "eccentricity": 0.0001,
    "inclination_deg": 51.6,
    "raan_deg": 0,
    "arg_periapsis_deg": 0,
    "true_anomaly_deg": 0,
    "epoch_utc": "2026-01-01T00:00:00Z",
})
print(result)
```

## Parameter Reference

### hohmann_transfer
- `--r1_m` (float, required): Initial circular orbit radius in meters
- `--r2_m` (float, required): Final circular orbit radius in meters

### lambert_problem_solver
- `--r1_m` (list[float]/JSON, required): Initial position vector `[x, y, z]` in meters
- `--r2_m` (list[float]/JSON, required): Final position vector `[x, y, z]` in meters
- `--tof_s` (float, required): Time of flight in seconds
- `--direction` (one of: prograde, retrograde; default: prograde)
- `--num_revolutions` (int, default: 0)
- `--central_body` (str, default: earth): one of `earth`, `sun`, `moon`, `mars`, `venus`, `jupiter`; any other name is an error. It sets the gravitational parameter and the radius the reported altitudes are measured from

Exactly collinear positions (0 or 180 degree transfers) have no unique transfer
plane and are rejected.

### elements_to_state_vector
- `--orbital_elements` (dict/JSON, required): `semi_major_axis_m`, `eccentricity`, `inclination_deg`, `raan_deg`, `arg_periapsis_deg`, `true_anomaly_deg`, `epoch_utc` (ISO 8601, required here)

### state_vector_to_elements
- `--state_vector` (dict/JSON, required): `position_m` `[x,y,z]`, `velocity_ms` `[vx,vy,vz]`

### propagate_orbit_j2
- `--initial_state` (dict/JSON, required): Orbital elements or state vector (`epoch_utc` optional, default J2000)
- `--propagation_time_s` (float, required): Propagation duration in seconds (up to 30 days)
- `--time_step_s` (float, default: 60.0): Integration time step (fixed-step RK4, at least 0.1 s)
- `--max_points` (int, default: 200): Number of states returned (2-5000), evenly spaced; every step is still integrated

Accuracy depends on the step: for a low Earth orbit a 10 s step is good to
about a metre per day, the 60 s default drifts by about 2 km per day, and steps
of several minutes are unusable. Earth only (its gravity and J2).

### calculate_ground_track
- `--orbital_state` (dict/JSON, required): Orbital state (elements or state vector, with `epoch_utc`)
- `--duration_s` (float, required): Ground track duration in seconds
- `--time_step_s` (float, default: 60.0): Time step for track points
- `--max_points` (int, default: 200): Number of track points returned (2-5000)

Longitude is geographic (east of Greenwich): Greenwich sidereal time at
`epoch_utc` and the Earth's rotation are accounted for, so the same orbit at a
different epoch lies over a different part of the Earth. Latitude is geocentric
and altitude is above the equatorial radius (spherical Earth).

### orbital_rendezvous_planning
- `--chaser_elements` (dict/JSON, required): Chaser spacecraft orbital elements
- `--target_elements` (dict/JSON, required): Target spacecraft orbital elements
- `--rendezvous_options` (dict/JSON, optional): Reserved; currently unused

The plan is the classical impulsive sequence: circularize an eccentric chaser,
wait for the Hohmann lead angle, Hohmann transfer to the target radius, then a
plane change for any inclination or RAAN difference (orbits of equal radius use
a phasing orbit). It reports each burn, `total_delta_v_ms`, `phasing_time_s`
(the wait) and `time_to_rendezvous_s`. The target is treated as circular and
motion is two-body about the Earth.
