---
name: aerodynamics
description: Analyze wing aerodynamics, airfoil polars, and stability derivatives
---

# Aerodynamics Analysis

Tools for wing aerodynamic analysis using the Vortex Lattice Method, airfoil polar generation, stability derivative calculations, and airfoil database lookup.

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
| `wing_vlm_analysis` | Vortex Lattice Method wing analysis (CL, CD, CM, L/D) |
| `airfoil_polar_analysis` | Generate airfoil polar data (CL, CD, CM vs alpha) |
| `calculate_stability_derivatives` | Calculate longitudinal stability derivatives |
| `get_airfoil_database` | List available airfoils and their data |

## CLI Examples

```bash
# Analyze a NACA 2412 airfoil
aerospace-mcp-cli run airfoil_polar_analysis --airfoil_name NACA2412 --reynolds_number 1000000

# NACA 0012 at a specific Mach number and chosen angles of attack
# (alpha_range_deg lists the angles themselves; it is not start/end/step)
aerospace-mcp-cli run airfoil_polar_analysis \
  --airfoil_name NACA0012 \
  --reynolds_number 500000 \
  --mach_number 0.3 \
  --alpha_range_deg '[-5, 0, 5, 10, 15]'

# VLM wing analysis
aerospace-mcp-cli run wing_vlm_analysis \
  --wing_config '{"span_m":10,"chord_root_m":2,"chord_tip_m":1,"sweep_deg":5,"dihedral_deg":3,"twist_deg":-2}' \
  --flight_conditions '{"alpha_deg_list":[0,2,4,6,8,10],"mach":0.2,"reynolds":1000000}'

# Stability derivatives at one angle of attack (alpha_deg, not a list)
aerospace-mcp-cli run calculate_stability_derivatives \
  --wing_config '{"span_m":10,"chord_root_m":2,"chord_tip_m":1}' \
  --flight_conditions '{"alpha_deg":5,"mach":0.2,"x_ref_mac":0.2}'

# Browse airfoil database
aerospace-mcp-cli run get_airfoil_database
```

## Programmatic Usage

```python
from aerospace_mcp.tools.aerodynamics import (
    airfoil_polar_analysis,
    wing_vlm_analysis,
    get_airfoil_database,
)

# Airfoil polar
result = airfoil_polar_analysis("NACA0012", reynolds_number=1e6)
print(result)

# Wing VLM analysis
result = wing_vlm_analysis(
    wing_config={"span_m": 10, "chord_root_m": 2, "chord_tip_m": 1},
    flight_conditions={"alpha_deg_list": [0, 5, 10], "mach": 0.2, "reynolds": 1e6},
)
print(result)
```

## Parameter Reference

### wing_vlm_analysis
- `--wing_config` (dict/JSON, required): Wing geometry — `span_m` (projected span), `chord_root_m`, `chord_tip_m`, `sweep_deg` (quarter chord), `dihedral_deg`, `twist_deg`, `airfoil_root`, `airfoil_tip`
- `--flight_conditions` (dict/JSON, required): `alpha_deg_list`, `mach` (< 0.9), `reynolds`, `x_ref_mac` (moment reference as a fraction of the MAC, default 0.25)
- `--analysis_options` (dict/JSON, optional): Reserved; currently unused

Unknown keys in `wing_config` or `flight_conditions` are rejected with an error
rather than silently replaced by defaults. The vortex-lattice solver runs only
when the optional AeroSandbox package is installed (`pip install
"aerospace-mcp[aircraft]"`); otherwise the tool uses a lifting-line / DATCOM
estimate (Helmbold-Diederich lift slope, span efficiency 0.85). The output's
`Method` line says which one ran.

### airfoil_polar_analysis
- `--airfoil_name` (str, required): Airfoil designation — a database name (`NACA0012`, `NACA2412`, `NACA4412`, `NACA6412`, `CLARKY`) or any NACA 4-digit name
- `--reynolds_number` (float, default: 1000000): Reynolds number
- `--mach_number` (float, default: 0.1): Mach number
- `--alpha_range_deg` (list[float]/JSON, optional): The angles of attack to evaluate, in degrees (a list of values such as `[-4, 0, 4, 8]`, not `[start, end, step]`); default -10 to 20 in 2 degree steps

### calculate_stability_derivatives
- `--wing_config` (dict/JSON, required): Wing geometry, same keys as `wing_vlm_analysis`
- `--flight_conditions` (dict/JSON, required): `alpha_deg` (a single angle, default 2), `mach` (default 0.2), `x_ref_mac` (moment reference, e.g. the CG, as a fraction of the MAC; default 0.25)

Wing-alone model: it returns `CL_alpha` and `CM_alpha` (per radian) with the
aerodynamic centre fixed at 0.25 MAC, so `CM_alpha = CL_alpha * (x_ref_mac -
0.25)` and is zero about the default reference. There is no tail, downwash,
neutral point or lateral derivative; `CL_alpha_dot` and `CM_alpha_dot` are null.

### get_airfoil_database
No parameters.
