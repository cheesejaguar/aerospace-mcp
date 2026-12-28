# Aerospace MCP engineering audit

Reviewed against upstream commit `b2f7d92`. The website covers 47 domain tools. The MCP server also exposes two discovery calls. The public [catalog](assets/catalog.json) contains their input schemas and examples. This is a software verification record for research use. It does not establish operational accuracy, airworthiness or compliance with flight rules.

## What changed

- **Discovery.** Comparing all top-level argument sets found 15 entries with obsolete names and another six with omissions only. All 21 now match. Removed the expected-failure exemptions and enforce equality in both directions. Parameter descriptions and read-only hints are served through MCP. The two optional AI helpers are marked as external.
- **Agent workflow.** The optional model selector used a partial list of 10 tools. It now sees the 45 non-helper domain tools and receives only names and descriptions for selection. Formatting uses the chosen function signature, checks argument binding and keeps user data in the user message. Binding checks keys and required arguments. Nested dictionary contents still require tool-specific validation.
- **Numeric behavior.** Distance uses a single WGS84 inverse solution and the exact 1,852 m nautical mile. Unit conversions reject nonfinite results, overflow and temperatures below absolute zero. Batch coordinate transforms check finiteness, and latitude checks also apply to identity transforms. The CLI rejects unknown parameters, nonfinite scalar floats and unrecognized boolean spellings.
- **Publication.** The static explorer uses the MCP client schema and smoke fixtures. A test checks the exported JSON against the running server and validates every example. All 47 displayed MCP calls and all 47 Bash examples were compared with the fixtures after parsing. The page does not execute a server or collect credentials. Its install commands target the published packages, so local changes require a release to reach installed clients.

## Evidence and limits

Every registered call has a case in [the smoke suite](tests/test_tool_smoke.py). The 45 non-helper domain calls and both discovery calls were exercised directly. The two optional model helpers were tested disabled and with provider doubles. No live model response was verified. End-to-end smoke coverage checks the interface and representative output. Independent numerical checks cover selected models.

| Domain | Calls | Evidence and interpretation |
| --- | ---: | --- |
| Flight planning and utilities | 8 | GeographicLib reference route gave 8,294.8293 km. An equatorial date-line case checks distance from the WGS84 radius. 100 kt gave 51.44444 m/s. OpenAP uses substitute drag polars for some aircraft. Constant wind and route estimates omit operational constraints. Unit conversion treats Mach as ISA sea level. |
| Orbital mechanics | 7 | Radii 6,778 and 42,164 km gave 3,854.009 m/s total delta-v and 19,048.403 s transfer time. Curtis example 5.2 gave departure velocity (−5992.495, 1925.367, 3245.638) m/s within 0.5 m/s per component. Element round trips, J2 propagation and ground-track timing have regression coverage. Hohmann assumes coplanar circular orbits. |
| Rockets | 3 | Regression tests cover burn timing, geometry, sizing margin and angle objectives. Results depend on the supplied thrust curve, drag and atmospheric assumptions. No flight-test calibration was performed. |
| Aerodynamics | 4 | Wing geometry, lift, drag, stall and stability tests include the built-in approximations. AeroSandbox availability changes the model path. Post-stall and wing-only predictions require independent validation. |
| Atmosphere | 2 | US Standard Atmosphere 1976 check at 11 km geometric altitude uses 216.774 K and 22,700 Pa. Power-law wind is normalized at 10 m. Neither model supplies observed weather. |
| Coordinate frames | 3 | WGS84 axes, poles, round trips, epoch and batch checks. Astropy could not refresh IERS tables due to TLS verification errors. Some epochs used approximate polar motion or UT1. Refresh trusted IERS data before precision work. The manual inertial transform omits nutation and polar motion. |
| Aircraft performance | 7 | ISA inversion, airspeed, stall relation, loading and reserve tests. Takeoff, landing and fuel estimates depend on simplified assumptions. Use approved aircraft data and current regulations for operations. |
| Propellers | 3 | Momentum-theory efficiency bounds, thrust, torque and energy checks. Planform, blade polars and motor efficiencies limit transfer to real hardware. |
| Optimization | 6 | Impulse conservation, bound behavior, objective comparison, sensitivity and sampling tests. Stochastic searches do not guarantee a global optimum. Record seeds and evaluate convergence. |
| Guidance and control | 2 | Double-integrator LQR gain checked against (1, √3). Kalman fixture recovers velocity (1, 2) within 0.01 per component. Check observability, model and noise assumptions for new systems. |
| AI helpers | 2 | Mocked selection, formatting, settings and failures. Verify provider configuration and returned values before use. |
| Additional discovery | 2 | Search, category counts, parameter parity and MCP registration checks. |

## Reproduce

With uv and Rust available, run from the repository root.

```sh
uv sync --frozen --extra dev --extra atmosphere --extra space --extra aircraft
.venv/bin/python -m scripts.export_catalog
.venv/bin/python -m pytest -o addopts='' -q -rs
git diff -- assets/catalog.json
```

Serve `index.html` and `assets/` over HTTP. The site uses native browser modules. No JavaScript build step is required. For production, retain the existing CNAME. The orbital marker is illustrative. It does not track the ISS.

The Python 3.12 run used the locked packages. 1,181 tests passed and the two live AI tests were skipped. Review warnings for IERS coverage, substitute OpenAP models and a NumPy binary-size warning from an optional compiled dependency. Recheck on the intended deployment platform before release. The [public contract tests](tests/test_public_catalog.py) and [schema tests](tests/test_tool_schema_contracts.py) guard future changes.
