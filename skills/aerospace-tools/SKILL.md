---
name: aerospace-tools
description: Discover, search, and explore all 47 aerospace-mcp tools across 11 domains
---

# Aerospace Tool Discovery

Meta-skill for discovering and searching across all 47 aerospace-mcp tools organized into 11 domains. Use this when unsure which tool to use for a given task.

## Choosing and verifying a calculation

1. When the client supports deferred tools, keep only `list_tool_categories` and `search_aerospace_tools` loaded initially. Use text search with `max_results=3` and a category when known. Inspect the selected tool’s input schema before calling it.
2. Use the connected server’s schema for the installed version. The [web catalog](https://aeroastro.org/assets/catalog.json) includes examples for the site version. Check units and coordinate frames before chaining results. A circular orbit radius includes the central body radius. Supply an explicit UTC epoch for inertial transforms.
3. Batch altitude and RPM sweeps where supported. For orbit propagation and ground tracks, start with `max_points=20` to limit returned samples. Choose integration time steps for accuracy independently.
4. Check for text errors, JSON error fields, partial results and model warnings. Preserve the units, assumptions, epoch and precision when reporting values. Do not use estimates for operational navigation or dispatch.
5. Use the deterministic tools directly for calculations. The two optional AI helpers send inputs to a configured provider and are unnecessary for search.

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

## Tool Categories

| Category | Tools | Description |
|----------|-------|-------------|
| core | 8 | Flight planning, airport search, distances, system status |
| atmosphere | 2 | ISA atmosphere profiles, wind models |
| frames | 3 | Coordinate frame transformations (ECEF, ECI, geodetic) |
| aerodynamics | 4 | Wing VLM analysis, airfoil polars, stability derivatives |
| propellers | 3 | Propeller BEMT, UAV energy estimation |
| rockets | 3 | 3DOF trajectory, sizing, launch angle optimization |
| orbits | 7 | Hohmann transfers, Lambert problem, orbit propagation, ground tracks |
| gnc | 2 | Kalman filters, LQR controller design |
| performance | 7 | Density altitude, airspeeds, stall, W&B, takeoff/landing, fuel |
| optimization | 6 | Thrust profiles, sensitivity, GA, PSO, porkchop plots, Monte Carlo |
| agents | 2 | LLM-assisted tool selection and data formatting |

## CLI Examples

```bash
# List all available tools
aerospace-mcp-cli list

# List tools in a specific category
aerospace-mcp-cli list --category orbits
aerospace-mcp-cli list --category performance

# Search for tools by keyword
aerospace-mcp-cli search "fuel"
aerospace-mcp-cli search "orbit transfer"
aerospace-mcp-cli search "trajectory" --category rockets

# Get detailed info about a specific tool
aerospace-mcp-cli info hohmann_transfer
aerospace-mcp-cli info takeoff_performance
aerospace-mcp-cli info search_airports

# Run the tool search/discovery tools directly
aerospace-mcp-cli run search_aerospace_tools --query "trajectory optimization"
aerospace-mcp-cli run search_aerospace_tools --query ".*orbit.*" --category orbits
aerospace-mcp-cli run list_tool_categories
```

## Programmatic Usage

```python
from aerospace_mcp.tools.tool_search import search_aerospace_tools, list_tool_categories

# Search for tools matching a query
result = search_aerospace_tools("orbital mechanics")
print(result)

# Search with regex
result = search_aerospace_tools(".*fuel.*", search_type="regex")
print(result)

# List all categories
categories = list_tool_categories()
print(categories)
```

## Using the CLI

The `aerospace-mcp-cli` command provides four subcommands:

### `list` — Browse available tools
```bash
aerospace-mcp-cli list                    # All 47 tools
aerospace-mcp-cli list -c core            # Only core tools
```

### `search` — Find tools by keyword
```bash
aerospace-mcp-cli search "distance"       # Text search
aerospace-mcp-cli search "fuel" -n 10     # Up to 10 results
```

### `info` — Tool parameter details
```bash
aerospace-mcp-cli info calculate_distance # Shows params, types, defaults
```

### `run` — Execute a tool
```bash
# Simple scalar args
aerospace-mcp-cli run hohmann_transfer --r1_m 6778000 --r2_m 42164000

# JSON dict/list args
aerospace-mcp-cli run plan_flight \
  --departure '{"city":"London","iata":"LHR"}' \
  --arrival '{"city":"New York","iata":"JFK"}'

# No-arg tools
aerospace-mcp-cli run get_system_status
```

## Parameter Reference

### search_aerospace_tools
- `--query` (str, required): Search query — text or regex pattern (e.g., `".*orbit.*"`)
- `--search_type` (one of: regex, text, auto; default: auto)
- `--max_results` (int, default: 5): Maximum results to return (max 10)
- `--category` (str, optional): Filter by category name

### list_tool_categories
No parameters. Returns all categories with tool counts.
