"""Public examples, MCP schemas, discovery and numerical edge cases."""

import asyncio
import json
import math

import pytest
from jsonschema import validate

from aerospace_mcp.tools.agents import AEROSPACE_TOOLS
from aerospace_mcp.tools.core import calculate_distance
from aerospace_mcp.tools.units import convert_units
from scripts.export_catalog import ROOT, catalog


def test_published_contracts():
    published = json.loads((ROOT / "assets/catalog.json").read_text())
    live = asyncio.run(catalog())
    assert live == published, "Regenerate with python -m scripts.export_catalog"
    assert {t.name for t in AEROSPACE_TOOLS} == {
        t["name"] for t in live["tools"] if t["domain"] != "agents"
    }
    for tool in live["tools"] + live["discovery"]:
        validate(tool["example"], tool["inputSchema"])
    for tool in live["tools"]:
        for prop in tool["inputSchema"]["properties"].values():
            assert prop["description"]


def test_equatorial_antimeridian():
    distance = json.loads(calculate_distance(0, 179, 0, -179))
    arc = 6378137 * math.radians(2)
    assert distance["distance_nm"] == pytest.approx(arc / 1852, rel=1e-13)
    assert distance["initial_bearing_deg"] == 90


@pytest.mark.parametrize("value", [math.inf, -math.inf, math.nan])
def test_invalid_coordinates_and_units(value):
    assert "finite" in calculate_distance(1, value, 2, 3)
    assert "finite" in convert_units(value, "m", "km")


def test_absolute_zero_and_overflow():
    assert "absolute zero" in convert_units(-274, "c", "k")
    assert json.loads(convert_units(-459.67, "f", "k"))["result"] == pytest.approx(0)
    assert "finite" in convert_units(1e308, "km", "mm")


def test_cli_rejects_misspelled_and_invalid_inputs():
    from aerospace_mcp.cli import cmd_run, coerce_value

    with pytest.raises(SystemExit) as error:
        cmd_run("get_system_status", ["--typo", "100"])
    assert error.value.code != 0
    for raw, kind in [("nan", float), ("inf", float), ("maybe", bool)]:
        with pytest.raises(ValueError):
            coerce_value(raw, kind)


def test_batch_and_scalar_frame_validation():
    from aerospace_mcp.integrations.frames import (
        transform_frames,
        transform_frames_batch,
    )

    for point in ([91, 0, 0], [0, 0, math.inf], [math.nan, 0, 0]):
        for target in ("GEODETIC", "ECEF"):
            with pytest.raises(ValueError):
                transform_frames(point, "GEODETIC", target)
            with pytest.raises(ValueError):
                transform_frames_batch([point], "GEODETIC", target)
