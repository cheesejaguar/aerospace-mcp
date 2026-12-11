"""Core flight planning tools for the Aerospace MCP server.

Provides the fundamental flight planning capabilities including airport search,
route generation via great-circle calculations, distance computation, and
aircraft performance estimation using the OpenAP library.

WARNING: This module is for educational and research purposes only.
Do NOT use for real flight planning, navigation, or aircraft operations.
"""

import json
import logging
import math
from typing import Literal

from ..core import (
    OPENAP_AVAILABLE,
    AirportResolutionError,
    OpenAPError,
    PlanRequest,
    _airport_from_iata,
    _find_city_airports,
    _resolve_endpoint,
    estimates_openap,
    great_circle_points,
)

logger = logging.getLogger(__name__)


def search_airports(
    query: str,
    country: str | None = None,
    query_type: Literal["iata", "city", "auto"] = "auto",
) -> str:
    """Search for airports by IATA code or city name.

    Args:
        query: IATA code (e.g., 'SJC') or city name (e.g., 'San Jose')
        country: Optional ISO country code to filter by (e.g., 'US', 'JP')
        query_type: Type of query - 'iata' for IATA codes, 'city' for city names, 'auto' to detect

    Returns:
        Formatted string with airport information

    Raises:
        No exceptions are raised directly; errors are returned as formatted strings.
    """
    query = query.strip()
    if not query:
        return "Error: Query parameter is required"

    results = []

    # Auto-detect query type: if the query is exactly 3 alphabetic characters,
    # it matches the IATA code format (e.g., "SFO", "NRT"); otherwise treat as
    # a city name search.
    if query_type == "auto":
        query_type = "iata" if len(query) == 3 and query.isalpha() else "city"

    try:
        if query_type == "iata":
            # Search by IATA code
            airport = _airport_from_iata(query)
            if airport:
                results = [airport]
        else:
            # Search by city name
            results = _find_city_airports(query, country)

        if not results:
            message = f"No airports found for {query_type} '{query}'"
            if country:
                message += f" in country '{country}'"
            return message

        # Format results
        response_lines = [f"Found {len(results)} airport(s):"]
        for airport in results:
            line = f"• {airport.iata} ({airport.icao}) - {airport.name}"
            line += f"\n  City: {airport.city}, {airport.country}"
            line += f"\n  Coordinates: {airport.lat:.4f}, {airport.lon:.4f}"
            if airport.tz:
                line += f"\n  Timezone: {airport.tz}"
            response_lines.append(line)

        return "\n\n".join(response_lines)

    except Exception as e:
        return f"Search error: {str(e)}"


def plan_flight(
    departure: dict,
    arrival: dict,
    aircraft: dict | None = None,
    route_options: dict | None = None,
    wind: dict | None = None,
) -> str:
    """Plan a flight route between two airports with performance estimates.

    Args:
        departure: Dict with departure info (city, country, iata)
        arrival: Dict with arrival info (city, country, iata)
        aircraft: Optional aircraft config with ``ac_type`` (default "A320"),
            ``cruise_alt_ft``, ``mass_kg`` and ``route_step_km``
        route_options: Optional route options; ``step_km`` sets the polyline
            spacing when ``aircraft.route_step_km`` is not given
        wind: Optional constant-wind model for cruise estimates, as a dict
            with ``wind_speed_kts`` (float) and ``wind_direction_deg``
            (float, meteorological convention: direction the wind blows
            FROM, 0 = north).  The headwind component along the route's
            initial bearing adjusts cruise ground speed, time, and fuel.
            Omit for the default zero-wind baseline.

    Returns:
        JSON string with flight plan details including departure/arrival airports,
        route waypoints, distances, and optional performance estimates.

    Raises:
        No exceptions are raised directly; errors are returned as formatted strings.
        Internally catches AirportResolutionError and OpenAPError.
    """
    try:
        departure = departure or {}
        arrival = arrival or {}
        aircraft = aircraft or {}
        route_options = route_options or {}

        # Build request object.  An endpoint may be given by IATA code only;
        # the code then doubles as the (unused) city label.
        request_data: dict = {
            "depart_city": departure.get("city") or departure.get("iata") or "",
            "arrive_city": arrival.get("city") or arrival.get("iata") or "",
        }

        # Add optional fields
        if departure.get("country"):
            request_data["depart_country"] = departure["country"]
        if arrival.get("country"):
            request_data["arrive_country"] = arrival["country"]
        if departure.get("iata"):
            request_data["prefer_depart_iata"] = departure["iata"]
        if arrival.get("iata"):
            request_data["prefer_arrive_iata"] = arrival["iata"]

        # Aircraft options: copy every supported key that was supplied (even
        # without ac_type), then default the type separately.
        request_data["ac_type"] = aircraft.get("ac_type") or "A320"
        for key in ("cruise_alt_ft", "mass_kg", "route_step_km"):
            if aircraft.get(key) is not None:
                request_data[key] = aircraft[key]
        # route_options.step_km is the advertised way to set the polyline
        # spacing; aircraft.route_step_km wins if both are given.
        step_km = route_options.get("step_km", route_options.get("route_step_km"))
        if step_km is not None and "route_step_km" not in request_data:
            request_data["route_step_km"] = step_km

        # Create and validate request
        try:
            request = PlanRequest(**request_data)
        except Exception as e:
            return f"Invalid request: {str(e)}"

        # Resolve airports
        try:
            depart_airport = _resolve_endpoint(
                request.depart_city,
                request.depart_country,
                request.prefer_depart_iata,
                role="departure",
            )
            arrive_airport = _resolve_endpoint(
                request.arrive_city,
                request.arrive_country,
                request.prefer_arrive_iata,
                role="arrival",
            )
        except AirportResolutionError as e:
            return f"Airport resolution error: {str(e)}"

        # Compare the *resolved* airports: the same city name in two
        # countries is a valid trip, the same airport twice is not.
        if depart_airport.iata == arrive_airport.iata:
            return (
                "Invalid request: departure and arrival both resolve to "
                f"{depart_airport.iata} ({depart_airport.name}); please specify "
                "different airports."
            )

        # Calculate route - great_circle_points returns (list[tuple], distance_km)
        from geographiclib.geodesic import Geodesic

        points_list, distance_km = great_circle_points(
            depart_airport.lat,
            depart_airport.lon,
            arrive_airport.lat,
            arrive_airport.lon,
            step_km=request.route_step_km,
        )

        # Calculate bearings using geodesic
        g = Geodesic.WGS84.Inverse(
            depart_airport.lat,
            depart_airport.lon,
            arrive_airport.lat,
            arrive_airport.lon,
        )
        # geographiclib azimuths are in (-180, 180]; report compass bearings.
        initial_bearing = g["azi1"] % 360.0
        final_bearing = g["azi2"] % 360.0

        # Convert to nautical miles (1 km = 0.539957 NM, per ICAO definition)
        NM_PER_KM = 0.539956803  # nautical miles per kilometer
        distance_nm = distance_km * NM_PER_KM

        # Build response
        response = {
            "departure": {
                "airport": {
                    "iata": depart_airport.iata,
                    "icao": depart_airport.icao,
                    "name": depart_airport.name,
                    "city": depart_airport.city,
                    "country": depart_airport.country,
                    "coordinates": {
                        "lat": depart_airport.lat,
                        "lon": depart_airport.lon,
                    },
                }
            },
            "arrival": {
                "airport": {
                    "iata": arrive_airport.iata,
                    "icao": arrive_airport.icao,
                    "name": arrive_airport.name,
                    "city": arrive_airport.city,
                    "country": arrive_airport.country,
                    "coordinates": {
                        "lat": arrive_airport.lat,
                        "lon": arrive_airport.lon,
                    },
                }
            },
            "route": {
                "distance_km": distance_km,
                "distance_nm": distance_nm,
                "initial_bearing_deg": initial_bearing,
                "final_bearing_deg": final_bearing,
                "points": [{"lat": p[0], "lon": p[1]} for p in points_list],
            },
        }

        # Wind: project the supplied constant wind onto the route's initial
        # bearing to get the average cruise headwind component.
        # Meteorological convention: wind_direction_deg is the direction the
        # wind blows FROM, so a wind from dead ahead (direction == bearing)
        # is a pure headwind: headwind = speed * cos(direction - bearing).
        headwind_kts = 0.0
        if wind:
            import math

            wind_speed = float(wind.get("wind_speed_kts", 0.0) or 0.0)
            wind_dir = float(wind.get("wind_direction_deg", 0.0) or 0.0)
            headwind_kts = wind_speed * math.cos(
                math.radians(wind_dir - initial_bearing)
            )
            response["wind"] = {
                "wind_speed_kts": wind_speed,
                "wind_direction_deg": wind_dir,
                "headwind_component_kts": headwind_kts,
            }

        # Add performance estimates if available
        if request.ac_type and OPENAP_AVAILABLE:
            try:
                performance, engine_name = estimates_openap(
                    request.ac_type,
                    request.cruise_alt_ft,
                    request.mass_kg,
                    distance_km,
                    headwind_kts=headwind_kts,
                )
                response["performance"] = performance
                response["engine"] = engine_name
            except OpenAPError as e:
                response["performance_note"] = (
                    f"Performance estimation failed: {str(e)}"
                )
        elif request.ac_type:
            response["performance_note"] = (
                f"OpenAP not available - no performance estimates for {request.ac_type}"
            )

        return json.dumps(response, indent=2)

    except Exception as e:
        logger.error(f"Flight planning error: {str(e)}", exc_info=True)
        return f"Flight planning error: {str(e)}"


def calculate_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> str:
    """Calculate great circle distance between two points.

    Args:
        lat1: Latitude of first point in degrees
        lon1: Longitude of first point in degrees
        lat2: Latitude of second point in degrees
        lon2: Longitude of second point in degrees

    Returns:
        JSON string with distance in km and NM, plus initial/final bearings.

    Raises:
        No exceptions are raised directly; errors are returned as formatted strings.
    """
    try:
        from geographiclib.geodesic import Geodesic

        # Out-of-range latitudes used to surface as "cannot convert float
        # NaN to integer" from deep inside the polyline sampler.
        for name, lat in (("lat1", lat1), ("lat2", lat2)):
            if not -90.0 <= float(lat) <= 90.0:
                raise ValueError(f"{name} must be between -90 and 90 degrees")

        # Calculate great circle route - returns (list[tuple], distance_km)
        _, distance_km = great_circle_points(
            lat1, lon1, lat2, lon2, step_km=1000000
        )  # Single segment

        # Calculate bearings
        g = Geodesic.WGS84.Inverse(lat1, lon1, lat2, lon2)
        # geographiclib azimuths are in (-180, 180]; report compass bearings
        # (0-360, clockwise from true north), the convention wind directions
        # use elsewhere in these tools.
        initial_bearing = g["azi1"] % 360.0
        final_bearing = g["azi2"] % 360.0

        # Convert to nautical miles
        NM_PER_KM = 0.539956803
        distance_nm = distance_km * NM_PER_KM

        return json.dumps(
            {
                "distance_km": distance_km,
                "distance_nm": distance_nm,
                "initial_bearing_deg": initial_bearing,
                "final_bearing_deg": final_bearing,
                "coordinates": {
                    "start": {"lat": lat1, "lon": lon1},
                    "end": {"lat": lat2, "lon": lon2},
                },
            },
            indent=2,
        )

    except Exception as e:
        return f"Distance calculation error: {str(e)}"


def get_aircraft_performance(
    aircraft_type: str, distance_km: float, cruise_altitude_ft: float = 35000
) -> str:
    """Get performance estimates for an aircraft type (requires OpenAP).

    Args:
        aircraft_type: ICAO aircraft type code (e.g., 'A320', 'B737')
        distance_km: Flight distance in kilometers (>= 0)
        cruise_altitude_ft: Cruise altitude in feet (8000-45000, the same
            range plan_flight accepts). Below the CAS/Mach crossover (about
            30,000 ft) cruise is flown at the climb schedule's CAS rather
            than at the cruise Mach.

    Returns:
        JSON string with performance estimates or error message.

    Raises:
        No exceptions are raised directly; errors are returned as formatted strings.
        Internally catches OpenAPError for unsupported aircraft types.
    """
    if not OPENAP_AVAILABLE:
        return "OpenAP library is not available. Install with: pip install openap"

    try:
        # A negative distance used to return negative time and fuel, and
        # altitudes outside the modelled range a normal-looking result.
        if not (math.isfinite(distance_km) and distance_km >= 0):
            return "Performance estimation error: distance_km must be >= 0"
        if not (
            math.isfinite(cruise_altitude_ft) and 8000 <= cruise_altitude_ft <= 45000
        ):
            return (
                "Performance estimation error: cruise_altitude_ft must be "
                "between 8000 and 45000"
            )

        # estimates_openap signature: (ac_type, cruise_alt_ft, mass_kg, route_dist_km)
        # returns: (dict, engine_name_str)
        performance, engine_name = estimates_openap(
            aircraft_type,
            int(cruise_altitude_ft),
            None,  # mass_kg - will use default 85% MTOW
            distance_km,
        )
        result = {"performance": performance, "engine": engine_name}
        return json.dumps(result, indent=2)
    except OpenAPError as e:
        return f"Performance estimation error: {str(e)}"
    except Exception as e:
        return f"Unexpected error: {str(e)}"


def get_system_status() -> str:
    """Get system status and capabilities.

    Returns:
        JSON string with system status information
    """
    status = {
        "system": "Aerospace MCP Server",
        "version": "0.1.0",
        "status": "operational",
        "capabilities": {
            "airport_search": True,
            "flight_planning": True,
            "great_circle_distance": True,
            "openap_performance": OPENAP_AVAILABLE,
        },
        "optional_features": {
            "openap_available": OPENAP_AVAILABLE,
        },
    }

    if OPENAP_AVAILABLE:
        # Every type in OpenAP's property database is plannable: types
        # without their own kinematic/fuel model fall back to OpenAP's
        # closest synonym (A20N -> A320, B38M -> B737, ...).
        try:
            from ..core import prop

            supported = ", ".join(
                sorted(str(a).upper() for a in prop.available_aircraft())
            )
        except Exception:
            supported = "see get_aircraft_database"
        status["openap_info"] = {
            "description": "OpenAP aircraft performance modeling available",
            "supported_aircraft": supported,
            "note": "Types without a dedicated OpenAP model use its closest synonym",
        }
    else:
        status["openap_info"] = {
            "description": "OpenAP not available - install with: pip install openap",
            "note": "Flight planning will work without performance estimates",
        }

    return json.dumps(status, indent=2)


def plan_multi_leg_flight(
    waypoints: list[dict],
    aircraft: dict | None = None,
) -> str:
    """Plan a multi-leg journey through 2-10 waypoints with aggregated totals.

    Each consecutive pair of waypoints becomes one flight leg, planned with
    the same airport resolution, great-circle routing, and OpenAP
    performance estimation as plan_flight.  The response includes per-leg
    details plus total distance, time, and fuel across the journey.

    Args:
        waypoints: Ordered list of 2-10 waypoint dicts, each with keys
            ``city`` (e.g. "Tokyo"), optional ``country`` (ISO alpha-2,
            e.g. "JP"), and optional ``iata`` (forces a specific airport,
            e.g. "NRT").
        aircraft: Optional aircraft config dict with ``ac_type`` (ICAO
            designator, default "A320"), ``cruise_alt_ft`` (default 35000),
            ``mass_kg``, and ``route_step_km`` (default 25).

    Returns:
        JSON string with ``legs`` (per-leg airports, distance, estimates)
        and ``totals`` (aggregate distance/time/fuel), or an error message.

    Raises:
        No exceptions are raised directly; errors are returned as formatted strings.
    """
    from ..core import plan_multi_leg

    try:
        aircraft = aircraft or {}
        # Explicit None means "use the default"; bounds are validated by
        # plan_multi_leg against the same limits as plan_flight.
        cruise_alt_ft = aircraft.get("cruise_alt_ft")
        route_step_km = aircraft.get("route_step_km")
        result = plan_multi_leg(
            waypoints,
            ac_type=aircraft.get("ac_type") or "A320",
            cruise_alt_ft=35000 if cruise_alt_ft is None else cruise_alt_ft,
            mass_kg=aircraft.get("mass_kg"),
            route_step_km=25.0 if route_step_km is None else route_step_km,
        )
        return json.dumps(result, indent=2)
    except AirportResolutionError as e:
        return f"Airport resolution error: {str(e)}"
    except OpenAPError as e:
        return f"Performance estimation error: {str(e)}"
    except Exception as e:
        logger.error(f"Multi-leg planning error: {str(e)}", exc_info=True)
        return f"Multi-leg planning error: {str(e)}"


def get_aircraft_database(search: str | None = None) -> str:
    """Browse or search the OpenAP aircraft performance database.

    Lists the aircraft types supported by OpenAP (used by plan_flight and
    get_aircraft_performance).  With an exact type match, returns key
    properties for that aircraft (MTOW, engine, wing area, cruise data).

    Args:
        search: Optional filter.  A substring (e.g. "a3") lists matching
            type codes; an exact ICAO type (e.g. "A320") returns that
            aircraft's properties.  Omit to list all supported types.

    Returns:
        JSON string with matching aircraft types and, for exact matches,
        detailed properties -- or an error message if OpenAP is missing.

    Raises:
        No exceptions are raised directly; errors are returned as formatted strings.
    """
    if not OPENAP_AVAILABLE:
        return "OpenAP library is not available. Install with: pip install openap"

    try:
        from ..core import prop

        # OpenAP's list API has varied across versions; fall back gracefully.
        available: list[str] = []
        if hasattr(prop, "available_aircraft"):
            available = sorted(str(a).upper() for a in prop.available_aircraft())

        result: dict = {"total_aircraft": len(available)}

        if search:
            needle = search.strip().upper()
            matches = [a for a in available if needle in a]
            result["search"] = search
            result["matches"] = matches

            # Exact match (or unique result): include detailed properties.
            exact = needle if needle in available else None
            if exact is None and len(matches) == 1:
                exact = matches[0]
            if exact or not available:
                try:
                    ac = prop.aircraft(exact or needle, use_synonym=True)
                    limits = ac.get("limits") or {}
                    result["aircraft"] = {
                        "type": exact or needle,
                        "mtow_kg": limits.get("MTOW") or ac.get("mtow"),
                        "oew_kg": limits.get("OEW") or ac.get("oew"),
                        "mfc_kg": limits.get("MFC"),
                        "engine": (ac.get("engine") or {}).get("default"),
                        "wing_area_m2": (ac.get("wing") or {}).get("area"),
                        "wing_span_m": (ac.get("wing") or {}).get("span"),
                        "cruise_mach": (ac.get("cruise") or {}).get("mach"),
                        "cruise_height_m": (ac.get("cruise") or {}).get("height"),
                    }
                except Exception as e:
                    if not matches:
                        return (
                            f"No aircraft matching '{search}' in the OpenAP "
                            f"database ({e})"
                        )
        else:
            result["aircraft_types"] = available

        return json.dumps(result, indent=2)
    except Exception as e:
        return f"Aircraft database error: {str(e)}"
