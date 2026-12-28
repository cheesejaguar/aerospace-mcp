"""Agent tools for helping users interact with aerospace-mcp tools effectively.

Provides LLM-powered assistant tools that help users:
- Select the most appropriate aerospace-mcp tool for a given task.
- Format input data correctly for a specific tool's expected schema.

These tools use a configurable LLM via LiteLLM and require:
- LLM_TOOLS_ENABLED=true environment variable to be set.
- OPENAI_API_KEY environment variable for API authentication.

WARNING: This module is for educational and research purposes only.
Do NOT use for real flight planning, navigation, or aircraft operations.
"""

import importlib.util
import json
import logging
import os
from typing import Any

from pydantic import BaseModel

from .tool_search import TOOL_REGISTRY

logger = logging.getLogger(__name__)

# Check if LLM tools are enabled via environment variable
LLM_TOOLS_ENABLED = os.environ.get("LLM_TOOLS_ENABLED", "false").lower() == "true"

# LiteLLM takes ~2.5 s to import -- over half of the MCP server's startup --
# and the agent tools are disabled by default, so it is imported on first
# use by _get_litellm(). Tests replace this attribute with a stub.
litellm: Any = None

# LiteLLM (~200 MB installed) is an optional extra so the default install,
# including `uvx aerospace-mcp`, stays small; only these tools need it.
LITELLM_INSTALL_HINT = (
    "LiteLLM is not installed. Install the 'llm' extra: "
    "pip install 'aerospace-mcp[llm]', or run the server with "
    "uvx --from 'aerospace-mcp[llm]' aerospace-mcp"
)


def _get_litellm() -> Any:
    """Import and configure LiteLLM on first use (or return the stub set)."""
    global litellm
    if litellm is None:
        try:
            import litellm as _litellm
        except ImportError as exc:
            raise ImportError(LITELLM_INSTALL_HINT) from exc

        # Configure LiteLLM for agentic tool calls
        _litellm.set_verbose = False
        litellm = _litellm
    return litellm


# Model used for agentic tool calls. Allow deployments to select any model
# supported by LiteLLM while defaulting to OpenAI's flagship model ID.
_AGENT_MODEL = os.environ.get("LLM_MODEL", "gpt-5.6-sol")

# Log status of LLM tools
if not LLM_TOOLS_ENABLED:
    logger.info("LLM tools disabled via LLM_TOOLS_ENABLED environment variable.")
else:
    if importlib.util.find_spec("litellm") is None:
        logger.warning("LLM_TOOLS_ENABLED=true but %s", LITELLM_INSTALL_HINT)
    if "OPENAI_API_KEY" not in os.environ:
        logger.warning(
            "LLM_TOOLS_ENABLED=true but OPENAI_API_KEY not set. Agent tools will not function without it."
        )


class ToolReference(BaseModel):
    """Reference to an aerospace-mcp tool with its schema."""

    name: str
    description: str
    parameters: dict[str, Any]
    examples: list[str] = []


# Only examples are hand-written. Parameter names come from discovery.
_EXAMPLES = {
    "search_airports": [
        'search_airports("SFO")',
        'search_airports("London", "GB")',
        'search_airports("Tokyo")',
    ],
    "plan_flight": [
        'plan_flight({"city": "San Francisco"}, {"city": "New York"}, {"ac_type": "A320", "cruise_alt_ft": 37000}, {})',
        'plan_flight({"city": "London", "iata": "LHR"}, {"city": "Dubai", "iata": "DXB"}, {"ac_type": "B77W", "cruise_alt_ft": 39000, "mass_kg": 220000}, {"step_km": 50.0})',
    ],
    "calculate_distance": [
        "calculate_distance(40.6413, -73.7781, 33.9416, -118.4085)",
        "calculate_distance(49.0097, 2.5479, 35.7647, 140.3864)",
    ],
    "get_aircraft_performance": [
        'get_aircraft_performance("A320", 2500.0, 37000)',
        'get_aircraft_performance("B77W", 5500.0, 39000)',
    ],
    "get_atmosphere_profile": [
        "get_atmosphere_profile([0, 1000, 5000, 10000])",
        'get_atmosphere_profile([0, 20000, 50000, 80000], "COESA")',
    ],
    "wind_model_simple": [
        "wind_model_simple([10, 100, 500, 1000], 10.0)",
        'wind_model_simple([10, 200, 1000, 3000], 15.0, 270.0, "power_law", 0.05)',
    ],
    "elements_to_state_vector": [
        'elements_to_state_vector({"semi_major_axis_m": 6793000, "eccentricity": 0.001, "inclination_deg": 51.6, "raan_deg": 0.0, "arg_periapsis_deg": 0.0, "true_anomaly_deg": 0.0, "epoch_utc": "2024-01-01T12:00:00"})'
    ],
    "propagate_orbit_j2": [
        'propagate_orbit_j2({"semi_major_axis_m": 6793000, "eccentricity": 0.001, "inclination_deg": 51.6, "raan_deg": 0.0, "arg_periapsis_deg": 0.0, "true_anomaly_deg": 0.0, "epoch_utc": "2024-01-01T12:00:00"}, 86400, 600)'
    ],
    "hohmann_transfer": [
        "hohmann_transfer(6778000, 42164000)",
        "hohmann_transfer(6578000, 6793000)",
    ],
    "rocket_3dof_trajectory": [
        'rocket_3dof_trajectory({"dry_mass_kg": 20, "propellant_mass_kg": 80, "diameter_m": 0.2, "length_m": 3.0, "cd": 0.4, "thrust_curve": [[0, 4000], [8, 4000], [8.1, 0]]}, {"launch_angle_deg": 85}, {"dt_s": 0.05})'
    ],
}
AEROSPACE_TOOLS = [
    ToolReference(
        name=t.name,
        description=t.description,
        parameters=t.parameters,
        examples=_EXAMPLES.get(t.name, []),
    )
    for t in TOOL_REGISTRY
    if t.category != "agents"
]


def format_data_for_tool(
    tool_name: str, user_requirements: str, raw_data: str = ""
) -> str:
    """
    Help format data in the correct format for a specific aerospace-mcp tool.

    Uses the configured LLM to analyze the user's requirements and raw data, then provides
    the correctly formatted parameters for the specified tool.

    Args:
        tool_name: Name of the aerospace-mcp tool to format data for
        user_requirements: Description of what the user wants to accomplish
        raw_data: Any raw data that needs to be formatted (optional)

    Returns:
        Formatted JSON string with the correct parameters for the tool,
        or a JSON error object if the tool is not found or LLM call fails.

    Raises:
        No exceptions are raised directly; errors are returned as formatted strings
        or JSON error objects.
    """
    # Check if LLM tools are enabled
    if not LLM_TOOLS_ENABLED:
        return "Error: LLM agent tools are disabled. Set LLM_TOOLS_ENABLED=true to enable them."

    # Find the tool reference first
    tool_ref = None
    for tool in AEROSPACE_TOOLS:
        if tool.name == tool_name:
            tool_ref = tool
            break

    if not tool_ref:
        available_tools = [t.name for t in AEROSPACE_TOOLS]
        return f"Error: Tool '{tool_name}' not found. Available tools: {', '.join(available_tools)}"

    if "OPENAI_API_KEY" not in os.environ:
        return "Error: OPENAI_API_KEY environment variable not set. Cannot use agent tools."

    import inspect

    from .registry import ALL_TOOLS

    signature = inspect.signature(ALL_TOOLS[tool_name])
    # Build the formatting prompt
    system_prompt = f"""You are a data formatting assistant for aerospace-mcp tools. Your job is to help format data correctly for the '{tool_name}' tool.

Tool Information:
- Name: {tool_ref.name}
- Description: {tool_ref.description}
- Signature: {signature}
- Parameters: {json.dumps(tool_ref.parameters, indent=2)}
- Examples: {json.dumps(tool_ref.examples, indent=2)}

Please provide ONLY a valid JSON object with the correctly formatted parameters for this tool. Do not include any explanation or additional text - just the JSON object that can be directly used as input to the tool.

If the user's requirements are unclear or insufficient data is provided, return a JSON object with an "error" field explaining what additional information is needed."""

    try:
        # Call the configured model via LiteLLM
        response = _get_litellm().completion(
            model=_AGENT_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": f"Format data for {tool_name}: {user_requirements}\nRaw Data (if provided): {raw_data}",
                },
            ],
            temperature=0.1,
            max_tokens=1000,
        )

        formatted_result = response.choices[0].message.content.strip()

        # Validate it's valid JSON
        try:
            params = json.loads(formatted_result)
            if not isinstance(params, dict):
                return json.dumps({"error": "Expected a JSON object"})
            if "error" not in params:
                signature.bind(**params)
            return formatted_result
        except json.JSONDecodeError:
            return json.dumps(
                {
                    "error": "Failed to generate valid JSON format. "
                    f"Raw response: {formatted_result}"
                }
            )

    except Exception as e:
        return json.dumps({"error": f"Failed to format data: {e}"})


def select_aerospace_tool(user_task: str, user_context: str = "") -> str:
    """
    Help select the most appropriate aerospace-mcp tool for a given task.

    Uses the configured LLM to analyze the user's task and recommend the best tool(s)
    along with guidance on how to use them.

    Args:
        user_task: Description of what the user wants to accomplish
        user_context: Additional context about the user's situation (optional)

    Returns:
        Recommendation with tool name(s) and usage guidance, including
        primary tool, secondary tools, workflow steps, and considerations.

    Raises:
        No exceptions are raised directly; errors are returned as formatted strings.
    """
    # Check if LLM tools are enabled
    if not LLM_TOOLS_ENABLED:
        return "Error: LLM agent tools are disabled. Set LLM_TOOLS_ENABLED=true to enable them."

    if "OPENAI_API_KEY" not in os.environ:
        return "Error: OPENAI_API_KEY environment variable not set. Cannot use agent tools."

    # Only send tool summaries for selection. Formatting loads one schema.
    tools_catalog = [
        {"name": t.name, "description": t.description} for t in AEROSPACE_TOOLS
    ]

    system_prompt = f"""You are an aerospace engineering assistant specialized in helping users select the right tools for their aerospace calculations and analysis tasks.

Available Aerospace Tools:
{json.dumps(tools_catalog, indent=2)}

Your job is to:
1. Analyze the user's task and context
2. Recommend the most appropriate tool(s) from the available aerospace tools
3. Provide clear guidance on how to use the recommended tool(s)
4. If multiple tools are needed, explain the workflow and order of operations
5. Highlight any prerequisites, limitations, or important considerations

Respond in a clear, structured format with:
- PRIMARY_TOOL: The main tool to use
- SECONDARY_TOOLS: Any additional tools needed (if applicable)
- WORKFLOW: Step-by-step guidance
- CONSIDERATIONS: Important notes, limitations, or prerequisites
- EXAMPLE: A concrete example of how to use the tool(s) for this task

If the user's task cannot be accomplished with the available tools, clearly explain what's missing and suggest alternatives."""

    try:
        # Call the configured model via LiteLLM
        response = _get_litellm().completion(
            model=_AGENT_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": f"Help me with this task: {user_task}\n\nContext: {user_context}",
                },
            ],
            temperature=0.2,
            max_tokens=1500,
        )

        return response.choices[0].message.content.strip()

    except Exception as e:
        return f"Error: Failed to select appropriate tool: {str(e)}"
