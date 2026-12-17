import sys

from aerospace_mcp import fastmcp_server


def test_sse_excludes_provider_tools(monkeypatch):
    registered = []
    invocation = []

    class RecordingServer:
        def __init__(self, name):
            assert name == "aerospace-mcp"

        def tool(self, function):
            registered.append(function)

        def run(self, **kwargs):
            invocation.append(kwargs)

    monkeypatch.setattr(fastmcp_server, "FastMCP", RecordingServer)
    monkeypatch.setattr(sys, "argv", ["aerospace-mcp", "sse", "127.0.0.1", "8001"])
    fastmcp_server.run()

    assert registered == [
        tool
        for name, tool in fastmcp_server.ALL_TOOLS.items()
        if name not in fastmcp_server.PROVIDER_TOOLS
    ]
    assert invocation == [{"transport": "sse", "host": "127.0.0.1", "port": 8001}]
