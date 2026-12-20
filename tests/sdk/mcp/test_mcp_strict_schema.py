"""Regression coverage for input schemas captured from real MCP servers.

The fixtures retain tool metadata and inputSchema from Wikipethia's hosted
rmcp 3.13.0 endpoint and Brave Search's 2.2.0 npm package over stdio.
"""

import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import mcp.types
import pytest
from jsonschema.validators import validator_for

from openhands.sdk.mcp.client import MCPClient
from openhands.sdk.mcp.tool import MCPToolDefinition


FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "mcp"


@pytest.mark.parametrize(
    ("server", "tool_count", "nonstrict_digest"),
    [
        (
            "wikipethia",
            6,
            "352391223b4dbc5e55e6766dc0c2f4f9847e80701cee5733c2c92441e59c42fa",
        ),
        (
            "brave",
            9,
            "d7d4ea8ce3ed8e58ba717b7554e67f183a199a4923c4439fc78d7eadca86e532",
        ),
    ],
)
def test_strict_tool_schemas_from_mcp_servers(
    server: str, tool_count: int, nonstrict_digest: str
) -> None:
    payload = mcp.types.ListToolsResult.model_validate_json(
        (FIXTURES / f"{server}_tools_list.json").read_text()
    )
    assert len(payload.tools) == tool_count
    nonstrict_tools = []

    for definition in payload.tools:
        original = json.dumps(definition.input_schema)
        (tool,) = MCPToolDefinition.create(definition, Mock(spec=MCPClient))
        chat = tool.to_openai_tool(add_security_risk_prediction=True, strict=True)
        responses = tool.to_responses_tool(
            add_security_risk_prediction=True, strict=True
        )
        function = chat["function"]
        assert function.get("strict") is responses["strict"] is True
        parameters = function.get("parameters")
        responses_parameters = responses["parameters"]
        assert parameters is not None and responses_parameters is not None
        assert json.dumps(parameters) == json.dumps(responses_parameters)
        assert parameters["type"] == "object"
        assert parameters["additionalProperties"] is False
        assert "$schema" not in parameters
        assert parameters.get("required") == definition.input_schema.get("required")
        required = parameters.get("required", [])
        assert list(parameters["properties"])[: len(required)] == required
        validator_for(parameters).check_schema(parameters)
        for prop in parameters["properties"].values():
            assert "format" not in prop
            prop_type = prop.get("type")
            assert not isinstance(prop_type, list) or "null" not in prop_type
        if definition.name == "brave_web_search":
            assert (
                parameters["properties"]["units"]
                == definition.input_schema["properties"]["units"]
            )

        assert json.dumps(tool.mcp_tool.input_schema) == original
        nonstrict_tools.append(tool.to_openai_tool(add_security_risk_prediction=True))

    # Hash the serialized pre-normalization baseline to check values and key order.
    serialized = json.dumps(nonstrict_tools, ensure_ascii=False) + "\n"
    assert hashlib.sha256(serialized.encode()).hexdigest() == nonstrict_digest


@pytest.mark.parametrize("read_only", [False, True])
def test_strict_mcp_schema_orders_required_fields_after_injection(
    read_only: bool,
) -> None:
    definition = mcp.types.Tool(
        name="search",
        input_schema={
            "type": "object",
            "properties": {
                "filters": {"type": "array", "items": {"$ref": "#/$defs/filter"}},
                "query": {"type": "string"},
            },
            "required": ["query"],
            "$defs": {
                "filter": {
                    "type": "object",
                    "properties": {
                        "limit": {"type": ["null", "integer"], "minimum": 0},
                        "format": {"type": "string", "format": "uri"},
                        "kind": {"type": "string"},
                    },
                    "required": ["kind", "format"],
                }
            },
        },
        annotations=mcp.types.ToolAnnotations(read_only_hint=read_only),
    )
    (tool,) = MCPToolDefinition.create(definition, Mock(spec=MCPClient))
    tool = tool.set_response_schema(
        {
            "type": "object",
            "properties": {"result": {"type": "string"}},
            "required": ["result"],
        }
    )

    function = tool.to_openai_tool(add_security_risk_prediction=True, strict=True)[
        "function"
    ]
    parameters = function.get("parameters")
    assert parameters is not None
    assert parameters["required"] == ["query", "result"]
    optional_metadata = ["summary"] if read_only else ["security_risk", "summary"]
    assert list(parameters["properties"]) == [
        "query",
        "result",
        *optional_metadata,
        "filters",
    ]
    nested = parameters["$defs"]["filter"]["properties"]
    assert list(nested) == ["kind", "format", "limit"]
    assert nested["format"] == {"type": "string"}
    assert nested["limit"] == {"type": "integer", "minimum": 0}
