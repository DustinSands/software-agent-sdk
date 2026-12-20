from typing import Any


def normalize_strict_schema(schema: dict[str, Any]) -> None:
    """Adapt an LLM-facing copy of an MCP schema for strict tool calling.

    Keep required lists and constraints such as minimum and const. Omission
    remains available for optional parameters whose nullable types are simplified.
    """
    schema["type"] = "object"
    schema["additionalProperties"] = False
    _normalize_schema_node(schema)


def _normalize_schema_node(node: Any) -> None:
    if not isinstance(node, dict):
        return

    node.pop("$schema", None)
    node.pop("format", None)
    schema_type = node.get("type")
    if isinstance(schema_type, list) and len(schema_type) == 2:
        non_null = [value for value in schema_type if value != "null"]
        if len(non_null) == 1:
            node["type"] = non_null[0]

    properties = node.get("properties")
    required = node.get("required")
    if isinstance(properties, dict) and isinstance(required, list):
        required_properties = {
            name: properties[name]
            for name in required
            if isinstance(name, str) and name in properties
        }
        node["properties"] = required_properties | properties

    # Visit only subschemas. Defaults, examples and constants contain data.
    for keyword, value in node.items():
        if keyword in {
            "properties",
            "patternProperties",
            "dependentSchemas",
            "dependencies",
            "$defs",
            "definitions",
        } and isinstance(value, dict):
            for child in value.values():
                _normalize_schema_node(child)
        elif keyword in {
            "anyOf",
            "allOf",
            "oneOf",
            "prefixItems",
            "items",
        } and isinstance(value, list):
            for child in value:
                _normalize_schema_node(child)
        elif keyword in {
            "additionalItems",
            "additionalProperties",
            "contains",
            "contentSchema",
            "else",
            "if",
            "items",
            "not",
            "propertyNames",
            "then",
            "unevaluatedItems",
            "unevaluatedProperties",
        }:
            _normalize_schema_node(value)
