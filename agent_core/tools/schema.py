"""Build model-facing tool schemas from argument models, and check the model's arguments"""
import json

from pydantic import ValidationError

from agent_core.tools.arguments import ToolArguments


# Oceanus's schemas list keys in this order. Keeping it makes the JSON the model
# sees identical to the hand-written schemas these models replaced.
SCHEMA_KEY_ORDER = (
    "type", "enum", "minimum", "maximum", "minLength", "maxLength", "minItems", "maxItems",
    "items", "properties", "required", "additionalProperties", "description",
)


def _clean_schema(node: dict, definitions: dict) -> dict:
    """Turn one part of Pydantic's JSON Schema into Oceanus's simpler form.

    Pydantic adds titles, refers to nested models through $ref, and writes an
    optional value as anyOf [X, null]. Oceanus's schemas have no titles, put
    nested objects inline, and write an optional value as "type": [X, "null"].
    """
    node = dict(node)
    node.pop("title", None)

    # A nested model is stored once under $defs; copy it in place of the reference
    if "$ref" in node:
        definition_name = node.pop("$ref").removeprefix("#/$defs/")
        node = {**definitions[definition_name], **node}
        node.pop("title", None)

    if "anyOf" in node:
        options = node.pop("anyOf")
        other_options = [option for option in options if option != {"type": "null"}]
        if len(options) != 2 or len(other_options) != 1:
            raise ValueError(f"Only 'X or null' unions are supported, got {options}")
        value_schema = _clean_schema(other_options[0], definitions)
        value_schema["type"] = [value_schema["type"], "null"]
        # Keys written next to anyOf, such as description, apply to the whole value
        node = {**value_schema, **node}

    # Defaults stay out of the schema; the tool function supplies them when a field is left out
    node.pop("default", None)

    cleaned = {}
    for key, value in node.items():
        if key not in SCHEMA_KEY_ORDER:
            # Fail loudly so a new kind of field is handled on purpose, not sent half-converted
            raise ValueError(f"Unsupported schema keyword: {key}")
        if key == "properties":
            properties = {}
            for name, property_schema in value.items():
                properties[name] = _clean_schema(property_schema, definitions)
            value = properties
        elif key == "items":
            value = _clean_schema(value, definitions)
        cleaned[key] = value

    # Strict function calling (OpenAI) needs every property listed as required,
    # including fields that have a default for models that leave them out
    if "properties" in cleaned:
        cleaned["required"] = list(cleaned["properties"])

    ordered = {}
    for key in SCHEMA_KEY_ORDER:
        if key in cleaned:
            ordered[key] = cleaned[key]
    return ordered


def parameters_schema(arguments_model: type[ToolArguments]) -> dict:
    raw_schema = arguments_model.model_json_schema()
    definitions = raw_schema.pop("$defs", {})
    return _clean_schema(raw_schema, definitions)


def build_tool_schema(name: str, description: str, arguments_model: type[ToolArguments]) -> dict:
    """The function definition sent to the model for one tool"""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "strict": True,
            "parameters": parameters_schema(arguments_model),
        },
    }


def describe_validation_error(tool_name: str, error: ValidationError) -> str:
    """One readable line per problem, such as 'max_chars: Input should be ...'"""
    problems = []
    for detail in error.errors():
        location_parts = [str(part) for part in detail["loc"]]
        location = ".".join(location_parts) or "arguments"
        problems.append(f"{location}: {detail['msg']}")
    return f"Invalid arguments for {tool_name}: " + "; ".join(problems)


# Problems with the call's shape, like Python's errors for a wrong keyword or a missing argument
SIGNATURE_ERRORS = {"extra_forbidden", "missing", "model_type"}


def validate_tool_arguments(tool_name: str, arguments_model: type[ToolArguments], arguments: object) -> dict:
    """Check the model's arguments against the tool's schema and return them as plain values.

    The loop reports the error to the model as a tool error, so a local model
    that ignores the schema learns exactly which field to fix. Following
    Python, an unknown or missing field raises TypeError and a bad value
    raises ValueError, the same types the tools raised before this check.
    """
    try:
        # Validate as JSON so types follow the schema: 8000 is an integer, "8000" is not
        validated = arguments_model.model_validate_json(json.dumps(arguments))
    except ValidationError as error:
        message = describe_validation_error(tool_name, error)
        signature_problem = False
        for detail in error.errors():
            if detail["type"] in SIGNATURE_ERRORS:
                signature_problem = True
        if signature_problem:
            raise TypeError(message) from None
        raise ValueError(message) from None
    # Pass only fields the model sent, so a left-out field gets the tool's own default.
    # Nested models become plain dicts and lists, as the tool functions expect.
    return validated.model_dump(exclude_unset=True)
