""" Build tool descriptions for the model and check the arguments it sends """

# A "schema" is the JSON description of a tool's arguments that the model reads.
# Pydantic can write one from each class in arguments.py. The functions below
# reshape it so it matches the hand-written schemas Oceanus used before.
import json

from pydantic import ValidationError

from agent_core.tools.arguments import ToolArguments


# The old hand-written schemas listed their keys in this order.
# Using the same order means the model sees exactly the same text as before.
SCHEMA_KEY_ORDER = (
    "type", "enum", "minimum", "maximum", "minLength", "maxLength", "minItems", "maxItems",
    "items", "properties", "required", "additionalProperties", "description",
)


def _clean_schema(node: dict, definitions: dict) -> dict:
    """ Reshape one part of Pydantic's schema into Oceanus's form """
    # Pydantic writes three things differently from Oceanus.
    # It adds a "title" to every field. Oceanus leaves titles out.
    node = dict(node)
    node.pop("title", None)

    # It stores a nested class once under "$defs" and points to it with "$ref".
    # Oceanus writes the nested class out in full where it is used.
    if "$ref" in node:
        definition_name = node.pop("$ref").removeprefix("#/$defs/")
        node = {**definitions[definition_name], **node}
        node.pop("title", None)

    # It writes "a number or nothing" as anyOf [number, null].
    # Oceanus writes the same thing as "type": ["integer", "null"].
    if "anyOf" in node:
        options = node.pop("anyOf")
        other_options = [option for option in options if option != {"type": "null"}]
        if len(options) != 2 or len(other_options) != 1:
            raise ValueError(f"Only 'X or null' unions are supported, got {options}")
        value_schema = _clean_schema(other_options[0], definitions)
        value_schema["type"] = [value_schema["type"], "null"]
        # A description written next to anyOf describes the whole field, so keep it
        node = {**value_schema, **node}

    # Default values aren't shown to the model.
    # If the model leaves a field out, the tool function uses its own default.
    node.pop("default", None)

    cleaned = {}
    for key, value in node.items():
        if key not in SCHEMA_KEY_ORDER:
            # Stop here if Pydantic writes something this function doesn't handle yet.
            # Otherwise the model could get a half-converted description.
            raise ValueError(f"Unsupported schema keyword: {key}")
        if key == "properties":
            properties = {}
            for name, property_schema in value.items():
                properties[name] = _clean_schema(property_schema, definitions)
            value = properties
        elif key == "items":
            value = _clean_schema(value, definitions)
        cleaned[key] = value

    # OpenAI's strict mode needs every field listed as required.
    # Fields with a default are listed too, even though local models may leave them out.
    if "properties" in cleaned:
        cleaned["required"] = list(cleaned["properties"])

    ordered = {}
    for key in SCHEMA_KEY_ORDER:
        if key in cleaned:
            ordered[key] = cleaned[key]
    return ordered


def parameters_schema(arguments_model: type[ToolArguments]) -> dict:
    """ Build the schema for one tool's arguments """
    raw_schema = arguments_model.model_json_schema()
    definitions = raw_schema.pop("$defs", {})
    return _clean_schema(raw_schema, definitions)


def build_tool_schema(name: str, description: str, arguments_model: type[ToolArguments]) -> dict:
    """ Build the full tool description that the model reads """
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
    """ List each problem with the arguments in one readable message """
    # For example: "Invalid arguments for read_file: offset: Input should be greater than or equal to 0"
    problems = []
    for detail in error.errors():
        location_parts = [str(part) for part in detail["loc"]]
        location = ".".join(location_parts) or "arguments"
        problems.append(f"{location}: {detail['msg']}")
    return f"Invalid arguments for {tool_name}: " + "; ".join(problems)


# These errors mean an argument is missing, unknown, or not a JSON object at all.
# Python reports the same kind of mistake in a function call as TypeError.
SIGNATURE_ERRORS = {"extra_forbidden", "missing", "model_type"}


def validate_tool_arguments(tool_name: str, arguments_model: type[ToolArguments], arguments: object) -> dict:
    """ Check the model's arguments before the tool runs """
    # If something is wrong, the model gets an error that names the field to fix.
    # A missing or unknown argument raises TypeError. A bad value raises ValueError.
    # The tools raised the same error types before this check existed.
    try:
        # Check the arguments as JSON text. Then the number 8000 is accepted for a
        # whole-number field, but the text "8000" is rejected.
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
    # Return only the fields the model sent. A field it left out then gets the tool's default.
    # model_dump() also turns nested classes into plain dictionaries, which the tools expect.
    return validated.model_dump(exclude_unset=True)
