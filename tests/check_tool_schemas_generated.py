"""Generated tool schemas, argument models and argument validation. No model calls.

The model-facing schemas must not change by accident. To change one on purpose,
edit its model in agent_core/tools/arguments.py, then save the new snapshot:

    .venv/bin/python -m tests.check_tool_schemas_generated --update
"""
import inspect
import json
from pathlib import Path
import sys
import unittest

from pydantic import Field

from agent_core.tools.arguments import ToolArguments
from agent_core.tools.registry import TOOL_REGISTRY, check_tool_arguments
from agent_core.tools.schema import parameters_schema


SNAPSHOT = Path(__file__).resolve().parent / "fixtures" / "tool_schemas_20261201.json"


def current_schemas() -> dict:
    schemas = {}
    for name, tool in TOOL_REGISTRY.items():
        schemas[name] = tool["schema"]
    return schemas


def model_parameters(name: str) -> dict:
    """The tool function's parameters that the model supplies, not the runtime ones"""
    tool = TOOL_REGISTRY[name]
    parameters = {}
    for parameter in inspect.signature(tool["handler"]).parameters.values():
        if parameter.name not in tool["runtime"]:
            parameters[parameter.name] = parameter
    return parameters


class GeneratedSchemaTests(unittest.TestCase):
    def test_schemas_match_the_saved_snapshot_byte_for_byte(self):
        saved = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
        current = current_schemas()
        self.assertEqual(list(current), list(saved))
        for name in saved:
            with self.subTest(tool=name):
                self.assertEqual(
                    json.dumps(current[name], ensure_ascii=False),
                    json.dumps(saved[name], ensure_ascii=False),
                )

    def test_every_property_is_required_for_strict_function_calling(self):
        def check(node, path):
            if "properties" in node:
                self.assertEqual(node["required"], list(node["properties"]), path)
                self.assertFalse(node["additionalProperties"], path)
                for name, child in node["properties"].items():
                    check(child, f"{path}.{name}")
            if "items" in node:
                check(node["items"], f"{path}[]")
        for name, tool in TOOL_REGISTRY.items():
            check(tool["schema"]["function"]["parameters"], name)

    def test_model_fields_match_the_tool_function(self):
        for name, tool in TOOL_REGISTRY.items():
            with self.subTest(tool=name):
                fields = tool["arguments"].model_fields
                parameters = model_parameters(name)
                self.assertEqual(list(fields), list(parameters))
                for field_name, field in fields.items():
                    parameter = parameters[field_name]
                    if parameter.default is inspect.Parameter.empty:
                        self.assertTrue(field.is_required(), field_name)
                    else:
                        self.assertEqual(field.default, parameter.default, field_name)

    def test_unsupported_schema_features_fail_loudly(self):
        class PatternArguments(ToolArguments):
            name: str = Field(pattern="^[a-z]+$")
        with self.assertRaisesRegex(ValueError, "Unsupported schema keyword: pattern"):
            parameters_schema(PatternArguments)


class ArgumentValidationTests(unittest.TestCase):
    def test_left_out_fields_are_not_filled_in(self):
        # The tool function supplies its own defaults for offset and max_chars
        self.assertEqual(check_tool_arguments("read_file", {"path": "a.txt"}), {"path": "a.txt"})

    def test_valid_nested_arguments_become_plain_values(self):
        arguments = {
            "source_path": "data.csv", "path": "out.json",
            "options": {
                "delimiter": "comma", "decimal_separator": ".", "group_column": None, "date_column": 2,
                "measures": [{"column": 3, "currency_column": None}], "expected_totals": [],
            },
        }
        self.assertEqual(check_tool_arguments("analyze_csv", arguments), arguments)

    def test_bad_values_raise_value_error_naming_the_field(self):
        cases = [
            ({"path": "a.txt", "max_chars": 16001}, "max_chars"),
            ({"path": "a.txt", "offset": -1}, "offset"),
            ({"path": "a.txt", "offset": "0"}, "offset"),
            ({"path": "a.txt", "offset": True}, "offset"),
        ]
        for arguments, field in cases:
            with self.subTest(arguments=arguments):
                with self.assertRaisesRegex(ValueError, f"Invalid arguments for read_file: {field}: "):
                    check_tool_arguments("read_file", arguments)

    def test_nested_problems_name_their_location(self):
        arguments = {
            "source_path": "data.csv", "path": "out.json",
            "options": {
                "delimiter": "comma", "decimal_separator": ".", "group_column": None, "date_column": None,
                "measures": [{"column": -1, "currency_column": None}], "expected_totals": [],
            },
        }
        with self.assertRaisesRegex(ValueError, r"options\.measures\.0\.column"):
            check_tool_arguments("analyze_csv", arguments)

    def test_unknown_missing_or_non_object_arguments_raise_type_error(self):
        cases = [
            ("run_shell", {"command": "pwd", "full_access": True}, "full_access"),
            ("write_file", {"path": "a.txt"}, "content"),
            ("run_shell", ["pwd"], "Input should be an object"),
        ]
        for tool, arguments, text in cases:
            with self.subTest(tool=tool, arguments=arguments):
                with self.assertRaisesRegex(TypeError, text):
                    check_tool_arguments(tool, arguments)


if __name__ == "__main__":
    if "--update" in sys.argv:
        SNAPSHOT.write_text(json.dumps(current_schemas(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved {len(TOOL_REGISTRY)} tool schemas to {SNAPSHOT}")
    else:
        unittest.main()
