"""Registry runtime declarations, ToolContext arguments and the explicit workspace. No model calls."""
from contextlib import chdir
from dataclasses import fields
import inspect
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from agent_core.loop import run_agent
from agent_core.tools.context import ToolContext, build_tool_arguments
from agent_core.tools.registry import TOOL_REGISTRY, has_structured_result
from agent_core.tools.shell import run_shell


CONTEXT_FIELDS = {field.name for field in fields(ToolContext)}


def all_runtime_keywords() -> set[str]:
    keywords = set()
    for tool in TOOL_REGISTRY.values():
        keywords.update(tool["runtime"])
    return keywords


def tool_request(name: str, arguments: dict) -> Mock:
    function = {"name": name, "arguments": json.dumps(arguments)}
    request = Mock(content=None, tool_calls=[SimpleNamespace(id="call_1", function=SimpleNamespace(**function))])
    request.model_dump.return_value = {
        "role": "assistant",
        "tool_calls": [{"id": "call_1", "type": "function", "function": function}],
    }
    return request


def final_reply() -> Mock:
    reply = Mock(content="Done.", tool_calls=[])
    reply.model_dump.return_value = {"role": "assistant", "content": "Done."}
    return reply


class RegistryRuntimeTests(unittest.TestCase):
    def test_every_tool_declares_runtime_and_result_shape(self):
        for name, tool in TOOL_REGISTRY.items():
            with self.subTest(tool=name):
                self.assertIsInstance(tool["runtime"], dict)
                self.assertIsInstance(tool["structured_result"], bool)

    def test_runtime_fields_exist_on_tool_context(self):
        for name, tool in TOOL_REGISTRY.items():
            for keyword, field_name in tool["runtime"].items():
                with self.subTest(tool=name, keyword=keyword):
                    self.assertIn(field_name, CONTEXT_FIELDS)

    def test_handlers_accept_their_runtime_keywords(self):
        for name, tool in TOOL_REGISTRY.items():
            parameters = inspect.signature(tool["handler"]).parameters
            for keyword in tool["runtime"]:
                with self.subTest(tool=name, keyword=keyword):
                    self.assertIn(keyword, parameters)

    def test_handlers_get_every_runtime_value_they_accept(self):
        # A tool that accepts should_cancel or an approval must not silently get its default
        runtime_keywords = all_runtime_keywords()
        for name, tool in TOOL_REGISTRY.items():
            parameters = inspect.signature(tool["handler"]).parameters
            for parameter in parameters:
                if parameter in runtime_keywords:
                    with self.subTest(tool=name, parameter=parameter):
                        self.assertIn(parameter, tool["runtime"])

    def test_model_schema_never_offers_a_runtime_keyword(self):
        for name, tool in TOOL_REGISTRY.items():
            properties = tool["schema"]["function"]["parameters"]["properties"]
            for keyword in tool["runtime"]:
                with self.subTest(tool=name, keyword=keyword):
                    self.assertNotIn(keyword, properties)

    def test_only_run_shell_and_unknown_tools_return_plain_text(self):
        plain = [name for name in TOOL_REGISTRY if not has_structured_result(name)]
        self.assertEqual(plain, ["run_shell"])
        self.assertFalse(has_structured_result("no_such_tool"))


class BuildToolArgumentsTests(unittest.TestCase):
    def setUp(self):
        values = {name: Mock(name=name) for name in CONTEXT_FIELDS}
        values["workspace_root"] = Path("/workspace")
        self.context = ToolContext(**values)

    def test_adds_declared_runtime_values_under_tool_keywords(self):
        runtime = {"workspace_root": "workspace_root", "on_fetch_approval": "render_approval"}
        arguments = build_tool_arguments({"url": "https://example.com"}, runtime, self.context)
        self.assertEqual(arguments, {
            "url": "https://example.com",
            "workspace_root": Path("/workspace"),
            "on_fetch_approval": self.context.render_approval,
        })

    def test_model_cannot_supply_a_runtime_value(self):
        runtime = {"full_access": "full_access", "on_approval": "shell_approval"}
        with self.assertRaisesRegex(TypeError, "full_access"):
            build_tool_arguments({"command": "pwd", "full_access": True}, runtime, self.context)

    def test_arguments_must_be_an_object(self):
        with self.assertRaises(TypeError):
            build_tool_arguments(["pwd"], {}, self.context)

    def test_original_arguments_are_not_changed(self):
        model_arguments = {"path": "a.txt"}
        build_tool_arguments(model_arguments, {"workspace_root": "workspace_root"}, self.context)
        self.assertEqual(model_arguments, {"path": "a.txt"})


class ExplicitWorkspaceTests(unittest.TestCase):
    def test_tools_use_the_given_workspace_not_the_current_directory(self):
        with TemporaryDirectory() as workspace_name, TemporaryDirectory() as elsewhere_name:
            workspace = Path(workspace_name).resolve()
            (workspace / "note.txt").write_text("inside the workspace", encoding="utf-8")
            history = []
            with chdir(elsewhere_name), patch(
                "agent_core.loop.call_model",
                side_effect=[tool_request("read_file", {"path": "note.txt"}), final_reply()],
            ):
                answer = run_agent("Read note.txt.", conversation_history=history, workspace=workspace)

            self.assertEqual(answer, "Done.")
            result = json.loads(history[-2]["content"])
            self.assertEqual(result["status"], "success")
            self.assertIn("inside the workspace", result["content"])

    def test_run_shell_runs_in_the_given_workspace(self):
        with TemporaryDirectory() as workspace_name:
            workspace = Path(workspace_name).resolve()
            approval = Mock(return_value=True)
            captured = {
                "returncode": 0, "timed_out": False, "capture_incomplete": False,
                "stdout": {"content": "", "truncated": False, "stored_chars": 0, "original_chars": 0},
                "stderr": {"content": "", "truncated": False, "stored_chars": 0, "original_chars": 0},
            }
            with patch("agent_core.tools.shell.capture_shell", return_value=captured) as capture:
                run_shell("pwd", on_approval=approval, workspace_root=workspace)

            approval.assert_called_once_with("pwd", str(workspace))
            self.assertEqual(capture.call_args.kwargs["cwd"], str(workspace))


if __name__ == "__main__":
    unittest.main()
