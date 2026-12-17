from contextlib import chdir, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

from agent_core.cli import main
from agent_core.loop import run_agent
from agent_core.tools import reports
from agent_core.tools.registry import get_tool_function, get_tool_schemas
from tests.check_report_export import PDF
from tests.check_tool_allowlist import request, final_reply


class ReportIntegrationTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.root = self.base / "workspace"
        self.root.mkdir()
        self.home = self.base / "home"
        self.home.mkdir()
        self.enterContext(patch.object(Path, "home", return_value=self.home))
        self.enterContext(chdir(self.root))
        (self.root / "report.md").write_text("# Findings\n\nReport")
        self.render = self.enterContext(patch.object(reports, "render_report_pdf_in_worker", return_value=PDF))
        self.enterContext(patch("agent_core.loop.compact_before_request", return_value=None))
        self.arguments = {"source_path": "report.md", "path": "report.pdf", "title": "Report"}

    def run_export(self, arguments=None, **options):
        history = []
        arguments = self.arguments if arguments is None else arguments
        with patch("agent_core.loop.call_model", side_effect=[
            request("export_pdf", arguments=json.dumps(arguments)), final_reply(),
        ]) as model:
            answer = run_agent("Export report", conversation_history=history, **options)
        tool_messages = [message for message in history if message["role"] == "tool"]
        return answer, json.loads(tool_messages[-1]["content"]), model

    def test_strict_schema_has_no_runtime_controls(self):
        self.assertIs(get_tool_function("export_pdf"), reports.export_pdf)
        schema = get_tool_schemas({"export_pdf"})[0]["function"]
        self.assertTrue(schema["strict"])
        self.assertEqual(set(schema["parameters"]["properties"]), {"source_path", "path", "title"})
        self.assertEqual(set(schema["parameters"]["required"]), {"source_path", "path", "title"})
        self.assertFalse(schema["parameters"]["additionalProperties"])

    def test_registered_export_writes_and_returns_structured_metadata(self):
        status = Mock()
        answer, result, model = self.run_export(allowed_tools={"export_pdf"}, on_tool_status=status)
        self.assertEqual(answer, "Done.")
        self.assertEqual(result["tool"], "export_pdf")
        self.assertEqual(result["status"], "success")
        metadata = json.loads(result["content"])
        self.assertEqual(metadata["bytes_written"], len(PDF))
        self.assertEqual(Path(metadata["path"]).read_bytes(), PDF)
        self.assertNotIn("%PDF-", result["content"])
        status.assert_called_once_with("export_pdf", "success")
        self.assertEqual(model.call_args.kwargs["allowed_tools"], frozenset({"export_pdf"}))

    def test_disallowed_export_never_reads_or_renders(self):
        with patch.object(reports, "read_edit_snapshot") as read:
            _, result, _ = self.run_export(allowed_tools=set())
        self.assertEqual(result["error_type"], "PermissionError")
        read.assert_not_called()
        self.render.assert_not_called()

    def test_model_cannot_override_runtime_arguments(self):
        for name, value in [("workspace_root", "/tmp"), ("should_cancel", False),
                            ("on_file_approval", True), ("on_sensitive_approval", True),
                            ("timeout", 9999), ("overwrite", True)]:
            with self.subTest(name=name):
                _, result, _ = self.run_export({**self.arguments, name: value})
                self.assertEqual(result["error_type"], "TypeError")
        self.render.assert_not_called()

    def test_external_denial_and_timeout_are_structured_errors(self):
        arguments = {**self.arguments, "path": str(self.base / "outside.pdf")}
        _, result, _ = self.run_export(arguments, on_file_approval=lambda operation, path: False)
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["error_type"], "PermissionError")
        self.render.assert_not_called()
        self.render.side_effect = TimeoutError("PDF rendering exceeded its overall time limit.")
        _, result, _ = self.run_export()
        self.assertEqual(result["error_type"], "TimeoutError")
        self.assertFalse((self.root / "report.pdf").exists())

    def test_cancellation_stops_next_model_turn(self):
        stop = Event()

        def render(*args, **kwargs):
            stop.set()
            return PDF

        self.render.side_effect = render
        answer, result, model = self.run_export(should_cancel=stop.is_set)
        self.assertEqual(answer, "Task cancelled.")
        self.assertEqual(result["error_type"], "InterruptedError")
        model.assert_called_once()
        self.assertFalse((self.root / "report.pdf").exists())

    def test_cli_allowlist_and_external_write_dialog(self):
        for decision in ["n", "y"]:
            target = self.base / f"outside-{decision}.pdf"
            arguments = {**self.arguments, "path": str(target)}
            output = StringIO()
            argv = ["oceanus", "Export report", "--tools", "export_pdf", "--save", str(self.base / "session.json")]
            with (
                patch("sys.argv", argv),
                patch("agent_core.cli.build_system_prompt", return_value="Test instructions"),
                patch("agent_core.cli.prepare_skill_prompt", return_value=("Test instructions", [])),
                patch("agent_core.loop.call_model", side_effect=[
                    request("export_pdf", arguments=json.dumps(arguments)), final_reply(),
                ]),
                patch("builtins.input", return_value=decision),
                redirect_stdout(output),
            ):
                main()
            self.assertIn("External file access requested", output.getvalue())
            self.assertIn(str(target), output.getvalue())
            self.assertEqual(target.exists(), decision == "y")


if __name__ == "__main__":
    unittest.main()
