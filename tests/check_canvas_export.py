from contextlib import chdir, redirect_stdout
from io import StringIO
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

from agent_core.cli import main
from agent_core.loop import run_agent
from agent_core.tools import reports
from agent_core.tools.registry import get_tool_function, get_tool_schemas
from tests.check_canvas_document import example
from tests.check_tool_allowlist import request, final_reply


class CanvasExportTests(unittest.TestCase):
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
        self.enterContext(patch("agent_core.loop.compact_before_request", return_value=None))
        self.source = self.root / "map.json"
        self.source.write_text(json.dumps(example()), encoding="utf-8")
        self.target = self.root / "map.canvas"
        self.arguments = {"source_path": "map.json", "path": "map.canvas"}

    def export(self, **options):
        arguments = {**self.arguments, "workspace_root": self.root, **options}
        return json.loads(reports.export_canvas(**arguments))

    def assert_no_output(self):
        self.assertFalse(self.target.exists())
        self.assertEqual(list(self.root.glob(".oceanus-report-*")), [])

    def test_real_export_preserves_source_and_references_without_opening_them(self):
        original = self.source.read_bytes()
        approval = Mock(side_effect=AssertionError("No extra approval expected"))
        result = self.export(on_file_approval=approval, on_sensitive_approval=approval)
        self.assertEqual(json.loads(self.target.read_bytes()), example())
        self.assertEqual(self.source.read_bytes(), original)
        self.assertEqual(result, {
            "source_path": str(self.source), "source_sha256": hashlib.sha256(original).hexdigest(),
            "path": str(self.target), "media_type": "application/json",
            "bytes_written": self.target.stat().st_size, "node_count": 4, "edge_count": 1,
        })
        self.assertEqual(self.target.stat().st_mode & 0o777, 0o600)
        self.assertEqual(list(self.root.glob(".oceanus-report-*")), [])

    def test_malformed_sources_and_bad_destinations_leave_no_output(self):
        for source in [b"invalid", b"\xff", b"\x00", b'{"nodes":[{}]}', b"x" * 200_001]:
            self.source.write_bytes(source)
            with self.assertRaises(ValueError):
                self.export()
            self.assert_no_output()
        self.source.write_text("{}")
        for path in ["map.pdf", "missing/map.canvas", ""]:
            with self.assertRaises((ValueError, OSError)):
                self.export(path=path)
            self.assert_no_output()

    def test_existing_file_and_symlink_are_never_overwritten(self):
        self.target.write_bytes(b"keep me")
        with self.assertRaises(FileExistsError):
            self.export()
        self.assertEqual(self.target.read_bytes(), b"keep me")
        self.target.unlink()
        self.target.symlink_to(self.base / "missing")
        with self.assertRaises(FileExistsError):
            self.export()
        self.assertTrue(self.target.is_symlink())

    def test_external_and_sensitive_paths_require_their_own_approvals(self):
        source = self.base / "external.json"
        source.write_bytes(self.source.read_bytes())
        destination = self.base / "external.canvas"
        with self.assertRaises(PermissionError):
            self.export(source_path=str(source), path=str(destination))
        approval = Mock(return_value=True)
        self.export(source_path=str(source), path=str(destination), on_file_approval=approval)
        self.assertEqual([call.args for call in approval.call_args_list], [
            ("read", str(source)), ("write", str(destination)),
        ])
        sensitive = self.root / ".ssh"
        sensitive.mkdir()
        source = sensitive / "map.json"
        source.write_bytes(self.source.read_bytes())
        destination = sensitive / "map.canvas"
        with self.assertRaises(PermissionError):
            self.export(source_path=str(source), path=str(destination))
        approval.reset_mock()
        self.export(source_path=str(source), path=str(destination), on_sensitive_approval=approval)
        self.assertEqual([call.args[:2] for call in approval.call_args_list], [
            ("read", str(source)), ("write", str(destination)),
        ])

    def test_denial_never_calls_builder(self):
        with patch.object(reports, "build_canvas_document") as build:
            with self.assertRaises(PermissionError):
                self.export(path=str(self.base / "outside.canvas"), on_file_approval=lambda operation, path: False)
        build.assert_not_called()
        self.assert_no_output()

    def test_cancellation_before_read_and_before_publication(self):
        stop = Event()
        stop.set()
        with patch.object(reports, "read_edit_snapshot") as read:
            with self.assertRaises(InterruptedError):
                self.export(should_cancel=stop.is_set)
        read.assert_not_called()
        stop.clear()
        with patch.object(reports.os, "fsync", side_effect=lambda descriptor: stop.set()):
            with self.assertRaises(InterruptedError):
                self.export(should_cancel=stop.is_set)
        self.assert_no_output()

    def test_write_failure_and_concurrent_destination_preserve_files(self):
        with patch.object(reports.os, "fsync", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.export()
        self.assert_no_output()
        original_link = os.link

        def race(*args, **kwargs):
            self.target.write_bytes(b"someone else's map")
            return original_link(*args, **kwargs)

        with patch.object(reports.os, "link", side_effect=race):
            with self.assertRaises(FileExistsError):
                self.export()
        self.assertEqual(self.target.read_bytes(), b"someone else's map")
        self.assertEqual(list(self.root.glob(".oceanus-report-*")), [])

    def run_export(self, arguments=None, **options):
        history = []
        arguments = self.arguments if arguments is None else arguments
        with patch("agent_core.loop.call_model", side_effect=[
            request("export_canvas", arguments=json.dumps(arguments)), final_reply(),
        ]):
            answer = run_agent("Export map", conversation_history=history, **options)
        return answer, json.loads(history[-2]["content"])

    def test_registered_tool_dispatch_and_metadata(self):
        self.assertIs(get_tool_function("export_canvas"), reports.export_canvas)
        schema = get_tool_schemas({"export_canvas"})[0]["function"]
        self.assertEqual(set(schema["parameters"]["required"]), {"source_path", "path"})
        self.assertFalse(schema["parameters"]["additionalProperties"])
        answer, result = self.run_export(allowed_tools={"export_canvas"})
        self.assertEqual(answer, "Done.")
        self.assertEqual(result["status"], "success")
        self.assertEqual(json.loads(result["content"])["node_count"], 4)
        self.assertNotIn("Café", result["content"])

    def test_disallowed_tool_and_injected_callbacks_never_read(self):
        with patch.object(reports, "read_edit_snapshot") as read:
            _, result = self.run_export(allowed_tools=set())
            self.assertEqual(result["error_type"], "PermissionError")
            for option in ["workspace_root", "on_file_approval", "on_sensitive_approval", "should_cancel", "overwrite"]:
                _, result = self.run_export({**self.arguments, option: True})
                self.assertEqual(result["error_type"], "TypeError")
        read.assert_not_called()

    def test_invalid_canvas_is_a_structured_tool_error(self):
        self.source.write_text('{"edges":[{"id":"a","fromNode":"absent","toNode":"absent"}]}')
        _, result = self.run_export()
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["error_type"], "ValueError")
        self.assert_no_output()

    def test_cli_export_uses_existing_external_write_approval(self):
        for decision in ["n", "y"]:
            target = self.base / f"outside-{decision}.canvas"
            arguments = {**self.arguments, "path": str(target)}
            argv = ["oceanus", "Export map", "--tools", "export_canvas", "--save", str(self.base / "session.json")]
            with (
                patch("sys.argv", argv),
                patch("agent_core.cli.build_system_prompt", return_value="Test instructions"),
                patch("agent_core.cli.prepare_skill_prompt", return_value=("Test instructions", [])),
                patch("agent_core.loop.call_model", side_effect=[
                    request("export_canvas", arguments=json.dumps(arguments)), final_reply(),
                ]),
                patch("builtins.input", return_value=decision),
                redirect_stdout(StringIO()),
            ):
                main()
            self.assertEqual(target.exists(), decision == "y")


if __name__ == "__main__":
    unittest.main()
