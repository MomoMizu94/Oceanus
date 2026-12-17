import hashlib
import json
import os
import stat
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import Mock, patch

from agent_core.tools import reports


PDF = b"%PDF-1.7\nexample\n%%EOF\n"


class ReportExportTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.root = self.base / "workspace"
        self.root.mkdir()
        self.source = self.root / "report.md"
        self.source.write_text("# Café\n\nSource report")
        self.target = self.root / "report.pdf"
        self.render = self.enterContext(patch.object(reports, "render_report_pdf_in_worker", return_value=PDF))

    def export(self, **options):
        arguments = {"source_path": "report.md", "path": "report.pdf", "title": "Report", "workspace_root": self.root}
        arguments.update(options)
        return json.loads(reports.export_pdf(**arguments))

    def assert_no_output(self):
        self.assertFalse(self.target.exists())
        self.assertEqual(list(self.root.glob(".oceanus-report-*")), [])

    def test_workspace_export_returns_metadata_and_preserves_source(self):
        original = self.source.read_bytes()
        approval = Mock(side_effect=AssertionError("Unexpected approval"))
        result = self.export(on_file_approval=approval, on_sensitive_approval=approval)
        self.assertEqual(self.target.read_bytes(), PDF)
        self.assertEqual(self.source.read_bytes(), original)
        self.assertEqual(stat.S_IMODE(self.target.stat().st_mode), 0o600)
        self.assertEqual(result, {
            "source_path": str(self.source), "source_sha256": hashlib.sha256(original).hexdigest(),
            "path": str(self.target), "media_type": "application/pdf", "bytes_written": len(PDF),
        })
        self.assertEqual(list(self.root.glob(".oceanus-report-*")), [])

    def test_existing_files_directories_and_symlinks_are_preserved(self):
        for kind in ["file", "directory", "symlink", "dangling"]:
            with self.subTest(kind=kind):
                if kind == "file":
                    self.target.write_bytes(b"existing")
                elif kind == "directory":
                    self.target.mkdir()
                else:
                    destination = self.source if kind == "symlink" else self.base / "missing"
                    self.target.symlink_to(destination)
                with self.assertRaises(FileExistsError):
                    self.export()
                if kind == "file":
                    self.assertEqual(self.target.read_bytes(), b"existing")
                if kind == "directory":
                    self.target.rmdir()
                else:
                    self.target.unlink()
        self.render.assert_not_called()

    def test_late_existing_destination_is_not_overwritten(self):
        original_link = os.link

        def create_competing_file(*args, **kwargs):
            self.target.write_bytes(b"someone else's work")
            return original_link(*args, **kwargs)

        with patch.object(reports.os, "link", side_effect=create_competing_file):
            with self.assertRaises(FileExistsError):
                self.export()
        self.assertEqual(self.target.read_bytes(), b"someone else's work")
        self.assertEqual(list(self.root.glob(".oceanus-report-*")), [])

    def test_external_source_and_destination_use_separate_approvals(self):
        source = self.base / "outside.md"
        source.write_text("External report")
        target = self.base / "outside.pdf"
        approval = Mock(return_value=True)
        self.export(source_path=str(source), path=str(target), on_file_approval=approval)
        self.assertEqual([call.args for call in approval.call_args_list], [
            ("read", str(source)), ("write", str(target)),
        ])
        self.assertEqual(target.read_bytes(), PDF)

    def test_external_denial_or_missing_approval_never_renders(self):
        outside = self.base / "outside.md"
        outside.write_text("External report")
        for decision in [None, False, 1, "yes"]:
            for operation in ["read", "write"]:
                approval = None if decision is None else Mock(return_value=decision)
                options = {"on_file_approval": approval}
                if operation == "read":
                    options["source_path"] = str(outside)
                else:
                    options["path"] = str(self.base / "outside.pdf")
                with self.subTest(decision=decision, operation=operation), self.assertRaises(PermissionError):
                    self.export(**options)
        self.render.assert_not_called()
        self.assert_no_output()

    def test_sensitive_source_and_destination_keep_separate_permissions(self):
        sensitive = self.root / ".ssh"
        sensitive.mkdir()
        source = sensitive / "report.md"
        source.write_text("Private report")
        target = sensitive / "report.pdf"
        with self.assertRaises(PermissionError):
            self.export(source_path=str(source), path=str(target))
        self.render.assert_not_called()
        approval = Mock(return_value=True)
        self.export(source_path=str(source), path=str(target), on_sensitive_approval=approval)
        self.assertEqual([(call.args[0], call.args[1]) for call in approval.call_args_list], [
            ("read", str(source)), ("write", str(target)),
        ])

    def test_invalid_arguments_and_missing_parent_never_render(self):
        for options in [
            {"source_path": None}, {"path": "report.txt"}, {"path": ""},
            {"title": " "}, {"title": "x" * 201}, {"path": "bad\x00.pdf"},
            {"path": "missing/report.pdf"}, {"source_path": "missing.md"},
        ]:
            with self.subTest(options=options), self.assertRaises((ValueError, OSError)):
                self.export(**options)
        self.render.assert_not_called()
        self.assert_no_output()

    def test_invalid_and_oversized_sources_never_render(self):
        for data in [b"", b" \n", b"bad\x00", b"bad\xff", b"x" * 200_001, b"x" * 1_000_001]:
            with self.subTest(length=len(data)):
                self.source.write_bytes(data)
                with self.assertRaises(ValueError):
                    self.export()
        self.render.assert_not_called()
        self.assert_no_output()

    def test_special_source_does_not_block(self):
        self.source.unlink()
        os.mkfifo(self.source)
        with self.assertRaises(ValueError):
            self.export()
        self.render.assert_not_called()

    def test_source_is_a_snapshot_even_if_edited_during_render(self):
        original = self.source.read_bytes()

        def render(markdown, **options):
            self.assertEqual(markdown, original.decode())
            self.source.write_text("New source")
            return PDF

        self.render.side_effect = render
        result = self.export()
        self.assertEqual(result["source_sha256"], hashlib.sha256(original).hexdigest())
        self.assertEqual(self.source.read_text(), "New source")

    def test_render_failure_or_invalid_output_never_publishes(self):
        for error in [TimeoutError("timeout"), InterruptedError("cancelled"), OSError("failed")]:
            with self.subTest(error=error):
                self.render.side_effect = error
                with self.assertRaises(type(error)):
                    self.export()
                self.assert_no_output()
        self.render.side_effect = None
        for data in [None, b"broken", b"%PDF-1.7\npartial"]:
            self.render.return_value = data
            with self.assertRaises(OSError):
                self.export()
            self.assert_no_output()

    def test_cancel_before_read_and_during_external_approval(self):
        stop = Event()
        stop.set()
        with patch.object(reports, "read_edit_snapshot") as read:
            with self.assertRaises(InterruptedError):
                self.export(should_cancel=stop.is_set)
            read.assert_not_called()
        stop.clear()
        external = self.base / "private.md"
        external.write_text("Private source")

        def approve(operation, path):
            stop.set()
            return True

        with self.assertRaises(InterruptedError):
            self.export(source_path=str(external), on_file_approval=approve, should_cancel=stop.is_set)
        self.render.assert_not_called()
        self.assert_no_output()

    def test_cancel_after_render_and_before_publication(self):
        stop = Event()

        def render(*args, **kwargs):
            stop.set()
            return PDF

        self.render.side_effect = render
        with self.assertRaises(InterruptedError):
            self.export(should_cancel=stop.is_set)
        self.assert_no_output()
        self.render.side_effect = None
        stop.clear()
        with patch.object(reports.os, "fsync", side_effect=lambda fd: stop.set()):
            with self.assertRaises(InterruptedError):
                self.export(should_cancel=stop.is_set)
        self.assert_no_output()

    def test_write_failure_removes_temporary_file(self):
        with patch.object(reports.os, "fsync", side_effect=OSError("disk failure")):
            with self.assertRaises(OSError):
                self.export()
        self.assert_no_output()

    def test_parent_replacement_during_render_does_not_redirect_output(self):
        parent = self.root / "exports"
        parent.mkdir()
        moved = self.root / "old-exports"

        def render(*args, **kwargs):
            parent.rename(moved)
            parent.mkdir()
            return PDF

        self.render.side_effect = render
        with self.assertRaises(PermissionError):
            self.export(path="exports/report.pdf")
        self.assertEqual(list(parent.iterdir()), [])
        self.assertEqual(list(moved.iterdir()), [])

    def test_symlink_parent_retarget_during_render_is_rejected(self):
        first = self.root / "first"
        second = self.base / "second"
        first.mkdir()
        second.mkdir()
        link = self.root / "exports"
        link.symlink_to(first, target_is_directory=True)

        def render(*args, **kwargs):
            link.unlink()
            link.symlink_to(second, target_is_directory=True)
            return PDF

        self.render.side_effect = render
        with self.assertRaises(PermissionError):
            self.export(path="exports/report.pdf")
        self.assertEqual(list(first.iterdir()), [])
        self.assertEqual(list(second.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
