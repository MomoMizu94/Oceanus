"""Storage limits, locking, and quota failures. Uses temporary files only."""
import fcntl
import multiprocessing
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from agent_core.output_store import OutputStorageFullError, save_output_log
from agent_core.tools.shell import run_shell
from tests.shell_fixtures import captured_result


def hold_directory_lock(directory, ready, release):
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        ready.set()
        release.wait(10)
    finally:
        os.close(descriptor)


class OutputBudgetTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.logs = self.root / "logs"

    def save(self, text, **options):
        return save_output_log(text, output_dir=self.logs, **options)

    def test_default_byte_budget_is_100_mib(self):
        self.logs.mkdir()
        # Sparse fixture: checks logical content size without writing 100 MiB.
        with (self.logs / "existing.txt").open("wb") as existing:
            existing.truncate(100 * 1024 * 1024)
        with self.assertRaises(OutputStorageFullError):
            self.save("x")

    def test_default_file_budget_is_1000(self):
        self.logs.mkdir()
        for number in range(1000):
            (self.logs / f"existing-{number}.txt").touch()
        with self.assertRaises(OutputStorageFullError):
            self.save("")

    def test_exact_byte_budget_accepts_log_and_next_write_preserves_it(self):
        first = self.save("hello", max_total_bytes=5)
        with self.assertRaises(OutputStorageFullError):
            self.save("!", max_total_bytes=5)
        self.assertEqual(list(self.logs.iterdir()), [Path(first["path"])])
        self.assertEqual(Path(first["path"]).read_text(), "hello")

    def test_utf8_bytes_determine_quota_not_character_count(self):
        first = self.save("🙂", max_total_bytes=5)
        self.assertEqual(first["stored_chars"], 1)
        with self.assertRaises(OutputStorageFullError):
            self.save("é", max_total_bytes=5)
        second = self.save("a", max_total_bytes=5)
        self.assertEqual(sum(path.stat().st_size for path in self.logs.iterdir()), 5)
        self.assertEqual(Path(second["path"]).read_text(), "a")

    def test_per_log_character_cap_is_applied_before_byte_budget(self):
        result = self.save("🙂extra", max_chars=1, max_total_bytes=4)
        self.assertTrue(result["truncated"])
        self.assertEqual(Path(result["path"]).read_bytes(), "🙂".encode())

    def test_single_oversized_log_creates_no_file(self):
        with patch("agent_core.output_store.NamedTemporaryFile") as create:
            with self.assertRaises(OutputStorageFullError):
                self.save("too large", max_total_bytes=3)
            create.assert_not_called()
        self.assertEqual(list(self.logs.iterdir()), [])

    def test_empty_files_count_toward_file_limit(self):
        first = self.save("", max_files=2)
        second = self.save("", max_files=2)
        with self.assertRaises(OutputStorageFullError):
            self.save("", max_files=2)
        self.assertEqual(set(self.logs.iterdir()), {Path(first["path"]), Path(second["path"])})

    def test_existing_files_count_without_in_memory_accounting(self):
        self.logs.mkdir()
        existing = self.logs / "older-log.txt"
        existing.write_bytes(b"older")
        with self.assertRaises(OutputStorageFullError):
            self.save("new", max_total_bytes=6)
        self.assertEqual(existing.read_bytes(), b"older")

    def test_byte_budget_sums_all_existing_files(self):
        self.logs.mkdir()
        first = self.logs / "first.txt"
        second = self.logs / "second.txt"
        first.write_bytes(b"aaaa")
        second.write_bytes(b"bbbb")
        # Either file alone fits with the new text, but their combined size does not.
        with self.assertRaises(OutputStorageFullError):
            self.save("ccc", max_total_bytes=10)
        self.assertEqual(set(self.logs.iterdir()), {first, second})
        self.assertEqual(first.read_bytes(), b"aaaa")
        self.assertEqual(second.read_bytes(), b"bbbb")

    def test_manual_deletion_of_test_log_releases_budget(self):
        first = self.save("hello", max_total_bytes=5, max_files=1)
        Path(first["path"]).unlink()
        second = self.save("world", max_total_bytes=5, max_files=1)
        self.assertEqual(Path(second["path"]).read_text(), "world")

    def test_invalid_budgets_fail_before_creating_directory(self):
        for name in ("max_total_bytes", "max_files"):
            for value in (0, -1, True, "100", None, 1.5):
                with self.subTest(name=name, value=value):
                    with self.assertRaises(ValueError):
                        self.save("text", **{name: value})
                    self.assertFalse(self.logs.exists())

    def test_symlink_or_subdirectory_is_rejected_without_following_it(self):
        self.logs.mkdir()
        outside = self.root / "outside.txt"
        outside.write_text("Keep this")
        link = self.logs / "link.txt"
        link.symlink_to(outside)
        with self.assertRaises(OSError):
            self.save("new")
        self.assertEqual(outside.read_text(), "Keep this")
        link.unlink()
        (self.logs / "subdir").mkdir()
        with self.assertRaises(OSError):
            self.save("new")

    def test_lock_is_held_during_file_creation(self):
        def create(*args, **kwargs):
            descriptor = os.open(self.logs, os.O_RDONLY | os.O_DIRECTORY)
            try:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            finally:
                os.close(descriptor)
            return NamedTemporaryFile(*args, **kwargs)
        with patch("agent_core.output_store.NamedTemporaryFile", side_effect=create):
            self.save("hello")

    def test_other_process_lock_prevents_write_without_waiting(self):
        self.logs.mkdir()
        context = multiprocessing.get_context("fork")
        ready, release = context.Event(), context.Event()
        process = context.Process(target=hold_directory_lock, args=(str(self.logs), ready, release))
        process.start()
        try:
            self.assertTrue(ready.wait(3), "Lock holder failed to start")
            with self.assertRaises(BlockingIOError):
                self.save("new")
            self.assertEqual(list(self.logs.iterdir()), [])
        finally:
            release.set()
            process.join(3)
            if process.is_alive():
                process.terminate()
                process.join(3)
        self.assertEqual(process.exitcode, 0)
        self.assertEqual(Path(self.save("after release")["path"]).read_text(), "after release")

    def test_write_failure_cleans_partial_log_and_releases_lock(self):
        def fail_write(*args, **kwargs):
            handle = NamedTemporaryFile(*args, **kwargs)
            handle.write = Mock(side_effect=OSError("disk full"))
            return handle
        with patch("agent_core.output_store.NamedTemporaryFile", side_effect=fail_write):
            with self.assertRaisesRegex(OSError, "disk full"):
                self.save("failed")
        self.assertEqual(list(self.logs.iterdir()), [])
        self.assertEqual(Path(self.save("retry storage")["path"]).read_text(), "retry storage")

    def test_budget_failure_preserves_shell_exit_code_and_preview_without_retry(self):
        existing = self.save("keep", max_total_bytes=4)

        def capped_save(text):
            return self.save(text, max_total_bytes=4)

        with patch("agent_core.tools.shell.save_output_log", side_effect=capped_save), patch(
            "agent_core.tools.shell.capture_shell", return_value=captured_result("x" * 5000, "error details", returncode=7)
        ) as reader:
            result = run_shell("test", on_approval=lambda *_: True)
        reader.assert_called_once()
        self.assertIn("Exit code: 7", result)
        self.assertIn("STDOUT:\n" + "x" * 4000, result)
        self.assertIn("STDERR:\nerror details", result)
        self.assertIn("Log unavailable (OutputStorageFullError)", result)
        self.assertIn("omitted output was not retained", result)
        self.assertEqual(Path(existing["path"]).read_text(), "keep")


if __name__ == "__main__":
    unittest.main()
