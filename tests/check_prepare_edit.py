"""Preparing an edit must not write. All files are temporary."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from agent_core.tools.edits import prepare_edit


class PrepareEditTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.root = self.base / "workspace"
        self.root.mkdir()
        self.file = self.root / "demo.py"
        self.raw = b"def add(a, b):\n    return a - b\n"
        self.file.write_bytes(self.raw)

    def prepare(self, old="a - b", new="a + b", **kwargs):
        return prepare_edit("demo.py", old, new, workspace_root=self.root, **kwargs)

    def test_preparation_preserves_disk_and_records_original_hash(self):
        result = self.prepare()
        self.assertEqual(result, {
            "path": str(self.file),
            "original_sha256": hashlib.sha256(self.raw).hexdigest(),
            "updated_content": "def add(a, b):\n    return a + b\n",
            "diff": "--- original\n+++ updated\n@@ -1,2 +1,2 @@\n"
                    " def add(a, b):\n-    return a - b\n+    return a + b\n",
            "match_mode": "exact",
        })
        self.assertEqual(self.file.read_bytes(), self.raw)

    def test_approval_not_needed_for_internal_read(self):
        approval = Mock()
        self.prepare(on_file_approval=approval)
        approval.assert_not_called()

    def test_external_approval_is_read_only_and_not_cached(self):
        external = self.base / "outside.py"
        external.write_bytes(self.raw)
        approval = Mock(return_value=True)
        result = prepare_edit(str(external), "a - b", "a + b", workspace_root=self.root,
                              on_file_approval=approval)
        approval.assert_called_once_with("read", str(external))
        self.assertEqual(result["path"], str(external))
        self.assertEqual(external.read_bytes(), self.raw)
        with self.assertRaises(PermissionError):
            prepare_edit(str(external), "a - b", "a + b", workspace_root=self.root)

    def test_denied_read_prevents_replacement_and_diff(self):
        external = self.base / "outside.py"
        external.write_bytes(self.raw)
        with patch("agent_core.tools.edits.replace_once") as replace:
            with patch("agent_core.tools.edits.build_edit_preview") as preview:
                with self.assertRaises(PermissionError):
                    prepare_edit(str(external), "a - b", "a + b", workspace_root=self.root,
                                 on_file_approval=Mock(return_value=False))
                replace.assert_not_called()
                preview.assert_not_called()

    def test_invalid_or_ambiguous_replacement_never_changes_disk(self):
        for old, new, error in (("missing", "new", ValueError), ("a", "x", ValueError),
                                ("", "x", ValueError), ("a - b", "a - b", ValueError),
                                (None, "x", TypeError), ("a - b", None, TypeError)):
            with self.subTest(old=old, new=new):
                with self.assertRaises(error):
                    self.prepare(old, new)
                self.assertEqual(self.file.read_bytes(), self.raw)

    def test_nul_and_unencodable_replacement_are_rejected(self):
        for new in ("\x00", "\ud800"):
            with self.subTest(new=repr(new)):
                with self.assertRaises(ValueError):
                    self.prepare(new=new)
                self.assertEqual(self.file.read_bytes(), self.raw)

    def test_updated_size_limit_is_in_bytes_and_accepts_exact_fit(self):
        # Most text is unchanged and outside the diff context.
        raw = b"x" * 999_990 + b"\n1\n2\n3\nx\n"
        self.assertEqual(len(raw), 999_999)
        self.file.write_bytes(raw)
        result = self.prepare("3\nx\n", "3\nxx\n")
        self.assertEqual(len(result["updated_content"].encode("utf-8")), 1_000_000)
        with self.assertRaises(ValueError):
            self.prepare("3\nx\n", "3\nxxx\n")
        with self.assertRaises(ValueError):
            self.prepare("3\nx\n", "3\n🙂\n")
        self.assertEqual(self.file.read_bytes(), raw)

    def test_truncated_diff_is_rejected_not_returned_for_approval(self):
        self.file.write_bytes(b"x" * 17_000)
        with self.assertRaises(ValueError) as caught:
            self.prepare("x" * 17_000, "new")
        # The error says the limit, so the model can size its next edit
        message = str(caught.exception)
        self.assertIn("16,000 characters", message)
        self.assertIn("smaller edits", message)
        self.assertEqual(self.file.read_bytes(), b"x" * 17_000)

    def test_deletion_preserves_bom_unicode_and_crlf(self):
        raw = "\ufeff# 日本語\r\nremove\r\nkeep".encode("utf-8")
        self.file.write_bytes(raw)
        result = self.prepare("remove\r\n", "")
        self.assertEqual(result["updated_content"], "\ufeff# 日本語\r\nkeep")
        self.assertEqual(result["original_sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(self.file.read_bytes(), raw)

    def test_prepared_proposal_does_not_change_when_file_changes(self):
        result = self.prepare()
        self.file.write_bytes(b"user's later edit\n")
        self.assertEqual(result["original_sha256"], hashlib.sha256(self.raw).hexdigest())
        self.assertEqual(result["updated_content"], "def add(a, b):\n    return a + b\n")
        self.assertNotEqual(result["original_sha256"], hashlib.sha256(self.file.read_bytes()).hexdigest())


if __name__ == "__main__":
    unittest.main()
