"""Sensitive exact edits, symlink scope, cancellation, and CLI dispatch.

All files contain fake data in temporary directories. Model replies are mocked.
"""

from contextlib import chdir, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

from agent_core.cli import main
from agent_core.loop import run_agent
from agent_core.memory.session import load_session, save_session
from agent_core.sensitive_paths import sensitive_path_reason
from agent_core.tools.edits import (
    apply_edit, edit_file, prepare_edit, read_edit_snapshot, verify_edit_snapshot,
)
from tests.check_tool_allowlist import final_reply, request


class SensitiveEditPreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name).resolve()
        self.root = self.base / "workspace"
        self.root.mkdir()
        self.target = self.root / ".env"
        self.raw = b"FAKE_VALUE=old\nKEEP_THIS=yes\n"
        self.target.write_bytes(self.raw)

    def test_approved_snapshot_and_preparation_preserve_the_file(self):
        approval = Mock(return_value=True)
        snapshot = read_edit_snapshot(".env", workspace_root=self.root,
                                      on_sensitive_approval=approval)
        self.assertEqual(snapshot["content"], self.raw.decode())
        proposal = prepare_edit(".env", "FAKE_VALUE=old", "FAKE_VALUE=new",
                                workspace_root=self.root, on_sensitive_approval=approval)
        self.assertEqual(proposal["updated_content"], self.raw.decode().replace("old", "new"))
        self.assertIn("-FAKE_VALUE=old", proposal["diff"])
        self.assertIn("+FAKE_VALUE=new", proposal["diff"])
        self.assertEqual([call.args for call in approval.call_args_list],
                         [("read", str(self.target), sensitive_path_reason(self.target))] * 2)
        self.assertEqual(self.target.read_bytes(), self.raw)

    def test_missing_or_denied_approval_stops_before_read_and_diff(self):
        for approval in (None, Mock(return_value=False), Mock(return_value=1)):
            with self.subTest(approval=approval):
                with patch("agent_core.tools.edits.os.open") as opened, patch(
                    "agent_core.tools.edits.replace_once"
                ) as replace, patch("agent_core.tools.edits.build_edit_preview") as preview:
                    with self.assertRaises(PermissionError):
                        prepare_edit(".env", "old", "new", workspace_root=self.root,
                                     on_sensitive_approval=approval)
                    opened.assert_not_called()
                    replace.assert_not_called()
                    preview.assert_not_called()
                self.assertEqual(self.target.read_bytes(), self.raw)

    def test_external_preparation_requires_both_read_approvals(self):
        target = self.base / ".env.local"
        target.write_bytes(self.raw)
        for allow_external in (False, True):
            with self.subTest(allow_external=allow_external):
                sensitive = Mock(return_value=True)
                external = Mock(return_value=allow_external)
                options = dict(workspace_root=self.root, on_sensitive_approval=sensitive,
                               on_file_approval=external)
                if allow_external:
                    proposal = prepare_edit(str(target), "old", "new", **options)
                    self.assertEqual(proposal["path"], str(target))
                else:
                    with self.assertRaises(PermissionError):
                        prepare_edit(str(target), "old", "new", **options)
                sensitive.assert_called_once_with("read", str(target), sensitive_path_reason(target))
                external.assert_called_once_with("read", str(target))
                self.assertEqual(target.read_bytes(), self.raw)


class SensitiveEditVerificationTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.target = self.root / ".env"
        self.raw = b"FAKE_VALUE=old\nKEEP_THIS=yes\n"
        self.target.write_bytes(self.raw)
        self.preparation_approval = Mock(return_value=True)
        self.proposal = prepare_edit(
            ".env", "old", "new", workspace_root=self.root,
            on_sensitive_approval=self.preparation_approval,
        )

    def test_approved_verification_returns_current_snapshot_without_writing(self):
        approval = Mock(return_value=True)
        before = dict(self.proposal)
        current = verify_edit_snapshot(
            self.proposal, workspace_root=self.root, on_sensitive_approval=approval,
        )
        approval.assert_called_once_with(
            "read", str(self.target), sensitive_path_reason(self.target),
        )
        self.assertEqual(current["content"], self.raw.decode())
        self.assertEqual(current["sha256"], self.proposal["original_sha256"])
        self.assertEqual(self.proposal, before)
        self.assertEqual(self.target.read_bytes(), self.raw)

    def test_preparation_approval_does_not_authorize_a_separate_verification(self):
        for approval in (None, Mock(return_value=False), Mock(return_value=1)):
            with self.subTest(approval=approval):
                with patch("agent_core.tools.edits.os.open") as opened:
                    with self.assertRaises(PermissionError):
                        verify_edit_snapshot(
                            self.proposal, workspace_root=self.root,
                            on_sensitive_approval=approval,
                        )
                    opened.assert_not_called()
                self.assertEqual(self.target.read_bytes(), self.raw)
        self.preparation_approval.assert_called_once()

    def test_approval_does_not_allow_stale_contents(self):
        changed = b"FAKE_VALUE=edited_elsewhere\nKEEP_THIS=yes\n"

        def approve(operation, path, reason):
            self.target.write_bytes(changed)
            return True

        before = dict(self.proposal)
        with self.assertRaises(ValueError):
            verify_edit_snapshot(
                self.proposal, workspace_root=self.root, on_sensitive_approval=approve,
            )
        self.assertEqual(self.target.read_bytes(), changed)
        self.assertEqual(self.proposal, before)


class SensitiveEditPathTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.target = self.root / "settings.txt"
        self.alias = self.root / ".env"
        self.raw = b"FAKE_VALUE=old\n"
        self.target.write_bytes(self.raw)
        self.alias.symlink_to(self.target)
        self.proposal = prepare_edit(
            ".env", "old", "new", workspace_root=self.root,
            on_sensitive_approval=Mock(return_value=True),
        )

    def test_sensitive_alias_still_requires_approval_during_verification(self):
        self.assertEqual(self.proposal["path"], str(self.target))
        self.assertEqual(self.proposal["access_path"], str(self.alias))
        for approval in (None, Mock(return_value=False)):
            with self.subTest(approval=approval):
                with patch("agent_core.tools.edits.os.open") as opened:
                    with self.assertRaises(PermissionError):
                        verify_edit_snapshot(
                            self.proposal, workspace_root=self.root,
                            on_sensitive_approval=approval,
                        )
                    opened.assert_not_called()
        approval = Mock(return_value=True)
        current = verify_edit_snapshot(
            self.proposal, workspace_root=self.root, on_sensitive_approval=approval,
        )
        approval.assert_called_once_with(
            "read", str(self.target), sensitive_path_reason(self.alias),
        )
        self.assertEqual(current["content"], self.raw.decode())
        self.assertEqual(self.target.read_bytes(), self.raw)

    def test_retargeted_alias_is_rejected_even_with_identical_contents(self):
        other = self.root / "other.txt"
        other.write_bytes(self.raw)
        self.alias.unlink()
        self.alias.symlink_to(other)
        with self.assertRaises(ValueError):
            verify_edit_snapshot(
                self.proposal, workspace_root=self.root,
                on_sensitive_approval=Mock(return_value=True),
            )
        self.assertEqual(self.target.read_bytes(), self.raw)
        self.assertEqual(other.read_bytes(), self.raw)

    def test_removed_alias_does_not_fall_back_to_the_old_target(self):
        self.alias.unlink()
        with self.assertRaises(FileNotFoundError):
            verify_edit_snapshot(
                self.proposal, workspace_root=self.root,
                on_sensitive_approval=Mock(return_value=True),
            )
        self.assertFalse(self.alias.exists())
        self.assertEqual(self.target.read_bytes(), self.raw)


class SensitiveEditTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name).resolve()
        self.root = self.base / "workspace"
        self.root.mkdir()
        self.target = self.root / ".env"
        self.raw = b"FAKE_VALUE=old\nKEEP_THIS=yes\n"
        self.target.write_bytes(self.raw)

    def edit(self, path=None, **options):
        return edit_file(str(path or self.target), "FAKE_VALUE=old", "FAKE_VALUE=new",
                         workspace_root=self.root, **options)

    def run_edit(self, path=None, extra=None, history=None, **options):
        history = [] if history is None else history
        arguments = {"path": str(path or self.target), "old_text": "FAKE_VALUE=old",
                     "new_text": "FAKE_VALUE=new", **(extra or {})}
        with chdir(self.root), patch("agent_core.loop.call_model", side_effect=[
            request("edit_file", arguments=json.dumps(arguments)), final_reply()
        ]):
            answer = run_agent("Edit the fake fixture.", conversation_history=history, **options)
        result = json.loads([m for m in history if m["role"] == "tool"][-1]["content"])
        return answer, result, history

    def assert_unchanged(self, path=None):
        self.assertEqual((path or self.target).read_bytes(), self.raw)
        self.assertEqual(list(self.root.glob(".oceanus-edit-*")), [])
        self.assertEqual(list(self.base.glob(".oceanus-edit-*")), [])

    def test_snapshot_preparation_and_verification_forward_approval(self):
        approval = Mock(return_value=True)
        snapshot = read_edit_snapshot(str(self.target), workspace_root=self.root,
                                      on_sensitive_approval=approval)
        self.assertEqual(snapshot["content"], self.raw.decode())
        proposal = prepare_edit(str(self.target), "old", "new", workspace_root=self.root,
                                on_sensitive_approval=approval)
        verify_edit_snapshot(proposal, workspace_root=self.root, on_sensitive_approval=approval)
        self.assertEqual([call.args[0] for call in approval.call_args_list], ["read"] * 3)
        self.assert_unchanged()

    def test_read_approval_diff_and_write_approval_are_separate(self):
        events = []
        def sensitive(operation, path, reason):
            events.append(operation)
            self.assertEqual(path, str(self.target))
            self.assertEqual(reason, sensitive_path_reason(self.target))
            return True
        def review(path, diff):
            events.append("diff")
            self.assertIn("-FAKE_VALUE=old", diff)
            self.assertIn("+FAKE_VALUE=new", diff)
            return True
        self.edit(on_sensitive_approval=sensitive, on_edit_approval=review)
        self.assertEqual(events, ["read", "diff", "write"])
        self.assertEqual(self.target.read_bytes(), self.raw.replace(b"old", b"new"))

    def test_missing_denied_and_truthy_read_approval_block_io_and_diff(self):
        for approval in (None, Mock(return_value=False), Mock(return_value=1), Mock(return_value="yes")):
            with self.subTest(approval=approval):
                review = Mock(return_value=True)
                with patch("agent_core.tools.edits.os.open") as opened:
                    with self.assertRaises(PermissionError):
                        self.edit(on_sensitive_approval=approval, on_edit_approval=review)
                    opened.assert_not_called()
                review.assert_not_called()
                self.assert_unchanged()

    def test_denied_sensitive_write_never_creates_a_temporary_file(self):
        sensitive = Mock(side_effect=[True, False])
        with patch("agent_core.tools.edits.NamedTemporaryFile") as temporary:
            with self.assertRaises(PermissionError):
                self.edit(on_sensitive_approval=sensitive, on_edit_approval=Mock(return_value=True))
            temporary.assert_not_called()
        self.assertEqual([call.args[0] for call in sensitive.call_args_list], ["read", "write"])
        self.assert_unchanged()

    def test_denied_diff_does_not_request_write_permission(self):
        sensitive = Mock(return_value=True)
        with self.assertRaises(PermissionError):
            self.edit(on_sensitive_approval=sensitive, on_edit_approval=Mock(return_value=False))
        self.assertEqual([call.args[0] for call in sensitive.call_args_list], ["read"])
        self.assert_unchanged()

    def test_direct_writer_requires_new_permissions_after_preparation(self):
        proposal = prepare_edit(str(self.target), "old", "new", workspace_root=self.root,
                                on_sensitive_approval=Mock(return_value=True))
        review = Mock(return_value=True)
        with self.assertRaises(PermissionError):
            apply_edit(proposal, workspace_root=self.root, on_edit_approval=review)
        review.assert_not_called()
        sensitive = Mock(return_value=True)
        apply_edit(proposal, workspace_root=self.root, on_edit_approval=review,
                   on_sensitive_approval=sensitive)
        self.assertEqual([call.args[0] for call in sensitive.call_args_list], ["read", "write"])

    def test_sensitive_and_external_permissions_remain_separate(self):
        target = self.base / ".env.local"
        target.write_bytes(self.raw)
        events = []
        def sensitive(operation, path, reason):
            events.append("sensitive " + operation)
            return True
        def external(operation, path):
            events.append("external " + operation)
            return True
        def review(*args):
            events.append("diff")
            return True
        self.edit(target, on_sensitive_approval=sensitive, on_file_approval=external,
                  on_edit_approval=review)
        self.assertEqual(events, ["sensitive read", "external read", "diff",
                                  "sensitive write", "external write"])

    def test_external_write_denial_still_blocks_after_sensitive_approval(self):
        target = self.base / ".env.local"
        target.write_bytes(self.raw)
        with self.assertRaises(PermissionError):
            self.edit(target, on_sensitive_approval=Mock(return_value=True),
                      on_file_approval=Mock(side_effect=[True, False]),
                      on_edit_approval=Mock(return_value=True))
        self.assert_unchanged(target)

    def test_sensitive_symlink_alias_keeps_write_approval(self):
        ordinary = self.root / "ordinary.txt"
        ordinary.write_bytes(self.raw)
        alias = self.root / ".env.local"
        alias.symlink_to(ordinary)
        approval = Mock(side_effect=[True, False])
        with self.assertRaises(PermissionError):
            self.edit(alias, on_sensitive_approval=approval, on_edit_approval=Mock(return_value=True))
        self.assertEqual([call.args[0] for call in approval.call_args_list], ["read", "write"])
        for call in approval.call_args_list:
            self.assertEqual(call.args[1], str(ordinary))
            self.assertEqual(call.args[2], sensitive_path_reason(alias))
        self.assert_unchanged(ordinary)
        self.assertTrue(alias.is_symlink())

    def test_alias_path_survives_separate_preparation_and_application(self):
        ordinary = self.root / "ordinary.txt"
        ordinary.write_bytes(self.raw)
        alias = self.root / ".env.local"
        alias.symlink_to(ordinary)
        proposal = prepare_edit(str(alias), "old", "new", workspace_root=self.root,
                                on_sensitive_approval=Mock(return_value=True))
        with self.assertRaises(PermissionError):
            apply_edit(proposal, workspace_root=self.root, on_edit_approval=Mock(return_value=True))
        approval = Mock(return_value=True)
        apply_edit(proposal, workspace_root=self.root, on_sensitive_approval=approval,
                   on_edit_approval=Mock(return_value=True))
        self.assertEqual([call.args[0] for call in approval.call_args_list], ["read", "write"])
        self.assertEqual(ordinary.read_bytes(), self.raw.replace(b"old", b"new"))
        self.assertTrue(alias.is_symlink())

    def test_ordinary_alias_to_sensitive_target_also_requires_both_permissions(self):
        alias = self.root / "ordinary.txt"
        alias.symlink_to(self.target)
        approval = Mock(return_value=True)
        self.edit(alias, on_sensitive_approval=approval, on_edit_approval=Mock(return_value=True))
        self.assertEqual([call.args[0] for call in approval.call_args_list], ["read", "write"])
        self.assertEqual(self.target.read_bytes(), self.raw.replace(b"old", b"new"))

    def test_alias_retargeted_during_review_does_not_change_either_file(self):
        ordinary = self.root / "ordinary.txt"
        ordinary.write_bytes(self.raw)
        other = self.root / "other.txt"
        other.write_bytes(self.raw)
        alias = self.root / ".env.local"
        alias.symlink_to(ordinary)
        def redirect(*args):
            alias.unlink()
            alias.symlink_to(other)
            return True
        with self.assertRaises(ValueError):
            self.edit(alias, on_sensitive_approval=Mock(return_value=True), on_edit_approval=redirect)
        self.assert_unchanged(ordinary)
        self.assert_unchanged(other)

    def test_changes_during_sensitive_write_approval_preserve_user_edits(self):
        def sensitive(operation, path, reason):
            if operation == "write":
                self.target.write_bytes(b"User changes during approval\n")
            return True
        with self.assertRaises(ValueError):
            self.edit(on_sensitive_approval=sensitive, on_edit_approval=Mock(return_value=True))
        self.assertEqual(self.target.read_bytes(), b"User changes during approval\n")
        self.assertEqual(list(self.root.glob(".oceanus-edit-*")), [])

    def test_read_grants_do_not_survive_another_edit_or_resume(self):
        _, result, history = self.run_edit(on_sensitive_approval=Mock(return_value=True),
                                           on_edit_approval=Mock(return_value=True))
        self.assertEqual(result["status"], "success")
        self.target.write_bytes(self.raw)
        saved = self.base / "session.json"
        save_session(saved, history)
        approval = Mock(return_value=False)
        _, result, _ = self.run_edit(history=load_session(saved), on_sensitive_approval=approval,
                                     on_edit_approval=Mock(return_value=True))
        self.assertEqual(result["error_type"], "PermissionError")
        self.assertEqual([call.args[0] for call in approval.call_args_list], ["read"])
        self.assert_unchanged()

    def test_loop_dispatch_and_callback_argument_protection(self):
        approval = Mock(return_value=True)
        _, result, history = self.run_edit(on_sensitive_approval=approval,
                                           on_edit_approval=Mock(return_value=True))
        self.assertEqual(result["status"], "success")
        self.assertEqual(history[-2]["tool_call_id"], "call_0")
        self.assertEqual([call.args[0] for call in approval.call_args_list], ["read", "write"])
        self.target.write_bytes(self.raw)
        approval.reset_mock()
        _, result, _ = self.run_edit(extra={"on_sensitive_approval": True},
                                     on_sensitive_approval=approval,
                                     on_edit_approval=Mock(return_value=True))
        self.assertEqual(result["error_type"], "TypeError")
        approval.assert_not_called()
        self.assert_unchanged()

    def test_cancellation_during_sensitive_read_or_write_prevents_commit(self):
        for stage in ("read", "write"):
            with self.subTest(stage=stage):
                stop = Event()
                def sensitive(operation, path, reason):
                    if operation == stage:
                        stop.set()
                    return True
                with patch("agent_core.tools.edits.os.replace") as replace:
                    answer, result, _ = self.run_edit(on_sensitive_approval=sensitive,
                                                     on_edit_approval=Mock(return_value=True),
                                                     should_cancel=stop.is_set)
                    replace.assert_not_called()
                self.assertEqual(answer, "Task cancelled.")
                self.assertEqual(result["error_type"], "PermissionError")
                self.assert_unchanged()

    def test_direct_edit_checks_cancellation_after_sensitive_callback(self):
        stop = Event()
        def cancel(*args):
            stop.set()
            return True
        with patch("agent_core.tools.edits.os.open") as opened:
            with self.assertRaises(PermissionError):
                self.edit(on_sensitive_approval=cancel, on_edit_approval=Mock(return_value=True),
                          should_cancel=stop.is_set)
            opened.assert_not_called()
        self.assert_unchanged()

    def test_cancellation_after_commit_keeps_successful_result(self):
        stop = Event()
        real_replace = os.replace
        def commit(*args):
            real_replace(*args)
            stop.set()
        with patch("agent_core.tools.edits.os.replace", side_effect=commit):
            answer, result, _ = self.run_edit(on_sensitive_approval=Mock(return_value=True),
                                             on_edit_approval=Mock(return_value=True),
                                             should_cancel=stop.is_set)
        self.assertEqual(answer, "Task cancelled.")
        self.assertEqual(result["status"], "success")
        self.assertEqual(self.target.read_bytes(), self.raw.replace(b"old", b"new"))

    def test_cli_prompts_for_read_diff_and_write_and_saves_outcome(self):
        for answers, success in ((["y", "y", "y"], True), (["y", "y", "n"], False)):
            with self.subTest(answers=answers):
                self.target.write_bytes(self.raw)
                saved = self.base / "session.json"
                arguments = json.dumps({"path": ".env", "old_text": "old", "new_text": "new"})
                with chdir(self.root), redirect_stdout(StringIO()) as output:
                    with patch("sys.argv", ["oceanus", "Edit fake fixture.", "--tools", "edit_file",
                                            "--save", str(saved)]), patch(
                        "agent_core.loop.call_model", side_effect=[
                            request("edit_file", arguments=arguments), final_reply()]
                    ), patch("builtins.input", side_effect=answers) as prompt:
                        main()
                self.assertEqual(prompt.call_count, 3)
                self.assertIn("Operation: read", output.getvalue())
                self.assertIn("Operation: write", output.getvalue())
                result = json.loads(load_session(saved)[-2]["content"])
                self.assertEqual(result["status"], "success" if success else "error")
                self.assertEqual(self.target.read_bytes(), self.raw.replace(b"old", b"new") if success else self.raw)


if __name__ == "__main__":
    unittest.main()
