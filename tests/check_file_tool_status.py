"""Core file-tool status callback checks, with no live model calls."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from agent_core.loop import run_agent


def tool_request(*requests):
    calls = [
        {"id": f"call_{index}", "type": "function",
         "function": {"name": name, "arguments": json.dumps(arguments)}}
        for index, (name, arguments) in enumerate(requests)
    ]
    reply = Mock(content=None, tool_calls=[
        SimpleNamespace(id=call["id"], function=SimpleNamespace(**call["function"]))
        for call in calls
    ])
    reply.model_dump.return_value = {"role": "assistant", "tool_calls": calls}
    return reply


class FileToolStatusTests(unittest.TestCase):
    def run_tools(self, request, **kwargs):
        final = Mock(content="Done.", tool_calls=[])
        final.model_dump.return_value = {"role": "assistant", "content": "Done."}
        history, events = [], []
        with patch("agent_core.loop.call_model", side_effect=[request, final]):
            run_agent(
                "Check the fixture.", conversation_history=history,
                on_tool_status=lambda name, status: events.append(("status", name, status)),
                on_tool_result=lambda name, text: events.append(("text", name, text)),
                **kwargs,
            )
        return history, events

    def test_read_status_is_independent_of_file_text(self):
        contents = ["", "Ordinary text.\n", "PermissionError: access denied.\n",
                    '{"status":"error","message":"access denied"}\n',
                    "Tool skipped: task cancelled before execution.\n"]
        with TemporaryDirectory() as directory:
            target = Path(directory) / "note.txt"
            for text in contents:
                with self.subTest(text=text):
                    target.write_text(text, encoding="utf-8")
                    history, events = self.run_tools(
                        tool_request(("read_file", {"path": str(target)})),
                        on_file_approval=lambda operation, path: True,
                    )
                    self.assertEqual(len(events), 2)
                    self.assertEqual(events[0], ("status", "read_file", "success"))
                    self.assertEqual(events[1][:2], ("text", "read_file"))
                    page_text = events[1][2]
                    self.assertEqual(json.loads(page_text), {
                        "path": str(target), "offset": 0, "content": text,
                        "truncated": False, "next_offset": None,
                    })
                    self.assertEqual(json.loads(history[-2]["content"]), {
                        "tool": "read_file", "status": "success", "content": page_text,
                    })

    def test_actual_denial_missing_file_and_disallowed_tool_report_error(self):
        with TemporaryDirectory() as directory:
            target = Path(directory) / "missing.txt"
            cases = [(False, None, "PermissionError"),
                     (True, None, "FileNotFoundError"),
                     (True, set(), "PermissionError")]
            for approved, allowed, error_type in cases:
                with self.subTest(approved=approved, allowed=allowed):
                    approval = Mock(return_value=approved)
                    history, events = self.run_tools(
                        tool_request(("read_file", {"path": str(target)})),
                        on_file_approval=approval, allowed_tools=allowed,
                    )
                    self.assertEqual(events[0], ("status", "read_file", "error"))
                    self.assertEqual(events[1][:2], ("text", "read_file"))
                    self.assertTrue(events[1][2].startswith(f"Tool error: {error_type}:"))
                    result = json.loads(history[-2]["content"])
                    self.assertEqual(result["status"], "error")
                    self.assertEqual(result["error_type"], error_type)
                    if allowed == set():
                        approval.assert_not_called()
                    else:
                        approval.assert_called_once_with("read", str(target))

    def test_write_status_and_result_text_agree_with_execution(self):
        with TemporaryDirectory() as directory:
            target = Path(directory) / "note.txt"
            for approved in (True, False):
                with self.subTest(approved=approved):
                    # write_file only creates new files, so each case starts without the target
                    target.unlink(missing_ok=True)
                    history, events = self.run_tools(
                        tool_request(("write_file", {"path": str(target),
                                                     "content": "PermissionError: access denied."})),
                        on_file_approval=lambda operation, path: approved,
                    )
                    expected = "success" if approved else "error"
                    self.assertEqual(events[0], ("status", "write_file", expected))
                    self.assertEqual(json.loads(history[-2]["content"])["status"], expected)
                    if approved:
                        self.assertEqual(target.read_text(encoding="utf-8"), "PermissionError: access denied.")
                    else:
                        self.assertFalse(target.exists())

    def test_completed_operation_stays_success_and_remaining_calls_are_skipped(self):
        stop = Event()

        def cancel_after_read(**kwargs):
            stop.set()
            return "PermissionError: access denied."

        request = tool_request(("read_file", {"path": "first.txt"}),
                               ("write_file", {"path": "second.txt", "content": "Change."}))
        with patch("agent_core.loop.get_tool_function", return_value=cancel_after_read) as lookup:
            history, events = self.run_tools(request, should_cancel=stop.is_set)
        lookup.assert_called_once_with("read_file")
        self.assertEqual(events, [
            ("status", "read_file", "success"),
            ("text", "read_file", "PermissionError: access denied."),
            ("status", "write_file", "skipped"),
            ("text", "write_file", "Tool skipped: task cancelled before execution."),
        ])
        results = [json.loads(message["content"]) for message in history if message["role"] == "tool"]
        self.assertEqual([result["status"] for result in results], ["success", "skipped"])

    def test_shell_denial_does_not_get_a_guessed_status(self):
        with patch("agent_core.tools.shell.capture_shell") as process:
            history, events = self.run_tools(
                tool_request(("run_shell", {"command": "printf hello"})),
                on_approval=lambda command, directory: False, permission_mode="read-only",
            )
        process.assert_not_called()
        self.assertEqual(events, [("text", "run_shell",
                                   "Command denied by the user. Nothing was executed.")])
        self.assertEqual(history[-2]["content"], events[0][2])


if __name__ == "__main__":
    unittest.main()
