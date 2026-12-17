""" Regressions for the failed CSV report session without live model calls """
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from agent_core.tools.files import read_file_page, read_file_lines
from agent_core.loop import run_agent
from agent_core.turn_budget import build_turn_budget_request
from agent_core.model_client import ModelOutputTruncatedError, QWEN_Q4_MODEL
from tests.check_tool_allowlist import request, final_reply
from tests.check_compaction_integration import history_fixture
from tests.check_runtime_notes import runtime_guidance


class EncodedFileTests(unittest.TestCase):
    def test_utf16_pages_and_lines_preserve_unicode_and_line_endings(self):
        text = 'Id\tSumma\r\n1\tää🙂\r\n2\t-10,5\n'
        with TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / 'example.csv'
            for encoding, bom in (('utf-16-le', b'\xff\xfe'), ('utf-16-be', b'\xfe\xff')):
                with self.subTest(encoding=encoding):
                    raw = bom + text.encode(encoding)
                    target.write_bytes(raw)
                    chunks = []
                    offset = 0
                    while True:
                        result = json.loads(read_file_page('example.csv', offset, 3, workspace_root=root))
                        chunks.append(result['content'])
                        if result['next_offset'] is None:
                            break
                        offset = result['next_offset']
                    self.assertEqual(''.join(chunks), text)
                    lines = json.loads(read_file_lines('example.csv', 2, 3, workspace_root=root))
                    self.assertEqual(''.join(item['text'] for item in lines['lines']), '1\tää🙂\r\n2\t-10,5\n')
                    self.assertEqual(target.read_bytes(), raw)

    def test_external_encoding_probe_requires_approval(self):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / 'workspace'
            root.mkdir()
            target = base / 'outside.csv'
            target.write_text('Id\tAmount\n', encoding='utf-16')
            for reader in (read_file_page, read_file_lines):
                with patch.object(Path, 'open') as opened, self.assertRaises(PermissionError):
                    reader(str(target), workspace_root=root, on_file_approval=lambda *args: False)
                opened.assert_not_called()
                approval = Mock(return_value=True)
                reader(str(target), workspace_root=root, on_file_approval=approval)
                approval.assert_called_once_with('read', str(target))

    def test_invalid_text_is_not_silently_replaced_or_guessed(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / 'invalid.txt'
            for raw in (b'\xff', b'\xff\xfeX', 'text'.encode('utf-32')):
                target.write_bytes(raw)
                for reader in (read_file_page, read_file_lines):
                    with self.subTest(raw=raw, reader=reader), self.assertRaises(ValueError):
                        reader('invalid.txt', workspace_root=root)


class TurnBudgetTests(unittest.TestCase):
    def test_early_requests_unchanged_and_late_guidance_is_transient(self):
        history = [{'role':'system','content':'Original'}, {'role':'user','content':'Create a PDF'}]
        original = deepcopy(history)
        self.assertIs(build_turn_budget_request(history, 1, 20), history)
        result = build_turn_budget_request(history, 15, 20)
        self.assertIn('5 turns remaining', runtime_guidance(result))
        self.assertEqual(result[0], original[0])
        result[1]['content'] = 'changed'
        self.assertEqual(history, original)
        self.assertIn('0 turns remaining', runtime_guidance(build_turn_budget_request(history, 20, 20)))

    def run_task(self, replies, *, compact=None, history=None):
        history = [] if history is None else history
        active = deepcopy(history)
        seen = []
        def model(messages, **options):
            seen.append(deepcopy(messages))
            response = replies.pop(0)
            if isinstance(response, Exception):
                raise response
            return response
        with patch('agent_core.loop.call_model', side_effect=model), patch(
            'agent_core.loop.compact_before_request', side_effect=compact, return_value=None
        ), patch('agent_core.loop.get_tool_function', return_value=lambda **args: 'done') as lookup:
            answer = run_agent('Create a PDF', max_turns=3, conversation_history=history,
                               active_messages=active, allowed_tools={'read_file'})
        self.assertNotIn('Oceanus runtime turn budget', str(history))
        self.assertNotIn('Oceanus runtime turn budget', str(active))
        return answer, seen, lookup, history, active

    def test_final_tool_request_stays_unexecuted_and_budget_counts_down(self):
        calls = [request('read_file', arguments='{"path":"x"}') for _ in range(3)]
        answer, seen, lookup, history, active = self.run_task(calls)
        self.assertEqual(lookup.call_count, 2)
        self.assertIn('final response were not executed', answer)
        for i, messages in enumerate(seen):
            self.assertIn(f'{2-i} turns remaining', runtime_guidance(messages))
        self.assertEqual(history, active)

    def test_output_recovery_keeps_both_notices_out_of_history(self):
        answer, seen, *_ = self.run_task([ModelOutputTruncatedError('output limit'), final_reply()])
        self.assertEqual(answer, 'Done.')
        self.assertIn('runtime recovery notice', seen[1][0]['content'])
        self.assertIn('1 turns remaining', runtime_guidance(seen[1]))

    def test_real_compaction_and_checkpoint_do_not_save_budget_notice(self):
        history = history_fixture()
        active = deepcopy(history)
        requests = []
        checkpoints = []

        def model(messages, **options):
            requests.append(deepcopy(messages))
            return final_reply()

        def checkpoint(path, messages, *, active_messages, workspace):
            checkpoints.append(deepcopy((messages, active_messages)))

        with patch('agent_core.loop.call_model', side_effect=model), patch(
            'agent_core.compaction_runtime.estimate_request_tokens', return_value=80000
        ), patch(
            'agent_core.compaction_runtime.generate_compaction_summary',
            return_value='The parser needs a fix. Preserve the existing tests.',
        ) as summary, patch('agent_core.loop.save_recovery_checkpoint', side_effect=checkpoint):
            answer = run_agent('Finish the report', conversation_history=history,
                               active_messages=active, allowed_tools=set(),
                               max_turns=3, model=QWEN_Q4_MODEL,
                               checkpoint_path=Path('unused-test-checkpoint.json'))

        self.assertEqual(answer, 'Done.')
        summary.assert_called_once()
        self.assertLess(len(active), len(history))
        self.assertIn('2 turns remaining', runtime_guidance(requests[0]))
        self.assertEqual(active[0]['content'], 'Preserve the public API')
        self.assertGreaterEqual(len(checkpoints), 3)
        self.assertNotIn('runtime turn budget', str(history))
        self.assertNotIn('runtime turn budget', str(checkpoints))

    def test_next_task_starts_with_a_fresh_budget(self):
        history = []
        replies = [request('read_file', arguments='{"path":"x"}'), final_reply()]
        self.run_task(replies, history=history)
        answer, seen, *_ = self.run_task([final_reply()], history=history)
        self.assertEqual(answer, 'Done.')
        self.assertIn('model turn 1/3', runtime_guidance(seen[0]))
        self.assertNotIn('model turn 2/3', str(seen[0]))

    def test_compaction_retains_summary_but_removes_runtime_notice(self):
        def compact(messages, *args, **kwargs):
            self.assertIn('runtime turn budget', runtime_guidance(messages))
            # Like real compaction, put the summary after a leading system message
            if messages and messages[0].get('role') == 'system':
                position = 1
            else:
                position = 0
            messages.insert(position, {'role':'assistant','content':'Historical summary'})
            return 'summarized'
        for initial in ([], [{'role':'system','content':'Keep instructions'}]):
            answer, seen, lookup, history, active = self.run_task([final_reply()], compact=compact, history=initial)
            self.assertEqual(answer, 'Done.')
            self.assertIn('Historical summary', str(active))
            if initial and initial[0].get('role')=='system':
                self.assertEqual(active[0]['content'], 'Keep instructions')
            else:
                self.assertEqual(active[0]['role'], 'assistant')


if __name__ == '__main__':
    unittest.main()
