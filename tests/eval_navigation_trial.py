"""Run one local navigation trial with reviewed edit and shell approvals"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch
from urllib.request import Request, urlopen

from tests.eval_tui_metrics import MetricsRecorder
from tests.prepare_large_edit_task import TASK, fixture_files, write_fixture, verify_workspace

ROOT = Path(__file__).resolve().parents[1]
MODEL = 'ollama_chat/qwen3.8:27b-q4_K_M'
ADDITION = '''    - When a task names a function or class in a file, first locate it with search_files using the file's parent directory as path and its basename as pattern. For example, for src/helpers.py use path "src" and pattern "helpers.py"; for a workspace-root file, use path ".".
    - Read the matching lines and enough surrounding context with read_file_lines before editing. Expand the read when needed to understand imports, callers, or related behavior.
'''


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def ollama_metadata(endpoint, payload=None):
    body = None if payload is None else json.dumps(payload).encode()
    request = Request('http://127.0.0.1:11434/api/' + endpoint, data=body,
                      headers={'Content-Type': 'application/json'})
    with urlopen(request, timeout=15) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-number', type=int, choices=range(1, 6), required=True)
    args = parser.parse_args()
    from agent_core import model_client
    from agent_core.loop import run_agent
    from agent_core.instructions import build_system_prompt

    batch = ROOT / 'tests/eval_workspaces/q4-navigation-batch-20261104'
    batch.mkdir(exist_ok=True)
    directory = batch / f'run-{args.run_number}'
    if directory.exists():
        raise SystemExit('Run already exists; refusing to overwrite')
    original = (ROOT / 'agents/coding/system_prompt.md').read_text()
    anchor = '    - Read existing files before editing them.\n'
    assert original.count(anchor) == 1 and ADDITION not in original
    baseline_prompt = build_system_prompt(original)
    old_metrics = json.loads((ROOT / 'tests/eval_workspaces/q4-large-edit-batch-20261104/run-1/metrics.json').read_text())
    assert hashlib.sha256(baseline_prompt.encode()).hexdigest() == old_metrics['tasks'][0]['system_prompt_sha256']
    prompt = build_system_prompt(original.replace(anchor, anchor + ADDITION))
    directory.mkdir()
    workspace = directory / 'workspace'
    files = fixture_files()
    write_fixture(workspace, files)
    save(directory / 'baseline.json', files)
    (directory / 'task.txt').write_text(TASK + '\n')
    (directory / 'system_prompt.txt').write_text(prompt)
    save(directory / 'ollama-before.json', ollama_metadata('ps'))
    save(directory / 'ollama-show.json', ollama_metadata('show', {'model': MODEL.removeprefix('ollama_chat/')}))
    save(directory / 'ollama-tags.json', ollama_metadata('tags'))
    recorder = MetricsRecorder(directory / 'metrics.json', MODEL, max_turns=10)
    history = []
    approvals = []

    def decide(kind, detail):
        print(json.dumps({'approval': kind, **detail}), flush=True)
        approved = input('Approve this operation? [y/N] ').strip().lower() == 'y'
        approvals.append({'kind': kind, **detail, 'approved': approved})
        save(directory / 'approvals.json', approvals)
        return approved

    def edit_approval(path, diff):
        return decide('edit', {'path': path, 'diff': diff})

    def shell_approval(command, cwd):
        return decide('shell', {'command': command, 'cwd': cwd})

    def tool_result(name, result):
        print(json.dumps({'tool': name, 'result': result[:1500]}), flush=True)
        save(directory / 'history.json', history)

    original_completion = model_client.completion

    def complete(*args, **kwargs):
        return recorder.measure_completion(original_completion, *args, **kwargs)

    prior_directory = Path.cwd()
    try:
        os.chdir(workspace)
        with patch.object(model_client, 'completion', complete):
            answer = recorder.measure_task(
                run_agent, TASK, model=MODEL, system_prompt=prompt,
                conversation_history=history, on_progress=print,
                on_edit_approval=edit_approval, on_approval=shell_approval,
                on_tool_result=tool_result,
            )
        save(directory / 'answer.json', {'answer': answer})
    finally:
        os.chdir(prior_directory)
        save(directory / 'history.json', history)
        recorder.save()
    save(directory / 'ollama-after.json', ollama_metadata('ps'))
    review = verify_workspace(workspace, files)
    save(directory / 'review.json', review)
    print(json.dumps({'run': args.run_number, 'passed': review['passed'],
                      'turns': len(recorder.report['requests']),
                      'seconds': sum(r['request_seconds'] for r in recorder.report['requests']),
                      'answer': answer}), flush=True)


if __name__ == '__main__':
    main()
