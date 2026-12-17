""" Ask local Oceanus to export an already verified Markdown report """
import argparse
from contextlib import chdir
import json
from pathlib import Path
import time
from unittest.mock import patch

from tests.eval_tui_metrics import MetricsRecorder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workspace', type=Path)
    arguments = parser.parse_args()
    workspace = arguments.workspace.resolve()
    if not (workspace / 'report.md').is_file() or (workspace / 'report.pdf').exists():
        raise ValueError('Expected report.md and a new report.pdf destination')
    from agent_core import model_client
    from agent_core.instructions import build_system_prompt
    from agent_core.loop import run_agent
    from agent_core.permissions import PermissionMode, permission_instructions
    root = Path(__file__).resolve().parents[1]
    model = model_client.QWEN_Q4_MODEL
    recorder = MetricsRecorder(workspace.parent / 'pdf-metrics.json', model, max_turns=6)
    original = model_client.completion
    def complete(*args, **kwargs):
        return recorder.measure_completion(original, *args, **kwargs)
    started = time.monotonic()
    def cancelled():
        return time.monotonic() - started > 300
    def progress(message):
        print(message, flush=True)
    history = []
    with chdir(workspace):
        system = build_system_prompt((root / 'agents/coding/system_prompt.md').read_text(), workspace=workspace)
        system += permission_instructions(PermissionMode.ASK)
        with patch.object(model_client, 'completion', complete):
            answer = recorder.measure_task(run_agent,
                'The CSV analysis in report.md has been independently verified. Read it, then use export_pdf '
                'to create report.pdf with title "Nordnet transaction summary". Do not change the source or '
                'redo the calculations. Report the actual export result and its path; do not claim visual '
                'inspection because no page-viewing tool is available in this task.',
                model=model, reasoning='medium', system_prompt=system, conversation_history=history,
                active_messages=[], checkpoint_path=str(workspace.parent / 'pdf-session.json'),
                allowed_tools={'read_file', 'export_pdf'}, permission_mode=PermissionMode.ASK,
                should_cancel=cancelled, on_progress=progress)
    (workspace.parent / 'pdf-answer.json').write_text(json.dumps({'answer':answer}, indent=2))
    print('Export task finished', flush=True)


if __name__ == '__main__':
    main()
