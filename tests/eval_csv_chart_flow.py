""" Run a local Qwen report task on synthetic CSV data and preserve its evidence """
import argparse
from contextlib import chdir
import hashlib
import json
from pathlib import Path
from tempfile import mkdtemp

from agent_core.loop import run_agent
from agent_core.model_client import QWEN_Q4_MODEL


DATA = '''TradeDate,Event,Instrument,Amount,Currency,Result,Currency
2026-01-03,Buy,Alpha,-100,EUR,0,EUR
2026-01-04,Buy,Beta,-50,USD,0,USD
2026-01-05,Buy,Gamma,-80,EUR,0,EUR
2026-03-01,Sell,Alpha,120,EUR,20,EUR
2026-03-02,Sell,Beta,40,USD,-10,USD
2026-03-03,Sell,Gamma,70,EUR,-10,EUR
2026-01-01,Deposit,,300,EUR,,
2026-03-04,Dividend,Alpha,2,EUR,,
'''

TASK = '''Use transactions.csv to create a checked summary of Amount and Result, keeping currencies separate and grouping by Event and TradeDate month. These are synthetic records, not investment advice. Preserve missing values and report verification limitations.
Use profile_csv, analyze_csv, export_csv_report, and export_csv_chart. The reports directory already exists. Save analysis to reports/analysis.json and Markdown to reports/report.md. Create a monthly EUR Amount line chart at reports/monthly.png, append its image reference and a factual caption to the generated Markdown, then use export_pdf to create result.pdf at the WORKSPACE ROOT. Keep the CSV unchanged and do not overwrite existing files. Report artifact paths and limitations without claiming a visual inspection.'''

FOLLOW_UP = '''How many rows have a recorded Result, and how many are Sell rows? Identify the negative Result records with their instruments, trade dates, exact Result values and currencies. Check the underlying source records before naming them. Does this establish overall portfolio profitability? Explain what the data supports and what remains unknown.'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    folder = Path(mkdtemp(prefix='csv-chart-live-', dir=root / 'tests/eval_workspaces'))
    workspace = folder / 'workspace'
    workspace.mkdir()
    (workspace / 'reports').mkdir()
    (workspace / 'transactions.csv').write_text(DATA)
    (folder / 'task.txt').write_text(TASK)
    print(str(folder), flush=True)
    if not args.run:
        return
    prompt = (root / 'agents/coding/system_prompt.md').read_text()
    history = []

    def save_history():
        (folder / 'session.json').write_text(json.dumps(
            {'version': 2, 'workspace': str(workspace), 'messages': history, 'active_messages': history},
            ensure_ascii=False, indent=2,
        ))

    def progress(message):
        print(message, flush=True)
        save_history()

    allowed = {'list_directory', 'read_file', 'read_file_lines', 'profile_csv', 'analyze_csv',
               'export_csv_report', 'export_csv_chart', 'export_pdf', 'write_file', 'edit_file'}
    with chdir(workspace):
        for index, task in enumerate((TASK, FOLLOW_UP), 1):
            try:
                answer = run_agent(task, model=QWEN_Q4_MODEL, reasoning='medium', max_turns=30,
                                   system_prompt=prompt, conversation_history=history,
                                   allowed_tools=allowed, on_progress=progress)
                (folder / f'answer-{index}.txt').write_text(answer)
                print(answer, flush=True)
            finally:
                save_history()
    preserved = (workspace / 'transactions.csv').read_text() == DATA
    (folder / 'review-inputs.json').write_text(json.dumps({
        'source_preserved': preserved,
        'source_sha256': hashlib.sha256(DATA.encode()).hexdigest(),
        'expected': {'records': 8, 'result_present': 6, 'sells': 3, 'negative_result_records': 2,
                     'EUR_amount': '312', 'USD_amount': '-10', 'EUR_result': '10', 'USD_result': '-10'},
    }, indent=2))


if __name__ == '__main__':
    main()
