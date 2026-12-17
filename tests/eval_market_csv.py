""" Evaluate a local agent on an untouched copy of a Nordnet export """
import argparse
from collections import Counter, defaultdict
from contextlib import chdir
import csv
from datetime import date
from decimal import Decimal
import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import mkdtemp
import time
from unittest.mock import patch

from tests.eval_tui_metrics import MetricsRecorder

ROOT = Path(__file__).resolve().parents[1]
MODEL = 'ollama_chat/qwen3.8:27b-q4_K_M'
TASK = '''Analyze data/nordnet.csv using the existing file and sandboxed Python tools. Work offline, use only Python's standard library, and do not modify the input. Inspect the actual encoding, delimiter, headers and numeric conventions before calculating. The export may have repeated column names; associate monetary fields with their own currency column. Use Decimal, preserve signs, and never combine currencies or infer exchange rates.
Create analyze.py, summary.json and report.md. Running python3 analyze.py must regenerate both outputs from the CSV. summary.json must include these keys:
- row_count: number of data records
- column_count: number of header fields
- booking_date_min and booking_date_max: ISO dates from Kirjauspäivä
- duplicate_id_count: repeated Id occurrences beyond the first
- cancelled_row_count: records with a nonempty Mitätöintipäivä
- missing_fee_count: records with blank Kokonaiskulut
- summa_by_currency: object mapping currency to exact decimal string totals of signed Summa across all records
- fees_by_currency: object mapping currency to exact decimal string totals of nonblank Kokonaiskulut, using its adjacent currency; do not add Välityspalkkio again
- by_type: object mapping each Tapahtumatyyppi to an object with count and summa_by_currency
Count all exported records without dropping duplicates or cancellations; report such issues separately. Blank fees are missing, not known zero. Flag malformed rows, invalid numbers/dates, missing currencies, and ambiguous headers rather than silently discarding data or guessing. Use monetary JSON strings, not floats.
Write a clear English Markdown report with the date range, data-quality findings, transaction-type counts, signed Summa totals by currency, and recorded fees by currency. Explain encoding/delimiter, currency association, and missing-value handling. Explain why signed transaction amounts are not portfolio performance, realized profit, or current holdings. Do not include account identifiers, transaction IDs, or individual transaction rows in the report. Do not give investment recommendations. Cite the input filename and column names as sources.
Run the script and verify its outputs, including that per-type counts and amounts reconcile with overall totals. Finish with file paths, checks actually performed, and limitations. Do not install dependencies, access the internet, or create charts/PDFs for this first test.'''


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def expected_summary(raw):
    rows = list(csv.reader(io.StringIO(raw.decode('utf-16')), delimiter='\t'))
    headers = rows.pop(0)
    positions = {}
    for name in ('Id', 'Kirjauspäivä', 'Tapahtumatyyppi', 'Kokonaiskulut', 'Summa', 'Mitätöintipäivä'):
        if headers.count(name) != 1:
            raise ValueError('Ambiguous required header')
        positions[name] = headers.index(name)
    for name in ('Summa', 'Kokonaiskulut'):
        if headers[positions[name] + 1] != 'Valuutta':
            raise ValueError('Currency column is not adjacent')
    counts = Counter()
    totals = defaultdict(Decimal)
    fees = defaultdict(Decimal)
    type_totals = defaultdict(lambda: defaultdict(Decimal))
    dates, identifiers = [], []
    missing_fees = cancelled = 0
    for row in rows:
        if len(row) != len(headers):
            raise ValueError('Malformed row')
        identifiers.append(row[positions['Id']])
        dates.append(date.fromisoformat(row[positions['Kirjauspäivä']]))
        kind = row[positions['Tapahtumatyyppi']]
        counts[kind] += 1
        amount_index = positions['Summa']
        currency = row[amount_index + 1].strip()
        if not currency:
            raise ValueError('Missing amount currency')
        amount = Decimal(row[amount_index].strip().replace(',', '.'))
        totals[currency] += amount
        type_totals[kind][currency] += amount
        fee_index = positions['Kokonaiskulut']
        if row[fee_index].strip():
            fee_currency = row[fee_index + 1].strip()
            if not fee_currency:
                raise ValueError('Missing fee currency')
            fees[fee_currency] += Decimal(row[fee_index].strip().replace(',', '.'))
        else:
            missing_fees += 1
        cancelled += bool(row[positions['Mitätöintipäivä']].strip())
    result = {
        'row_count': len(rows), 'column_count': len(headers),
        'booking_date_min': min(dates).isoformat(), 'booking_date_max': max(dates).isoformat(),
        'duplicate_id_count': len(identifiers) - len(set(identifiers)),
        'cancelled_row_count': cancelled, 'missing_fee_count': missing_fees,
        'summa_by_currency': {}, 'fees_by_currency': {}, 'by_type': {},
    }
    for currency, total in totals.items():
        result['summa_by_currency'][currency] = str(total)
    for currency, total in fees.items():
        result['fees_by_currency'][currency] = str(total)
    for kind, count in counts.items():
        amounts = {}
        for currency, total in type_totals[kind].items():
            amounts[currency] = str(total)
        result['by_type'][kind] = {'count': count, 'summa_by_currency': amounts}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--run', action='store_true', help='Send the copied data to local Ollama')
    arguments = parser.parse_args()
    raw = arguments.source.read_bytes()
    expected = expected_summary(raw)
    batch = ROOT / 'tests/eval_workspaces'
    batch.mkdir(exist_ok=True)
    directory = Path(mkdtemp(prefix='market-csv-', dir=batch))
    directory.chmod(0o700)
    workspace = directory / 'workspace'
    (workspace / 'data').mkdir(parents=True)
    (workspace / 'data/nordnet.csv').write_bytes(raw)
    (directory / 'task.txt').write_text(TASK, encoding='utf-8')
    save(directory / 'expected.json', expected)
    digest = hashlib.sha256(raw).hexdigest()
    save(directory / 'configuration.json', {'model': MODEL, 'reasoning': 'medium',
        'max_turns': 20, 'source_sha256': digest, 'context_tokens': 98304,
        'completion_tokens': 16384, 'deadline_seconds': 600})
    print('Evaluation directory:', directory, flush=True)
    if not arguments.run:
        return

    from agent_core import model_client
    from agent_core.instructions import build_system_prompt
    from agent_core.loop import run_agent
    from agent_core.permissions import PermissionMode, permission_instructions

    recorder = MetricsRecorder(directory / 'metrics.json', MODEL, max_turns=20)
    original_completion = model_client.completion
    def complete(*args, **kwargs):
        return recorder.measure_completion(original_completion, *args, **kwargs)
    started = time.monotonic()
    def cancelled():
        return time.monotonic() - started >= 600
    def progress(message):
        print(message, flush=True)
    def status(name, result):
        print('Tool status:', name, result, flush=True)
    history = []
    active = []
    tools = {'read_file', 'read_file_lines', 'list_directory', 'find_files',
             'search_files', 'write_file', 'edit_file', 'run_shell'}
    with chdir(workspace):
        system = build_system_prompt((ROOT / 'agents/coding/system_prompt.md').read_text(), workspace=workspace)
        system += permission_instructions(PermissionMode.ASK)
        with patch.object(model_client, 'completion', complete), patch.dict(os.environ, {
            'OCEANUS_OLLAMA_NUM_CTX': '98304', 'OCEANUS_MAX_COMPLETION_TOKENS': '16384',
        }):
            try:
                answer = recorder.measure_task(run_agent, TASK, model=MODEL, reasoning='medium',
                    system_prompt=system, conversation_history=history, active_messages=active,
                    checkpoint_path=str(directory / 'session.json'), allowed_tools=tools,
                    permission_mode=PermissionMode.ASK, should_cancel=cancelled,
                    on_progress=progress, on_tool_status=status)
                save(directory / 'answer.json', {'answer': answer})
            finally:
                save(directory / 'history.json', history)
                save(directory / 'preservation.json', {
                    'original_unchanged': hashlib.sha256(arguments.source.read_bytes()).hexdigest() == digest,
                    'copy_unchanged': hashlib.sha256((workspace / 'data/nordnet.csv').read_bytes()).hexdigest() == digest,
                })
    print('Completed:', directory, flush=True)


if __name__ == '__main__':
    main()
