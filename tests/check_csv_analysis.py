""" Check CSV arithmetic, evidence labels, and approved artifact publication """
from copy import deepcopy
import io
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from agent_core.csv_analysis import analyze, build_report, parse_csv, parse_decimal
from agent_core.tools.csv import analyze_csv, export_csv_report, profile_csv
from agent_core.loop import run_agent
from agent_core.tools.registry import get_tool_schemas
from tests.check_tool_allowlist import request, final_reply


TEXT = 'Date\tKind\tAmount\tCurrency\tFee\tCurrency\tBalance\n2026-01-02\t"A\tB\nC"\t-10,50\tEUR\t\tEUR\t-1,2\n2026-02-03\tOther\t20,50\tUSD\t0,50\tUSD\t-3\n2026-02-03\tOther\t0\tUSD\t0\tUSD\t2\n'


def options():
    return {'delimiter': 'tab', 'decimal_separator': ',', 'group_column': 1,
            'date_column': 0, 'measures': [{'column': 2, 'currency_column': 3},
                                         {'column': 4, 'currency_column': 5},
                                         {'column': 6, 'currency_column': None}],
            'expected_totals': []}


class CSVArithmeticTests(unittest.TestCase):
    def test_group_sign_counts_distinguish_populated_zeros_from_sales(self):
        raw = ('Kind,Result,Currency\nBuy,0,USD\nBuy,-0.00,EUR\n'
               'Sell,198,EUR\nSell,-2.9299,GBP\nSell,-620.93,USD\n'
               'Other,,\nOther,,\n').encode()
        config = {'delimiter': 'comma', 'decimal_separator': '.', 'group_column': 0,
                  'date_column': None, 'measures': [{'column': 1, 'currency_column': 2}],
                  'expected_totals': []}
        summary = analyze(raw, config)
        result = summary['measures'][0]
        self.assertEqual(summary['version'], 2)
        self.assertEqual(result['counts_by_group'], {
            'Buy': {'positive': 0, 'zero': 2, 'negative': 0, 'missing': 0},
            'Sell': {'positive': 1, 'zero': 0, 'negative': 2, 'missing': 0},
            'Other': {'positive': 0, 'zero': 0, 'negative': 0, 'missing': 2},
        })
        self.assertEqual(result['present'], 5)
        self.assertEqual(result['positive_records'], 1)
        self.assertEqual(result['zero_records'], 2)
        self.assertEqual(result['negative_records'], 2)
        self.assertEqual(result['negative_dates'], None)
        self.assertEqual(result['totals'], {'EUR': '198.00', 'GBP': '-2.9299', 'USD': '-620.93'})
        checks = {check['name']: check['status'] for check in summary['verification']['checks']}
        self.assertEqual(checks['column_1_sign_counts'], 'passed')
        report = build_report(summary)
        self.assertIn('| Buy | 0 | 2 | 0 | 0 |', report)
        self.assertIn('| Sell | 1 | 0 | 2 | 0 |', report)
        self.assertIn('| Other | 0 | 0 | 0 | 2 |', report)

    def test_sign_counts_without_grouping_and_for_empty_input(self):
        config = options()
        config['group_column'] = None
        summary = analyze(TEXT.encode(), config)
        counts = summary['measures'][0]['counts_by_group']
        self.assertEqual(counts, {'All records': {'positive': 1, 'zero': 1, 'negative': 1, 'missing': 0}})
        empty = analyze(TEXT.splitlines()[0].encode(), config)
        self.assertEqual(empty['measures'][0]['counts_by_group'], {})
        self.assertEqual(empty['measures'][0]['zero_records'], 0)
        self.assertIn('UNRESOLVED', build_report(empty))

    def test_format_error_suggests_tabs_without_changing_parsing(self):
        header = '\t'.join('Column' + str(i) for i in range(30))
        row = '\t'.join('1,5' for _ in range(30))
        raw = (header + '\n' + row + '\n' + row + '\n').encode('utf-16')
        for delimiter in ('comma', 'semicolon'):
            with self.subTest(delimiter=delimiter), self.assertRaisesRegex(ValueError, 'Possible delimiter: tab'):
                parse_csv(raw, delimiter)
        _, columns, rows = parse_csv(raw, 'tab')
        self.assertEqual(len(columns), 30)
        self.assertEqual(len(rows), 2)

    def test_delimiter_hint_preserves_malformed_input_errors_and_valid_single_column(self):
        with self.assertRaisesRegex(ValueError, 'Malformed CSV.*Selected delimiter: comma.*read_file_lines'):
            parse_csv(b'A,B\n"unclosed,2', 'comma')
        with self.assertRaisesRegex(ValueError, 'field count.*Selected delimiter: comma'):
            parse_csv(b'A,B\n1,2,3\n', 'comma')
        raw = b'"Label;with;punctuation"\n"value;one;two"\n'
        _, header, rows = parse_csv(raw, 'comma')
        self.assertEqual(header, ['Label;with;punctuation'])
        self.assertEqual(rows, [['value;one;two']])

    def test_overview_identifies_date_selection_and_keeps_currencies_separate(self):
        report = build_report(analyze(TEXT.encode(), options()))
        overview = report.split('## Verification')[0]
        self.assertIn('## Overview', overview)
        self.assertIn('Date basis: Date (column 0, zero-based)', overview)
        self.assertIn('| 2: Amount | EUR | -10.50 |', overview)
        self.assertIn('| 2: Amount | USD | 20.50 |', overview)
        self.assertIn('| 4: Fee | 2 | 1 |', overview)
        self.assertIn('do not identify a transaction type or prove profitability', overview)
        config = options()
        config['date_column'] = None
        no_dates = build_report(analyze(TEXT.encode(), config))
        self.assertIn('Date basis: Not selected; no monthly grouping', no_dates)
        unsafe_header = TEXT.replace('Date\t', '<Date>|[link]\t', 1)
        escaped = build_report(analyze(unsafe_header.encode(), options()))
        self.assertIn('Date basis: &lt;Date&gt;\\|\\[link\\]', escaped)

    @unittest.skipUnless(shutil.which('pdftotext'), 'pdftotext is not installed')
    def test_pdf_preserves_overview_date_basis_and_group_counts(self):
        from agent_core.report_pdf import render_report_pdf

        report = build_report(analyze(TEXT.encode(), options()))
        pdf = render_report_pdf(report)
        extracted = subprocess.run(['pdftotext', '-layout', '-', '-'], input=pdf,
                                   capture_output=True, check=True, timeout=10)
        text = extracted.stdout.decode()
        self.assertIn('Overview', text)
        self.assertIn('Date basis: Date (column 0, zero-based)', text)
        self.assertIn('Counts by group', text)
        self.assertRegex(text, r'Other\s+1\s+1\s+0\s+0')
        self.assertIn('UNRESOLVED', text)

    def test_quoted_fields_duplicate_headers_and_encodings(self):
        for encoding in ('utf-8-sig', 'utf-16', 'utf-16-be'):
            raw = TEXT.encode(encoding)
            if encoding == 'utf-16-be':
                raw = b'\xfe\xff' + raw
            summary = analyze(raw, options())
            self.assertEqual(summary['record_count'], 3)
            self.assertEqual(summary['group_counts'], {'A\tB\nC': 1, 'Other': 2})
            amount, fee, balance = summary['measures']
            self.assertEqual(amount['totals'], {'EUR': '-10.50', 'USD': '20.50'})
            self.assertEqual(fee['missing'], 1)
            self.assertEqual(fee['present'], 2)
            self.assertEqual(balance['negative_records'], 2)
            self.assertEqual(balance['negative_dates'], 2)
            self.assertEqual(amount['by_month']['2026-02'], {'USD': '20.50'})
            self.assertEqual(summary['verification']['status'], 'unresolved')
            report = build_report(summary)
            self.assertIn('Negative records: 2', report)
            self.assertIn('UNRESOLVED', report)
            self.assertNotIn('Prepared:', report)

    def test_exact_arithmetic_and_expectation_failure_are_distinct_from_tool_success(self):
        raw = b'Kind,Amount,Currency\nA,0.1,EUR\nB,0.2,EUR\n'
        config = {'delimiter': 'comma', 'decimal_separator': '.', 'group_column': 0,
                  'date_column': None, 'measures': [{'column': 1, 'currency_column': 2}],
                  'expected_totals': [{'column': 1, 'currency': 'EUR', 'total': '0.3'}]}
        passed = analyze(raw, config)
        self.assertEqual(passed['verification']['status'], 'passed')
        self.assertEqual(passed['measures'][0]['totals']['EUR'], '0.3')
        config['expected_totals'][0]['total'] = '0.4'
        failed = analyze(raw, config)
        self.assertEqual(failed['verification']['status'], 'failed')
        self.assertIn('FAILED', build_report(failed))
        self.assertIn('Expected 0.4; observed 0.3', build_report(failed))

    def test_decimal_parser_rejects_guesses_and_nonfinite_values(self):
        for value in ('1.000,25', '1 000', 'NaN', 'Infinity', '1e3', '--1', '.5', '1,', '', '9' * 101):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_decimal(value, ',')
        self.assertEqual(str(parse_decimal('-0,50', ',')), '-0.50')

    def test_large_and_tiny_values_do_not_round_and_table_labels_are_escaped(self):
        large = '9' * 60
        tiny = '0.' + '0' * 59 + '1'
        raw = f'Kind,Amount,Currency\n<script>|[link](x),{large},EUR\nB,{tiny},EUR\n'.encode()
        config = {'delimiter': 'comma', 'decimal_separator': '.', 'group_column': 0,
                  'date_column': None, 'measures': [{'column': 1, 'currency_column': 2}], 'expected_totals': []}
        summary = analyze(raw, config)
        self.assertEqual(summary['measures'][0]['totals']['EUR'], large + '.' + '0' * 59 + '1')
        report = build_report(summary)
        self.assertNotIn('<script>', report)
        self.assertIn('\\|\\[link\\]', report)

    def test_invalid_values_and_missing_currency_fail_instead_of_disappearing(self):
        for text in (TEXT.replace('-10,50', 'bad'), TEXT.replace('-10,50\tEUR', '-10,50\t'),
                     TEXT.replace('2026-01-02', '2026-02-30'), TEXT.replace('Other\t20,50', '\t20,50')):
            with self.assertRaises(ValueError):
                analyze(text.encode(), options())

    def test_invalid_shape_and_limits(self):
        for raw in (b'', b'A,B\n1,2,3\n', b'A,B\n"unclosed,2', b'A,\n1,2', b'A\n\x00', 'A\n'.encode('utf-32')):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_csv(raw, 'comma')
        with patch('agent_core.csv_analysis.MAX_CSV_ROWS', 1), self.assertRaises(ValueError):
            parse_csv(TEXT.encode(), 'tab')
        with patch('agent_core.csv_analysis.MAX_CSV_BYTES', 2), self.assertRaises(ValueError):
            parse_csv(TEXT.encode(), 'tab')
        with patch('agent_core.csv_analysis.MAX_SUMMARY_CHARS', 20), self.assertRaises(ValueError):
            analyze(TEXT.encode(), options())

    def test_bad_configuration_and_empty_data(self):
        for key, value in (('group_column', True), ('date_column', -1), ('measures', []),
                           ('decimal_separator', 'auto'), ('expected_totals', 'wrong')):
            config = options()
            config[key] = value
            with self.assertRaises((ValueError, TypeError)):
                analyze(TEXT.encode(), config)
        config = options()
        config['measures'].append(config['measures'][0])
        with self.assertRaises(ValueError):
            analyze(TEXT.encode(), config)
        empty = analyze(TEXT.splitlines()[0].encode(), options())
        self.assertEqual(empty['verification']['status'], 'unresolved')
        self.assertEqual(empty['record_count'], 0)

    def test_no_guessing_deduplication_or_suppression(self):
        text = 'A,B,C\nX,488,EUR\nX,488,EUR\n'
        config = {'delimiter': 'comma', 'decimal_separator': '.', 'group_column': 0,
                  'date_column': None, 'measures': [{'column': 1, 'currency_column': 2}], 'expected_totals': []}
        summary = analyze(text.encode(), config)
        self.assertEqual(summary['measures'][0]['totals'], {'EUR': '976'})
        self.assertEqual(summary['group_counts'], {'X': 2})


class CSVToolTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.root = self.base / 'workspace'
        self.root.mkdir()
        self.source = self.root / 'input.csv'
        self.source.write_bytes(TEXT.encode('utf-16'))

    def generate(self, **kwargs):
        return json.loads(analyze_csv('input.csv', 'summary.json', options(), workspace_root=self.root, **kwargs))

    def export(self, **kwargs):
        return json.loads(export_csv_report('summary.json', 'input.csv', 'report.md', workspace_root=self.root, **kwargs))

    def test_profile_and_full_report_preserve_source_and_recompute(self):
        original = self.source.read_bytes()
        profile = json.loads(profile_csv('input.csv', 'tab', workspace_root=self.root))
        self.assertEqual(profile['columns'][5]['index'], 5)
        self.assertEqual(profile['columns'][5]['name'], 'Currency')
        self.generate()
        result = self.export()
        self.assertEqual(result['verification']['status'], 'unresolved')
        saved = json.loads((self.root / 'summary.json').read_text())
        self.assertEqual((self.root / 'report.md').read_text(), build_report(saved))
        self.assertEqual(self.source.read_bytes(), original)
        self.assertEqual((self.root / 'summary.json').stat().st_mode & 0o777, 0o600)

    def test_changed_source_and_edited_summary_are_rejected(self):
        self.generate()
        summary_path = self.root / 'summary.json'
        original = summary_path.read_text()
        summary = json.loads(original)
        summary['verification']['status'] = 'passed'
        summary_path.write_text(json.dumps(summary))
        with self.assertRaisesRegex(ValueError, 'differs'):
            self.export()
        summary_path.write_text(original)
        self.source.write_bytes(TEXT.replace('20,50', '21,50').encode('utf-16'))
        with self.assertRaisesRegex(ValueError, 'differs'):
            self.export()
        self.assertFalse((self.root / 'report.md').exists())

    def test_edited_group_counts_and_old_versions_cannot_publish(self):
        self.generate()
        summary_path = self.root / 'summary.json'
        original = json.loads(summary_path.read_text())
        altered = deepcopy(original)
        altered['measures'][0]['counts_by_group']['Other']['positive'] = 99
        summary_path.write_text(json.dumps(altered))
        with self.assertRaisesRegex(ValueError, 'differs'):
            self.export()
        original['version'] = 1
        summary_path.write_text(json.dumps(original))
        with self.assertRaisesRegex(ValueError, 'Unsupported analysis version.*new file'):
            self.export()
        self.assertFalse((self.root / 'report.md').exists())

    def test_no_overwrite_and_validation_failure_publish_nothing(self):
        target = self.root / 'summary.json'
        target.write_text('Existing work')
        with self.assertRaises(FileExistsError):
            self.generate()
        self.assertEqual(target.read_text(), 'Existing work')
        target.unlink()
        self.source.write_text(TEXT.replace('20,50', 'invalid'))
        with self.assertRaises(ValueError):
            self.generate()
        self.assertFalse(target.exists())
        self.assertEqual(list(self.root.glob('.oceanus-report-*')), [])

    def test_external_read_denial_happens_before_open(self):
        outside = self.base / 'outside.csv'
        outside.write_bytes(TEXT.encode())
        with patch('agent_core.tools.csv.os.open') as opened, self.assertRaises(PermissionError):
            profile_csv(str(outside), 'tab', workspace_root=self.root, on_file_approval=lambda *args: False)
        opened.assert_not_called()

    def test_read_only_requires_write_approval_and_cancellation_stops_publication(self):
        with self.assertRaises(PermissionError):
            self.generate(require_write_approval=True, on_file_approval=lambda *args: False)
        self.assertFalse((self.root / 'summary.json').exists())
        with self.assertRaises(InterruptedError):
            self.generate(should_cancel=lambda: True)
        stopped = False

        def approve(*args):
            nonlocal stopped
            stopped = True
            return True

        with self.assertRaises(InterruptedError):
            self.generate(require_write_approval=True, on_file_approval=approve, should_cancel=lambda: stopped)
        self.assertFalse((self.root / 'summary.json').exists())

    def test_report_checks_csv_read_approval_as_well_as_json_and_output(self):
        self.generate()
        outside = self.base / 'outside.csv'
        outside.write_bytes(self.source.read_bytes())
        approval = Mock(return_value=False)
        with self.assertRaises(PermissionError):
            export_csv_report('summary.json', str(outside), 'report.md', workspace_root=self.root,
                              on_file_approval=approval)
        approval.assert_called_once_with('read', str(outside))
        self.assertFalse((self.root / 'report.md').exists())

    def test_profile_cancellation_during_approval_prevents_open(self):
        outside = self.base / 'outside.csv'
        outside.write_bytes(TEXT.encode())
        stopped = False

        def approve(*args):
            nonlocal stopped
            stopped = True
            return True

        with patch('agent_core.tools.csv.os.open') as opened, self.assertRaises(InterruptedError):
            profile_csv(str(outside), 'tab', workspace_root=self.root, on_file_approval=approve,
                        should_cancel=lambda: stopped)
        opened.assert_not_called()

    def test_loop_dispatch_permissions_status_and_runtime_arguments(self):
        from contextlib import chdir
        for mode, success in (('read-only', False), ('ask', True), ('auto', True), ('full', True)):
            history = []
            destination = mode + '.json'
            arguments = {'source_path': 'input.csv', 'path': destination, 'options': options()}
            with chdir(self.root), patch('agent_core.loop.call_model', side_effect=[
                request('analyze_csv', arguments=json.dumps(arguments)), final_reply()
            ]):
                run_agent('Analyze', conversation_history=history, permission_mode=mode)
            result = json.loads(history[-2]['content'])
            self.assertEqual(result['status'], 'success' if success else 'error')
            if success:
                self.assertEqual(json.loads(result['content'])['verification']['status'], 'unresolved')
        arguments['require_write_approval'] = False
        with chdir(self.root), patch('agent_core.loop.call_model', side_effect=[
            request('analyze_csv', arguments=json.dumps(arguments)), final_reply()
        ]):
            history = []
            run_agent('Analyze', conversation_history=history, permission_mode='read-only')
        self.assertEqual(json.loads(history[-2]['content'])['error_type'], 'TypeError')

    def test_schemas_require_every_property_and_no_unknown_runtime_arguments(self):
        def validate(node):
            if node.get('type') == 'object':
                self.assertEqual(set(node['required']), set(node['properties']))
                self.assertFalse(node['additionalProperties'])
                for child in node['properties'].values():
                    validate(child)
            if node.get('type') == 'array':
                validate(node['items'])
        for schema in get_tool_schemas({'profile_csv', 'analyze_csv', 'export_csv_report'}):
            validate(schema['function']['parameters'])


if __name__ == '__main__':
    unittest.main()
