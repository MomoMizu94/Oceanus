""" Check chart evidence, permissions, rendering, and PDF inclusion """
from contextlib import chdir
from copy import deepcopy
import hashlib
import io
import json
import math
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from agent_core.csv_analysis import analyze
from agent_core.report_chart import build_chart_spec, validate_chart_spec
from agent_core.report_runtime import render_chart_png_in_worker
from agent_core.tools.csv import analyze_csv, export_csv_chart, export_csv_report
from agent_core.tools.reports import export_pdf
from agent_core.loop import run_agent
from agent_core.tools.registry import get_tool_schemas
from tests.check_tool_allowlist import request, final_reply


CSV = ('Date,Kind,Amount,Currency\n2026-01-02,Sale,-2.5,EUR\n'
       '2026-03-03,Sale,10,EUR\n2026-03-04,Buy,0,EUR\n2026-04-01,Buy,20,USD\n'
       '2026-04-02,Unknown,,EUR\n')
CONFIG = {'delimiter': 'comma', 'decimal_separator': '.', 'group_column': 1,
          'date_column': 0, 'measures': [{'column': 2, 'currency_column': 3}], 'expected_totals': []}
OPTIONS = {'column': 2, 'currency': 'EUR', 'grouping': 'month', 'kind': 'line',
           'title': 'Recorded monthly amounts', 'x_label': 'Month', 'y_label': 'Amount'}


class ChartSpecificationTests(unittest.TestCase):
    def setUp(self):
        self.summary = analyze(CSV.encode(), CONFIG)

    def test_months_keep_negative_zero_and_missing_distinct(self):
        spec = build_chart_spec(self.summary, OPTIONS)
        self.assertEqual(spec['points'], [
            {'label': '2026-01', 'value': '-2.5'}, {'label': '2026-02', 'value': None},
            {'label': '2026-03', 'value': '10'}, {'label': '2026-04', 'value': None},
        ])
        values = validate_chart_spec(spec)
        self.assertTrue(math.isnan(values[1]))
        self.assertTrue(math.isnan(values[3]))
        self.assertEqual(spec['verification'], 'unresolved')
        self.assertEqual(spec['missing'], 1)
        self.assertEqual(spec['currency'], 'EUR')
        self.assertEqual(spec['basis'], 'Date')

    def test_group_chart_does_not_mix_currencies_or_invent_missing_zero(self):
        options = {**OPTIONS, 'grouping': 'group', 'kind': 'bar'}
        spec = build_chart_spec(self.summary, options)
        self.assertEqual(spec['points'], [{'label': 'Buy', 'value': '0'}, {'label': 'Sale', 'value': '7.5'}])
        self.assertEqual(spec['basis'], 'Kind')

    def test_rejects_wrong_columns_currency_kind_and_labels(self):
        for key, value in [('column', True), ('column', 99), ('currency', 'GBP'),
                           ('kind', 'pie'), ('grouping', 'group'), ('title', ''), ('y_label', 'a\x00b')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                build_chart_spec(self.summary, {**OPTIONS, key: value})

    def test_bounded_points_labels_and_finite_coordinates(self):
        spec = build_chart_spec(self.summary, OPTIONS)
        for value in ('NaN', '1e200', '0.' + '0' * 150 + '1', '9' * 102):
            altered = deepcopy(spec)
            altered['points'][0]['value'] = value
            with self.subTest(value=value[:20]), self.assertRaises(ValueError):
                validate_chart_spec(altered)
        altered = deepcopy(spec)
        altered['points'][1]['label'] = '2026-04'
        with self.assertRaisesRegex(ValueError, 'consecutive'):
            validate_chart_spec(altered)
        altered = deepcopy(self.summary)
        altered['date_max'] = '2040-01-01'
        with self.assertRaisesRegex(ValueError, '120'):
            build_chart_spec(altered, OPTIONS)
        altered = deepcopy(self.summary)
        altered['measures'][0]['by_group'] = {f'Group {n}': {'EUR': '1'} for n in range(31)}
        with self.assertRaisesRegex(ValueError, '30'):
            build_chart_spec(altered, {**OPTIONS, 'kind': 'bar', 'grouping': 'group'})

    def test_failures_stay_visible_and_input_is_not_mutated(self):
        self.summary['verification']['status'] = 'failed'
        original = deepcopy(self.summary)
        spec = build_chart_spec(self.summary, OPTIONS)
        self.assertEqual(spec['verification'], 'failed')
        self.assertEqual(self.summary, original)

    def test_worker_renders_valid_png_with_reproducible_evidence_metadata(self):
        spec = build_chart_spec(self.summary, OPTIONS)
        png = render_chart_png_in_worker(spec)
        with Image.open(io.BytesIO(png)) as image:
            self.assertEqual(image.format, 'PNG')
            self.assertEqual(json.loads(image.info['Description']), spec)
            self.assertLess(image.width * image.height, 20_000_000)
        with self.assertRaises(InterruptedError):
            render_chart_png_in_worker(spec, should_cancel=lambda: True)
        with self.assertRaises(ValueError):
            render_chart_png_in_worker({'bad': 'spec'})

    def test_both_bar_layouts_render_checked_points(self):
        for grouping in ('group', 'month'):
            with self.subTest(grouping=grouping):
                spec = build_chart_spec(self.summary, {**OPTIONS, 'kind': 'bar', 'grouping': grouping})
                png = render_chart_png_in_worker(spec)
                with Image.open(io.BytesIO(png)) as image:
                    self.assertEqual(json.loads(image.info['Description'])['points'], spec['points'])
                    image.verify()


class ChartToolTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.root = self.base / 'workspace'
        self.root.mkdir()
        (self.root / 'reports').mkdir()
        (self.root / 'data.csv').write_text(CSV)
        analyze_csv('data.csv', 'summary.json', CONFIG, workspace_root=self.root)

    def chart(self, **kwargs):
        return json.loads(export_csv_chart('summary.json', 'data.csv', 'reports/chart.png', OPTIONS,
                                          workspace_root=self.root, **kwargs))

    @unittest.skipUnless(shutil.which('pdfimages'), 'pdfimages is not installed')
    def test_complete_csv_chart_markdown_pdf_flow(self):
        original = (self.root / 'data.csv').read_bytes()
        chart = self.chart()
        export_csv_report('summary.json', 'data.csv', 'reports/report.md', workspace_root=self.root)
        markdown = self.root / 'reports/report.md'
        with markdown.open('a') as output:
            output.write('\n## Monthly chart\n\n![Monthly amounts](chart.png)\n')
        result = json.loads(export_pdf('reports/report.md', 'result.pdf', workspace_root=self.root))
        self.assertEqual(result['path'], str(self.root / 'result.pdf'))
        self.assertEqual(result['images'][0]['sha256'], chart['chart_sha256'])
        self.assertEqual((self.root / 'data.csv').read_bytes(), original)
        self.assertEqual(chart['csv_sha256'], hashlib.sha256(original).hexdigest())
        info = subprocess.run(['pdfimages', '-list', result['path']], capture_output=True, text=True, check=True)
        self.assertIn('image', info.stdout.splitlines()[-1])
        with self.assertRaises(FileExistsError):
            self.chart()

    def test_edited_summary_or_changed_source_cannot_render(self):
        path = self.root / 'summary.json'
        original = path.read_text()
        data = json.loads(original)
        data['measures'][0]['by_month']['2026-01']['EUR'] = '99'
        path.write_text(json.dumps(data))
        with patch('agent_core.tools.csv.render_chart_png_in_worker') as renderer:
            with self.assertRaisesRegex(ValueError, 'differs'):
                self.chart()
            path.write_text(original)
            (self.root / 'data.csv').write_text(CSV.replace('10,EUR', '11,EUR'))
            with self.assertRaisesRegex(ValueError, 'differs'):
                self.chart()
            renderer.assert_not_called()
        self.assertFalse((self.root / 'reports/chart.png').exists())

    def test_permissions_and_cancellation_prevent_publication(self):
        with self.assertRaises(PermissionError):
            self.chart(require_write_approval=True)
        with self.assertRaises(InterruptedError):
            self.chart(should_cancel=lambda: True)
        outside = self.base / 'external.csv'
        outside.write_text(CSV)
        with self.assertRaises(PermissionError):
            export_csv_chart('summary.json', str(outside), 'reports/chart.png', OPTIONS, workspace_root=self.root)
        self.assertFalse((self.root / 'reports/chart.png').exists())

    def test_loop_trusted_arguments_and_read_only_mode(self):
        arguments = {'analysis_path': 'summary.json', 'source_path': 'data.csv',
                     'path': 'reports/chart.png', 'options': OPTIONS}
        for mode, extra in [('read-only', {}), ('ask', {'workspace_root': str(self.root)})]:
            history = []
            with chdir(self.root), patch('agent_core.loop.call_model', side_effect=[
                request('export_csv_chart', arguments=json.dumps({**arguments, **extra})), final_reply()
            ]):
                run_agent('Create a chart', conversation_history=history, permission_mode=mode)
            result = json.loads(history[-2]['content'])
            self.assertEqual(result['status'], 'error')
            self.assertEqual(result['error_type'], 'PermissionError' if mode == 'read-only' else 'TypeError')

    def test_schema_has_no_runtime_arguments_and_all_fields_required(self):
        schema = get_tool_schemas({'export_csv_chart'})[0]['function']['parameters']
        self.assertEqual(set(schema['properties']), set(schema['required']))
        options = schema['properties']['options']
        self.assertEqual(set(options['properties']), set(options['required']))
        self.assertFalse(schema['additionalProperties'])
        self.assertFalse(options['additionalProperties'])


if __name__ == '__main__':
    unittest.main()
