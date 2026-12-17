""" Regressions for the Nordnet report prototype using synthetic records """
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tests.nordnet_report import summarize, generate, build_report

HEADER = ['Id', 'Kirjauspäivä', 'Tapahtumatyyppi', 'Kokonaiskulut', 'Valuutta',
          'Summa', 'Valuutta', 'Mitätöintipäivä', 'Tapahtumateksti']
ROW = ['1', '2026-01-01', 'BUY', '1,25', 'USD', '-10,50', 'EUR', '', 'note']


def encoded(rows=None, *, header=None, encoding='utf-16', delimiter='\t'):
    stream = io.StringIO(newline='')
    writer = csv.writer(stream, delimiter=delimiter)
    writer.writerow(HEADER if header is None else header)
    writer.writerows([ROW] if rows is None else rows)
    return stream.getvalue().encode(encoding)


class NordnetReportTests(unittest.TestCase):
    def test_quoted_tabs_newlines_quotes_and_unicode_preserve_totals(self):
        baseline = summarize(encoded())
        row = ROW.copy()
        row[-1] = 'ä with\ttab\r\nnew line and "quotes"'
        self.assertEqual(summarize(encoded([row])), baseline)

    def test_supported_encodings_and_delimiters(self):
        for encoding in ('utf-8', 'utf-8-sig', 'utf-16', 'utf-16-be'):
            for delimiter in ('\t', ';', ',', '|'):
                raw = encoded(encoding=encoding, delimiter=delimiter)
                if encoding == 'utf-16-be':
                    raw = b'\xfe\xff' + raw
                with self.subTest(encoding=encoding, delimiter=delimiter):
                    result = summarize(raw)
                    self.assertEqual(result['summa_by_currency'], {'EUR': '-10.50'})
                    self.assertEqual(result['fees_by_currency'], {'USD': '1.25'})

    def test_currency_labels_are_not_a_fixed_allowlist(self):
        row = ROW.copy()
        row[4] = 'NZD'
        row[6] = 'PLN'
        result = summarize(encoded([row]))
        self.assertEqual(result['summa_by_currency'], {'PLN': '-10.50'})
        self.assertEqual(result['fees_by_currency'], {'NZD': '1.25'})

    def test_blank_fees_are_missing_and_zero_is_recorded(self):
        blank = ROW.copy()
        blank[3:5] = ['', '']
        zero = ROW.copy()
        zero[0] = '2'
        zero[3] = '0'
        result = summarize(encoded([blank, zero]))
        self.assertEqual(result['missing_fee_count'], 1)
        self.assertEqual(result['fees_by_currency'], {'USD': '0'})
        self.assertEqual(result['row_count'], 2)

    def test_duplicates_and_cancelled_rows_remain_in_totals(self):
        row = ROW.copy()
        row[7] = '2026-01-02'
        result = summarize(encoded([row, row]))
        self.assertEqual(result['row_count'], 2)
        self.assertEqual(result['cancelled_row_count'], 2)
        self.assertEqual(result['duplicate_id_count'], 1)
        self.assertEqual(result['summa_by_currency'], {'EUR': '-21.00'})
        self.assertTrue(result['reconciled'])

    def test_large_and_tiny_decimals_do_not_round(self):
        large = ROW.copy()
        large[5] = '9' * 60
        tiny = ROW.copy()
        tiny[0] = '2'
        tiny[5] = '0,' + '0' * 59 + '1'
        result = summarize(encoded([large, tiny]))
        self.assertEqual(result['summa_by_currency']['EUR'], '9' * 60 + '.' + '0' * 59 + '1')

    def test_invalid_numbers_never_produce_partial_totals(self):
        for value in ('--1', '+-1', 'NaN', 'Infinity', '1e3', '1.234,56', '1,2,3', '1.50', '', '9' * 101):
            row = ROW.copy()
            row[5] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'decimal'):
                summarize(encoded([row]))
        row = ROW.copy()
        row[3] = '--1'
        with self.assertRaisesRegex(ValueError, 'Kokonaiskulut'):
            summarize(encoded([row]))

    def test_invalid_dates_and_missing_identifiers_fail(self):
        for index, value in ((1, '2026-02-30'), (1, '20260101'), (1, ''), (7, 'bad'), (0, ''), (2, '')):
            row = ROW.copy()
            row[index] = value
            with self.subTest(index=index, value=value), self.assertRaises(ValueError):
                summarize(encoded([row]))

    def test_missing_and_invalid_currency_fail(self):
        for index in (4, 6):
            for value in ('', 'eur', 'EURO', '123'):
                row = ROW.copy()
                row[index] = value
                with self.subTest(index=index, value=value), self.assertRaisesRegex(ValueError, 'currency'):
                    summarize(encoded([row]))

    def test_required_headers_cannot_be_duplicated_or_missing(self):
        for column in ('Summa', 'Id', 'Kirjauspäivä'):
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, 'Ambiguous'):
                summarize(encoded([ROW + ['unused']], header=HEADER + [column]))
        with self.assertRaises(ValueError):
            summarize(encoded([ROW[:-2]], header=HEADER[:-2]))
        header = HEADER.copy()
        header[6] = 'Other'
        with self.assertRaisesRegex(ValueError, 'adjacent'):
            summarize(encoded(header=header))

    def test_malformed_record_width_and_quotes_fail(self):
        for row in (ROW[:-1], ROW + ['extra']):
            with self.assertRaisesRegex(ValueError, 'field count'):
                summarize(encoded([row]))
        text = encoded(encoding='utf-8').decode()
        with self.assertRaisesRegex(ValueError, 'quoting'):
            summarize((text + '"unterminated').encode())

    def test_empty_inputs_and_header_only(self):
        for data in (b'', b'\xff\xfe', b'not a header', b'\xff\xff'):
            with self.assertRaises(ValueError):
                summarize(data)
        result = summarize(encoded([]))
        self.assertEqual(result['row_count'], 0)
        self.assertIsNone(result['booking_date_min'])
        self.assertEqual(result['summa_by_currency'], {})
        self.assertTrue(result['reconciled'])

    def test_report_escapes_transaction_labels(self):
        row = ROW.copy()
        row[2] = '<img src=x>|[link](url)\nnext'
        report = build_report(summarize(encoded([row])))
        self.assertNotIn('<img', report)
        self.assertIn('\\|', report)
        self.assertIn('\\[link\\]', report)

    def test_invalid_input_preserves_prior_outputs(self):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / 'input.csv'
            source.write_bytes(encoded([ROW[:-1]]))
            for name in ('summary.json', 'report.md'):
                (base / name).write_text('keep me')
            with self.assertRaises(ValueError):
                generate(source, base)
            for name in ('summary.json', 'report.md'):
                self.assertEqual((base / name).read_text(), 'keep me')

    def test_source_cannot_be_an_output_path(self):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / 'report.md'
            source.write_bytes(encoded())
            with self.assertRaisesRegex(ValueError, 'Input path'):
                generate(source, base)
            self.assertEqual(source.read_bytes(), encoded())

    def test_success_is_reproducible_and_preserves_source(self):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / 'input.csv'
            raw = encoded()
            source.write_bytes(raw)
            generate(source, base)
            first = [(base / name).read_bytes() for name in ('summary.json', 'report.md')]
            generate(source, base)
            self.assertEqual(first, [(base / name).read_bytes() for name in ('summary.json', 'report.md')])
            self.assertEqual(source.read_bytes(), raw)
            self.assertEqual(json.loads((base / 'summary.json').read_text())['row_count'], 1)


if __name__ == '__main__':
    unittest.main()
