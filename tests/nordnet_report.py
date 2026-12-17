""" Validate a Nordnet export before producing a reproducible report """
import csv
from collections import Counter, defaultdict
from datetime import date
from decimal import Decimal, Inexact, Rounded, localcontext
from html import escape
import io
import json
from pathlib import Path
import re

REQUIRED = ('Id', 'Kirjauspäivä', 'Tapahtumatyyppi', 'Kokonaiskulut', 'Summa', 'Mitätöintipäivä')
DELIMITERS = {'tab': '\t', 'semicolon': ';', 'comma': ',', 'pipe': '|'}


def read_records(raw):
    if len(raw) > 10 * 1024 * 1024:
        raise ValueError('Export exceeds 10 MiB')
    encoding = 'utf-8-sig'
    if raw.startswith((b'\xff\xfe', b'\xfe\xff')):
        encoding = 'utf-16'
    text = raw.decode(encoding)
    if '\x00' in text:
        raise ValueError('Unsupported encoding or NUL character')
    candidates = []
    for name, delimiter in DELIMITERS.items():
        reader = csv.reader(io.StringIO(text, newline=''), delimiter=delimiter, strict=True)
        try:
            header = next(reader, [])
        except csv.Error:
            continue
        if all(column in header for column in REQUIRED):
            candidates.append((name, delimiter))
    if len(candidates) != 1:
        raise ValueError('Missing required headers or ambiguous delimiter')
    name, delimiter = candidates[0]
    reader = csv.reader(io.StringIO(text, newline=''), delimiter=delimiter, strict=True)
    try:
        header = next(reader)
        rows = []
        for record_number, row in enumerate(reader, start=2):
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f'Record {record_number}: field count does not match header')
            rows.append(row)
    except csv.Error as error:
        raise ValueError('Malformed CSV quoting') from error
    positions = {}
    for column in REQUIRED:
        if header.count(column) != 1:
            raise ValueError(f'Ambiguous required header: {column}')
        positions[column] = header.index(column)
    for column in ('Summa', 'Kokonaiskulut'):
        index = positions[column] + 1
        if index >= len(header) or header[index] != 'Valuutta':
            raise ValueError(f'Missing adjacent currency for {column}')
    return encoding, name, header, positions, rows


def parse_amount(value, record_number, column):
    value = value.strip()
    # This export uses decimal commas without grouping separators
    if len(value) > 100 or re.fullmatch(r'[+-]?[0-9]+(?:,[0-9]+)?', value) is None:
        raise ValueError(f'Record {record_number}: invalid {column} decimal')
    return Decimal(value.replace(',', '.'))


def parse_date(value, record_number, column):
    if re.fullmatch(r'[0-9]{4}-[0-9]{2}-[0-9]{2}', value) is None:
        raise ValueError(f'Record {record_number}: invalid {column} date')
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise ValueError(f'Record {record_number}: invalid {column} date') from None


def currency_for(row, index, record_number, column):
    currency = row[index + 1].strip()
    if re.fullmatch(r'[A-Z]{3}', currency) is None:
        raise ValueError(f'Record {record_number}: missing or invalid {column} currency')
    return currency


def decimal_strings(totals):
    result = {}
    for currency in sorted(totals):
        result[currency] = format(totals[currency], 'f')
    return result


def summarize(raw):
    encoding, delimiter, header, positions, rows = read_records(raw)
    counts = Counter()
    identifiers = Counter()
    dates = []
    totals = defaultdict(Decimal)
    fees = defaultdict(Decimal)
    per_type = {}
    cancelled = missing_fees = 0
    with localcontext() as context:
        # Bound input digits and reserve enough precision for every row's sum
        context.prec = 256 + len(str(len(rows)))
        context.traps[Inexact] = True
        context.traps[Rounded] = True
        for number, row in enumerate(rows, start=2):
            identifier = row[positions['Id']].strip()
            kind = row[positions['Tapahtumatyyppi']].strip()
            if not identifier or not kind:
                raise ValueError(f'Record {number}: blank Id or transaction type')
            identifiers[identifier] += 1
            counts[kind] += 1
            dates.append(parse_date(row[positions['Kirjauspäivä']].strip(), number, 'Kirjauspäivä'))
            cancellation = row[positions['Mitätöintipäivä']].strip()
            if cancellation:
                parse_date(cancellation, number, 'Mitätöintipäivä')
                cancelled += 1
            if kind not in per_type:
                per_type[kind] = defaultdict(Decimal)
            index = positions['Summa']
            amount = parse_amount(row[index], number, 'Summa')
            currency = currency_for(row, index, number, 'Summa')
            totals[currency] += amount
            per_type[kind][currency] += amount
            index = positions['Kokonaiskulut']
            if not row[index].strip():
                missing_fees += 1
            else:
                amount = parse_amount(row[index], number, 'Kokonaiskulut')
                currency = currency_for(row, index, number, 'Kokonaiskulut')
                fees[currency] += amount
        reconciled = defaultdict(Decimal)
        for values in per_type.values():
            for currency, amount in values.items():
                reconciled[currency] += amount
        if dict(reconciled) != dict(totals) or sum(counts.values()) != len(rows):
            raise ValueError('Transaction totals do not reconcile')
    by_type = {}
    for kind in sorted(counts):
        by_type[kind] = {'count': counts[kind], 'summa_by_currency': decimal_strings(per_type[kind])}
    return {
        'encoding': encoding, 'delimiter': delimiter, 'row_count': len(rows),
        'column_count': len(header),
        'booking_date_min': min(dates).isoformat() if dates else None,
        'booking_date_max': max(dates).isoformat() if dates else None,
        'duplicate_id_count': sum(count - 1 for count in identifiers.values()),
        'cancelled_row_count': cancelled, 'missing_fee_count': missing_fees,
        'summa_by_currency': decimal_strings(totals), 'fees_by_currency': decimal_strings(fees),
        'by_type': by_type, 'reconciled': True,
    }


def markdown_cell(value):
    text = escape(str(value))
    for marker in ('\\', '`', '*', '_', '[', ']', '|'):
        text = text.replace(marker, '\\' + marker)
    return ' '.join(text.splitlines())


def build_report(summary):
    lines = [
        '# Nordnet transaction summary', '',
        'Source: `data/nordnet.csv`. All amounts below come from this export.', '',
        f"**Records:** {summary['row_count']} · **Columns:** {summary['column_count']}", '',
        f"**Booking dates:** {summary['booking_date_min'] or 'none'} to {summary['booking_date_max'] or 'none'}", '',
        '## Transaction types', '', '| Type | Records |', '| --- | ---: |',
    ]
    for kind, values in summary['by_type'].items():
        lines.append(f"| {markdown_cell(kind)} | {values['count']} |")
    lines.extend([f"| Total | {summary['row_count']} |", '', '## Recorded amounts', '',
                  '| Currency | Signed Summa | Recorded Kokonaiskulut |', '| --- | ---: | ---: |'])
    currencies = sorted(set(summary['summa_by_currency']) | set(summary['fees_by_currency']))
    for currency in currencies:
        amount = summary['summa_by_currency'].get(currency, 'Not recorded')
        fee = summary['fees_by_currency'].get(currency, 'Not recorded')
        lines.append(f'| {currency} | {amount} | {fee} |')
    lines.extend([
        '', 'Each amount uses its own adjacent `Valuutta` column. Currencies are kept separate; no exchange rates are inferred.', '',
        'Fees total only the recorded `Kokonaiskulut` field. `Välityspalkkio` is not added separately.', '',
        '## Data quality and method', '',
        f"- Encoding: {summary['encoding']}; delimiter: {summary['delimiter']}.",
        '- Quoted delimiters and embedded newlines are parsed as CSV fields.',
        '- Required headers are unique; repeated currency headers are resolved by position.',
        f"- Duplicate ID occurrences beyond the first: {summary['duplicate_id_count']}.",
        f"- Records with a cancellation date: {summary['cancelled_row_count']}.",
        f"- Blank fees: {summary['missing_fee_count']}. These are missing values, not known zeros.",
        '- All accepted records are counted, including duplicates and cancellation-marked records.',
        '- Malformed records, ambiguous headers, invalid dates/numbers, or missing currencies stop generation before outputs are written.',
        '- Currency labels must contain three uppercase ASCII letters; labels are not checked against an external currency registry.',
        '- Decimal-comma amounts retain their signs. Decimal arithmetic is checked for rounding.',
        '- Per-type counts and currency totals reconcile with the overall totals.', '',
        '## Interpretation and scope', '',
        'Signed transaction amounts are not portfolio performance, realized profit, or current holdings. '
        'This summary does not value positions, match purchases to sales, or calculate returns. '
        'It makes no investment recommendations.', '',
        'This analyzer supports the required Nordnet columns in UTF-16 with a BOM or UTF-8, '
        'and decimal commas without thousands separators. It is not a general financial-data importer.', '',
        'Sources: `nordnet.csv` columns `Kirjauspäivä`, `Tapahtumatyyppi`, `Summa`, '
        '`Kokonaiskulut`, their adjacent `Valuutta` columns, `Id`, and `Mitätöintipäivä`.', '',
    ])
    return '\n'.join(lines)


def generate(source=Path('data/nordnet.csv'), destination=Path('.')):
    for name in ('summary.json', 'report.md'):
        if source.resolve() == (destination / name).resolve():
            raise ValueError('Input path must differ from output paths')
    summary = summarize(source.read_bytes())
    report = build_report(summary)
    # Validate the entire input before replacing either output
    (destination / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (destination / 'report.md').write_text(report, encoding='utf-8')
    return summary


if __name__ == '__main__':
    generate()
