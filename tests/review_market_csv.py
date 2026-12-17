""" Independently check the CSV trial without another model call """
import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path

from tests.eval_market_csv import expected_summary, save


def compare_summary(actual, expected, path='summary'):
    errors = []
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return [path + ': expected an object']
        if path != 'summary' and set(actual) != set(expected):
            errors.append(path + ': keys differ')
        for key, value in expected.items():
            if key not in actual:
                errors.append(path + '.' + key + ': missing')
            else:
                errors.extend(compare_summary(actual[key], value, path + '.' + key))
    elif '.summa_by_currency.' in path or '.fees_by_currency.' in path:
        if not isinstance(actual, str):
            errors.append(path + ': amount must be a decimal string')
        else:
            try:
                if Decimal(actual) != Decimal(expected):
                    errors.append(path + ': amount differs')
            except ArithmeticError:
                errors.append(path + ': invalid decimal')
    elif type(actual) is not type(expected) or actual != expected:
        errors.append(path + ': value differs')
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('source', type=Path)
    arguments = parser.parse_args()
    directory = arguments.directory.resolve()
    workspace = directory / 'workspace'
    raw = arguments.source.read_bytes()
    expected = expected_summary(raw)
    actual = json.loads((workspace / 'summary.json').read_text(encoding='utf-8'))
    errors = compare_summary(actual, expected)
    digest = hashlib.sha256(raw).hexdigest()
    configuration = json.loads((directory / 'configuration.json').read_text())
    original_unchanged = digest == configuration['source_sha256']
    copy_unchanged = hashlib.sha256((workspace / 'data/nordnet.csv').read_bytes()).hexdigest() == digest
    report = (workspace / 'report.md').read_text(encoding='utf-8')
    result = {'numeric_errors': errors, 'original_unchanged': original_unchanged,
              'copy_unchanged': copy_unchanged, 'report_exists': bool(report.strip()),
              'numeric_checks_passed': not errors and original_unchanged and copy_unchanged,
              'report_review': 'Requires a separate content review'}
    save(directory / 'review.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
