"""Extract and validate one year of WRA daily station rainfall from a PDF."""
import argparse
import calendar
import csv
from datetime import date
import hashlib
import json
from pathlib import Path
import re

from pypdf import PdfReader


def station_values(text, year, all_zero_unavailable=False):
    start = text.index('日　day')
    end = text.index('上旬合計', start)
    lines = text[start:end].splitlines()[1:]
    day_rows = [line.split() for line in lines if line.strip()]
    assert len(day_rows) == 31
    result = {}
    symbols = {'-': 0.0, '*': None}
    for day, (day_label, *values) in enumerate(day_rows, 1):
        months = [month for month in range(1, 13) if day <= calendar.monthrange(year, month)[1]]
        assert int(day_label) == day and len(months) == len(values), (day_label, values)
        for month, value in zip(months, values):
            result[date(year, month, day)] = symbols[value] if value in symbols else float(value)

    summary = text.split('Annual Rain Days', 1)[1].splitlines()[1].split()
    total, wet_days, maximum = summary[:3]
    present = [value for value in result.values() if value is not None]
    missing_days = len(result) - len(present)
    if all_zero_unavailable:
        assert total == wet_days == maximum == '*' and all(value == 0.0 for value in result.values())
        return dict.fromkeys(result), dict(annual_mm=None, wet_days=None, max_day_mm=None,
                                           missing_days=len(result), quality='all_zero_no_annual_summary')
    assert (total == '*') == (missing_days > 0)
    if total != '*':
        assert abs(sum(present) - float(total)) < 0.05
        assert sum(value > 0 for value in present) == int(wet_days)
    assert max(present) == float(maximum)
    return result, {
        'annual_mm': None if total == '*' else float(total),
        'wet_days': None if wet_days == '*' else int(wet_days),
        'max_day_mm': float(maximum),
        'missing_days': missing_days,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pdf', type=Path)
    parser.add_argument('year', type=int)
    parser.add_argument('station_inventory', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--unlisted-station', action='append', default=[],
                        help='Confirm an inventory station lacks a daily table in this yearbook')
    parser.add_argument('--suspect-all-zero-station', action='append', default=[],
                        help='Treat an all-dash table with unavailable annual statistics as missing')
    args = parser.parse_args()
    with args.station_inventory.open() as file:
        stations = {row['station_id']: row['station'] for row in csv.DictReader(file)}
    reader = PdfReader(args.pdf)
    records, index = {}, {}
    for page_number, page in enumerate(reader.pages, 1):
        text = page.extract_text(extraction_mode='layout')
        if not re.search(rf'Daily Rainfall in\s+{args.year}', text):
            continue
        for code in stations.keys() - records.keys():
            if code in text:
                records[code], checks = station_values(text, args.year, code in args.suspect_all_zero_station)
                index[code] = dict(page=page_number, **checks)
        if records.keys() == stations.keys():
            break
    missing = stations.keys() - records.keys()
    assert missing == set(args.unlisted_station), (args.year, missing)
    for code in missing:
        records[code] = dict.fromkeys(next(iter(records.values())))
        index[code] = dict(page=None, missing_days=len(records[code]))
    with (args.output / f'wra_{args.year}_daily.csv').open('w') as file:
        writer = csv.writer(file)
        writer.writerow(['date', *stations.values()])
        for day in sorted(next(iter(records.values()))):
            writer.writerow([day, *(records[code][day] for code in stations)])
    info = dict(pdf_sha256=hashlib.sha256(args.pdf.read_bytes()).hexdigest(), stations=index)
    (args.output / f'wra_{args.year}_extraction.json').write_text(json.dumps(info, indent=2) + '\n')


if __name__ == '__main__':
    main()
