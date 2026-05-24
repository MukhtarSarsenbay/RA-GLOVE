"""Filter average GloVe output to rows with a nonblank score."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


csv.field_size_limit(min(sys.maxsize, 2**31 - 1))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="experiments/output/average_glove_score_per_trademark.csv",
        type=Path,
    )
    parser.add_argument(
        "--output",
        default="experiments/output/average_glove_score_per_trademark_nonblank.csv",
        type=Path,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    total_rows = 0
    kept_rows = 0
    blank_rows = 0
    blank_no_statement = 0
    blank_with_statement = 0

    with args.input.open(newline="", encoding="utf-8") as source, args.output.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as target:
        reader = csv.DictReader(source)
        writer = csv.DictWriter(target, fieldnames=reader.fieldnames)
        writer.writeheader()

        for row in reader:
            total_rows += 1
            if row.get("glove_average"):
                writer.writerow(row)
                kept_rows += 1
                continue

            blank_rows += 1
            if row.get("statement_text"):
                blank_with_statement += 1
            else:
                blank_no_statement += 1

    print(f"Input rows: {total_rows:,}")
    print(f"Kept rows with nonblank glove_average: {kept_rows:,}")
    print(f"Removed blank rows: {blank_rows:,}")
    print(f"Removed blank rows with no statement_text: {blank_no_statement:,}")
    print(f"Removed blank rows with statement_text but no valid GloVe pair: {blank_with_statement:,}")
    print(f"Wrote: {args.output}")


if __name__ == "__main__":
    main()
