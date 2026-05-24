"""Create average GloVe score per trademark.

This script is GloVe-only. It does not use lexical, character, or hybrid
fallback scoring.

Output columns:
    serial_no,mark_id_char,statement_text,glove_average

The average is computed over all valid mark-word x statement-word pairs where
both words exist in the GloVe vocabulary. Rows are kept when at least one
mark_id_char token exists in GloVe.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from array import array
from pathlib import Path
from typing import Sequence

from trademark_similarity_experiment import clean_cell, serial_gt, serial_lte, tokenize


csv.field_size_limit(min(sys.maxsize, 2**31 - 1))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--marks", default="case_file_word_marks.csv", type=Path)
    parser.add_argument("--statements", default="statement_products.csv", type=Path)
    parser.add_argument("--glove-path", default="data/glove/glove.6B.50d.txt", type=Path)
    parser.add_argument(
        "--output",
        default="experiments/output/average_glove_score_per_trademark.csv",
        type=Path,
    )
    parser.add_argument(
        "--coverage-output",
        default="experiments/output/glove_mark_vocab_coverage.csv",
        type=Path,
    )
    parser.add_argument(
        "--max-serials",
        type=int,
        default=0,
        help="Use 0 for all serials; otherwise process the first N mark records.",
    )
    parser.add_argument("--start-after-serial", default=None)
    parser.add_argument("--end-at-serial", default=None)
    parser.add_argument("--append-output", action="store_true")
    return parser.parse_args()


def load_glove_all(glove_path: Path) -> dict[str, Sequence[float]]:
    vectors: dict[str, Sequence[float]] = {}
    with glove_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            parts = line.rstrip().split(" ")
            if len(parts) < 3:
                continue
            try:
                vectors[parts[0]] = array("f", (float(value) for value in parts[1:]))
            except ValueError:
                continue
    return vectors


def cosine(vec_a: Sequence[float], vec_b: Sequence[float]) -> float | None:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return None
    return dot / (norm_a * norm_b)


def cosine_to_01(value: float | None) -> float | None:
    if value is None:
        return None
    return (value + 1.0) / 2.0


def format_float(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:.6f}"


def token_list(text: str) -> list[str]:
    return tokenize(
        text,
        keep_numbers=False,
        min_token_len=2,
        drop_stopwords=True,
    )


def unique_preserve_order(items) -> list[str]:
    return list(dict.fromkeys(items))


def average_glove_pair_score(
    mark_tokens: list[str],
    statement_tokens: list[str],
    glove_vectors: dict[str, Sequence[float]],
) -> float | None:
    total = 0.0
    count = 0
    for mark_word in mark_tokens:
        mark_vector = glove_vectors.get(mark_word)
        if mark_vector is None:
            continue
        for statement_word in statement_tokens:
            statement_vector = glove_vectors.get(statement_word)
            if statement_vector is None:
                continue
            score = cosine_to_01(cosine(mark_vector, statement_vector))
            if score is None:
                continue
            total += score
            count += 1
    if count == 0:
        return None
    return total / count


class PendingRowReader:
    def __init__(self, reader: csv.DictReader):
        self.reader = reader
        self.pending_row = None

    def __iter__(self):
        return self

    def __next__(self):
        if self.pending_row is not None:
            row = self.pending_row
            self.pending_row = None
            return row
        return next(self.reader)


def read_statement_group(reader: PendingRowReader) -> tuple[str | None, list[str], list[str], int]:
    try:
        row = next(reader)
    except StopIteration:
        return None, [], [], 0

    serial = clean_cell(row.get("serial_no"))
    statement_texts: list[str] = []
    statement_tokens: list[str] = []
    row_count = 0

    while True:
        text = clean_cell(row.get("statement_text"))
        if text:
            statement_texts.append(text)
            statement_tokens.extend(token_list(text))
            row_count += 1

        try:
            row = next(reader)
        except StopIteration:
            break

        row_serial = clean_cell(row.get("serial_no"))
        if row_serial != serial:
            reader.pending_row = row
            break

    return serial, statement_texts, unique_preserve_order(statement_tokens), row_count


def write_streamed_outputs(
    marks_path: Path,
    statements_path: Path,
    output: Path,
    coverage_output: Path,
    glove_vectors: dict[str, Sequence[float]],
    max_serials: int,
    start_after_serial: str | None,
    end_at_serial: str | None,
    append_output: bool,
) -> tuple[int, int, int, int]:
    output.parent.mkdir(parents=True, exist_ok=True)
    coverage_output.parent.mkdir(parents=True, exist_ok=True)

    average_fields = ["serial_no", "mark_id_char", "statement_text", "glove_average"]
    coverage_fields = [
        "serial_no",
        "mark_id_char",
        "mark_tokens",
        "mark_tokens_in_glove",
        "mark_tokens_not_in_glove",
        "mark_token_count",
        "mark_token_in_glove_count",
        "mark_token_not_in_glove_count",
    ]

    eligible_rows = 0
    rows_with_score = 0
    matched_statement_rows = 0
    skipped_no_glove_mark = 0

    output_mode = "a" if append_output else "w"

    with marks_path.open(newline="", encoding="utf-8-sig") as marks_handle, (
        statements_path.open(newline="", encoding="utf-8-sig")
    ) as statements_handle, output.open(
        output_mode,
        newline="",
        encoding="utf-8",
    ) as output_handle, coverage_output.open(
        output_mode,
        newline="",
        encoding="utf-8",
    ) as coverage_handle:
        mark_reader = csv.DictReader(marks_handle)
        statement_reader = PendingRowReader(csv.DictReader(statements_handle))
        average_writer = csv.DictWriter(output_handle, fieldnames=average_fields)
        coverage_writer = csv.DictWriter(coverage_handle, fieldnames=coverage_fields)
        if not append_output:
            average_writer.writeheader()
            coverage_writer.writeheader()

        statement_serial, statement_texts, statement_tokens, statement_row_count = (
            read_statement_group(statement_reader)
        )

        for row in mark_reader:
            serial = clean_cell(row.get("serial_no"))
            mark_text = clean_cell(row.get("mark_id_char"))
            if not serial or not mark_text:
                continue
            if start_after_serial and serial_lte(serial, start_after_serial):
                continue
            if end_at_serial and serial_gt(serial, end_at_serial):
                break

            mark_tokens = token_list(mark_text)
            mark_tokens_in_glove = [token for token in mark_tokens if token in glove_vectors]
            mark_tokens_not_in_glove = [
                token for token in mark_tokens if token not in glove_vectors
            ]
            if not mark_tokens_in_glove:
                skipped_no_glove_mark += 1
                continue

            while statement_serial is not None and serial_gt(serial, statement_serial):
                statement_serial, statement_texts, statement_tokens, statement_row_count = (
                    read_statement_group(statement_reader)
                )

            current_statement_texts: list[str] = []
            current_statement_tokens: list[str] = []
            if statement_serial == serial:
                current_statement_texts = statement_texts
                current_statement_tokens = statement_tokens
                matched_statement_rows += statement_row_count

            average_score = average_glove_pair_score(
                mark_tokens,
                current_statement_tokens,
                glove_vectors,
            )
            if average_score is not None:
                rows_with_score += 1

            average_writer.writerow(
                {
                    "serial_no": serial,
                    "mark_id_char": mark_text,
                    "statement_text": " | ".join(current_statement_texts),
                    "glove_average": format_float(average_score),
                }
            )
            coverage_writer.writerow(
                {
                    "serial_no": serial,
                    "mark_id_char": mark_text,
                    "mark_tokens": " ".join(mark_tokens),
                    "mark_tokens_in_glove": " ".join(mark_tokens_in_glove),
                    "mark_tokens_not_in_glove": " ".join(mark_tokens_not_in_glove),
                    "mark_token_count": len(mark_tokens),
                    "mark_token_in_glove_count": len(mark_tokens_in_glove),
                    "mark_token_not_in_glove_count": len(mark_tokens_not_in_glove),
                }
            )

            eligible_rows += 1
            if max_serials and eligible_rows >= max_serials:
                break

    return eligible_rows, rows_with_score, matched_statement_rows, skipped_no_glove_mark


def main() -> None:
    args = parse_args()
    glove_vectors = load_glove_all(args.glove_path)
    print(f"Loaded GloVe vectors: {len(glove_vectors):,}")

    rows, rows_with_score, matched_statement_rows, skipped_no_glove_mark = (
        write_streamed_outputs(
            args.marks,
            args.statements,
            args.output,
            args.coverage_output,
            glove_vectors,
            args.max_serials,
            clean_cell(args.start_after_serial),
            clean_cell(args.end_at_serial),
            args.append_output,
        )
    )
    print(f"Eligible serials with at least one mark word in GloVe: {rows:,}")
    print(f"Skipped serials with no mark words in GloVe: {skipped_no_glove_mark:,}")
    print(f"Matched statement rows: {matched_statement_rows:,}")
    print(f"Wrote average rows: {rows:,}")
    print(f"Rows with nonblank GloVe average: {rows_with_score:,}")
    print(f"Wrote coverage: {args.coverage_output}")
    print(f"Wrote average scores: {args.output}")


if __name__ == "__main__":
    main()
