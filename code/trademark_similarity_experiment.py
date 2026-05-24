"""Estimate trademark/product word similarity without modifying source CSVs.

This script is intentionally conservative for large USPTO-style files:

* source files are read-only;
* tokenization is deterministic and dependency-light;
* GloVe is optional and loaded only for tokens found in the sample/run;
* full pair output is opt-in because all mark-word x statement-word pairs can
  become very large.

Example sample run:
    python experiments/trademark_similarity_experiment.py ^
        --max-serials 1000 ^
        --summary-output experiments/output/sample_similarity.csv ^
        --pairs-output experiments/output/sample_pairs.csv

Example with local GloVe vectors:
    python experiments/trademark_similarity_experiment.py ^
        --glove-path data/glove.6B.50d.txt ^
        --max-serials 1000 ^
        --summary-output experiments/output/sample_similarity_glove.csv ^
        --pairs-output experiments/output/sample_pairs_glove.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from array import array
from collections import OrderedDict
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Iterable, Sequence


DEFAULT_STOPWORDS = {
    "a",
    "an",
    "and",
    "any",
    "are",
    "as",
    "at",
    "be",
    "by",
    "co",
    "company",
    "consist",
    "consists",
    "corp",
    "corporation",
    "for",
    "from",
    "goods",
    "facsimile",
    "in",
    "inc",
    "is",
    "llc",
    "ltd",
    "manufacturing",
    "mark",
    "namely",
    "no",
    "of",
    "on",
    "or",
    "product",
    "products",
    "said",
    "services",
    "signature",
    "the",
    "to",
    "water",
    "with",
}

TOKEN_RE = re.compile(r"[a-z0-9]+")
csv.field_size_limit(min(sys.maxsize, 2**31 - 1))


@dataclass(frozen=True)
class RunOptions:
    marks_path: Path
    statements_path: Path
    summary_output: Path
    pairs_output: Path | None
    glove_path: Path | None
    max_serials: int | None
    max_statement_rows: int | None
    max_pairs_per_serial: int
    write_all_pairs: bool
    compact_summary: bool
    score_mode: str
    start_after_serial: str | None
    end_at_serial: str | None
    append_output: bool
    keep_numbers: bool
    min_token_len: int
    drop_stopwords: bool


@dataclass
class SerialRecord:
    serial_no: str
    mark_text: str
    mark_tokens: list[str]
    statement_texts: list[str]
    statement_tokens: list[str]


def parse_args() -> RunOptions:
    parser = argparse.ArgumentParser(
        description=(
            "Estimate similarity between mark_id_char and statement_text by "
            "tokenizing both fields and scoring all word-pair combinations."
        )
    )
    parser.add_argument("--marks", default="case_file_word_marks.csv", type=Path)
    parser.add_argument("--statements", default="statement_products.csv", type=Path)
    parser.add_argument(
        "--summary-output",
        default=Path("experiments/output/sample_similarity.csv"),
        type=Path,
    )
    parser.add_argument(
        "--pairs-output",
        default=Path("experiments/output/sample_pairs.csv"),
        type=Path,
        help="Pair-level output path. Use --no-pairs-output to skip.",
    )
    parser.add_argument(
        "--no-pairs-output",
        action="store_true",
        help="Do not write mark-word/statement-word pair rows.",
    )
    parser.add_argument(
        "--glove-path",
        type=Path,
        default=None,
        help="Optional local GloVe .txt file, e.g. glove.6B.50d.txt.",
    )
    parser.add_argument(
        "--max-serials",
        type=int,
        default=1000,
        help="Limit marks for experiments. Use 0 for all serial numbers.",
    )
    parser.add_argument(
        "--max-statement-rows",
        type=int,
        default=None,
        help="Optional row limit while scanning statement_products.csv.",
    )
    parser.add_argument(
        "--max-pairs-per-serial",
        type=int,
        default=10,
        help="Top pair rows to write per serial unless --write-all-pairs is set.",
    )
    parser.add_argument(
        "--write-all-pairs",
        action="store_true",
        help="Write every trademarked_word x statement_word pair. This can be huge.",
    )
    parser.add_argument(
        "--compact-summary",
        action="store_true",
        help=(
            "Write a smaller per-serial summary without statement text, token lists, "
            "or best-pair text. Recommended for full runs."
        ),
    )
    parser.add_argument(
        "--score-mode",
        choices=["both", "glove", "lexical"],
        default="both",
        help="Scores to compute. Use 'glove' for faster full GloVe runs.",
    )
    parser.add_argument(
        "--start-after-serial",
        default=None,
        help="Resume a sorted run after this serial_no.",
    )
    parser.add_argument(
        "--end-at-serial",
        default=None,
        help="Stop a sorted run at this serial_no.",
    )
    parser.add_argument(
        "--append-output",
        action="store_true",
        help="Append to output files instead of overwriting and do not write headers.",
    )
    parser.add_argument(
        "--keep-numbers",
        action="store_true",
        help="Keep number-only tokens. By default they are dropped.",
    )
    parser.add_argument("--min-token-len", type=int, default=2)
    parser.add_argument(
        "--keep-stopwords",
        action="store_true",
        help="Keep common English/legal boilerplate tokens.",
    )
    args = parser.parse_args()

    pairs_output = None if args.no_pairs_output else args.pairs_output
    max_serials = None if args.max_serials == 0 else args.max_serials

    return RunOptions(
        marks_path=args.marks,
        statements_path=args.statements,
        summary_output=args.summary_output,
        pairs_output=pairs_output,
        glove_path=args.glove_path,
        max_serials=max_serials,
        max_statement_rows=args.max_statement_rows,
        max_pairs_per_serial=args.max_pairs_per_serial,
        write_all_pairs=args.write_all_pairs,
        compact_summary=args.compact_summary,
        score_mode=args.score_mode,
        start_after_serial=clean_cell(args.start_after_serial),
        end_at_serial=clean_cell(args.end_at_serial),
        append_output=args.append_output,
        keep_numbers=args.keep_numbers,
        min_token_len=args.min_token_len,
        drop_stopwords=not args.keep_stopwords,
    )


def tokenize(
    text: str,
    *,
    keep_numbers: bool,
    min_token_len: int,
    drop_stopwords: bool,
) -> list[str]:
    if not text:
        return []

    tokens: list[str] = []
    for token in TOKEN_RE.findall(text.lower().replace("&", " and ")):
        if len(token) < min_token_len:
            continue
        if not keep_numbers and token.isdigit():
            continue
        if drop_stopwords and token in DEFAULT_STOPWORDS:
            continue
        tokens.append(token)
    return unique_preserve_order(tokens)


def unique_preserve_order(items: Iterable[str]) -> list[str]:
    return list(OrderedDict.fromkeys(items))


def simple_lemma(token: str) -> str:
    """Small plural normalizer; avoids adding NLP dependencies for this pass."""
    if len(token) <= 3:
        return token
    if token.endswith("ies") and len(token) > 4:
        return f"{token[:-3]}y"
    if token.endswith("sses"):
        return token[:-2]
    if token.endswith("es") and len(token) > 4:
        return token[:-2]
    if token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def lexical_similarity(mark_word: str, statement_word: str) -> float:
    if not mark_word or not statement_word:
        return 0.0
    if mark_word == statement_word:
        return 1.0

    mark_lemma = simple_lemma(mark_word)
    statement_lemma = simple_lemma(statement_word)
    if mark_lemma == statement_lemma:
        return 0.95

    edit_score = SequenceMatcher(None, mark_lemma, statement_lemma).ratio()
    substring_score = 0.0
    shorter, longer = sorted((mark_lemma, statement_lemma), key=len)
    if len(shorter) >= 4 and shorter in longer:
        substring_score = len(shorter) / len(longer)

    return round(max(edit_score, substring_score), 6)


def cosine(
    vec_a: Sequence[float] | None,
    vec_b: Sequence[float] | None,
) -> float | None:
    if vec_a is None or vec_b is None:
        return None

    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return None
    return dot / (norm_a * norm_b)


def cosine_to_unit_interval(value: float | None) -> float | None:
    if value is None:
        return None
    return (value + 1.0) / 2.0


def load_marks(options: RunOptions) -> OrderedDict[str, SerialRecord]:
    records: OrderedDict[str, SerialRecord] = OrderedDict()
    with options.marks_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"serial_no", "mark_id_char"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{options.marks_path} is missing columns: {sorted(missing)}")

        for row in reader:
            serial_no = clean_cell(row.get("serial_no"))
            mark_text = clean_cell(row.get("mark_id_char"))
            if not serial_no or not mark_text or serial_no in records:
                continue
            if options.start_after_serial and serial_lte(serial_no, options.start_after_serial):
                continue
            if options.end_at_serial and serial_gt(serial_no, options.end_at_serial):
                continue

            records[serial_no] = SerialRecord(
                serial_no=serial_no,
                mark_text=mark_text,
                mark_tokens=tokenize(
                    mark_text,
                    keep_numbers=options.keep_numbers,
                    min_token_len=options.min_token_len,
                    drop_stopwords=options.drop_stopwords,
                ),
                statement_texts=[],
                statement_tokens=[],
            )
            if options.max_serials is not None and len(records) >= options.max_serials:
                break
    return records


def clean_cell(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()


def serial_lte(left: str, right: str) -> bool:
    if left.isdigit() and right.isdigit():
        return int(left) <= int(right)
    return left <= right


def serial_gt(left: str, right: str) -> bool:
    if left.isdigit() and right.isdigit():
        return int(left) > int(right)
    return left > right


def attach_statements(records: OrderedDict[str, SerialRecord], options: RunOptions) -> int:
    selected_serials = set(records)
    max_selected_numeric_serial = numeric_max_serial(selected_serials)
    rows_seen = 0
    matched_statement_rows = 0

    with options.statements_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"serial_no", "statement_text"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{options.statements_path} is missing columns: {sorted(missing)}")

        for row in reader:
            rows_seen += 1
            if (
                options.max_statement_rows is not None
                and rows_seen > options.max_statement_rows
            ):
                break

            serial_no = clean_cell(row.get("serial_no"))
            if (
                options.max_serials is not None
                and max_selected_numeric_serial is not None
                and serial_no.isdigit()
                and int(serial_no) > max_selected_numeric_serial
            ):
                break

            if serial_no not in selected_serials:
                continue

            statement_text = clean_cell(row.get("statement_text"))
            if not statement_text:
                continue

            record = records[serial_no]
            record.statement_texts.append(statement_text)
            record.statement_tokens.extend(
                tokenize(
                    statement_text,
                    keep_numbers=options.keep_numbers,
                    min_token_len=options.min_token_len,
                    drop_stopwords=options.drop_stopwords,
                )
            )
            record.statement_tokens = unique_preserve_order(record.statement_tokens)
            matched_statement_rows += 1

    return matched_statement_rows


def numeric_max_serial(serials: Iterable[str]) -> int | None:
    serial_list = list(serials)
    if not serial_list or not all(serial.isdigit() for serial in serial_list):
        return None
    return max(int(serial) for serial in serial_list)


def collect_vocab(records: Iterable[SerialRecord]) -> set[str]:
    vocab: set[str] = set()
    for record in records:
        vocab.update(record.mark_tokens)
        vocab.update(record.statement_tokens)
    return vocab


def load_glove_subset(glove_path: Path, vocab: set[str]) -> dict[str, Sequence[float]]:
    vectors: dict[str, Sequence[float]] = {}
    if not vocab:
        return vectors

    with glove_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            pieces = line.rstrip().split(" ")
            if len(pieces) < 3:
                continue
            token = pieces[0]
            if token not in vocab:
                continue
            try:
                vectors[token] = array("f", (float(value) for value in pieces[1:]))
            except ValueError:
                continue
            if len(vectors) == len(vocab):
                break
    return vectors


def load_glove_all(glove_path: Path) -> dict[str, Sequence[float]]:
    vectors: dict[str, Sequence[float]] = {}
    with glove_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            pieces = line.rstrip().split(" ")
            if len(pieces) < 3:
                continue
            try:
                vectors[pieces[0]] = array("f", (float(value) for value in pieces[1:]))
            except ValueError:
                continue
    return vectors


def pair_scores(
    mark_tokens: list[str],
    statement_tokens: list[str],
    glove_vectors: dict[str, Sequence[float]] | None,
) -> list[dict[str, object]]:
    pairs: list[dict[str, object]] = []
    for mark_word in mark_tokens:
        for statement_word in statement_tokens:
            lex = lexical_similarity(mark_word, statement_word)
            raw_cosine = None
            glove_01 = None
            if glove_vectors is not None:
                raw_cosine = cosine(
                    glove_vectors.get(mark_word),
                    glove_vectors.get(statement_word),
                )
                glove_01 = cosine_to_unit_interval(raw_cosine)

            pairs.append(
                {
                    "trademarked_word": mark_word,
                    "statement_word": statement_word,
                    "lexical_similarity": lex,
                    "glove_cosine": raw_cosine,
                    "glove_similarity_01": glove_01,
                    "exact_match": mark_word == statement_word,
                    "lemma_match": simple_lemma(mark_word) == simple_lemma(statement_word),
                }
            )
    return pairs


def directional_best_mean(
    source_words: list[str],
    target_words: list[str],
    pair_rows: list[dict[str, object]],
    score_column: str,
    source_column: str,
    target_column: str,
) -> float | None:
    if not source_words or not target_words:
        return None

    best_by_source = {word: None for word in source_words}
    for row in pair_rows:
        score = row.get(score_column)
        if score is None:
            continue
        source = row[source_column]
        if source not in best_by_source:
            continue
        current = best_by_source[source]
        if current is None or float(score) > current:
            best_by_source[source] = float(score)

    values = [value for value in best_by_source.values() if value is not None]
    if not values:
        return None
    return sum(values) / len(source_words)


def symmetric_best_mean(
    mark_tokens: list[str],
    statement_tokens: list[str],
    pair_rows: list[dict[str, object]],
    score_column: str,
) -> float | None:
    mark_to_statement = directional_best_mean(
        mark_tokens,
        statement_tokens,
        pair_rows,
        score_column,
        "trademarked_word",
        "statement_word",
    )
    statement_to_mark = directional_best_mean(
        statement_tokens,
        mark_tokens,
        pair_rows,
        score_column,
        "statement_word",
        "trademarked_word",
    )
    values = [v for v in (mark_to_statement, statement_to_mark) if v is not None]
    if not values:
        return None
    return sum(values) / len(values)


def max_pair_score(pair_rows: list[dict[str, object]], score_column: str) -> float | None:
    values = [float(row[score_column]) for row in pair_rows if row.get(score_column) is not None]
    return max(values) if values else None


def format_float(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:.6f}"


def top_pairs_text(
    pair_rows: list[dict[str, object]],
    score_column: str,
    limit: int,
) -> str:
    scored = [row for row in pair_rows if row.get(score_column) is not None]
    scored.sort(key=lambda row: float(row[score_column]), reverse=True)
    pieces = []
    for row in scored[:limit]:
        pieces.append(
            f"{row['trademarked_word']}~{row['statement_word']}:"
            f"{float(row[score_column]):.3f}"
        )
    return "; ".join(pieces)


def summary_fields(options: RunOptions) -> list[str]:
    if options.compact_summary:
        return [
            "serial_no",
            "mark_id_char",
            "statement_text_count",
            "mark_token_count",
            "statement_token_count",
            "pair_count",
            "lexical_similarity_score",
            "lexical_max_pair_score",
            "glove_similarity_score",
            "glove_max_pair_score",
            "glove_mark_oov_count",
            "glove_statement_oov_count",
        ]

    return [
        "serial_no",
        "mark_id_char",
        "statement_text",
        "statement_text_count",
        "mark_tokens",
        "statement_tokens",
        "mark_token_count",
        "statement_token_count",
        "pair_count",
        "lexical_similarity_score",
        "lexical_max_pair_score",
        "lexical_best_pairs",
        "glove_similarity_score",
        "glove_max_pair_score",
        "glove_best_pairs",
        "glove_mark_oov_count",
        "glove_statement_oov_count",
        "glove_mark_oov_tokens",
        "glove_statement_oov_tokens",
    ]


def pair_fields() -> list[str]:
    return [
        "serial_no",
        "trademarked_word",
        "statement_word",
        "lexical_similarity",
        "glove_cosine",
        "glove_similarity_01",
        "exact_match",
        "lemma_match",
    ]


def build_summary_row(
    record: SerialRecord,
    pairs: list[dict[str, object]],
    options: RunOptions,
    glove_vectors: dict[str, Sequence[float]] | None,
) -> dict[str, object]:
    lexical_score = symmetric_best_mean(
        record.mark_tokens,
        record.statement_tokens,
        pairs,
        "lexical_similarity",
    )
    lexical_max = max_pair_score(pairs, "lexical_similarity")

    glove_score = None
    glove_max = None
    glove_mark_oov: list[str] = []
    glove_statement_oov: list[str] = []
    if glove_vectors is not None:
        glove_score = symmetric_best_mean(
            record.mark_tokens,
            record.statement_tokens,
            pairs,
            "glove_similarity_01",
        )
        glove_max = max_pair_score(pairs, "glove_similarity_01")
        glove_mark_oov = [token for token in record.mark_tokens if token not in glove_vectors]
        glove_statement_oov = [
            token for token in record.statement_tokens if token not in glove_vectors
        ]

    base_row: dict[str, object] = {
        "serial_no": record.serial_no,
        "mark_id_char": record.mark_text,
        "statement_text_count": len(record.statement_texts),
        "mark_token_count": len(record.mark_tokens),
        "statement_token_count": len(record.statement_tokens),
        "pair_count": len(pairs),
        "lexical_similarity_score": format_float(lexical_score),
        "lexical_max_pair_score": format_float(lexical_max),
        "glove_similarity_score": format_float(glove_score),
        "glove_max_pair_score": format_float(glove_max),
        "glove_mark_oov_count": len(glove_mark_oov),
        "glove_statement_oov_count": len(glove_statement_oov),
    }

    if options.compact_summary:
        return base_row

    base_row.update(
        {
            "statement_text": " | ".join(record.statement_texts),
            "mark_tokens": " ".join(record.mark_tokens),
            "statement_tokens": " ".join(record.statement_tokens),
            "lexical_best_pairs": top_pairs_text(
                pairs,
                "lexical_similarity",
                options.max_pairs_per_serial,
            ),
            "glove_best_pairs": top_pairs_text(
                pairs,
                "glove_similarity_01",
                options.max_pairs_per_serial,
            )
            if glove_vectors is not None
            else "",
            "glove_mark_oov_tokens": " ".join(glove_mark_oov),
            "glove_statement_oov_tokens": " ".join(glove_statement_oov),
        }
    )
    return base_row


def mean_best_score(best_scores: dict[str, float | None]) -> float | None:
    if not best_scores:
        return None
    values = [value for value in best_scores.values() if value is not None]
    if not values:
        return None
    return sum(values) / len(best_scores)


def symmetric_from_best_scores(
    mark_best: dict[str, float | None],
    statement_best: dict[str, float | None],
) -> float | None:
    mark_side = mean_best_score(mark_best)
    statement_side = mean_best_score(statement_best)
    values = [value for value in (mark_side, statement_side) if value is not None]
    if not values:
        return None
    return sum(values) / len(values)


def build_compact_summary_row_fast(
    record: SerialRecord,
    options: RunOptions,
    glove_vectors: dict[str, Sequence[float]] | None,
) -> dict[str, object]:
    pair_count = len(record.mark_tokens) * len(record.statement_tokens)
    compute_lexical = options.score_mode in {"both", "lexical"}
    compute_glove = options.score_mode in {"both", "glove"} and glove_vectors is not None

    lexical_mark_best = {token: None for token in record.mark_tokens}
    lexical_statement_best = {token: None for token in record.statement_tokens}
    glove_mark_best = {token: None for token in record.mark_tokens}
    glove_statement_best = {token: None for token in record.statement_tokens}

    lexical_max = None
    glove_max = None
    mark_vectors = (
        {token: glove_vectors.get(token) for token in record.mark_tokens}
        if compute_glove
        else {}
    )
    statement_vectors = (
        {token: glove_vectors.get(token) for token in record.statement_tokens}
        if compute_glove
        else {}
    )

    for mark_word in record.mark_tokens:
        mark_vector = mark_vectors.get(mark_word)
        for statement_word in record.statement_tokens:
            if compute_lexical:
                lexical = lexical_similarity(mark_word, statement_word)
                current_mark = lexical_mark_best[mark_word]
                if current_mark is None or lexical > current_mark:
                    lexical_mark_best[mark_word] = lexical
                current_statement = lexical_statement_best[statement_word]
                if current_statement is None or lexical > current_statement:
                    lexical_statement_best[statement_word] = lexical
                if lexical_max is None or lexical > lexical_max:
                    lexical_max = lexical

            if compute_glove:
                glove_similarity = cosine_to_unit_interval(
                    cosine(mark_vector, statement_vectors.get(statement_word))
                )
                if glove_similarity is None:
                    continue
                current_mark = glove_mark_best[mark_word]
                if current_mark is None or glove_similarity > current_mark:
                    glove_mark_best[mark_word] = glove_similarity
                current_statement = glove_statement_best[statement_word]
                if current_statement is None or glove_similarity > current_statement:
                    glove_statement_best[statement_word] = glove_similarity
                if glove_max is None or glove_similarity > glove_max:
                    glove_max = glove_similarity

    lexical_score = (
        symmetric_from_best_scores(lexical_mark_best, lexical_statement_best)
        if compute_lexical
        else None
    )
    glove_score = (
        symmetric_from_best_scores(glove_mark_best, glove_statement_best)
        if compute_glove
        else None
    )
    glove_mark_oov_count = 0
    glove_statement_oov_count = 0
    if glove_vectors is not None:
        glove_mark_oov_count = sum(1 for token in record.mark_tokens if token not in glove_vectors)
        glove_statement_oov_count = sum(
            1 for token in record.statement_tokens if token not in glove_vectors
        )

    return {
        "serial_no": record.serial_no,
        "mark_id_char": record.mark_text,
        "statement_text_count": len(record.statement_texts),
        "mark_token_count": len(record.mark_tokens),
        "statement_token_count": len(record.statement_tokens),
        "pair_count": pair_count,
        "lexical_similarity_score": format_float(lexical_score),
        "lexical_max_pair_score": format_float(lexical_max),
        "glove_similarity_score": format_float(glove_score),
        "glove_max_pair_score": format_float(glove_max),
        "glove_mark_oov_count": glove_mark_oov_count,
        "glove_statement_oov_count": glove_statement_oov_count,
    }


def write_record(
    record: SerialRecord,
    summary_writer: csv.DictWriter,
    pairs_writer: csv.DictWriter | None,
    options: RunOptions,
    glove_vectors: dict[str, Sequence[float]] | None,
) -> None:
    if options.compact_summary and pairs_writer is None:
        summary_writer.writerow(build_compact_summary_row_fast(record, options, glove_vectors))
        return

    pairs = pair_scores(record.mark_tokens, record.statement_tokens, glove_vectors)
    summary_writer.writerow(build_summary_row(record, pairs, options, glove_vectors))

    if pairs_writer is None:
        return

    pair_rows = pairs
    if not options.write_all_pairs:
        score_column = "glove_similarity_01" if glove_vectors is not None else "lexical_similarity"
        pair_rows = sorted(
            pairs,
            key=lambda row: float(row[score_column] or -1.0),
            reverse=True,
        )[: options.max_pairs_per_serial]

    for row in pair_rows:
        pairs_writer.writerow(
            {
                "serial_no": record.serial_no,
                "trademarked_word": row["trademarked_word"],
                "statement_word": row["statement_word"],
                "lexical_similarity": format_float(float(row["lexical_similarity"])),
                "glove_cosine": format_float(row["glove_cosine"]),
                "glove_similarity_01": format_float(row["glove_similarity_01"]),
                "exact_match": row["exact_match"],
                "lemma_match": row["lemma_match"],
            }
        )


def write_outputs(
    records: Iterable[SerialRecord],
    options: RunOptions,
    glove_vectors: dict[str, Sequence[float]] | None,
) -> None:
    options.summary_output.parent.mkdir(parents=True, exist_ok=True)
    if options.pairs_output is not None:
        options.pairs_output.parent.mkdir(parents=True, exist_ok=True)

    summary_mode = "a" if options.append_output else "w"
    with options.summary_output.open(summary_mode, encoding="utf-8", newline="") as summary_handle:
        summary_writer = csv.DictWriter(summary_handle, fieldnames=summary_fields(options))
        if not options.append_output:
            summary_writer.writeheader()

        pairs_handle = None
        pairs_writer = None
        if options.pairs_output is not None:
            pair_mode = "a" if options.append_output else "w"
            pairs_handle = options.pairs_output.open(pair_mode, encoding="utf-8", newline="")
            pairs_writer = csv.DictWriter(pairs_handle, fieldnames=pair_fields())
            if not options.append_output:
                pairs_writer.writeheader()

        try:
            for record in records:
                write_record(record, summary_writer, pairs_writer, options, glove_vectors)
        finally:
            if pairs_handle is not None:
                pairs_handle.close()


def write_outputs_stream_sorted(
    records: OrderedDict[str, SerialRecord],
    options: RunOptions,
    glove_vectors: dict[str, Sequence[float]] | None,
) -> int:
    """Stream statement rows sorted by serial_no and write outputs incrementally."""
    options.summary_output.parent.mkdir(parents=True, exist_ok=True)
    if options.pairs_output is not None:
        options.pairs_output.parent.mkdir(parents=True, exist_ok=True)

    selected_serials = set(records)
    matched_statement_rows = 0
    written_serials: set[str] = set()
    current_serial: str | None = None
    current_texts: list[str] = []
    current_tokens: list[str] = []

    def flush_current(
        summary_writer: csv.DictWriter,
        pairs_writer: csv.DictWriter | None,
    ) -> None:
        nonlocal current_serial, current_texts, current_tokens
        if current_serial is None or current_serial not in records:
            return
        base = records[current_serial]
        record = SerialRecord(
            serial_no=current_serial,
            mark_text=base.mark_text,
            mark_tokens=base.mark_tokens,
            statement_texts=current_texts,
            statement_tokens=unique_preserve_order(current_tokens),
        )
        write_record(record, summary_writer, pairs_writer, options, glove_vectors)
        written_serials.add(current_serial)

    with options.summary_output.open("w", encoding="utf-8", newline="") as summary_handle:
        summary_writer = csv.DictWriter(summary_handle, fieldnames=summary_fields(options))
        summary_writer.writeheader()

        pairs_handle = None
        pairs_writer = None
        if options.pairs_output is not None:
            pairs_handle = options.pairs_output.open("w", encoding="utf-8", newline="")
            pairs_writer = csv.DictWriter(pairs_handle, fieldnames=pair_fields())
            pairs_writer.writeheader()

        try:
            with options.statements_path.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                required = {"serial_no", "statement_text"}
                missing = required - set(reader.fieldnames or [])
                if missing:
                    raise ValueError(
                        f"{options.statements_path} is missing columns: {sorted(missing)}"
                    )

                for row_number, row in enumerate(reader, start=1):
                    if (
                        options.max_statement_rows is not None
                        and row_number > options.max_statement_rows
                    ):
                        break

                    serial_no = clean_cell(row.get("serial_no"))
                    if options.start_after_serial and serial_lte(
                        serial_no,
                        options.start_after_serial,
                    ):
                        continue
                    if options.end_at_serial and serial_gt(serial_no, options.end_at_serial):
                        flush_current(summary_writer, pairs_writer)
                        break

                    if serial_no != current_serial:
                        flush_current(summary_writer, pairs_writer)
                        current_serial = serial_no
                        current_texts = []
                        current_tokens = []

                    if serial_no not in selected_serials:
                        continue

                    statement_text = clean_cell(row.get("statement_text"))
                    if not statement_text:
                        continue

                    current_texts.append(statement_text)
                    current_tokens.extend(
                        tokenize(
                            statement_text,
                            keep_numbers=options.keep_numbers,
                            min_token_len=options.min_token_len,
                            drop_stopwords=options.drop_stopwords,
                        )
                    )
                    matched_statement_rows += 1

            flush_current(summary_writer, pairs_writer)

            for serial_no, base in records.items():
                if serial_no in written_serials:
                    continue
                empty_record = SerialRecord(
                    serial_no=serial_no,
                    mark_text=base.mark_text,
                    mark_tokens=base.mark_tokens,
                    statement_texts=[],
                    statement_tokens=[],
                )
                write_record(empty_record, summary_writer, pairs_writer, options, glove_vectors)
        finally:
            if pairs_handle is not None:
                pairs_handle.close()

    return matched_statement_rows


def main() -> None:
    options = parse_args()
    if options.score_mode == "glove" and options.glove_path is None:
        raise SystemExit("--score-mode glove requires --glove-path.")

    records = load_marks(options)
    if not records:
        raise SystemExit("No mark records were loaded.")

    glove_vectors = None
    stream_full_run = options.max_serials is None

    if options.glove_path is not None:
        if stream_full_run:
            glove_vectors = load_glove_all(options.glove_path)
            print(f"Loaded {len(glove_vectors):,} GloVe vectors.")
        else:
            matched_statement_rows = attach_statements(records, options)
            vocab = collect_vocab(records.values())
            glove_vectors = load_glove_subset(options.glove_path, vocab)
            print(
                f"Loaded {len(glove_vectors):,} GloVe vectors for "
                f"{len(vocab):,} unique tokens."
            )

    if stream_full_run:
        matched_statement_rows = write_outputs_stream_sorted(records, options, glove_vectors)
    else:
        if options.glove_path is None:
            matched_statement_rows = attach_statements(records, options)
        write_outputs(records.values(), options, glove_vectors)

    print(f"Loaded mark serials: {len(records):,}")
    print(f"Matched statement rows: {matched_statement_rows:,}")
    print(f"Wrote summary: {options.summary_output}")
    if options.pairs_output is not None:
        print(f"Wrote pairs: {options.pairs_output}")


if __name__ == "__main__":
    main()
