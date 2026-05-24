"""Create GloVe scores for word-word and root-root pairs.

Input is the nonblank average GloVe file:
    experiments/output/average_glove_score_per_trademark_nonblank.csv

Output columns:
    serial_no
    word_mark_id_char
    word_statement_text
    glove_raw
    root_word_mark
    root_word_statement
    glove_root

`glove_raw` and `glove_root` are raw cosine similarities, not 0-1 scaled
scores. Roots are read from lemmas_60k_words_m1984.txt using the `word` ->
`lemma` mapping.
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


OUTPUT_COLUMNS = [
    "serial_no",
    "word_mark_id_char",
    "word_statement_text",
    "glove_raw",
    "root_word_mark",
    "root_word_statement",
    "glove_root",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="experiments/output/average_glove_score_per_trademark_nonblank.csv",
        type=Path,
    )
    parser.add_argument("--glove-path", default="data/glove/glove.6B.50d.txt", type=Path)
    parser.add_argument("--lemma-path", default="lemmas_60k_words_m1984.txt", type=Path)
    parser.add_argument(
        "--output",
        default="experiments/output/glove_word_root_pair_scores.csv",
        type=Path,
    )
    parser.add_argument(
        "--max-serials",
        type=int,
        default=0,
        help="Use 0 for all serials; otherwise process first N eligible serial rows.",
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


def load_lemma_map(lemma_path: Path) -> dict[str, str]:
    lemma_by_word: dict[str, str] = {}
    with lemma_path.open("r", encoding="utf-8-sig", errors="ignore") as handle:
        reader = None
        for line in handle:
            if line.startswith("lemRank\t"):
                reader = csv.DictReader([line, *handle], delimiter="\t")
                break
        if reader is None:
            raise ValueError(f"Could not find lemma table header in {lemma_path}")
        for row in reader:
            word = clean_cell(row.get("word")).lower()
            lemma = clean_cell(row.get("lemma")).lower()
            if word and lemma and word not in lemma_by_word:
                lemma_by_word[word] = lemma
            if lemma and lemma not in lemma_by_word:
                lemma_by_word[lemma] = lemma
    return lemma_by_word


def token_list(text: str) -> list[str]:
    return tokenize(
        text,
        keep_numbers=False,
        min_token_len=2,
        drop_stopwords=True,
    )


def unique_preserve_order(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


def cosine(vec_a: Sequence[float] | None, vec_b: Sequence[float] | None) -> float | None:
    if vec_a is None or vec_b is None:
        return None
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return None
    return dot / (norm_a * norm_b)


def format_float(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:.6f}"


def root_for_word(word: str, lemma_by_word: dict[str, str]) -> str:
    return lemma_by_word.get(word, word)


def in_range(serial: str, start_after: str | None, end_at: str | None) -> bool:
    if start_after and serial_lte(serial, start_after):
        return False
    if end_at and serial_gt(serial, end_at):
        return False
    return True


def write_pair_scores(
    input_path: Path,
    output_path: Path,
    glove_vectors: dict[str, Sequence[float]],
    lemma_by_word: dict[str, str],
    max_serials: int,
    start_after: str | None,
    end_at: str | None,
    append_output: bool,
) -> tuple[int, int, int, int]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append_output else "w"
    serial_rows = 0
    pair_rows = 0
    raw_scored_rows = 0
    root_scored_rows = 0

    with input_path.open(newline="", encoding="utf-8") as source, output_path.open(
        mode,
        newline="",
        encoding="utf-8",
    ) as target:
        reader = csv.DictReader(source)
        writer = csv.DictWriter(target, fieldnames=OUTPUT_COLUMNS)
        if not append_output:
            writer.writeheader()

        for row in reader:
            serial = clean_cell(row.get("serial_no"))
            if not serial or not in_range(serial, start_after, end_at):
                continue

            mark_tokens = unique_preserve_order(token_list(row.get("mark_id_char") or ""))
            statement_tokens = unique_preserve_order(token_list(row.get("statement_text") or ""))
            if not mark_tokens or not statement_tokens:
                continue

            serial_rows += 1
            mark_roots = {token: root_for_word(token, lemma_by_word) for token in mark_tokens}
            statement_roots = {
                token: root_for_word(token, lemma_by_word) for token in statement_tokens
            }

            for mark_word in mark_tokens:
                mark_vector = glove_vectors.get(mark_word)
                mark_root = mark_roots[mark_word]
                mark_root_vector = glove_vectors.get(mark_root)

                for statement_word in statement_tokens:
                    statement_vector = glove_vectors.get(statement_word)
                    raw_score = cosine(mark_vector, statement_vector)
                    if raw_score is not None:
                        raw_scored_rows += 1

                    statement_root = statement_roots[statement_word]
                    root_score = cosine(
                        mark_root_vector,
                        glove_vectors.get(statement_root),
                    )
                    if root_score is not None:
                        root_scored_rows += 1

                    writer.writerow(
                        {
                            "serial_no": serial,
                            "word_mark_id_char": mark_word,
                            "word_statement_text": statement_word,
                            "glove_raw": format_float(raw_score),
                            "root_word_mark": mark_root,
                            "root_word_statement": statement_root,
                            "glove_root": format_float(root_score),
                        }
                    )
                    pair_rows += 1

            if max_serials and serial_rows >= max_serials:
                break

    return serial_rows, pair_rows, raw_scored_rows, root_scored_rows


def main() -> None:
    args = parse_args()
    glove_vectors = load_glove_all(args.glove_path)
    print(f"Loaded GloVe vectors: {len(glove_vectors):,}")

    lemma_by_word = load_lemma_map(args.lemma_path)
    print(f"Loaded lemma mappings: {len(lemma_by_word):,}")

    serial_rows, pair_rows, raw_scored_rows, root_scored_rows = write_pair_scores(
        args.input,
        args.output,
        glove_vectors,
        lemma_by_word,
        args.max_serials,
        clean_cell(args.start_after_serial),
        clean_cell(args.end_at_serial),
        args.append_output,
    )

    print(f"Serial rows processed: {serial_rows:,}")
    print(f"Pair rows written: {pair_rows:,}")
    print(f"Rows with nonblank glove_raw: {raw_scored_rows:,}")
    print(f"Rows with nonblank glove_root: {root_scored_rows:,}")
    print(f"Wrote: {args.output}")


if __name__ == "__main__":
    main()
