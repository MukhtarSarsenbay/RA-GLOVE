"""Split a large CSV into N nearly equal parts, preserving the header."""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--parts", type=int, default=10)
    parser.add_argument(
        "--rows",
        type=int,
        default=0,
        help="Known data-row count. If omitted, rows are counted first.",
    )
    parser.add_argument("--prefix", default=None)
    return parser.parse_args()


def count_data_rows(path: Path) -> int:
    line_count = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(64 * 1024 * 1024), b""):
            line_count += chunk.count(b"\n")
    return max(0, line_count - 1)


def part_sizes(total_rows: int, parts: int) -> list[int]:
    base = total_rows // parts
    remainder = total_rows % parts
    return [base + (1 if index < remainder else 0) for index in range(parts)]


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    total_rows = args.rows or count_data_rows(args.input)
    sizes = part_sizes(total_rows, args.parts)
    prefix = args.prefix or args.input.stem

    print(f"Input: {args.input}")
    print(f"Data rows: {total_rows:,}")
    print(f"Parts: {args.parts}")

    with args.input.open("r", encoding="utf-8", newline="") as source:
        header = source.readline()
        for index, size in enumerate(sizes, start=1):
            output_path = args.output_dir / f"{prefix}_part{index:02d}_of_{args.parts:02d}.csv"
            written = 0
            with output_path.open("w", encoding="utf-8", newline="") as target:
                target.write(header)
                while written < size:
                    line = source.readline()
                    if not line:
                        break
                    target.write(line)
                    written += 1
            print(f"{output_path}: {written:,} rows")


if __name__ == "__main__":
    main()
