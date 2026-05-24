# Average GloVe Score Per Trademark

This README explains how to reproduce the GloVe-only average score file.

## Goal

Create one row per eligible `serial_no` with:

```text
serial_no, mark_id_char, statement_text, glove_average
```

`glove_average` is the mean GloVe cosine score across all valid
`mark_id_char` word x `statement_text` word pairs.

## Inputs

```text
case_file_word_marks.csv
statement_products.csv
data\glove\glove.6B.50d.txt
```

`case_file_word_marks.csv` already excludes empty `mark_id_char`, so
logo/image-only marks without word text are not included.

## Script

```text
experiments\create_average_glove_score_per_trademark.py
```

## Logic

1. Load Stanford GloVe vectors.
2. Tokenize `mark_id_char` and `statement_text`.
3. Keep a `serial_no` if at least one mark word exists in GloVe.
4. For each eligible serial, create all mark-word x statement-word pairs.
5. Keep only pairs where both words exist in GloVe.
6. Compute cosine similarity for each valid pair.
7. Convert cosine to a 0-1 scale with `(cosine + 1) / 2`.
8. Average all valid pair scores into `glove_average`.

No lexical, character, semantic fallback, or hybrid scoring is used.

## Full Run

```powershell
.\venv\Scripts\python experiments\create_average_glove_score_per_trademark.py `
  --marks case_file_word_marks.csv `
  --statements statement_products.csv `
  --glove-path data\glove\glove.6B.50d.txt `
  --output experiments\output\average_glove_score_per_trademark.csv `
  --coverage-output experiments\output\glove_mark_vocab_coverage.csv
```

## Sample Run

```powershell
.\venv\Scripts\python experiments\create_average_glove_score_per_trademark.py `
  --max-serials 1000 `
  --output experiments\output\sample_average_glove_score_per_trademark.csv `
  --coverage-output experiments\output\sample_glove_mark_vocab_coverage.csv
```

## Resume With Serial Ranges

For large runs, process chunks:

```powershell
.\venv\Scripts\python experiments\create_average_glove_score_per_trademark.py `
  --start-after-serial 78049220 `
  --end-at-serial 86000000 `
  --output experiments\output\average_glove_part2a_78049221_86000000.csv `
  --coverage-output experiments\output\glove_mark_vocab_coverage_part2a_78049221_86000000.csv
```

Then combine chunk files after validation, keeping only one header row.

## Outputs

Main output:

```text
experiments\output\average_glove_score_per_trademark.csv
```

Nonblank-score output:

```text
experiments\output\average_glove_score_per_trademark_nonblank.csv
```

Coverage output:

```text
experiments\output\glove_mark_vocab_coverage.csv
```

## Validation

- Source word-mark rows: 11,231,474
- Eligible rows with at least one mark word in GloVe: 7,430,131
- Rows with nonblank `glove_average`: 7,126,424
- Duplicates: 0

The original average file includes rows where at least one mark word is in
GloVe, even if no `glove_average` could be calculated. Blank-score rows occur
when the mark words are GloVe-applicable but there is no matched statement text
or no valid statement word in GloVe. The nonblank file removes these rows.

Removed from the nonblank file:

- Blank `glove_average` rows: 303,707
- Blank rows with no `statement_text`: 301,412
- Blank rows with `statement_text` but no valid GloVe word pair: 2,295

## Create Nonblank File

Script:

```text
experiments\filter_nonblank_average_glove.py
```

Command:

```powershell
.\venv\Scripts\python experiments\filter_nonblank_average_glove.py `
  --input experiments\output\average_glove_score_per_trademark.csv `
  --output experiments\output\average_glove_score_per_trademark_nonblank.csv
```
