# GloVe Word-Root Pair Scores

This README explains the second GloVe-only output file.

## Goal

Create one row for each `mark_id_char` word x `statement_text` word pair,
including both original-word GloVe scores and root/lemma GloVe scores.

## Input

The script uses the nonblank average GloVe file:

```text
experiments\output\average_glove_score_per_trademark_nonblank.csv
```

It also uses:

```text
data\glove\glove.6B.50d.txt
lemmas_60k_words_m1984.txt
```

## Output

Final pair-level output:

```text
experiments\output\glove_word_root_pair_scores.csv
```

Columns:

```text
serial_no
word_mark_id_char
word_statement_text
glove_raw
root_word_mark
root_word_statement
glove_root
```

## Logic

1. Read each row from `average_glove_score_per_trademark_nonblank.csv`.
2. Tokenize `mark_id_char` and `statement_text`.
3. Create all possible mark-word x statement-word pairs.
4. Compute `glove_raw` as the raw cosine similarity between the original words.
5. Use `lemmas_60k_words_m1984.txt` to map each word form to its `lemma`.
   For example:
   - `pistols -> pistol`
   - `guns -> gun`
   - `magazines -> magazine`
6. Compute `glove_root` as the raw cosine similarity between the root/lemma
   forms.
7. If a word or root is not in GloVe, the corresponding score is left blank.

No lexical, character, semantic fallback, or hybrid scoring is used.

`glove_raw` and `glove_root` are raw cosine scores, not 0-1 scaled scores.

## Script

```text
experiments\create_glove_word_root_pair_scores.py
```

## Sample Run

```powershell
.\venv\Scripts\python experiments\create_glove_word_root_pair_scores.py `
  --max-serials 1000 `
  --output experiments\output\sample_glove_word_root_pair_scores_1000.csv
```

## Full Run

```powershell
.\venv\Scripts\python experiments\create_glove_word_root_pair_scores.py `
  --input experiments\output\average_glove_score_per_trademark_nonblank.csv `
  --glove-path data\glove\glove.6B.50d.txt `
  --lemma-path lemmas_60k_words_m1984.txt `
  --output experiments\output\glove_word_root_pair_scores.csv
```

For large runs, process serial ranges and combine chunk files after validation.
Example:

```powershell
.\venv\Scripts\python experiments\create_glove_word_root_pair_scores.py `
  --start-after-serial 78049220 `
  --end-at-serial 86000000 `
  --output experiments\output\glove_word_root_pair_scores_part2a_78049221_86000000.csv
```

## Validation

- Final file: `experiments\output\glove_word_root_pair_scores.csv`
- File size: 21,883,711,580 bytes
- Data rows: 391,397,754
- Header rows: 1
- Total lines including header: 391,397,755

Sample first rows:

```text
60146682,machine,pistols,0.592027,machine,pistol,0.658286
60146682,pistol,pistols,0.791071,pistol,pistol,1.000000
```
