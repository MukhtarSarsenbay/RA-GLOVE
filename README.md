# Beginner Instructions: Reproduce The GloVe Trademark Files

This folder contains the final output files and the Python code used to create
them. The code can be run on Windows or macOS.

You only need basic command-line steps. No advanced programming knowledge is
required.

## 1. Final Files Included

The two final files are already created:

```text
delivery_glove_scores/outputs/average_glove_score_per_trademark_nonblank.csv
delivery_glove_scores/outputs/glove_word_root_pair_scores.csv
```

The second file is also divided into 10 smaller files:

```text
delivery_glove_scores/outputs/glove_word_root_pair_scores_split10/
```

File 1:

```text
average_glove_score_per_trademark_nonblank.csv
```

Columns:

```text
serial_no, mark_id_char, statement_text, glove_average
```

File 2:

```text
glove_word_root_pair_scores.csv
```

Columns:

```text
serial_no, word_mark_id_char, word_statement_text, glove_raw,
root_word_mark, root_word_statement, glove_root
```

Split version of File 2:

```text
glove_word_root_pair_scores_split10/glove_word_root_pair_scores_part01_of_10.csv
...
glove_word_root_pair_scores_split10/glove_word_root_pair_scores_part10_of_10.csv
```

Each split file has the same header as `glove_word_root_pair_scores.csv`.

## 2. Required Input Files To Re-run The Code

To reproduce the output files from scratch, these files must be in the main
project folder:

```text
case_file_word_marks.csv
statement_products.csv
lemmas_60k_words_m1984.txt
data/glove/glove.6B.50d.txt
```

Expected project structure:

```text
RA project/
  case_file_word_marks.csv
  statement_products.csv
  lemmas_60k_words_m1984.txt
  data/
    glove/
      glove.6B.50d.txt
  delivery_glove_scores/
    code/
    outputs/
    README.md
```

## 3. Install Python

You need Python 3 installed.

Recommended version:

```text
Python 3.10 or newer
```

### Windows

1. Download Python from:

```text
https://www.python.org/downloads/
```

2. During installation, check:

```text
Add python.exe to PATH
```

3. Open PowerShell and check Python:

```powershell
python --version
```

If that does not work, try:

```powershell
py --version
```

### macOS

Open Terminal and check Python:

```bash
python3 --version
```

If Python is missing, install it from:

```text
https://www.python.org/downloads/
```

or install with Homebrew:

```bash
brew install python
```

## 4. Windows Instructions

Use these commands in **PowerShell**.

### Step 1: Open Project Folder

```powershell
cd "D:\downloads\RA project"
```

If the project is somewhere else, replace the path with your project path.

### Step 2: Create A Virtual Environment

```powershell
python -m venv venv
```

If `python` does not work, use:

```powershell
py -m venv venv
```

### Step 3: Activate The Virtual Environment

```powershell
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run this once:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

Then activate again:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 4: Upgrade pip

```powershell
python -m pip install --upgrade pip
```

### Step 5: Install Requirements

No additional packages are required. The scripts use only built-in Python
libraries.

So there is no need to run `pip install`.

## 5. macOS Instructions

Use these commands in **Terminal**.

### Step 1: Open Project Folder

Example:

```bash
cd "/Users/yourname/Downloads/RA project"
```

Replace the path with the actual project folder path on your computer.

### Step 2: Create A Virtual Environment

```bash
python3 -m venv venv
```

### Step 3: Activate The Virtual Environment

```bash
source venv/bin/activate
```

### Step 4: Upgrade pip

```bash
python -m pip install --upgrade pip
```

### Step 5: Install Requirements

No additional packages are required. The scripts use only built-in Python
libraries.

So there is no need to run `pip install`.

## 6. Run A Small Test First

Before running the full dataset, run a small test. This makes sure Python,
GloVe, and the input files are working.

### Windows

```powershell
python delivery_glove_scores\code\create_average_glove_score_per_trademark.py `
  --max-serials 1000 `
  --output delivery_glove_scores\outputs\test_average_glove.csv `
  --coverage-output delivery_glove_scores\outputs\test_glove_coverage.csv
```

Then:

```powershell
python delivery_glove_scores\code\create_glove_word_root_pair_scores.py `
  --input delivery_glove_scores\outputs\test_average_glove.csv `
  --max-serials 1000 `
  --output delivery_glove_scores\outputs\test_word_root_pairs.csv
```

### macOS

```bash
python delivery_glove_scores/code/create_average_glove_score_per_trademark.py \
  --max-serials 1000 \
  --output delivery_glove_scores/outputs/test_average_glove.csv \
  --coverage-output delivery_glove_scores/outputs/test_glove_coverage.csv
```

Then:

```bash
python delivery_glove_scores/code/create_glove_word_root_pair_scores.py \
  --input delivery_glove_scores/outputs/test_average_glove.csv \
  --max-serials 1000 \
  --output delivery_glove_scores/outputs/test_word_root_pairs.csv
```

If both commands finish, the setup works.

## 7. Create File 1: Average GloVe Score

This creates average GloVe similarity per trademark.

### Windows

```powershell
python delivery_glove_scores\code\create_average_glove_score_per_trademark.py `
  --marks case_file_word_marks.csv `
  --statements statement_products.csv `
  --glove-path data\glove\glove.6B.50d.txt `
  --output delivery_glove_scores\outputs\average_glove_score_per_trademark.csv `
  --coverage-output delivery_glove_scores\outputs\glove_mark_vocab_coverage.csv
```

Then remove rows with blank `glove_average`:

```powershell
python delivery_glove_scores\code\filter_nonblank_average_glove.py `
  --input delivery_glove_scores\outputs\average_glove_score_per_trademark.csv `
  --output delivery_glove_scores\outputs\average_glove_score_per_trademark_nonblank.csv
```

### macOS

```bash
python delivery_glove_scores/code/create_average_glove_score_per_trademark.py \
  --marks case_file_word_marks.csv \
  --statements statement_products.csv \
  --glove-path data/glove/glove.6B.50d.txt \
  --output delivery_glove_scores/outputs/average_glove_score_per_trademark.csv \
  --coverage-output delivery_glove_scores/outputs/glove_mark_vocab_coverage.csv
```

Then remove rows with blank `glove_average`:

```bash
python delivery_glove_scores/code/filter_nonblank_average_glove.py \
  --input delivery_glove_scores/outputs/average_glove_score_per_trademark.csv \
  --output delivery_glove_scores/outputs/average_glove_score_per_trademark_nonblank.csv
```

Final first file:

```text
delivery_glove_scores/outputs/average_glove_score_per_trademark_nonblank.csv
```

## 8. Create File 2: Word-Word And Root-Root Pair Scores

This creates the large pair-level file.

### Windows

```powershell
python delivery_glove_scores\code\create_glove_word_root_pair_scores.py `
  --input delivery_glove_scores\outputs\average_glove_score_per_trademark_nonblank.csv `
  --glove-path data\glove\glove.6B.50d.txt `
  --lemma-path lemmas_60k_words_m1984.txt `
  --output delivery_glove_scores\outputs\glove_word_root_pair_scores.csv
```

### macOS

```bash
python delivery_glove_scores/code/create_glove_word_root_pair_scores.py \
  --input delivery_glove_scores/outputs/average_glove_score_per_trademark_nonblank.csv \
  --glove-path data/glove/glove.6B.50d.txt \
  --lemma-path lemmas_60k_words_m1984.txt \
  --output delivery_glove_scores/outputs/glove_word_root_pair_scores.csv
```

Final second file:

```text
delivery_glove_scores/outputs/glove_word_root_pair_scores.csv
```

If the full file is too large to share as one file, use the 10 split files:

```text
delivery_glove_scores/outputs/glove_word_root_pair_scores_split10/
```

## 9. What The Code Does

For file 1:

1. Splits `mark_id_char` and `statement_text` into words.
2. Keeps serial numbers where at least one mark word exists in GloVe.
3. Creates all mark-word x statement-word pairs.
4. Keeps only pairs where both words exist in GloVe.
5. Computes cosine similarity for every valid pair.
6. Converts cosine to a 0-1 scale:

```text
(cosine + 1) / 2
```

7. Averages all valid pair scores into `glove_average`.

For file 2:

1. Uses the nonblank average file as input.
2. Creates every mark-word x statement-word pair.
3. Computes `glove_raw` as raw cosine similarity between original words.
4. Uses `lemmas_60k_words_m1984.txt` to map word forms to roots/lemmas.
5. Computes `glove_root` as raw cosine similarity between root words.

No lexical, character, hybrid, or fallback score is used. These final files are
GloVe-only.

## 10. How To Interpret The Scores

There are two different score types.

### File 1: `glove_average`

File:

```text
average_glove_score_per_trademark_nonblank.csv
```

Score column:

```text
glove_average
```

This is a 0-1 scaled score.

For every `serial_no`, the code:

1. Creates all valid mark-word x statement-word pairs.
2. Computes raw GloVe cosine similarity for each pair.
3. Converts each cosine score to a 0-1 scale:

```text
scaled_score = (raw_cosine + 1) / 2
```

4. Averages all valid scaled pair scores:

```text
glove_average = mean(scaled_score)
```

Interpretation:

```text
closer to 1 = higher average semantic similarity
closer to 0 = lower average semantic similarity
blank = no valid GloVe word pair was available
```

Blank scores were removed from the final nonblank file.

### File 2: `glove_raw` and `glove_root`

File:

```text
glove_word_root_pair_scores.csv
```

Score columns:

```text
glove_raw
glove_root
```

These are raw cosine similarity scores, not 0-1 scaled scores.

Raw cosine can be:

```text
positive
zero
negative
```

Interpretation:

```text
closer to 1 = more semantically similar
around 0 = weak/no semantic relation
negative = dissimilar or opposite direction in vector space
blank = one or both words were not found in GloVe
```

Example:

```text
machine, pistols, 0.592027, machine, pistol, 0.658286
```

Meaning:

```text
glove_raw compares original words: machine vs pistols
glove_root compares root words: machine vs pistol
```

This difference is intentional:

```text
File 1 = average 0-1 scaled score per trademark
File 2 = raw pair-level cosine scores for original words and roots
```

Again, no lexical, character, hybrid, or fallback score is used.

## 11. Validation From Existing Run

File 1:

- Source word-mark rows: 11,231,474
- Eligible rows with at least one mark word in GloVe: 7,430,131
- Rows with nonblank `glove_average`: 7,126,424
- Duplicates: 0

File 2:

- Data rows: 391,397,754
- Header rows: 1
- Total lines including header: 391,397,755
- File size: 21,883,711,580 bytes

Split File 2:

- Number of split files: 10
- Part 01-04: 39,139,776 data rows each
- Part 05-10: 39,139,775 data rows each
- Combined data rows: 391,397,754
- Each split file includes the header row

## 12. Important Note About File Size

The second file is very large, about 21.88 GB. It may take a long time to
generate.

If the full run is too slow, run it by serial-number chunks.

### Windows chunk example

```powershell
python delivery_glove_scores\code\create_glove_word_root_pair_scores.py `
  --start-after-serial 78049220 `
  --end-at-serial 86000000 `
  --output delivery_glove_scores\outputs\glove_word_root_pair_scores_part2a.csv
```

### macOS chunk example

```bash
python delivery_glove_scores/code/create_glove_word_root_pair_scores.py \
  --start-after-serial 78049220 \
  --end-at-serial 86000000 \
  --output delivery_glove_scores/outputs/glove_word_root_pair_scores_part2a.csv
```

After running chunks, combine them into one CSV and keep only one header row.

## 13. Split The Pair-Level File Into 10 Files

This has already been done in the delivered folder. To reproduce the split,
run the following command.

### Windows

```powershell
python delivery_glove_scores\code\split_csv_evenly.py `
  --input delivery_glove_scores\outputs\glove_word_root_pair_scores.csv `
  --output-dir delivery_glove_scores\outputs\glove_word_root_pair_scores_split10 `
  --parts 10 `
  --rows 391397754 `
  --prefix glove_word_root_pair_scores
```

### macOS

```bash
python delivery_glove_scores/code/split_csv_evenly.py \
  --input delivery_glove_scores/outputs/glove_word_root_pair_scores.csv \
  --output-dir delivery_glove_scores/outputs/glove_word_root_pair_scores_split10 \
  --parts 10 \
  --rows 391397754 \
  --prefix glove_word_root_pair_scores
```
