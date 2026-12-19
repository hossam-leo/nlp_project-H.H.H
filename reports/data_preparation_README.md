# Arabic Short Story Generation: Data Preparation & Text Preprocessing

> Detailed report for the data-preparation phase. The project overview is in the [main README](../README.md). Paths below are relative to the project root.

**Project 5, Person 1 deliverable:** a clean, deduplicated, reproducible Arabic story dataset for training and validating a story-generation model.

- **Source:** [`AtheerSky/ArabicSci_Story`](https://huggingface.co/datasets/AtheerSky/ArabicSci_Story) on Hugging Face
- **Pipeline:** [`notebooks/Data_Preprocessing.ipynb`](../notebooks/Data_Preprocessing.ipynb), plus the identical importable module `src/data_preprocessing.py`. It downloads the data and reproduces every output below.

All numbers in this README come from an actual execution of the notebook. Two full runs produced byte-identical CSV files (same SHA-256 hashes).

---

## 1. Deliverables

| File | Rows | Description |
|---|---|---|
| `notebooks/Data_Preprocessing.ipynb` | – | The complete pipeline, with English explanations. Runs in Google Colab or locally |
| `data/processed/Cleaned_Arabic_Stories.csv` | 2,500 | The final cleaned sample (train + validation) |
| `data/processed/train.csv` | 2,250 | Training split (90%) |
| `data/processed/validation.csv` | 250 | Validation split (10%) |
| `eda_plots/` | 9 PNGs | EDA charts (see Section 6) |
| `reports/` | 6 CSVs | Cleaning-rule counts, before/after counts, length statistics, top words, QA checks, pipeline summary |
| `requirements.txt` | – | Packages for running the notebook locally |

### Columns (all three CSVs)
| Column | Meaning |
|---|---|
| `story_id` | Row index in the original Hugging Face `train` split (traceability) |
| `original_text` | The story exactly as downloaded, **never modified** |
| `cleaned_text` | The story after cleaning; **use this column for training** |
| `original_word_count`, `cleaned_word_count` | Whitespace-separated word counts |
| `original_char_count`, `cleaned_char_count` | Character counts (including spaces) |

The files are encoded as **UTF-8 with BOM (`utf-8-sig`)**, so Arabic displays correctly in Excel. To load them:

```python
import pandas as pd
train = pd.read_csv("data/processed/train.csv", encoding="utf-8-sig")

# or with Hugging Face
from datasets import load_dataset
ds = load_dataset("csv", data_files={"train": "data/processed/train.csv", "validation": "data/processed/validation.csv"})
```

---

## 2. How to run

**Google Colab:** upload `notebooks/Data_Preprocessing.ipynb`, then choose *Runtime → Run all*. The first cell installs whatever is missing (`datasets`, `arabic-reshaper`, `python-bidi`). Outputs are written to `/content/`. The optional last cell zips and downloads them.

**Locally:**
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/Data_Preprocessing.ipynb
# or, without Jupyter:
python -m src.data_preprocessing
```
A full run takes about 1–2 minutes, most of it the dataset download. No Hugging Face token is needed.

---

## 3. Dataset inspection (Phase 1)

| Property | Value |
|---|---|
| Configurations / splits | `default` / `train` only (no validation split, so we create one) |
| Records | 30,000 |
| Columns | 1 (`text`, string) |
| Null or empty records | 0 |
| Exact duplicates | 0 (also 0 after whitespace normalization) |
| Words per story | min 30, median 86, mean 84.3, max 111 |
| Characters per story | min 240, median 485, mean 471.0, max 588 |

**Content:** each record is a short children's story, often ending with «النهاية», followed by a **science-fact section** (for example, a character explains a fact about light or animals). The science-fact sections define this dataset and are **fully preserved**.

**Text quality:** the source is already clean. It has no URLs, HTML, emoji, newlines or invisible characters. 94% of stories contain diacritics, mostly tanween. The issues we found were spacing around punctuation, 110 tatweel characters, and a handful of translation artifacts.

---

## 4. Methodology

### Order of operations
1. **Validity filtering before anything else:** drop null or empty records and exact duplicates.
2. **Clean every valid story:** `cleaned_text` is created, and `original_text` is kept untouched.
3. **Post-cleaning check:** drop stories that became empty, and drop duplicates found with a **normalized comparison key** (no diacritics or tatweel; alef forms, ى/ي and ة/ه unified; punctuation removed). The key is used only for comparison and is not saved.
4. **Sample exactly 2,500 stories** with `random_state=42`.
5. **Split 90/10** with `random_state=42`. Because the sample is unique by normalized key, no story or near-copy can appear in both splits.

### Cleaning rules (applied in this order)
"Stories changed" is counted over all 30,000 valid stories.

| # | Rule | Stories changed | Justification |
|---|---|---:|---|
| R01 | Unicode NFC normalization | 51 | Puts stacked diacritics in canonical order (e.g. shadda + fatha). No character added or removed (verified) |
| R02 | Remove invisible / control characters | 0 | Safety net |
| R03 | Remove URLs | 0 | Safety net |
| R04 | Remove HTML tags | 0 | Safety net |
| R05 | Remove tatweel (ـ) and rejoin the detached prefix: «لـ تيمي» → «لتيمي» | 104 | Requested. Every tatweel in the data is a detached one-letter prefix before a name, so removing the character alone would leave a stray «ل» |
| R06 | Remove stray asterisks `*` | 1 | Formatting leftovers |
| R07 | Remove bracketed picture/page references | 1 | «[الصورة في الصفحة ٢٦]» ("picture on page 26") is a picture-book caption, not story text |
| R08 | Other `[...]` → `(...)` | 1 | Keeps the stage direction «يعزف بوقًا»; parentheses are the Arabic convention |
| R09 | Remove a lone lowercase Latin letter between Arabic words | 1 | Leftover English article («وكشفت a نجمة»). Uppercase letters such as «حرف X» are meaningful and kept |
| R10 | Latin comma `,` → Arabic comma `،` (not between digits) | 7 | Consistent Arabic punctuation; `1,000` stays as is |
| R11 | Remove spaces before punctuation | 2,185 | «واو ، هذا» → «واو، هذا» |
| R12 | Add a space after punctuation glued to the next word | 1,264 | «جداً!أكلت» → «جداً! أكلت» |
| R13 | Spacing at quote boundaries (balanced-quote stories only) | 341 | `"…!"ابتسمت` → `"…!" ابتسمت`; `قال:"` → `قال: "` |
| R14 | Remove characters outside the allowed set | 0 | Safety net. Allows the **whole Arabic Unicode block**, so «پ» in the name «فلوپي» is kept |
| R15 | Normalize whitespace | 1 | Cleans up double spaces left by removals |

In total, **3,667 of 30,000 stories (12.2%)** were changed by at least one rule. In the final 2,500-story sample, 332 stories differ from their original.

### What was deliberately NOT done
- **No stemming, lemmatization or stopword removal.** The target is text generation, so the model must see natural, complete Arabic.
- **No letter normalization** (أ/إ/آ→ا, ى→ي, ة→ه) in `cleaned_text`. It would teach the model misspellings. It is used only inside the deduplication key.
- **Diacritics are kept:** 141,067 before and 141,067 after.
- **Quotation marks are never added, removed or moved:** 32,717 before and 32,717 after. 607 source stories have an unbalanced number of double quotes. They are left as they are, because the position of the missing quote cannot be known; R13 only adjusts spacing, and only in balanced stories.
- **Digits, «النهاية» markers (4,833 → 4,833) and science-fact sections are kept.**
- **No length filter.** All stories are already between 30 and 111 words.

### Preservation checks (story by story, all 30,000 stories pass)
For every story, `original_text` and `cleaned_text` have the same double-quote count, the same digits in the same order, the same diacritic count, the same «النهاية» count, and the same Arabic-script letters. The only exception is the single documented R07 caption removal (−14 letters, −2 digits). These checks caught two bugs during development, both fixed before the final run:
- the letter range U+0621–U+064A contains tatweel (U+0640)
- an early allow-list deleted the Persian letter «پ»

---

## 5. Final row counts

| Stage | Rows |
|---|---:|
| Raw dataset (Hugging Face `train` split) | 30,000 |
| After removing empty records and exact duplicates (before cleaning) | 30,000 |
| After cleaning (non-empty, unique by normalized key) | 30,000 |
| After sampling (`random_state=42`) | 2,500 |
| Train split | 2,250 (90%) |
| Validation split | 250 (10%) |

The source had no empty records, exact duplicates or normalized-key duplicates, so no row was removed before sampling. The checks still run, and they are reported so the result can be verified.

### Length statistics of the final sample (cleaned text)
| | Words | Characters |
|---|---:|---:|
| Mean ± std | 83.9 ± 11.1 | 469.2 ± 60.6 |
| Min / median / max | 47 / 86 / 106 | 263 / 482 / 574 |
| 5th / 95th percentile | 63 / 98 | 349 / 542 |
| Train mean / median words | 83.9 / 86 | |
| Validation mean / median words | 83.7 / 85 | |

The sample's statistics match the full 30,000-story pool, and train and validation have the same length distribution.

---

## 6. EDA plots (`eda_plots/`)

| File | Shows |
|---|---|
| `01_word_count_distribution.png` | Words per story (sample, cleaned) |
| `02_char_count_distribution.png` | Characters per story (sample, cleaned) |
| `03_top_words_all.png` | Top 20 words, function words included |
| `04_top_content_words.png` | Top 20 content words. The most frequent are «مرة، يوم، ذات، الأيام» (from the formulaic openings «ذات مرة / في يوم من الأيام»), then «الماء، الأرض، الشمس» (from the science facts) |
| `05_length_statistics.png` | Box plots with min, quartiles and max for words and characters |
| `06_cleaning_rule_impact.png` | Stories changed by each rule |
| `07_before_after_counts.png` | Artifacts removed (before vs after) and a table of preserved content |
| `08_before_after_lengths.png` | Length distribution before vs after, and per-story change (2,174 of 2,500 stories unchanged in length) |
| `09_train_vs_validation_lengths.png` | Word-count distribution, train vs validation |

For counting only, word frequencies strip diacritics and punctuation from tokens. Arabic chart labels are shaped with `arabic-reshaper` and `python-bidi`.

---

## 7. Quality assurance

The notebook reloads every CSV from disk and runs **30 checks; all pass** (`reports/qa_checks.csv`):
- Each file loads with the expected 7 columns and has no missing values, no empty `cleaned_text`, no tatweel in `cleaned_text`, and no duplicates (exact or normalized key).
- The full dataset has exactly 2,500 rows, the splits have exactly 2,250 and 250, and train + validation covers exactly the full set of `story_id`s.
- No `story_id`, identical `cleaned_text` or normalized-key duplicate appears in both splits.
- `original_text` matches the source dataset exactly, and all 9 plots exist.

A separate script outside the notebook confirmed the following:
- All three CSVs start with a UTF-8 BOM.
- No story overlaps between splits, even with a looser letters-only key.
- Every `original_text` matches a fresh download from Hugging Face.
- The word counts are correct.
- `datasets.load_dataset("csv", ...)` reads the splits as 2,250 / 250.

---

## 8. Notes for the modeling team
- Train on **`cleaned_text`**. Stories are about 47–106 words (≈ 260–575 characters), so a maximum length of about **256 subword tokens** should cover nearly all of them. Confirm this with your tokenizer.
- Every story has the structure *story → (often «النهاية») → science fact*. Generated stories will likely learn this structure, which is intended for this dataset.
- To change the sample size, split ratio or seed, edit `SAMPLE_SIZE`, `VALIDATION_FRACTION` or `SEED` in the configuration cell, then rerun.
