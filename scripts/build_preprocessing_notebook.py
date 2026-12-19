"""Builds notebooks/Data_Preprocessing.ipynb from the cell list below.

Usage:  python scripts/build_preprocessing_notebook.py notebooks/Data_Preprocessing.ipynb
"""
import sys
import nbformat as nbf

cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip("\n")))

# ---------------------------------------------------------------- Title
md(r'''
# Arabic Short Story Generation: Data Preparation & Text Preprocessing

**Project 5, Person 1 (Data Preparation & Text Preprocessing)**

> The same cleaning rules are available as an importable module in `src/data_preprocessing.py` (used by training, the app and the tests).

This notebook turns the Hugging Face dataset [`AtheerSky/ArabicSci_Story`](https://huggingface.co/datasets/AtheerSky/ArabicSci_Story) into clean, deduplicated training and validation files for an Arabic story-generation model.

It is self-contained: it downloads the dataset, then runs every step and saves every output. It works in **Google Colab** (*Runtime → Run all*) and in a local Jupyter environment.

| Phase | What happens |
|---|---|
| 0. Setup | Install missing packages, import libraries, set the random seed and paths |
| 1. Data inspection | Look at the real schema, splits, missing values, duplicates, lengths and sample stories |
| 2. Validity filtering | Remove empty records and exact duplicates *before* anything else |
| 3. Arabic preprocessing | Build `cleaned_text` with documented, conservative rules; `original_text` is never changed |
| 4. Post-cleaning deduplication and sampling | Deduplicate again with a normalized key, then draw a reproducible sample of 2,500 stories |
| 5. EDA | Length distributions, frequent words, length statistics, before-vs-after comparison |
| 6. Splitting and saving | 90% train / 10% validation (`random_state=42`), no story in both splits |
| 7. Quality assurance | Reload every CSV and check counts, missing values, duplicates and overlap; final summary table |

**Outputs** (paths relative to the project root; in Colab, relative to `/content`):
`data/processed/Cleaned_Arabic_Stories.csv`, `data/processed/train.csv`, `data/processed/validation.csv`, `eda_plots/*.png`, `reports/*.csv`.
''')

# ---------------------------------------------------------------- Setup
md(r'''
## 0. Setup

### 0.1 Install missing packages
Colab already has `pandas`, `numpy`, `matplotlib` and `seaborn`. This cell installs only what is missing:
- `datasets` downloads the data from Hugging Face.
- `arabic-reshaper` and `python-bidi` make Arabic words display correctly (connected letters, right-to-left) in Matplotlib charts.
''')
code(r'''
import importlib.util, subprocess, sys

REQUIRED = {  # import name -> pip package name
    "datasets": "datasets",
    "pandas": "pandas",
    "numpy": "numpy",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "arabic_reshaper": "arabic-reshaper",
    "bidi": "python-bidi",
}
missing = [pkg for mod, pkg in REQUIRED.items() if importlib.util.find_spec(mod) is None]
if missing:
    print("Installing:", missing)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
else:
    print("All required packages are already installed.")
''')

md(r'''
### 0.2 Imports and configuration
All settings that affect the result are defined **once** here. Running the notebook again with the same settings gives exactly the same files.
''')
code(r'''
import re
import json
import random
import unicodedata
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import datasets
from datasets import load_dataset, get_dataset_config_names
import arabic_reshaper
from bidi.algorithm import get_display

warnings.filterwarnings("ignore", category=UserWarning)

# ---- Reproducibility -------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# ---- Pipeline settings -----------------------------------------------------
DATASET_NAME = "AtheerSky/ArabicSci_Story"
TEXT_COLUMN = "text"          # confirmed in Phase 1 (the dataset has a single text column)
SAMPLE_SIZE = 2_500           # exact number of stories to keep
VALIDATION_FRACTION = 0.10    # 90% train / 10% validation
CSV_ENCODING = "utf-8-sig"    # UTF-8 with BOM, so Excel shows Arabic correctly

# ---- Output paths ------------------------------------------------------------
# Inside the project the notebook lives in notebooks/, so outputs go to the project root.
# In Colab (no project folder) everything is written under /content.
PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
DATA_DIR = PROJECT_ROOT / "data" / "processed"
PLOT_DIR = PROJECT_ROOT / "eda_plots"
REPORT_DIR = PROJECT_ROOT / "reports"
for d in (DATA_DIR, PLOT_DIR, REPORT_DIR):
    d.mkdir(parents=True, exist_ok=True)
print("Project root:", PROJECT_ROOT.resolve())

pd.set_option("display.max_colwidth", 120)
pd.set_option("display.width", 160)

print("Python   :", sys.version.split()[0])
print("datasets :", datasets.__version__)
print("pandas   :", pd.__version__)
print("numpy    :", np.__version__)
print("matplotlib:", matplotlib.__version__, "| seaborn:", sns.__version__)
''')

md(r'''
### 0.3 Plot style and an Arabic text helper
Matplotlib does not join Arabic letters or lay them out right to left by itself. The helper `ar()` reshapes the letters (`arabic_reshaper`) and reorders them for display (`python-bidi`). It is used **only for chart labels**; it never touches the data.
''')
code(r'''
# Colors: one blue for single-series charts, blue vs orange for before/after
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    "figure.facecolor": "white", "axes.facecolor": "white",
    "font.family": "DejaVu Sans",          # ships with Matplotlib and contains Arabic glyphs
    "axes.edgecolor": INK_2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlelocation": "left",
})

def ar(text: str) -> str:
    """Prepare an Arabic string for display in a Matplotlib chart."""
    return get_display(arabic_reshaper.reshape(text))

def save_fig(fig, name: str):
    path = PLOT_DIR / name
    fig.savefig(path)
    print("Saved:", path)
''')

# ---------------------------------------------------------------- Phase 1
md(r'''
## 1. Data inspection

We do **not** assume the schema. We ask Hugging Face which configurations and splits exist, then look at the actual columns.
''')
code(r'''
print("Configurations:", get_dataset_config_names(DATASET_NAME))
raw = load_dataset(DATASET_NAME)
print(raw)
for split_name, split in raw.items():
    print(f"\nSplit '{split_name}': {split.num_rows:,} rows | features: {split.features}")
''')

md(r'''
**Finding:** the dataset has one configuration (`default`) and one split (`train`) with **one column, `text`**. There is no validation split, so we will create one in Phase 6.

Next we convert the data to a pandas DataFrame. We keep the original row position as `story_id`, so every story can be traced back to the source dataset.
''')
code(r'''
split_name = list(raw.keys())[0]
assert TEXT_COLUMN in raw[split_name].column_names, f"Column '{TEXT_COLUMN}' not found!"

df_raw = raw[split_name].to_pandas()
df_raw.insert(0, "story_id", np.arange(len(df_raw)))
df_raw = df_raw.rename(columns={TEXT_COLUMN: "original_text"})

print("Shape:", df_raw.shape)
print("Columns:", list(df_raw.columns))
print("dtypes:\n", df_raw.dtypes)
df_raw.head()
''')

md(r'''
### 1.1 Missing values and duplicates
''')
code(r'''
text = df_raw["original_text"]
n_null = int(text.isna().sum())
n_blank = int((text.fillna("").str.strip() == "").sum())
n_exact_dup = int(text.duplicated().sum())
n_ws_dup = int(text.fillna("").str.split().str.join(" ").duplicated().sum())

pd.DataFrame({
    "check": ["Total records", "Null values", "Empty / whitespace-only",
              "Exact duplicates", "Duplicates after collapsing whitespace"],
    "count": [len(df_raw), n_null, n_blank, n_exact_dup, n_ws_dup],
})
''')

md(r'''
### 1.2 Length analysis (raw text)
A *word* here is a run of characters between spaces. The *character count* includes spaces and punctuation.
''')
code(r'''
def word_count(s: pd.Series) -> pd.Series:
    return s.fillna("").str.split().str.len()

def char_count(s: pd.Series) -> pd.Series:
    return s.fillna("").str.len()

raw_words, raw_chars = word_count(text), char_count(text)
percentiles = [.01, .05, .25, .5, .75, .95, .99]
raw_length_stats = pd.DataFrame({
    "words": raw_words.describe(percentiles=percentiles),
    "characters": raw_chars.describe(percentiles=percentiles),
}).round(1)
display(raw_length_stats)
print("Stories with fewer than 50 words:", int((raw_words < 50).sum()))
''')

md(r'''
### 1.3 Sample stories
Each record is a short children's story followed by a **science-fact ending** (for example, a character explains why the sky is blue). That ending is what makes this the *Sci* Story dataset, so we **keep it**.
''')
code(r'''
for i in [0, len(df_raw) // 2, len(df_raw) - 1]:
    print(f"--- story_id {i} ({raw_words[i]} words) ---")
    print(df_raw.loc[i, "original_text"], "\n")
''')

md(r'''
### 1.4 Character inventory: what needs cleaning?
We count every character that is **not** Arabic script and not a space, and search for common web or translation artifacts. This tells us which cleaning rules are actually needed, so we do not clean blindly.
''')
code(r'''
char_counter = Counter()
for s in text:
    char_counter.update(s)

def is_arabic_char(ch):
    return ("\u0600" <= ch <= "\u06FF" or "\u0750" <= ch <= "\u077F"
            or "\uFB50" <= ch <= "\uFDFF" or "\uFE70" <= ch <= "\uFEFF")

non_arabic = pd.DataFrame(
    [(ch, f"U+{ord(ch):04X}", n) for ch, n in char_counter.most_common()
     if not is_arabic_char(ch) and not ch.isspace()],
    columns=["character", "codepoint", "occurrences"])
print("Non-Arabic, non-space characters:")
display(non_arabic)

ARTIFACT_PATTERNS = {
    "URL": r"https?://|www\.",
    "HTML tag": r"<[^>]+>",
    "Latin word (2+ letters)": r"[A-Za-z]{2,}",
    "Single Latin letter": r"(?<![A-Za-z])[A-Za-z](?![A-Za-z])",
    "Emoji": r"[\U0001F300-\U0001FAFF\u2600-\u27BF]",
    "Zero-width / bidi control": r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]",
    "Newline": r"\n",
    "Tatweel (ـ)": "\u0640",
    "Asterisk (*)": r"\*",
    "Square brackets": r"[\[\]]",
    "Latin comma (,)": ",",
    "Space before punctuation": r"\s[،.!؟?؛:]",
    "Punctuation glued to next word": r"[،.!؟?؛:][\u0621-\u064A]",
    "Diacritics (tashkeel)": r"[\u064B-\u0652]",
    "Digits": r"[0-9\u0660-\u0669]",
    "Unbalanced double quotes": None,
}
rows = []
for name, pat in ARTIFACT_PATTERNS.items():
    if pat is None:
        n = int((text.str.count('"') % 2 == 1).sum())
    else:
        n = int(text.str.contains(pat, regex=True).sum())
    rows.append((name, n))
pd.DataFrame(rows, columns=["pattern", "stories containing it"])
''')

md(r'''
**What the inspection shows**
- The text is already fairly clean: there are no URLs, HTML, emoji, invisible characters or newlines.
- **Diacritics** appear in about 94% of stories, mostly tanween (جداً، شيئاً). We **keep** them: a generation model should learn correct written Arabic.
- **Tatweel** (ـ) appears only as a detached prefix before names, as in «لـ تيمي». We remove it from `cleaned_text` and rejoin the prefix to its word («لتيمي»). Removing the character alone would leave a stray letter («ل تيمي»).
- A few **translation artifacts** need fixing: a stray `*`, `[...]` stage directions, one lone Latin `a` (a leftover English article), and the Latin comma `,` used instead of the Arabic comma `،`.
- **Spacing** is inconsistent around punctuation.
- **Digits** are meaningful (عمره 3 سنوات) and are kept. The uppercase `X` is meaningful too («حرف X»).
- Some stories have **unbalanced double quotes**. We do **not** add or remove any quotation mark, because we cannot know where the missing one belongs.
''')

# ---------------------------------------------------------------- Phase 2
md(r'''
## 2. Validity filtering: remove empty records and exact duplicates

This happens **before** cleaning and sampling, so that every later step works only on valid, unique stories.
''')
code(r'''
count_log = []   # (stage, rows) for the final summary table
count_log.append(("Raw dataset (Hugging Face 'train' split)", len(df_raw)))

df_valid = df_raw[df_raw["original_text"].notna()]
df_valid = df_valid[df_valid["original_text"].str.strip() != ""]
removed_empty = len(df_raw) - len(df_valid)

before = len(df_valid)
df_valid = df_valid.drop_duplicates(subset="original_text", keep="first").reset_index(drop=True)
removed_dup = before - len(df_valid)

count_log.append(("After removing empty records and exact duplicates (before cleaning)", len(df_valid)))
print(f"Removed empty records  : {removed_empty}")
print(f"Removed exact duplicates: {removed_dup}")
print(f"Valid unique stories   : {len(df_valid):,}")
''')

# ---------------------------------------------------------------- Phase 3
md(r'''
## 3. Arabic text preprocessing

### Principles
1. **`original_text` is never modified.** All changes go into a new `cleaned_text` column.
2. **Conservative cleaning.** Each rule targets a problem we actually found in Phase 1, or is a cheap safety net for common web artifacts.
3. **No stemming, lemmatization, stopword removal or letter normalization** (أ/إ/آ→ا, ى→ي, ة→ه). These help classification, but for *generation* they would teach the model misspelled Arabic.
4. **Diacritics, digits, story endings («النهاية») and science-fact sections are kept.**
5. **Quotation marks are never added, removed or moved.** We only adjust *spacing* next to a quote, and only when the story's quotes are balanced, so we know for certain which quotes open and which close.

### The rules, applied in this order
| # | Rule | Why |
|---|---|---|
| R01 | Unicode NFC normalization | Puts stacked diacritics in one canonical order (e.g. shadda before fatha), so identical words have identical bytes. No character is added or removed |
| R02 | Remove invisible / control characters (zero-width, bidi marks, BOM) | Invisible noise that splits tokens |
| R03 | Remove URLs | Web artifact (safety net) |
| R04 | Remove HTML tags | Web artifact (safety net) |
| R05 | Remove tatweel (ـ), rejoining detached prefixes «لـ تيمي» → «لتيمي» (and «لـ ال…» → «لل…») | Decorative character; requested to be removed from `cleaned_text` only |
| R06 | Remove stray asterisks `*` | Formatting leftovers with no meaning in the story |
| R07 | Remove bracketed picture/page references such as «[الصورة في الصفحة ٢٦]» | Leftover picture-book caption ("picture on page 26"), not part of the story |
| R08 | Other square brackets `[...]` → parentheses `(...)` | Keeps the words (e.g. the stage direction «يعزف بوقًا»); parentheses are the usual Arabic convention |
| R09 | Remove a lone lowercase Latin letter between Arabic words | Leftover English article from translation (e.g. «وكشفت a نجمة»); uppercase letters such as «حرف X» are kept |
| R10 | Latin comma `,` → Arabic comma `،` (not between digits) | Consistent Arabic punctuation |
| R11 | Remove spaces *before* punctuation `، . ! ؟ ? ؛ :` | Arabic typography: no space before punctuation |
| R12 | Add a space *after* punctuation glued to the next Arabic word | «ممتعًا!ابتسمت» → «ممتعًا! ابتسمت» |
| R13 | Spacing at quote boundaries (balanced-quote stories only): space after a closing quote glued to a word, and after a colon glued to an opening quote | `"…!"ابتسمت` → `"…!" ابتسمت`; `قال:"` → `قال: "` |
| R14 | Remove characters outside an allowed set (the **whole** Arabic Unicode block, so letters like «پ» in the name «فلوپي» are kept; digits; Latin letters; standard punctuation) | Safety net for any unexpected symbol |
| R15 | Collapse repeated whitespace and trim | Some removals above leave double spaces |
''')
code(r'''
# ---------------------------------------------------------------- regexes
# Arabic-script letters. NOTE: tatweel (U+0640) lies inside U+0621-U+064A but is NOT a letter, so it is excluded.
# U+0671-U+06D3 adds extended letters used in borrowed names, e.g. «پ» in «فلوپي».
AR_LETTER = r"\u0621-\u063A\u0641-\u064A\u0671-\u06D3"
DIACRITICS_RE = re.compile(r"[\u064B-\u0652\u0670]")   # tanween, harakat, shadda, sukun, superscript alef
TATWEEL = "\u0640"

INVISIBLE_RE = re.compile(r"[\u061c\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff\u00ad]|[\x00-\x08\x0b-\x1f\x7f]")
URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
HTML_RE = re.compile(r"<[^>]+>")
PAGE_REF_RE = re.compile(r"\[[^\]]*(?:الصورة|صورة|الصفحة|صفحة)[^\]]*\]")
# prefix letter + tatweel + optional space(s), e.g. "لـ تيمي" / "بـ \"قفز"
PREFIX_AL_RE = re.compile(r"(?<!\S)ل" + TATWEEL + r"+\s*ال")              # "لـ الولد" -> "للولد"
PREFIX_TATWEEL_RE = re.compile(r"(?<!\S)([بلكفو])" + TATWEEL + r"+\s*")   # "لـ تيمي"  -> "لتيمي"
LONE_LATIN_RE = re.compile(r"(?<=[" + AR_LETTER + r"\u064B-\u0652])\s+[a-z](?=\s+[" + AR_LETTER + r"])")
LATIN_COMMA_RE = re.compile(r"(?<![0-9]),|,(?![0-9])")
SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([،.!؟?؛:])")
GLUED_PUNCT_RE = re.compile(r"([،.!؟?؛:])(?=[" + AR_LETTER + r"])")
ALLOWED_RE = re.compile(
    r"[^\u0600-\u06FF\u0750-\u077F"   # the whole Arabic block + Arabic Supplement (letters, diacritics, digits, ، ؛ ؟)
    r"0-9A-Za-z"                       # Western digits and Latin letters
    r"\s.,،؛;:!؟?\"'«»()\-–—…/%]"                       # punctuation we keep
)
MULTISPACE_RE = re.compile(r"\s+")


def fix_quote_spacing(s: str) -> str:
    """R13: fix spacing next to double quotes WITHOUT adding/removing any quote.

    Only applied when the story has an even number of quotes, so the 1st, 3rd, ...
    quote is certainly an opening quote and the 2nd, 4th, ... a closing one.
    """
    if '"' not in s or s.count('"') % 2 == 1:
        return s
    out, n_quotes = [], 0
    for i, ch in enumerate(s):
        if ch == '"':
            n_quotes += 1
            opening = n_quotes % 2 == 1
            if opening and out and out[-1] == ":":          # قال:"مرحبا"  -> قال: "مرحبا"
                out.append(" ")
            out.append(ch)
            nxt = s[i + 1] if i + 1 < len(s) else ""
            if not opening and re.match(r"[" + AR_LETTER + r"0-9]", nxt):  # "...!"ابتسمت -> "...!" ابتسمت
                out.append(" ")
        else:
            out.append(ch)
    return "".join(out)


def remove_tatweel(s: str) -> str:
    """R05: drop tatweel; a detached one-letter prefix is joined to the next word."""
    s = PREFIX_AL_RE.sub("لل", s)
    s = PREFIX_TATWEEL_RE.sub(r"\1", s)
    return s.replace(TATWEEL, "")


CLEANING_RULES = [
    ("R01", "Unicode NFC normalization",               lambda s: unicodedata.normalize("NFC", s)),
    ("R02", "Remove invisible / control characters",   lambda s: INVISIBLE_RE.sub("", s)),
    ("R03", "Remove URLs",                             lambda s: URL_RE.sub(" ", s)),
    ("R04", "Remove HTML tags",                        lambda s: HTML_RE.sub(" ", s)),
    ("R05", "Remove tatweel (rejoin detached prefix)", remove_tatweel),
    ("R06", "Remove stray asterisks",                  lambda s: s.replace("*", " ")),
    ("R07", "Remove bracketed picture/page references", lambda s: PAGE_REF_RE.sub(" ", s)),
    ("R08", "Other square brackets -> parentheses",    lambda s: s.replace("[", "(").replace("]", ")")),
    ("R09", "Remove lone Latin letter (translation leftover)", lambda s: LONE_LATIN_RE.sub("", s)),
    ("R10", "Latin comma -> Arabic comma",             lambda s: LATIN_COMMA_RE.sub("،", s)),
    ("R11", "Remove space before punctuation",         lambda s: SPACE_BEFORE_PUNCT_RE.sub(r"\1", s)),
    ("R12", "Add space after glued punctuation",       lambda s: GLUED_PUNCT_RE.sub(r"\1 ", s)),
    ("R13", "Spacing at quote boundaries",             fix_quote_spacing),
    ("R14", "Remove characters outside allowed set",   lambda s: ALLOWED_RE.sub("", s)),
    ("R15", "Normalize whitespace",                    lambda s: MULTISPACE_RE.sub(" ", s).strip()),
]


def clean_arabic_text(s: str, rule_hits: Counter | None = None) -> str:
    """Apply every rule in order. If `rule_hits` is given, count the stories each rule changed."""
    for rule_id, _, fn in CLEANING_RULES:
        new = fn(s)
        if rule_hits is not None and new != s:
            rule_hits[rule_id] += 1
        s = new
    return s
''')

md(r'''
### 3.1 Unit tests for the cleaning function
Small hand-written examples check that each rule does what we intend, especially that quotes, diacritics, digits and «النهاية» survive.
''')
code(r'''
tests = [
    ("كان يومًا ممتعًا لـ ميل وأمها.",            "كان يومًا ممتعًا لميل وأمها."),
    ('أعطى الكرة بـ "قفز" كبيرة.',               'أعطى الكرة ب"قفز" كبيرة.'),
    ("قال: \"دعنا نتخيل رحلة!\"ابتسمت زوجته.",   "قال: \"دعنا نتخيل رحلة!\" ابتسمت زوجته."),
    ('قال:"مرحبا" ثم ذهب.',                       'قال: "مرحبا" ثم ذهب.'),
    ("قالت \"واو ، هذا عالي!",                   "قالت \"واو، هذا عالي!"),         # unbalanced quote kept as is
    ("قفز من الماء و صرّق بأسنانه*. فر بعيدا.",   "قفز من الماء و صرّق بأسنانه. فر بعيدا."),
    ("مثل هذا [يعزف بوقًا] الآن.",                 "مثل هذا (يعزف بوقًا) الآن."),
    ("شكر الدب [الصورة في الصفحة ٢٦]. وفي النهاية", "شكر الدب. وفي النهاية"),
    ("أرنب صغير اسمه فلوپي.",                      "أرنب صغير اسمه فلوپي."),          # Persian letter پ kept
    ("قَلبَتْه وَكشفتْ a نجمة بحرِ.",              "قَلبَتْه وَكشفتْ نجمة بحرِ."),
    ("ووضع علامة X في التراب.",                   "ووضع علامة X في التراب."),       # meaningful uppercase X kept
    ("في يوم من الايام, صاد جو 1,000 سمكة.",      "في يوم من الايام، صاد جو 1,000 سمكة."),
    ("كانت لذيذة جداً!أكلت التفاحة. النهاية.",     "كانت لذيذة جداً! أكلت التفاحة. النهاية."),
    ("عمره 3 سنوات\u200b فقط   هنا.",             "عمره 3 سنوات فقط هنا."),
]
for raw_s, expected in tests:
    got = clean_arabic_text(raw_s)
    assert got == expected, f"\ninput   : {raw_s}\nexpected: {expected}\ngot     : {got}"
print(f"All {len(tests)} cleaning unit tests passed.")
''')

md(r'''
### 3.2 Apply cleaning to every valid story
We clean **all** valid stories first and sample afterwards. This way the post-cleaning duplicate check sees the whole pool, and the sample comes only from stories that are still valid after cleaning.
''')
code(r'''
rule_hits = Counter()
df_clean = df_valid.copy()
df_clean["cleaned_text"] = [clean_arabic_text(s, rule_hits) for s in df_clean["original_text"]]

df_clean["original_word_count"] = word_count(df_clean["original_text"])
df_clean["cleaned_word_count"] = word_count(df_clean["cleaned_text"])
df_clean["original_char_count"] = char_count(df_clean["original_text"])
df_clean["cleaned_char_count"] = char_count(df_clean["cleaned_text"])

pool_texts = df_clean[["original_text", "cleaned_text"]].copy()   # all valid stories, used for the before/after chart
n_changed = int((df_clean["original_text"] != df_clean["cleaned_text"]).sum())
print(f"Stories cleaned: {len(df_clean):,} | stories changed by at least one rule: {n_changed:,} "
      f"({n_changed / len(df_clean):.1%})")

rules_report = pd.DataFrame(
    [(rid, desc, rule_hits.get(rid, 0)) for rid, desc, _ in CLEANING_RULES],
    columns=["rule", "description", "stories_changed"])
rules_report["percent_of_stories"] = (rules_report["stories_changed"] / len(df_clean) * 100).round(2)
rules_report.to_csv(REPORT_DIR / "cleaning_rules_report.csv", index=False, encoding=CSV_ENCODING)
rules_report
''')

md(r'''
### 3.3 Preservation checks
These checks prove that cleaning did **not** damage meaningful content. Each one compares `original_text` with `cleaned_text` **story by story**:
- The number of **double quotes** is identical (no quote added or removed).
- The **digits** are identical and in the same order (except inside the documented page reference removed by R07).
- The number of **diacritics** is identical.
- The number of «**النهاية**» markers is identical.
- Arabic-script **letters** (including extended letters such as «پ») are identical, except for the documented R07 page reference and the tatweel-prefix merge «لـ ال» → «لل», which drops one alef.
''')
code(r'''
def digits(s):   return re.findall(r"[0-9\u0660-\u0669]", PAGE_REF_RE.sub(" ", s))  # digits inside a removed page reference (R07) are excluded
def n_diac(s):   return len(DIACRITICS_RE.findall(s))
def letters(s):  # every Arabic-script letter (Unicode category "Lo"); tatweel is category "Lm", so it is not counted
    s = PAGE_REF_RE.sub(" ", s)                       # words inside a removed page reference (R07) are excluded
    return "".join(ch for ch in s if ("\u0600" <= ch <= "\u06FF" or "\u0750" <= ch <= "\u077F")
                   and unicodedata.category(ch) == "Lo")

o, c = df_clean["original_text"], df_clean["cleaned_text"]
checks = {
    "Double-quote count unchanged":  (o.str.count('"') == c.str.count('"')),
    "Digits unchanged":              pd.Series([digits(a) == digits(b) for a, b in zip(o, c)], index=o.index),
    "Diacritic count unchanged":     pd.Series([n_diac(a) == n_diac(b) for a, b in zip(o, c)], index=o.index),
    "'النهاية' count unchanged":      (o.str.count("النهاية") == c.str.count("النهاية")),
}
al_merge = o.str.contains(PREFIX_AL_RE.pattern, regex=True)
checks["Arabic-script letters unchanged (except documented R07 / 'لـ ال' cases)"] = pd.Series(
    [letters(a) == letters(b) or m for a, b, m in zip(o, c, al_merge)], index=o.index)

preservation = pd.DataFrame({"check": list(checks),
                             "stories_passing": [int(v.sum()) for v in checks.values()],
                             "stories_failing": [int((~v).sum()) for v in checks.values()]})
display(preservation)
print("Stories with a 'لـ ال' merge:", int(al_merge.sum()), "| stories with a removed page reference (R07):",
      int(o.str.contains(PAGE_REF_RE.pattern, regex=True).sum()))
assert preservation["stories_failing"].sum() == 0, "A preservation check failed!"
print("All preservation checks passed.")
''')

md(r'''
### 3.4 Before vs after: examples
We show one example for each of the main rules that changed real stories.
''')
code(r'''
def show_example(pattern, label, n_chars=110):
    match = df_clean[df_clean["original_text"].str.contains(pattern, regex=True)]
    if match.empty:
        print(f"[{label}] no example found\n"); return
    row = match.iloc[0]
    m = re.search(pattern, row["original_text"])
    start = max(0, m.start() - n_chars // 2)
    # cleaning changes only a few characters, so the same window shows the same passage
    print(f"[{label}] story_id={row['story_id']}")
    print("  BEFORE:", row["original_text"][start:start + n_chars])
    print("  AFTER :", row["cleaned_text"][start:start + n_chars], "\n")

show_example("\u0640", "R05 tatweel")
show_example(r"\*", "R06 asterisk")
show_example(PAGE_REF_RE.pattern, "R07 picture/page reference")
show_example(r"\[(?![^\]]*(?:الصورة|الصفحة))", "R08 brackets")
show_example(r"[" + AR_LETTER + r"\u064B-\u0652]\s+[a-z]\s", "R09 lone Latin letter")
show_example(r"(?<![0-9]),", "R10 Latin comma")
show_example(r"\s[،.!؟?؛:]", "R11 space before punctuation")
show_example(r'!"[' + AR_LETTER + r"]", "R12/R13 glued punctuation and quote")
''')

md(r'''
### 3.5 Post-cleaning validity and duplicate check (normalized key)
Two stories can differ only in spacing, punctuation or diacritics and still be **the same story**. To catch these we build a **normalized comparison key**. The key is used **only for comparison** and is never saved as training text. It:
- removes diacritics and tatweel
- unifies alef forms (أ إ آ ٱ → ا), ى → ي and ة → ه
- removes all punctuation and symbols
- collapses whitespace
''')
code(r'''
def normalized_key(s: str) -> str:
    s = DIACRITICS_RE.sub("", s).replace(TATWEEL, "")
    s = re.sub(r"[إأآٱ]", "ا", s).replace("ى", "ي").replace("ة", "ه")
    s = re.sub(r"[^\w\s]", " ", s)
    return MULTISPACE_RE.sub(" ", s).strip()

df_clean["dedup_key"] = df_clean["cleaned_text"].map(normalized_key)

before = len(df_clean)
df_clean = df_clean[df_clean["cleaned_text"].str.strip() != ""]
empty_after = before - len(df_clean)

dup_mask = df_clean["dedup_key"].duplicated(keep="first")
n_key_dups = int(dup_mask.sum())
if n_key_dups:
    print("Examples of normalized-key duplicates:")
    display(df_clean[df_clean["dedup_key"].isin(df_clean.loc[dup_mask, "dedup_key"])]
            .sort_values("dedup_key")[["story_id", "cleaned_text"]].head(6))
df_clean = df_clean[~dup_mask].reset_index(drop=True)

count_log.append(("After cleaning (non-empty, unique by normalized key)", len(df_clean)))
print(f"Empty after cleaning           : {empty_after}")
print(f"Duplicates by normalized key   : {n_key_dups}")
print(f"Clean, unique stories available: {len(df_clean):,}")
''')

# ---------------------------------------------------------------- Sampling
md(r'''
## 4. Reproducible sampling (exactly 2,500 stories)
We draw a simple random sample from the clean, unique pool with `random_state=42`. The same seed always gives the same 2,500 stories. If fewer than 2,500 valid stories were available, we would keep all of them and print a warning.
''')
code(r'''
if len(df_clean) >= SAMPLE_SIZE:
    df_sample = df_clean.sample(n=SAMPLE_SIZE, random_state=SEED).reset_index(drop=True)
else:
    print(f"WARNING: only {len(df_clean)} valid stories available; keeping all of them.")
    df_sample = df_clean.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

count_log.append(("After sampling", len(df_sample)))
print(f"Sampled stories: {len(df_sample):,}")
print("First 5 sampled story_ids:", df_sample["story_id"].head().tolist())

# Is the sample representative? Compare length statistics with the full clean pool.
pd.DataFrame({
    "full pool: words": df_clean["cleaned_word_count"].describe(),
    "sample: words": df_sample["cleaned_word_count"].describe(),
    "full pool: chars": df_clean["cleaned_char_count"].describe(),
    "sample: chars": df_sample["cleaned_char_count"].describe(),
}).round(1)
''')

md(r'''
The sample's length statistics match the full pool closely, so the sample is representative.

The **final cleaned dataset** has these columns:

| column | meaning |
|---|---|
| `story_id` | Row position in the original Hugging Face `train` split (for traceability) |
| `original_text` | The story exactly as downloaded, never modified |
| `cleaned_text` | The story after rules R01–R15; **use this column for training** |
| `original_word_count`, `cleaned_word_count` | Whitespace-separated words |
| `original_char_count`, `cleaned_char_count` | Characters, including spaces |
''')
code(r'''
OUTPUT_COLUMNS = ["story_id", "original_text", "cleaned_text",
                  "original_word_count", "cleaned_word_count",
                  "original_char_count", "cleaned_char_count"]
df_final = df_sample[OUTPUT_COLUMNS + ["dedup_key"]].copy()
df_final[OUTPUT_COLUMNS].head(3)
''')

# ---------------------------------------------------------------- EDA
md(r'''
## 5. Exploratory data analysis
Unless a chart title says otherwise, all charts describe the **final sample of 2,500 cleaned stories**. Every chart is saved to `eda_plots/`.

### 5.1 Story word-count distribution
''')
code(r'''
def hist_with_median(series, color, xlabel, title, fname, binwidth):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.histplot(series, binwidth=binwidth, color=color, edgecolor="white", linewidth=1, ax=ax)
    med, mean = series.median(), series.mean()
    ax.axvline(med, color=INK, linewidth=1.5, linestyle="--")
    ax.text(0.01, 0.97, f"- - median {med:.0f}   (mean {mean:.1f})", transform=ax.transAxes,
            va="top", ha="left", color=INK, fontsize=10)
    ax.set(xlabel=xlabel, ylabel="Number of stories", title=title)
    ax.grid(axis="x", visible=False)
    save_fig(fig, fname); plt.show()

hist_with_median(df_final["cleaned_word_count"], BLUE, "Words per story (cleaned text)",
                 f"Story word-count distribution (n = {len(df_final):,})",
                 "01_word_count_distribution.png", binwidth=2)
''')
md(r'''
### 5.2 Story character-count distribution
''')
code(r'''
hist_with_median(df_final["cleaned_char_count"], BLUE, "Characters per story (cleaned text, including spaces)",
                 f"Story character-count distribution (n = {len(df_final):,})",
                 "02_char_count_distribution.png", binwidth=10)
''')

md(r'''
### 5.3 Most frequent words
To **count** words we strip punctuation and diacritics from each token, so «جداً» and «جدا» count as the same word. This is done only for counting; the saved text keeps its diacritics.

We show two views:
1. **All words**, which are dominated by function words (في، كان، من …).
2. **Content words**, after removing a small list of common Arabic function words. These show what the stories are about.
''')
code(r'''
ARABIC_STOPWORDS = set("""
في من على إلى الى عن مع ب ل و ف ثم أو او أم بل لكن لكنه لكنها حتى إذا اذا إن ان أن إنه انه أنه أنها انها
لأن لان لا لم لن ما ماذا قد لقد كان كانت كانوا يكون تكون كنت أصبح أصبحت كل بعض أي هذا هذه ذلك تلك هؤلاء
هناك هنا الذي التي الذين هو هي هم هما نحن أنا انا أنت انت له لها لهم به بها بهم منه منها عنه عنها فيه فيها
عليه عليها إليه إليها اليه معه معها عند عندما بين قبل بعد أيضا ايضا جدا كما مثل يا نعم وكان وكانت وقد وقال وقالت
فقال فقالت قال قالت وهو وهي وهم ولكن لذلك وفي ومن وعلى وأن وان فكان فكانت أكثر الى إلا غير كي كيف لماذا متى
""".split())

def tokens_for_counting(s: str):
    s = DIACRITICS_RE.sub("", s).replace(TATWEEL, "")
    return re.findall(r"[" + AR_LETTER + r"]+", s)

all_tokens = [t for s in df_final["cleaned_text"] for t in tokens_for_counting(s)]
freq_all = Counter(all_tokens)
freq_content = Counter({w: n for w, n in freq_all.items() if w not in ARABIC_STOPWORDS and len(w) > 1})
print(f"Total tokens: {len(all_tokens):,} | vocabulary size: {len(freq_all):,} | "
      f"content-word vocabulary: {len(freq_content):,}")

def plot_top_words(counter, title, fname, color, top_n=20):
    top = counter.most_common(top_n)[::-1]           # reverse so the largest is on top
    words, counts = [ar(w) for w, _ in top], [n for _, n in top]
    fig, ax = plt.subplots(figsize=(9, 7))
    bars = ax.barh(words, counts, color=color, height=0.7)
    ax.bar_label(bars, labels=[f"{n:,}" for n in counts], padding=3, fontsize=9, color=INK_2)
    ax.set(xlabel="Occurrences in the 2,500 sampled stories", title=title)
    ax.tick_params(axis="y", labelsize=12, colors=INK)
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.1)
    save_fig(fig, fname); plt.show()

plot_top_words(freq_all, "Top 20 most frequent words (all words)", "03_top_words_all.png", BLUE)
plot_top_words(freq_content, "Top 20 most frequent content words (function words removed)",
               "04_top_content_words.png", BLUE)
pd.DataFrame(freq_content.most_common(30), columns=["word", "count"]).to_csv(
    REPORT_DIR / "top_content_words.csv", index=False, encoding=CSV_ENCODING)
''')

md(r'''
### 5.4 Story length statistics
''')
code(r'''
length_stats = pd.DataFrame({
    "words (cleaned)": df_final["cleaned_word_count"].describe(percentiles=percentiles),
    "characters (cleaned)": df_final["cleaned_char_count"].describe(percentiles=percentiles),
}).round(1)
length_stats.to_csv(REPORT_DIR / "length_statistics.csv", encoding=CSV_ENCODING)
display(length_stats)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, col, label in [(axes[0], "cleaned_word_count", "Words per story"),
                       (axes[1], "cleaned_char_count", "Characters per story")]:
    s = df_final[col]
    sns.boxplot(x=s, ax=ax, color=BLUE, width=0.45, fliersize=3, linewidth=1.2,
                boxprops=dict(alpha=0.85), medianprops=dict(color="white", linewidth=2))
    q1, med, q3 = s.quantile([.25, .5, .75])
    ax.set_title(f"{label}\nmin {s.min()} · Q1 {q1:.0f} · median {med:.0f} · Q3 {q3:.0f} · max {s.max()}",
                 fontsize=10.5)
    ax.set_xlabel(label)
    ax.grid(axis="y", visible=False)
fig.suptitle(f"Story length statistics (n = {len(df_final):,})", x=0.01, ha="left",
             fontweight="bold", fontsize=12)
fig.tight_layout()
save_fig(fig, "05_length_statistics.png"); plt.show()
''')

md(r'''
### 5.5 Before vs after cleaning
Three views:
1. **How many stories each rule changed** (across the whole clean pool, before sampling).
2. **Artifacts removed vs content preserved** across **all valid stories** (most artifacts are too rare to show up in the 2,500-story sample).
3. **Length before vs after**, which shows that cleaning barely changes story length.
''')
code(r'''
# (1) rule impact, whole pool
rr = rules_report.iloc[::-1]
fig, ax = plt.subplots(figsize=(9.5, 6))
bars = ax.barh(rr["rule"] + "  " + rr["description"], rr["stories_changed"], color=BLUE, height=0.65)
ax.bar_label(bars, labels=[f"{n:,}" for n in rr["stories_changed"]], padding=3, fontsize=9, color=INK_2)
ax.set(xlabel=f"Stories changed (out of {len(df_valid):,} valid stories)",
       title="How many stories each cleaning rule changed")
ax.grid(axis="y", visible=False); ax.margins(x=0.12)
save_fig(fig, "06_cleaning_rule_impact.png"); plt.show()
''')
code(r'''
# (2) artifacts vs preserved content, ALL valid stories (the sample has too few artifacts to show)
def count_pattern(series, pat):
    return int(series.str.count(pat).sum())

o_p, c_p = pool_texts["original_text"], pool_texts["cleaned_text"]
artifact_patterns = {
    "Tatweel (ـ)": "\u0640",
    "Asterisks (*)": r"\*",
    "Square brackets": r"[\[\]]",
    "Latin commas (,)": r"(?<![0-9]),|,(?![0-9])",
    "Lone Latin letter": r"(?<=[" + AR_LETTER + r"\u064B-\u0652])\s+[a-z](?=\s)",
    "Space before punctuation": r"\s[،.!؟?؛:]",
    "Punctuation glued to next word": r"[،.!؟?؛:][" + AR_LETTER + r"]",
    "Closing quote glued to next word*": None,
}
def glued_closing_quotes(s):
    if s.count('"') % 2:      # unbalanced: not counted (R13 does not touch these stories)
        return 0
    positions = [m.start() for m in re.finditer('"', s)]
    return sum(1 for k, pos in enumerate(positions) if k % 2 == 1 and pos + 1 < len(s)
               and re.match(r"[" + AR_LETTER + r"0-9]", s[pos + 1]))
content_patterns = {
    "Arabic letters": r"[" + AR_LETTER + r"]",
    "Diacritics": r"[\u064B-\u0652\u0670]",
    "Double quotes": '"',
    "Digits": r"[0-9\u0660-\u0669]",
    "End markers": "النهاية",
    "Words": None,
}
rows = []
for k, pat in artifact_patterns.items():
    if pat is None:
        rows.append((k, "artifact", int(o_p.map(glued_closing_quotes).sum()), int(c_p.map(glued_closing_quotes).sum())))
    else:
        rows.append((k, "artifact", count_pattern(o_p, pat), count_pattern(c_p, pat)))
for k, pat in content_patterns.items():
    if pat is None:
        rows.append((k, "content", int(word_count(o_p).sum()), int(word_count(c_p).sum())))
    else:
        rows.append((k, "content", count_pattern(o_p, pat), count_pattern(c_p, pat)))
before_after = pd.DataFrame(rows, columns=["item", "kind", "before", "after"])
before_after["change"] = before_after["after"] - before_after["before"]
before_after.to_csv(REPORT_DIR / "before_after_counts.csv", index=False, encoding=CSV_ENCODING)
display(before_after)

artifacts = before_after[before_after["kind"] == "artifact"].iloc[::-1].reset_index(drop=True)
content = before_after[before_after["kind"] == "content"].reset_index(drop=True)

fig, (ax, ax_t) = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1.35, 1]})
y = np.arange(len(artifacts)); h = 0.38
b1 = ax.barh(y + h / 2, artifacts["before"], height=h - 0.05, color=BLUE, label="Before (original_text)")
b2 = ax.barh(y - h / 2, artifacts["after"], height=h - 0.05, color=ORANGE, label="After (cleaned_text)")
for bars in (b1, b2):
    ax.bar_label(bars, labels=[f"{v:,.0f}" for v in bars.datavalues], padding=3, fontsize=8.5, color=INK_2)
ax.set_yticks(y, artifacts["item"])
ax.set_title("Artifacts: removed or fixed")
ax.set_xlabel(f"Occurrences in all {len(pool_texts):,} valid stories")
ax.grid(axis="y", visible=False); ax.margins(x=0.15)
ax.legend(loc="lower right", frameon=False)

ax_t.axis("off")
ax_t.set_title("Content: preserved")
table = ax_t.table(
    cellText=[[r.item, f"{r.before:,}", f"{r.after:,}", f"{r.change:+,}"] for r in content.itertuples()],
    colLabels=["Item", "Before", "After", "Change"], cellLoc="right", colLoc="right",
    colWidths=[0.40, 0.22, 0.22, 0.16], loc="upper center", bbox=[0, 0.25, 1, 0.68])
table.auto_set_font_size(False); table.set_fontsize(10)
for (r, cidx), cell in table.get_celld().items():
    cell.set_edgecolor(GRID); cell.set_linewidth(0.8)
    if cidx == 0: cell.set_text_props(ha="left"); cell._loc = "left"
    if r == 0: cell.set_text_props(weight="bold", color=INK)
ax_t.text(0, 0.17, "Arabic-script letters drop only through the documented R07 page-reference removal.\n"
                   "Word count drops because detached punctuation marks, detached tatweel prefixes\n"
                   "and stray symbols are no longer counted as separate words.\n"
                   "* counted only in stories with balanced quotes (the ones R13 may change).",
          transform=ax_t.transAxes, fontsize=8.5, color=INK_2, va="top")
fig.suptitle("Before vs after cleaning (all valid stories)", x=0.01, ha="left", fontweight="bold", fontsize=12)
fig.tight_layout()
save_fig(fig, "07_before_after_counts.png"); plt.show()
''')
code(r'''
# (3) length before vs after, sampled stories
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
ax = axes[0]
bins = np.arange(df_final[["original_char_count", "cleaned_char_count"]].min().min() // 10 * 10,
                 df_final[["original_char_count", "cleaned_char_count"]].max().max() + 20, 10)
ax.hist(df_final["original_char_count"], bins=bins, histtype="step", linewidth=2, color=BLUE,
        label=f"Before (mean {df_final['original_char_count'].mean():.1f})")
ax.hist(df_final["cleaned_char_count"], bins=bins, histtype="step", linewidth=2, color=ORANGE,
        label=f"After (mean {df_final['cleaned_char_count'].mean():.1f})")
ax.set(xlabel="Characters per story", ylabel="Number of stories", title="Character-count distribution")
ax.legend(frameon=False, loc="upper left"); ax.grid(axis="x", visible=False)

ax = axes[1]
diff = df_final["cleaned_char_count"] - df_final["original_char_count"]
vc = diff.value_counts().sort_index()
ax.bar(vc.index, vc.values, color=BLUE, width=0.8)
ax.set(xlabel="Change in characters per story (after − before)", ylabel="Number of stories",
       title=f"Per-story change: {int((diff == 0).sum()):,} of {len(diff):,} stories unchanged in length")
ax.grid(axis="x", visible=False)
fig.suptitle("Story length before vs after cleaning", x=0.01, ha="left", fontweight="bold", fontsize=12)
fig.tight_layout()
save_fig(fig, "08_before_after_lengths.png"); plt.show()

print("Mean words  before/after:", round(df_final["original_word_count"].mean(), 2), "/",
      round(df_final["cleaned_word_count"].mean(), 2))
print("Mean chars  before/after:", round(df_final["original_char_count"].mean(), 2), "/",
      round(df_final["cleaned_char_count"].mean(), 2))
''')

# ---------------------------------------------------------------- Split
md(r'''
## 6. Train / validation split (90% / 10%)
- `random_state=42` makes the split reproducible.
- Because every story in the sample has a **unique normalized key** (Section 3.5), no story, not even a near-identical copy, can end up in both splits. We still verify this explicitly in Section 7.
''')
code(r'''
n_val = int(round(len(df_final) * VALIDATION_FRACTION))
val_df = df_final.sample(n=n_val, random_state=SEED)
train_df = df_final.drop(index=val_df.index)

train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)

count_log.append(("Train split", len(train_df)))
count_log.append(("Validation split", len(val_df)))
print(f"Train: {len(train_df):,} ({len(train_df) / len(df_final):.1%}) | "
      f"Validation: {len(val_df):,} ({len(val_df) / len(df_final):.1%})")

overlap_keys = set(train_df["dedup_key"]) & set(val_df["dedup_key"])
overlap_ids = set(train_df["story_id"]) & set(val_df["story_id"])
assert not overlap_keys and not overlap_ids, "Duplicate stories across splits!"
print("No story appears in both splits.")
''')

code(r'''
fig, ax = plt.subplots(figsize=(9, 4.5))
bins = np.arange(df_final["cleaned_word_count"].min() - 1, df_final["cleaned_word_count"].max() + 3, 2)
ax.hist(train_df["cleaned_word_count"], bins=bins, density=True, histtype="step", linewidth=2,
        color=BLUE, label=f"Train (n = {len(train_df):,}, median {train_df['cleaned_word_count'].median():.0f})")
ax.hist(val_df["cleaned_word_count"], bins=bins, density=True, histtype="step", linewidth=2,
        color=ORANGE, label=f"Validation (n = {len(val_df):,}, median {val_df['cleaned_word_count'].median():.0f})")
ax.set(xlabel="Words per story (cleaned text)", ylabel="Share of stories (density)",
       title="Word-count distribution: train vs validation")
ax.legend(frameon=False, loc="upper left"); ax.grid(axis="x", visible=False)
save_fig(fig, "09_train_vs_validation_lengths.png"); plt.show()
''')

md(r'''
### 6.1 Save the CSV files
All files use **UTF-8 with BOM** (`utf-8-sig`), so Excel opens the Arabic text correctly and pandas or Hugging Face can read it directly. The helper column `dedup_key` is not saved.
''')
code(r'''
FILES = {
    "Cleaned_Arabic_Stories.csv": df_final,
    "train.csv": train_df,
    "validation.csv": val_df,
}
for name, frame in FILES.items():
    frame[OUTPUT_COLUMNS].to_csv(DATA_DIR / name, index=False, encoding=CSV_ENCODING)
    print(f"Saved {name:<28} {len(frame):>5,} rows  {(DATA_DIR / name).stat().st_size / 1024:,.0f} KB")
''')

# ---------------------------------------------------------------- QA
md(r'''
## 7. Quality assurance
We **reload every file from disk**, in the same way a teammate would, and check it independently of the in-memory DataFrames.
''')
code(r'''
loaded = {name: pd.read_csv(DATA_DIR / name, encoding=CSV_ENCODING) for name in FILES}
full, tr, va = loaded["Cleaned_Arabic_Stories.csv"], loaded["train.csv"], loaded["validation.csv"]

qa = []
def check(name, ok, detail=""):
    qa.append({"check": name, "result": "PASS" if ok else "FAIL", "detail": detail})

for name, f in loaded.items():
    check(f"{name}: loads with expected columns", list(f.columns) == OUTPUT_COLUMNS, f"{f.shape[0]} rows × {f.shape[1]} cols")
    check(f"{name}: no missing values", int(f.isna().sum().sum()) == 0, f"missing = {int(f.isna().sum().sum())}")
    check(f"{name}: no empty cleaned_text", int((f['cleaned_text'].str.strip() == '').sum()) == 0)
    check(f"{name}: no duplicate cleaned_text", int(f["cleaned_text"].duplicated().sum()) == 0,
          f"duplicates = {int(f['cleaned_text'].duplicated().sum())}")
    keys = f["cleaned_text"].map(normalized_key)
    check(f"{name}: no duplicates by normalized key", int(keys.duplicated().sum()) == 0,
          f"duplicates = {int(keys.duplicated().sum())}")
    check(f"{name}: no tatweel in cleaned_text", int(f["cleaned_text"].str.contains(TATWEEL).sum()) == 0)
    check(f"{name}: Arabic text intact after reload",
          f["cleaned_text"].str.contains(r"[" + AR_LETTER + r"]").all())

check("Full dataset has exactly SAMPLE_SIZE rows", len(full) == SAMPLE_SIZE, f"{len(full)} rows")
check("Split sizes are 90% / 10%", (len(tr), len(va)) == (SAMPLE_SIZE - n_val, n_val), f"train {len(tr)}, validation {len(va)}")
check("train + validation = full dataset", len(tr) + len(va) == len(full))
check("Splits together contain exactly the full set of story_ids",
      set(tr["story_id"]) | set(va["story_id"]) == set(full["story_id"]))
check("No story_id in both splits", not (set(tr["story_id"]) & set(va["story_id"])))
check("No identical cleaned_text in both splits", not (set(tr["cleaned_text"]) & set(va["cleaned_text"])))
check("No normalized-key duplicate across splits",
      not (set(tr["cleaned_text"].map(normalized_key)) & set(va["cleaned_text"].map(normalized_key))))
check("original_text matches the source dataset exactly",
      (full.set_index("story_id")["original_text"] == df_raw.set_index("story_id").loc[full["story_id"], "original_text"]).all())
expected_plots = ["01_word_count_distribution.png", "02_char_count_distribution.png", "03_top_words_all.png",
                  "04_top_content_words.png", "05_length_statistics.png", "06_cleaning_rule_impact.png",
                  "07_before_after_counts.png", "08_before_after_lengths.png", "09_train_vs_validation_lengths.png"]
missing_plots = [p for p in expected_plots if not (PLOT_DIR / p).exists()]
check("All EDA plots saved", not missing_plots, f"{len(expected_plots) - len(missing_plots)}/{len(expected_plots)} found")

qa_df = pd.DataFrame(qa)
qa_df.to_csv(REPORT_DIR / "qa_checks.csv", index=False, encoding=CSV_ENCODING)
display(qa_df)
assert (qa_df["result"] == "PASS").all(), "Some QA checks failed!"
print(f"All {len(qa_df)} QA checks passed.")
''')

md(r'''
### 7.1 Final summary table: row counts at every stage
''')
code(r'''
rows = []
prev = None
for stage, n in count_log:
    is_split = stage in ("Train split", "Validation split")
    rows.append({
        "stage": stage,
        "rows": n,
        "change vs previous stage": "" if prev is None or is_split else f"{n - prev:+,}",
        "share of sampled data": f"{n / len(full):.0%}" if is_split else "",
    })
    if not is_split:
        prev = n
summary = pd.DataFrame(rows)
summary.to_csv(REPORT_DIR / "pipeline_summary.csv", index=False, encoding=CSV_ENCODING)
summary
''')

md(r'''
## Next steps for the modeling team
- Use the **`cleaned_text`** column of `train.csv` and `validation.csv` as model input. Load them with `pd.read_csv(path, encoding="utf-8-sig")`, or with `datasets.load_dataset("csv", data_files={"train": "train.csv", "validation": "validation.csv"})`.
- Stories are short (about 70–100 words, roughly 450–550 characters), so a maximum length of about **256 subword tokens** should cover almost all of them. Verify this with the chosen tokenizer.
- `original_text` is kept for traceability and comparison only.

*(Optional, Colab only) Download all outputs as a single zip file:*
''')
code(r'''
# Uncomment in Google Colab to download every output as a zip file.
# import zipfile
# from google.colab import files
# with zipfile.ZipFile("data_preparation_outputs.zip", "w", zipfile.ZIP_DEFLATED) as z:
#     for p in [*(DATA_DIR / f for f in FILES), *PLOT_DIR.glob("*.png"), *REPORT_DIR.glob("*.csv")]:
#         z.write(p)
# files.download("data_preparation_outputs.zip")
''')

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
    "colab": {"provenance": []},
}
out = sys.argv[1]
nbf.write(nb, out)
print("Wrote", out, "with", len(cells), "cells")
