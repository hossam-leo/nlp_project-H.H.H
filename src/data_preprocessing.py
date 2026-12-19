"""Arabic story data preparation: validity filtering, cleaning, deduplication, sampling, splitting.

This module is the reusable (importable, testable) version of
``notebooks/Data_Preprocessing.ipynb``. Both use exactly the same rules and
settings; ``tests/test_data_preprocessing.py`` verifies that this module
reproduces the CSV files produced by the notebook row for row.

Command line::

    python -m src.data_preprocessing            # rebuild data/processed/*.csv
    python -m src.data_preprocessing --save-raw # also save a raw snapshot to data/raw/
"""
from __future__ import annotations

import argparse
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

# ----------------------------------------------------------------------------- settings
DATASET_NAME = "AtheerSky/ArabicSci_Story"
TEXT_COLUMN = "text"
SEED = 42
SAMPLE_SIZE = 2_500
VALIDATION_FRACTION = 0.10
CSV_ENCODING = "utf-8-sig"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_COLUMNS = ["story_id", "original_text", "cleaned_text",
                  "original_word_count", "cleaned_word_count",
                  "original_char_count", "cleaned_char_count"]

# ----------------------------------------------------------------------------- regexes
# Arabic-script letters. Tatweel (U+0640) lies inside U+0621-U+064A but is NOT a letter.
# U+0671-U+06D3 adds extended letters used in borrowed names, e.g. «پ» in «فلوپي».
AR_LETTER = r"\u0621-\u063A\u0641-\u064A\u0671-\u06D3"
DIACRITICS_RE = re.compile(r"[\u064B-\u0652\u0670]")
TATWEEL = "\u0640"

INVISIBLE_RE = re.compile(r"[\u061c\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff\u00ad]|[\x00-\x08\x0b-\x1f\x7f]")
URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
HTML_RE = re.compile(r"<[^>]+>")
PAGE_REF_RE = re.compile(r"\[[^\]]*(?:الصورة|صورة|الصفحة|صفحة)[^\]]*\]")
PREFIX_AL_RE = re.compile(r"(?<!\S)ل" + TATWEEL + r"+\s*ال")
PREFIX_TATWEEL_RE = re.compile(r"(?<!\S)([بلكفو])" + TATWEEL + r"+\s*")
LONE_LATIN_RE = re.compile(r"(?<=[" + AR_LETTER + r"\u064B-\u0652])\s+[a-z](?=\s+[" + AR_LETTER + r"])")
LATIN_COMMA_RE = re.compile(r"(?<![0-9]),|,(?![0-9])")
SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([،.!؟?؛:])")
GLUED_PUNCT_RE = re.compile(r"([،.!؟?؛:])(?=[" + AR_LETTER + r"])")
ALLOWED_RE = re.compile(
    r"[^\u0600-\u06FF\u0750-\u077F"
    r"0-9A-Za-z"
    r"\s.,،؛;:!؟?\"'«»()\-–—…/%]"
)
MULTISPACE_RE = re.compile(r"\s+")


def fix_quote_spacing(s: str) -> str:
    """R13: fix spacing next to double quotes without adding/removing any quote.

    Applied only when the number of quotes is even, so odd-numbered quotes are
    certainly opening quotes and even-numbered ones closing quotes.
    """
    if '"' not in s or s.count('"') % 2 == 1:
        return s
    out, n_quotes = [], 0
    for i, ch in enumerate(s):
        if ch == '"':
            n_quotes += 1
            opening = n_quotes % 2 == 1
            if opening and out and out[-1] == ":":
                out.append(" ")
            out.append(ch)
            nxt = s[i + 1] if i + 1 < len(s) else ""
            if not opening and re.match(r"[" + AR_LETTER + r"0-9]", nxt):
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
    ("R01", "Unicode NFC normalization", lambda s: unicodedata.normalize("NFC", s)),
    ("R02", "Remove invisible / control characters", lambda s: INVISIBLE_RE.sub("", s)),
    ("R03", "Remove URLs", lambda s: URL_RE.sub(" ", s)),
    ("R04", "Remove HTML tags", lambda s: HTML_RE.sub(" ", s)),
    ("R05", "Remove tatweel (rejoin detached prefix)", remove_tatweel),
    ("R06", "Remove stray asterisks", lambda s: s.replace("*", " ")),
    ("R07", "Remove bracketed picture/page references", lambda s: PAGE_REF_RE.sub(" ", s)),
    ("R08", "Other square brackets -> parentheses", lambda s: s.replace("[", "(").replace("]", ")")),
    ("R09", "Remove lone Latin letter (translation leftover)", lambda s: LONE_LATIN_RE.sub("", s)),
    ("R10", "Latin comma -> Arabic comma", lambda s: LATIN_COMMA_RE.sub("،", s)),
    ("R11", "Remove space before punctuation", lambda s: SPACE_BEFORE_PUNCT_RE.sub(r"\1", s)),
    ("R12", "Add space after glued punctuation", lambda s: GLUED_PUNCT_RE.sub(r"\1 ", s)),
    ("R13", "Spacing at quote boundaries", fix_quote_spacing),
    ("R14", "Remove characters outside allowed set", lambda s: ALLOWED_RE.sub("", s)),
    ("R15", "Normalize whitespace", lambda s: MULTISPACE_RE.sub(" ", s).strip()),
]


def clean_arabic_text(s: str, rule_hits: Counter | None = None) -> str:
    """Apply rules R01-R15 in order. Optionally count the texts each rule changed."""
    if not isinstance(s, str):
        raise TypeError(f"clean_arabic_text expects str, got {type(s).__name__}")
    for rule_id, _, fn in CLEANING_RULES:
        new = fn(s)
        if rule_hits is not None and new != s:
            rule_hits[rule_id] += 1
        s = new
    return s


def normalized_key(s: str) -> str:
    """Comparison key for duplicate detection only (never used as training text)."""
    s = DIACRITICS_RE.sub("", s).replace(TATWEEL, "")
    s = re.sub(r"[إأآٱ]", "ا", s).replace("ى", "ي").replace("ة", "ه")
    s = re.sub(r"[^\w\s]", " ", s)
    return MULTISPACE_RE.sub(" ", s).strip()


def word_count(s: pd.Series) -> pd.Series:
    return s.fillna("").str.split().str.len()


def char_count(s: pd.Series) -> pd.Series:
    return s.fillna("").str.len()


# ----------------------------------------------------------------------------- pipeline
@dataclass
class PipelineResult:
    full: pd.DataFrame
    train: pd.DataFrame
    validation: pd.DataFrame
    counts: list[tuple[str, int]]
    rule_hits: Counter


def load_raw_dataset(dataset_name: str = DATASET_NAME) -> pd.DataFrame:
    """Download the Hugging Face dataset and return it with a traceable ``story_id``."""
    from datasets import load_dataset  # imported lazily: heavy dependency

    raw = load_dataset(dataset_name)
    split_name = list(raw.keys())[0]
    if TEXT_COLUMN not in raw[split_name].column_names:
        raise KeyError(f"Expected a '{TEXT_COLUMN}' column, found {raw[split_name].column_names}")
    df = raw[split_name].to_pandas()
    df.insert(0, "story_id", range(len(df)))
    return df.rename(columns={TEXT_COLUMN: "original_text"})


def run_pipeline(df_raw: pd.DataFrame, sample_size: int = SAMPLE_SIZE,
                 validation_fraction: float = VALIDATION_FRACTION, seed: int = SEED) -> PipelineResult:
    """Filter -> clean -> deduplicate -> sample -> split (same order as the notebook)."""
    counts = [("Raw dataset", len(df_raw))]

    df = df_raw[df_raw["original_text"].notna()]
    df = df[df["original_text"].str.strip() != ""]
    df = df.drop_duplicates(subset="original_text", keep="first").reset_index(drop=True)
    counts.append(("After removing empty records and exact duplicates", len(df)))

    rule_hits: Counter = Counter()
    df = df.copy()
    df["cleaned_text"] = [clean_arabic_text(s, rule_hits) for s in df["original_text"]]
    df["original_word_count"] = word_count(df["original_text"])
    df["cleaned_word_count"] = word_count(df["cleaned_text"])
    df["original_char_count"] = char_count(df["original_text"])
    df["cleaned_char_count"] = char_count(df["cleaned_text"])

    df["dedup_key"] = df["cleaned_text"].map(normalized_key)
    df = df[df["cleaned_text"].str.strip() != ""]
    df = df[~df["dedup_key"].duplicated(keep="first")].reset_index(drop=True)
    counts.append(("After cleaning (non-empty, unique by normalized key)", len(df)))

    if len(df) >= sample_size:
        sample = df.sample(n=sample_size, random_state=seed).reset_index(drop=True)
    else:
        sample = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    counts.append(("After sampling", len(sample)))

    n_val = int(round(len(sample) * validation_fraction))
    val = sample.sample(n=n_val, random_state=seed)
    train = sample.drop(index=val.index).reset_index(drop=True)
    val = val.reset_index(drop=True)
    if set(train["dedup_key"]) & set(val["dedup_key"]):
        raise AssertionError("Duplicate stories across train and validation")
    counts += [("Train split", len(train)), ("Validation split", len(val))]

    return PipelineResult(sample[OUTPUT_COLUMNS], train[OUTPUT_COLUMNS], val[OUTPUT_COLUMNS], counts, rule_hits)


def save_outputs(result: PipelineResult, out_dir: Path = PROCESSED_DIR) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, frame in [("Cleaned_Arabic_Stories.csv", result.full),
                        ("train.csv", result.train), ("validation.csv", result.validation)]:
        paths[name] = out_dir / name
        frame.to_csv(paths[name], index=False, encoding=CSV_ENCODING)
    return paths


def load_split(name: str, processed_dir: Path = PROCESSED_DIR) -> pd.DataFrame:
    """Load ``train``, ``validation`` or ``full`` from data/processed."""
    files = {"train": "train.csv", "validation": "validation.csv", "full": "Cleaned_Arabic_Stories.csv"}
    if name not in files:
        raise ValueError(f"Unknown split '{name}'. Choose from {list(files)}")
    return pd.read_csv(processed_dir / files[name], encoding=CSV_ENCODING)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--save-raw", action="store_true", help="also save the raw dataset to data/raw/")
    args = parser.parse_args()

    df_raw = load_raw_dataset()
    if args.save_raw:
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        df_raw.to_csv(RAW_DIR / "ArabicSci_Story_raw.csv", index=False, encoding=CSV_ENCODING)
    result = run_pipeline(df_raw)
    for name, path in save_outputs(result, args.out_dir).items():
        print(f"saved {path}")
    for stage, n in result.counts:
        print(f"{stage:<55} {n:>6,}")


if __name__ == "__main__":
    main()
