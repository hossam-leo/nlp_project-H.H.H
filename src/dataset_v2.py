"""Build the improved (v2) dataset from ALL 30,000 raw stories.

Pipeline (every step is reproducible with SEED=42 and never edits story wording):

1. Load the raw Hugging Face snapshot (data/raw/ArabicSci_Story_raw.csv; downloaded if missing).
2. Split every story into narrative + appended science-fact tail (src.data_quality.split_story).
3. Clean the narrative with the unchanged v1 rules R01-R15 (src.data_preprocessing.clean_arabic_text).
4. Quality signals, exact and near-duplicate detection, optional base-model perplexity flag.
5. Classify KEEP / REVIEW / REMOVE (src.data_quality.classify). Only KEEP is used for training.
6. Sample the training pool from KEEP and split 90/10. The validation split never contains a story
   that the v1 model was trained on, so v1 and v2 can be compared fairly on it.

Outputs (data/v2/):
    all_stories_classified.csv   every raw story with its parts, signals, class and reasons
    removed_stories.csv          story_id, original_text, classification, reasons
    review_stories.csv           same, for REVIEW
    Cleaned_Arabic_Stories_v2.csv, train.csv, validation.csv
    science_facts.csv            the de-duplicated science facts (subject, fact) of the dataset
    build_summary.json           counts per stage

    python -m src.dataset_v2 --sample-size 12000
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from src.data_preprocessing import (CSV_ENCODING, PROCESSED_DIR, RAW_DIR, SEED, VALIDATION_FRACTION,
                                    clean_arabic_text, load_raw_dataset, normalized_key)
from src.data_quality import (PPL_REVIEW_QUANTILE, classify, minhash_near_duplicates, quality_signals,
                              split_story, subject_in_narrative)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
V2_DIR = PROJECT_ROOT / "data" / "v2"
RAW_CSV = RAW_DIR / "ArabicSci_Story_raw.csv"
DEFAULT_SAMPLE_SIZE = 12_000
POOL_SIZE = 13_000      # KEEP candidates scored with the base model (perplexity); the sample is drawn
                        # from the candidates that stay KEEP after the perplexity check

SPLIT_COLUMNS = ["story_id", "original_text", "cleaned_text", "science_template", "science_subject",
                 "science_fact", "narrative_words", "perplexity"]


def load_raw() -> pd.DataFrame:
    if RAW_CSV.exists():
        return pd.read_csv(RAW_CSV, encoding=CSV_ENCODING)
    df = load_raw_dataset()
    RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_CSV, index=False, encoding=CSV_ENCODING)
    return df


def reason_category(reason: str) -> str:
    return reason.split(" (")[0]


def audit(raw: pd.DataFrame, ppl_csv: Path | None = V2_DIR / "narrative_perplexity.csv") -> pd.DataFrame:
    """Return one row per raw story with narrative/tail parts, quality signals, class and reasons."""
    rows = []
    for sid, text in zip(raw["story_id"], raw["original_text"].fillna("")):
        sp = split_story(str(text))
        clean = clean_arabic_text(sp.narrative)
        rows.append({"story_id": sid, "original_text": text, "narrative_original": sp.narrative,
                     "cleaned_text": clean, "science_tail": sp.tail, "science_template": sp.template,
                     "science_subject": sp.subject,
                     "science_fact": clean_arabic_text(sp.fact) if sp.fact else None,
                     "subject_in_narrative": subject_in_narrative(sp.subject, sp.narrative),
                     **quality_signals(clean)})
    df = pd.DataFrame(rows)
    df["empty"] = df["cleaned_text"].str.strip() == ""
    df["dedup_key"] = df["cleaned_text"].map(normalized_key)
    df["exact_dup"] = df["dedup_key"].duplicated(keep="first")
    sim, idx = minhash_near_duplicates(df["cleaned_text"].tolist())
    df["near_dup_similarity"] = sim.round(3)
    df["near_dup_of"] = [int(df["story_id"].iloc[i]) if i >= 0 else None for i in idx]

    df["perplexity"] = float("nan")
    ppl_flag = pd.Series(False, index=df.index)
    if ppl_csv is not None and Path(ppl_csv).exists():
        ppl = pd.read_csv(ppl_csv).drop_duplicates("row_id").set_index("row_id")["perplexity"]
        df["perplexity"] = df["story_id"].map(ppl)
        # threshold over the scored stories only (unscored stories are never flagged)
        ppl_flag = df["perplexity"] > df["perplexity"].quantile(PPL_REVIEW_QUANTILE)

    classes, reasons = [], []
    for i, r in df.iterrows():
        if r["empty"]:
            c, rs = "REMOVE", ["empty narrative"]
        else:
            c, rs = classify(r.to_dict(), r["science_template"] is not None, bool(r["exact_dup"]),
                             float(r["near_dup_similarity"]), bool(ppl_flag[i]))
        classes.append(c)
        reasons.append("; ".join(rs))
    df["quality"] = classes
    df["reasons"] = reasons
    return df


def candidate_pool(audited: pd.DataFrame, size: int = POOL_SIZE, seed: int = SEED) -> pd.DataFrame:
    """Reproducible random pool of stories that are KEEP on the mechanical checks alone."""
    keep = audited[audited["quality"] == "KEEP"]
    return keep.sample(n=min(size, len(keep)), random_state=seed)


def select_and_split(audited: pd.DataFrame, sample_size: int, seed: int = SEED,
                     validation_fraction: float = VALIDATION_FRACTION,
                     exclude_from_validation: set[int] = frozenset()) -> tuple[pd.DataFrame, pd.DataFrame]:
    keep = audited[audited["quality"] == "KEEP"]
    if "perplexity" in keep and keep["perplexity"].notna().any():
        keep = keep[keep["perplexity"].notna()]          # only candidates that passed every check
    sample = keep.sample(n=min(sample_size, len(keep)), random_state=seed)
    n_val = int(round(len(sample) * validation_fraction))
    val_pool = sample[~sample["story_id"].isin(exclude_from_validation)]
    val = val_pool.sample(n=n_val, random_state=seed)
    train = sample.drop(index=val.index)
    if set(train["dedup_key"]) & set(val["dedup_key"]):
        raise AssertionError("Duplicate narratives across train and validation")
    return train.reset_index(drop=True), val.reset_index(drop=True)


def build(sample_size: int = DEFAULT_SAMPLE_SIZE, out_dir: Path = V2_DIR) -> dict:
    raw = load_raw()
    audited = audit(raw)
    out_dir.mkdir(parents=True, exist_ok=True)
    drop_cols = ["dedup_key", "empty"]
    audited.drop(columns=drop_cols).to_csv(out_dir / "all_stories_classified.csv", index=False,
                                           encoding=CSV_ENCODING)
    for cls, name in (("REMOVE", "removed_stories.csv"), ("REVIEW", "review_stories.csv")):
        part = audited[audited["quality"] == cls]
        part[["story_id", "original_text", "cleaned_text", "quality", "reasons", "near_dup_of"]].rename(
            columns={"quality": "classification"}).to_csv(out_dir / name, index=False, encoding=CSV_ENCODING)

    v1_train = set(pd.read_csv(PROCESSED_DIR / "train.csv", encoding=CSV_ENCODING)["story_id"]) \
        if (PROCESSED_DIR / "train.csv").exists() else set()
    train, val = select_and_split(audited, sample_size, exclude_from_validation=v1_train)
    full = pd.concat([train, val], ignore_index=True)
    for frame, name in ((full, "Cleaned_Arabic_Stories_v2.csv"), (train, "train.csv"), (val, "validation.csv")):
        frame[SPLIT_COLUMNS].to_csv(out_dir / name, index=False, encoding=CSV_ENCODING)

    facts = (audited[["science_subject", "science_fact"]].dropna().drop_duplicates()
             .sort_values(["science_subject", "science_fact"]))
    facts.to_csv(out_dir / "science_facts.csv", index=False, encoding=CSV_ENCODING)

    reason_counts = Counter(reason_category(x) for rs in audited["reasons"] for x in rs.split("; ") if x)
    summary = {
        "raw_stories": len(raw),
        "science_tail_found": int(audited["science_template"].notna().sum()),
        "science_templates": int(audited["science_template"].nunique()),
        "subject_in_narrative": int(audited["subject_in_narrative"].sum()),
        "unique_science_facts": len(facts), "unique_science_subjects": int(facts["science_subject"].nunique()),
        "perplexity_available": bool(audited["perplexity"].notna().any()),
        "classes": audited["quality"].value_counts().to_dict(),
        "reasons": dict(reason_counts.most_common()),
        "exact_duplicates": int(audited["exact_dup"].sum()),
        "near_duplicates_ge_0.6": int((audited["near_dup_similarity"] >= 0.6).sum()),
        "sample_size": len(full), "train": len(train), "validation": len(val),
        "validation_overlap_with_v1_train": int(val["story_id"].isin(v1_train).sum()),
        "train_overlap_with_v1_train": int(train["story_id"].isin(v1_train).sum()),
        "seed": SEED,
    }
    (out_dir / "build_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def load_split_v2(name: str, data_dir: Path = V2_DIR) -> pd.DataFrame:
    files = {"train": "train.csv", "validation": "validation.csv", "full": "Cleaned_Arabic_Stories_v2.csv"}
    if name not in files:
        raise ValueError(f"Unknown split '{name}'. Choose from {list(files)}")
    return pd.read_csv(data_dir / files[name], encoding=CSV_ENCODING)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE)
    p.add_argument("--out-dir", type=Path, default=V2_DIR)
    a = p.parse_args()
    print(json.dumps(build(a.sample_size, a.out_dir), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
