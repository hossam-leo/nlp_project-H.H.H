"""Decoding sweep for the v2 adapter: same prompts and seeds, one setting changed at a time.

    python scripts/decoding_sweep.py           # ~1 h on a 4 GB GPU
    python scripts/decoding_sweep.py --summary # only print the table from saved results

Results: reports/v2/evaluation_results_sweep_<name>.json (+ generations CSV) and
reports/v2/decoding_sweep.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.evaluate_v2 import OUT_DIR, run  # noqa: E402
from src.generate import GenerationSettings  # noqa: E402

BASE = dict(temperature=0.8, top_p=0.92, top_k=50, repetition_penalty=1.05, no_repeat_ngram_size=4)
CONFIGS = {
    "base_t0.8_p0.92_rp1.05_ng4": {},
    "t0.7_p0.90": {"temperature": 0.7, "top_p": 0.90},
    "t0.9_p0.95": {"temperature": 0.9, "top_p": 0.95},
    "rp1.00": {"repetition_penalty": 1.0},
    "rp1.10": {"repetition_penalty": 1.10},
    "ng3": {"no_repeat_ngram_size": 3},
}
COLS = ["topic_top1", "topic_rank", "keyword_recall", "stopped_by_eos", "complete_ending", "repeated_trigram_ratio",
        "distinct_2", "corpus_distinct_2", "judge_perplexity", "train_8gram_copy_rate", "words"]


def summary() -> pd.DataFrame:
    rows = []
    for name in CONFIGS:
        f = OUT_DIR / f"evaluation_results_sweep_{name}.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text(encoding="utf-8"))
        g = r["v2"]["generation"]
        for mode in ("generate", "continue"):
            rows.append({"config": name, "mode": mode, **{c: g[mode].get(c) for c in COLS}})
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "decoding_sweep.csv", index=False, encoding="utf-8-sig")
    return df


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    if not a.summary:
        for name, change in CONFIGS.items():
            if (OUT_DIR / f"evaluation_results_sweep_{name}.json").exists():
                print("skip (exists):", name)
                continue
            print(f"### {name}", flush=True)
            run(models=("v2",), settings=GenerationSettings(**{**BASE, **change}), tag=f"sweep_{name}",
                with_likelihood=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(summary().round(3).to_string(index=False))


if __name__ == "__main__":
    main()
