"""Per-story perplexity of the narratives under the *pretrained* base model (a fluency signal).

Used only to flag the least natural-looking texts for REVIEW (e.g. broken machine translation);
it never edits text. Scores the candidate pool of src.dataset_v2 (13,000 stories that pass every
mechanical check; scoring all 30,000 takes > 2 h on a 4 GB GPU). Results are appended to
data/v2/narrative_perplexity.csv every few batches, so an interrupted run resumes where it stopped.

    python scripts/score_perplexity.py              # the candidate pool (~13,000 narratives)
    python scripts/score_perplexity.py --all        # all 30,000 narratives
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.dataset_v2 import V2_DIR, audit, candidate_pool, load_raw  # noqa: E402

OUT = V2_DIR / "narrative_perplexity.csv"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--all", action="store_true")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--max-length", type=int, default=256)
    a = p.parse_args()

    import torch
    import torch.nn.functional as F
    from src.model_loader import load_model

    audited = audit(load_raw(), ppl_csv=None)
    rows = audited if a.all else candidate_pool(audited)
    done = set(pd.read_csv(OUT)["row_id"]) if OUT.exists() else set()
    rows = rows[~rows["story_id"].isin(done)]
    print(f"to score: {len(rows):,} (already scored: {len(done):,})", flush=True)
    ids, texts = rows["story_id"].tolist(), rows["cleaned_text"].tolist()
    loaded = load_model(adapter_path=None)
    tok, model = loaded.tokenizer, loaded.model
    decoder, head = model.get_decoder(), model.get_output_embeddings()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    buf, t0 = [], time.time()
    with torch.inference_mode():
        for bi in range(0, len(order), a.batch_size):
            idx = order[bi:bi + a.batch_size]
            enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, truncation=True,
                      max_length=a.max_length, add_special_tokens=False).to(loaded.device)
            hidden = decoder(**enc).last_hidden_state
            for r, i in enumerate(idx):
                n = int(enc["attention_mask"][r].sum())
                nll = F.cross_entropy(head(hidden[r, :n - 1]).float(), enc["input_ids"][r, 1:n],
                                      reduction="sum").item()
                buf.append({"row_id": ids[i], "tokens": n - 1, "nll": nll, "perplexity": math.exp(nll / max(1, n - 1))})
            del hidden, enc
            if len(buf) >= 400 or bi + a.batch_size >= len(order):
                pd.DataFrame(buf).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
                buf = []
                torch.cuda.empty_cache()
                print(f"{bi + len(idx)}/{len(texts)}  {time.time() - t0:.0f}s", flush=True)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
