"""Evaluation utilities: perplexity, bits-per-character and generation-quality metrics.

Story generation has no single "correct" output, so BLEU against a reference is
not meaningful here. We combine:

* Likelihood on held-out stories: loss, perplexity (same tokenizer only) and
  bits per character (comparable across tokenizers).
* Generation metrics on a fixed prompt set: Arabic share, length, sentence
  completeness, repetition (repeated 3-grams, distinct-1/2), prompt relevance
  (keyword recall) and copying from the training data (8-gram overlap).
* Qualitative examples, read and judged manually (see reports/evaluation_report.md).

Command line (runs the full evaluation and writes reports/evaluation_results.json)::

    python -m src.evaluation
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

from src.data_preprocessing import AR_LETTER, load_split
from src.model_loader import PROJECT_ROOT
from src.prompting import KeywordExtractor, assign_topics, build_training_text, content_words, tokenize_words

REPORT_DIR = PROJECT_ROOT / "reports"

# Fixed, hand-written topic prompts (not taken from the dataset).
TOPIC_PROMPTS = [
    "قطة صغيرة تحب البحر",
    "الصداقة بين فيل وفأر",
    "رحلة إلى القمر",
    "النحلة والعسل",
    "المطر والغيوم",
    "ولد شجاع يخاف من الظلام",
    "البركان",
    "شجرة التفاح في الحديقة",
    "الأمانة",
    "الديناصورات",
]
N_CONTINUATION_PROMPTS = 10
CONTINUATION_WORDS = 25        # opening length taken from held-out validation stories
EVAL_SEED = 1234


# ----------------------------------------------------------------------------- likelihood
def story_nll(loaded, stories: list[str], topics: list | None = None, max_length: int = 384,
              batch_size: int = 2) -> dict:
    """Token-weighted negative log-likelihood of the story tokens (prompt part masked).

    Returns total nats, token and character counts, loss, perplexity and bits/char.
    """
    import torch
    from src.train import PadCollator, encode_example

    tok, model = loaded.tokenizer, loaded.model
    topics = topics or [None] * len(stories)
    examples = [encode_example(tok, *build_training_text(s, t), max_length) for s, t in zip(stories, topics)]
    collate = PadCollator(tok.pad_token_id)
    total_nll, total_tokens = 0.0, 0
    model.eval()
    with torch.inference_mode():
        for i in range(0, len(examples), batch_size):
            batch = [{k: v for k, v in e.items() if k != "truncated"} for e in examples[i:i + batch_size]]
            b = {k: v.to(loaded.device) for k, v in collate(batch).items()}
            logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits.float()
            shift_logits, shift_labels = logits[:, :-1], b["labels"][:, 1:]
            nll = torch.nn.functional.cross_entropy(shift_logits.reshape(-1, shift_logits.size(-1)),
                                                    shift_labels.reshape(-1), ignore_index=-100, reduction="sum")
            total_nll += nll.item()
            total_tokens += int((shift_labels != -100).sum().item())
    n_chars = sum(len(" " + s.strip()) for s in stories)   # characters of the scored story text
    loss = total_nll / total_tokens
    return {"nll_nats": total_nll, "tokens": total_tokens, "chars": n_chars, "loss": loss,
            "perplexity": math.exp(loss), "bits_per_char": total_nll / (n_chars * math.log(2)),
            "tokens_per_char": total_tokens / n_chars}


# ----------------------------------------------------------------------------- text metrics
def ngrams(words: list[str], n: int) -> list[tuple]:
    return [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]


def repetition_metrics(text: str) -> dict:
    words = text.split()
    tri = ngrams(words, 3)
    counts = Counter(tri)
    repeated = sum(c - 1 for c in counts.values() if c > 1)
    return {
        "words": len(words),
        "distinct_1": len(set(words)) / len(words) if words else 0.0,
        "distinct_2": len(set(ngrams(words, 2))) / max(1, len(words) - 1) if len(words) > 1 else 0.0,
        "repeated_trigram_ratio": repeated / len(tri) if tri else 0.0,
    }


def arabic_share(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    return len(re.findall(r"[" + AR_LETTER + r"]", text)) / len(letters) if letters else 0.0


def _strip_al(w: str) -> str:
    for p in ("وال", "بال", "فال", "كال", "لل", "ال"):
        if w.startswith(p) and len(w) - len(p) >= 2:
            return w[len(p):]
    return w


def keyword_recall(prompt: str, generated: str) -> float | None:
    """Share of the prompt's content words that appear in the generated text (light normalisation)."""
    kws = {_strip_al(w) for w in content_words(prompt)}
    if not kws:
        return None
    gen = {_strip_al(w) for w in tokenize_words(generated)}
    hits = sum(1 for k in kws if any(k in g for g in gen))
    return hits / len(kws)


def ends_with_sentence(text: str) -> bool:
    return bool(re.search(r"[.!؟?][\"»]?\s*$", text.strip()))


class CopyDetector:
    """Share of generated word 8-grams that appear verbatim in the training stories."""

    def __init__(self, train_stories: list[str], n: int = 8):
        self.n = n
        self.grams = {g for s in train_stories for g in ngrams(tokenize_words(s), n)}

    def copy_rate(self, text: str) -> float:
        grams = ngrams(tokenize_words(text), self.n)
        return sum(g in self.grams for g in grams) / len(grams) if grams else 0.0


def text_metrics(prompt: str, generated: str, copy_detector: CopyDetector | None = None) -> dict:
    m = repetition_metrics(generated)
    m.update(arabic_share=arabic_share(generated), complete_ending=ends_with_sentence(generated),
             keyword_recall=keyword_recall(prompt, generated))
    if copy_detector is not None:
        m["train_8gram_copy_rate"] = copy_detector.copy_rate(generated)
    return m


# ----------------------------------------------------------------------------- prompt set
def evaluation_prompts() -> list[dict]:
    """10 hand-written topics + openings (first 25 words) of 10 held-out validation stories."""
    val = load_split("validation")
    prompts = [{"mode": "generate", "prompt": t, "source": "hand-written topic"} for t in TOPIC_PROMPTS]
    for _, row in val.head(N_CONTINUATION_PROMPTS).iterrows():
        opening = " ".join(row["cleaned_text"].split()[:CONTINUATION_WORDS])
        prompts.append({"mode": "continue", "prompt": opening, "source": f"validation story_id={row['story_id']}"})
    return prompts


def run_generations(generator, prompts: list[dict], settings, copy_detector: CopyDetector) -> list[dict]:
    rows = []
    for i, p in enumerate(prompts):
        s = type(settings)(**{**settings.as_dict(), "seed": EVAL_SEED + i})
        r = generator.generate(p["mode"], p["prompt"], s)
        scored = r.continuation  # metrics on the newly generated text only
        rows.append({**p, "model": generator.model_label, "seed": r.seed, "output": r.text,
                     "continuation": r.continuation, "new_tokens": r.new_tokens, "seconds": r.seconds,
                     "warnings": ";".join(r.warnings), **text_metrics(p["prompt"], scored, copy_detector)})
        print(f"  [{i + 1}/{len(prompts)}] {p['mode']:<8} {r.seconds:>6.1f}s  {r.continuation[:70]}")
    return rows


def summarise(rows: list[dict]) -> dict:
    import pandas as pd

    df = pd.DataFrame(rows)
    cols = ["words", "distinct_1", "distinct_2", "repeated_trigram_ratio", "arabic_share",
            "complete_ending", "keyword_recall", "train_8gram_copy_rate", "seconds"]
    out = {}
    for mode, g in df.groupby("mode"):
        out[mode] = {c: round(float(g[c].astype(float).mean()), 4) for c in cols if c in g and g[c].notna().any()}
    out["all"] = {c: round(float(df[c].astype(float).mean()), 4) for c in cols if c in df and df[c].notna().any()}
    return out


# ----------------------------------------------------------------------------- main
def run_evaluation(adapter_path="auto", include_baseline: bool = True, out_dir: Path = REPORT_DIR,
                   settings=None) -> dict:
    import gc

    import pandas as pd
    import torch
    from src.generate import GenerationSettings, StoryGenerator

    settings = settings or GenerationSettings()
    train_df, val_df = load_split("train"), load_split("validation")
    extractor = KeywordExtractor(train_df["cleaned_text"].tolist())
    val_stories = val_df["cleaned_text"].tolist()
    val_topics = assign_topics(val_stories, extractor, seed=43)   # same assignment as training's validation set
    copy_detector = CopyDetector(train_df["cleaned_text"].tolist())
    prompts = evaluation_prompts()

    results, all_rows = {"settings": settings.as_dict(), "n_val_stories": len(val_stories)}, []
    variants = [("baseline", None)] if include_baseline else []
    variants.append(("finetuned", adapter_path))
    for name, adapter in variants:
        print(f"== {name} ==")
        gen = StoryGenerator.load(adapter_path=adapter)
        if name == "finetuned" and not gen.loaded.is_finetuned:
            raise FileNotFoundError("No fine-tuned adapter found; train first (python -m src.train).")
        lik_fmt = story_nll(gen.loaded, val_stories, val_topics)           # training format
        lik_plain = story_nll(gen.loaded, val_stories, None)               # "القصة:" prefix only
        rows = run_generations(gen, prompts, settings, copy_detector)
        for r in rows:
            r["variant"] = name
        all_rows += rows
        results[name] = {"model_label": gen.model_label, "validation_likelihood": lik_fmt,
                         "validation_likelihood_story_prefix_only": lik_plain, "generation": summarise(rows)}
        del gen
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "evaluation_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(all_rows).to_csv(out_dir / "evaluation_generations.csv", index=False, encoding="utf-8-sig")
    print("saved", out_dir / "evaluation_results.json", "and evaluation_generations.csv")
    return results


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--adapter", default="auto")
    p.add_argument("--no-baseline", action="store_true")
    a = p.parse_args()
    run_evaluation(adapter_path=a.adapter, include_baseline=not a.no_baseline)


if __name__ == "__main__":
    main()
