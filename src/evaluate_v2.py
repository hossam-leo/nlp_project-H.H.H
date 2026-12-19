"""Before/after evaluation: baseline (no fine-tuning) vs v1 adapter vs v2 adapter.

Same prompts, same seeds, same decoding settings for every model. Measures:

* Likelihood on the v2 validation narratives (no overlap with v1 or v2 training data):
  loss / perplexity / bits per character, with the v2 topic line and with "القصة:" only.
* Topic relevance, two ways:
  - keyword recall (surface: share of the topic's content words that appear in the story);
  - topic identification: a neutral judge (the *pretrained* base model, never fine-tuned) scores
    log P(story | "قصة عن <topic>:") for every candidate topic; the story counts as on-topic when
    its own topic ranks first. Reported as accuracy and mean rank (chance = 1/N_topics).
* Story completeness: model stopped by itself (EOS) and the text ends with a full sentence.
* Repetition and diversity: repeated 3-grams, distinct-1/2, corpus distinct-2 across all outputs.
* Science-tail rate: raw outputs that contain an appended science-fact template.
* Fluency proxy: judge perplexity of the generated story (lower = more natural to the base model;
  it also rewards bland text, so it is reported, not optimised).
* Copying: share of word 8-grams found verbatim in the v2 training narratives.
* Speed: seconds and tokens per second.

    python -m src.evaluate_v2                         # all three models, default settings
    python -m src.evaluate_v2 --models v2 --tag sweep_t07 --temperature 0.7
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path

import pandas as pd

from src.data_quality import find_tail_opener
from src.dataset_v2 import load_split_v2
from src.evaluation import CopyDetector, arabic_share, ends_with_sentence, keyword_recall, ngrams, repetition_metrics
from src.model_loader import PROJECT_ROOT, V1_ADAPTER_DIR, V2_ADAPTER_DIR
from src.prompting import TopicBuilder, assign_topics_v2

OUT_DIR = PROJECT_ROOT / "reports" / "v2"
EVAL_SEEDS = (1234, 5678)

# The 8 topics requested for the project + 8 further hand-written topics.
TOPIC_PROMPTS = [
    "رحلة إلى القمر", "قطة صغيرة تحب البحر", "الصداقة بين فيل وفأر", "النحلة والعسل",
    "المطر والغيوم", "ولد شجاع يخاف من الظلام", "شجرة التفاح في الحديقة", "الأمانة",
    "روبوت يتعلم الرسم", "سمكة ذهبية في حوض صغير", "أول يوم في المدرسة", "مزارع وبقرته",
    "الديناصورات", "رحلة بالقطار إلى الجبل", "الكذب", "عيد ميلاد الجدة",
]
# Hand-written openings + openings (first 20 words) of held-out v2 validation stories.
HANDWRITTEN_OPENINGS = [
    "كان سامي يحب الرسم كثيراً، وفي صباح أحد الأيام وجد علبة ألوان غريبة في حديقة منزله.",
    "في قرية صغيرة بجانب النهر، عاشت بطة بيضاء لا تحب السباحة.",
    "استيقظت ليلى مبكراً لأن اليوم هو يوم الرحلة المدرسية إلى حديقة الحيوانات.",
    "كان هناك أرنب سريع يسخر دائماً من السلحفاة البطيئة.",
]
N_VALIDATION_OPENINGS = 8
OPENING_WORDS = 20
JUDGE_TOPIC_TEMPLATE = "قصة قصيرة عن {topic}:\n"
JUDGE_NO_TOPIC = "قصة قصيرة:\n"


def evaluation_prompts() -> list[dict]:
    prompts = [{"mode": "generate", "prompt": t, "source": "requested topic" if i < 8 else "extra topic"}
               for i, t in enumerate(TOPIC_PROMPTS)]
    prompts += [{"mode": "continue", "prompt": o, "source": "hand-written opening"} for o in HANDWRITTEN_OPENINGS]
    val = load_split_v2("validation")
    for _, row in val.head(N_VALIDATION_OPENINGS).iterrows():
        prompts.append({"mode": "continue", "prompt": " ".join(row["cleaned_text"].split()[:OPENING_WORDS]),
                        "source": f"v2 validation story_id={row['story_id']}"})
    return prompts


def topic_familiarity(topic: str, train_texts: list[str]) -> int:
    """How many training narratives contain every content word of the topic (0 = unseen combination)."""
    from src.data_quality import strip_al
    from src.prompting import content_words
    words = [strip_al(w) for w in content_words(topic)]
    return sum(all(w in t for w in words) for t in train_texts) if words else 0


# ----------------------------------------------------------------------------- judge (base model)
class Judge:
    """The pretrained base model used as a neutral scorer (never fine-tuned)."""

    def __init__(self):
        from src.model_loader import load_model
        self.loaded = load_model(adapter_path=None)

    def nll(self, prefix: str, text: str) -> tuple[float, int]:
        import torch
        import torch.nn.functional as F
        tok, model = self.loaded.tokenizer, self.loaded.model
        p = tok(prefix, add_special_tokens=False)["input_ids"]
        s = tok(" " + text.strip() if not prefix.endswith("\n") else text.strip(), add_special_tokens=False)["input_ids"]
        ids = torch.tensor([p + s], device=self.loaded.device)
        with torch.inference_mode():
            hidden = model.get_decoder()(input_ids=ids).last_hidden_state[0, len(p) - 1:-1]
            logits = model.get_output_embeddings()(hidden).float()
            nll = F.cross_entropy(logits, ids[0, len(p):], reduction="sum").item()
        return nll, len(s)

    def topic_ranks(self, stories: list[str], true_topics: list[str], candidates: list[str]) -> list[int]:
        ranks = []
        for story, true in zip(stories, true_topics):
            if not story.strip():
                ranks.append(len(candidates))
                continue
            scores = {c: self.nll(JUDGE_TOPIC_TEMPLATE.format(topic=c), story)[0] for c in candidates}
            ordered = sorted(candidates, key=lambda c: scores[c])
            ranks.append(ordered.index(true) + 1)
        return ranks

    def perplexity(self, story: str) -> float | None:
        if not story.strip():
            return None
        nll, n = self.nll(JUDGE_NO_TOPIC, story)
        return math.exp(nll / max(1, n))


# ----------------------------------------------------------------------------- runs
def generate_all(generator, prompts, settings, seeds=EVAL_SEEDS) -> list[dict]:
    rows = []
    for i, p in enumerate(prompts):
        for seed in seeds:
            s = type(settings)(**{**settings.as_dict(), "seed": seed + i})
            r = generator.generate(p["mode"], p["prompt"], s)
            rows.append({**p, "seed": r.seed, "output": r.text, "continuation": r.continuation,
                         "raw_continuation": r.raw_continuation, "new_tokens": r.new_tokens,
                         "seconds": r.seconds, "stopped_by_eos": r.stopped_by_eos,
                         "warnings": ";".join(r.warnings), "science_subject": r.science_subject,
                         "science_fact": r.science_fact})
        print(f"  [{i + 1}/{len(prompts)}] {p['mode']:<8} {rows[-1]['continuation'][:60]}", flush=True)
    return rows


def score_rows(rows: list[dict], copy_detector: CopyDetector) -> None:
    for r in rows:
        text = r["continuation"]
        r.update(repetition_metrics(text))
        r["arabic_share"] = arabic_share(text)
        r["complete_ending"] = ends_with_sentence(text)
        r["keyword_recall"] = keyword_recall(r["prompt"], text) if r["mode"] == "generate" else None
        r["science_tail_in_raw"] = find_tail_opener(r["raw_continuation"]) >= 0
        r["train_8gram_copy_rate"] = copy_detector.copy_rate(text)
        r["tokens_per_second"] = r["new_tokens"] / r["seconds"] if r["seconds"] else None


def judge_rows(judge: Judge, rows: list[dict]) -> None:
    gen = [r for r in rows if r["mode"] == "generate"]
    ranks = judge.topic_ranks([r["continuation"] for r in gen], [r["prompt"] for r in gen], TOPIC_PROMPTS)
    for r, k in zip(gen, ranks):
        r["topic_rank"] = k
        r["topic_top1"] = k == 1
    for r in rows:
        r["judge_perplexity"] = judge.perplexity(r["continuation"])


def summarise(rows: list[dict]) -> dict:
    df = pd.DataFrame(rows)
    cols = ["words", "new_tokens", "distinct_1", "distinct_2", "repeated_trigram_ratio", "arabic_share",
            "complete_ending", "stopped_by_eos", "keyword_recall", "topic_top1", "topic_rank",
            "science_tail_in_raw", "judge_perplexity", "train_8gram_copy_rate", "seconds", "tokens_per_second"]
    out = {}
    for mode, g in list(df.groupby("mode")) + [("all", df)]:
        out[mode] = {c: round(float(g[c].dropna().astype(float).mean()), 4)
                     for c in cols if c in g and g[c].notna().any()}
        words = [w for t in g["continuation"] for w in ngrams(t.split(), 2)]
        out[mode]["corpus_distinct_2"] = round(len(set(words)) / max(1, len(words)), 4)
    if "source" in df:
        for src, g in df[df["mode"] == "generate"].groupby("source"):
            out[f"generate:{src}"] = {c: round(float(g[c].dropna().astype(float).mean()), 4)
                                      for c in ("keyword_recall", "topic_top1", "topic_rank") if c in g}
    return out


def likelihood(loaded, stories, topics) -> dict:
    from src.evaluation import story_nll
    return story_nll(loaded, stories, topics, max_length=256)


VARIANTS = {"baseline": None, "v1": V1_ADAPTER_DIR, "v2": V2_ADAPTER_DIR}


def run(models=("baseline", "v1", "v2"), settings=None, tag: str = "", with_likelihood: bool = True,
        out_dir: Path = OUT_DIR, seeds=EVAL_SEEDS, topics_only: bool = False) -> dict:
    import torch
    from src.generate import GenerationSettings, StoryGenerator

    settings = settings or GenerationSettings()
    train, val = load_split_v2("train"), load_split_v2("validation")
    copy = CopyDetector(train["cleaned_text"].tolist())
    prompts = evaluation_prompts()
    if topics_only:
        prompts = [p for p in prompts if p["mode"] == "generate"]
    val_stories = val["cleaned_text"].tolist()
    val_topics = assign_topics_v2(val_stories, TopicBuilder(train["cleaned_text"].tolist()), seed=43)

    results = {"settings": settings.as_dict(), "seeds": list(seeds), "n_prompts": len(prompts),
               "n_validation_stories": len(val_stories),
               "topic_familiarity": {t: topic_familiarity(t, train["cleaned_text"].tolist()) for t in TOPIC_PROMPTS}}
    all_rows = []
    for name in models:
        print(f"== {name} ==", flush=True)
        gen = StoryGenerator.load(adapter_path=VARIANTS.get(name, name))   # a name, or an adapter path
        entry = {"model_label": gen.model_label}
        if with_likelihood:
            entry["validation_likelihood_with_topic"] = likelihood(gen.loaded, val_stories, val_topics)
            entry["validation_likelihood_story_prefix_only"] = likelihood(gen.loaded, val_stories, None)
            print("  val loss", round(entry["validation_likelihood_with_topic"]["loss"], 4), flush=True)
        rows = generate_all(gen, prompts, settings, seeds)
        for r in rows:
            r["model"] = name
        all_rows += rows
        results[name] = entry
        del gen
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    score_rows(all_rows, copy)
    judge = Judge()
    judge_rows(judge, all_rows)
    del judge
    for name in models:
        results[name]["generation"] = summarise([r for r in all_rows if r["model"] == name])

    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{tag}" if tag else ""
    (out_dir / f"evaluation_results{suffix}.json").write_text(json.dumps(results, indent=2, ensure_ascii=False),
                                                              encoding="utf-8")
    pd.DataFrame(all_rows).to_csv(out_dir / f"evaluation_generations{suffix}.csv", index=False, encoding="utf-8-sig")
    print("saved", out_dir / f"evaluation_results{suffix}.json")
    return results


def main() -> None:
    from src.generate import GenerationSettings
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=["baseline", "v1", "v2"],
                   help="baseline, v1, v2 or adapter directories")
    p.add_argument("--seeds", type=int, nargs="+", default=list(EVAL_SEEDS))
    p.add_argument("--topics-only", action="store_true", help="only the topic prompts (fast ablations)")
    p.add_argument("--tag", default="")
    p.add_argument("--no-likelihood", action="store_true")
    for name, value in GenerationSettings().as_dict().items():
        if name == "seed":
            continue
        typ = (lambda v: v.lower() in ("1", "true", "yes")) if isinstance(value, bool) else type(value)
        p.add_argument(f"--{name.replace('_', '-')}", type=typ, default=value)
    a = p.parse_args()
    settings = GenerationSettings(**{k: getattr(a, k) for k in GenerationSettings().as_dict() if k != "seed"})
    run(a.models, settings, a.tag, not a.no_likelihood, seeds=tuple(a.seeds), topics_only=a.topics_only)


if __name__ == "__main__":
    main()
