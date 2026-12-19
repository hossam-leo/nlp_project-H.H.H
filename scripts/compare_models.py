"""Compare candidate pretrained decoder-only models on the project's own Arabic stories.

Measured (all on CPU, before any fine-tuning):
  * tokenizer fertility: tokens per word on the 2,250 training stories (lower = cheaper, longer context)
  * share of stories that fit in 384 tokens
  * zero-shot bits per character on the 250 validation stories (comparable across tokenizers)
  * generation speed and three sample continuations

Tokenizer-only candidates are compared on fertility without downloading their weights.

    python scripts/compare_models.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_preprocessing import load_split  # noqa: E402
from src.evaluation import story_nll  # noqa: E402
from src.model_loader import LoadedModel, PROJECT_ROOT  # noqa: E402

FULL_CANDIDATES = ["aubmindlab/aragpt2-base", "Qwen/Qwen3-0.6B-Base"]
TOKENIZER_ONLY = ["Qwen/Qwen2.5-0.5B", "bigscience/bloom-560m", "HuggingFaceTB/SmolLM2-360M"]
SAMPLE_PROMPTS = ["القصة: ذات مرة، كانت هناك قطة صغيرة تحب البحر.",
                  "القصة: في يوم من الأيام، ذهب ولد شجاع إلى الغابة",
                  "القصة: كان هناك فيل صغير يخاف من الظلام."]


def fertility(tokenizer, stories):
    tokens = [len(tokenizer(" " + s, add_special_tokens=False)["input_ids"]) for s in stories]
    words = sum(len(s.split()) for s in stories)
    tokens_sorted = sorted(tokens)
    return {"tokens_per_word": round(sum(tokens) / words, 3),
            "median_tokens_per_story": tokens_sorted[len(tokens) // 2],
            "max_tokens_per_story": tokens_sorted[-1],
            "share_fitting_384": round(sum(t <= 370 for t in tokens) / len(tokens), 4)}


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(0)
    train = load_split("train")["cleaned_text"].tolist()
    val = load_split("validation")["cleaned_text"].tolist()
    results = {}
    for name in TOKENIZER_ONLY:
        try:
            tok = AutoTokenizer.from_pretrained(name)
            results[name] = {"tokenizer_only": True, **fertility(tok, train)}
        except Exception as exc:
            results[name] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        print(name, results[name])

    for name in FULL_CANDIDATES:
        print("==", name)
        tok = AutoTokenizer.from_pretrained(name)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        t0 = time.time()
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()
        load_s = time.time() - t0
        n_params = sum(p.numel() for p in model.parameters())
        res = {"params": n_params, "load_seconds": round(load_s, 1), "eos_token": tok.eos_token,
               "vocab_size": len(tok), "max_positions": getattr(model.config, "max_position_embeddings", None)
               or getattr(model.config, "n_positions", None), **fertility(tok, train)}
        loaded = LoadedModel(model, tok, "cpu", name, None)
        t0 = time.time()
        lik = story_nll(loaded, val, None, max_length=1024, batch_size=8)
        res["val_zero_shot"] = {k: round(v, 4) if isinstance(v, float) else v for k, v in lik.items()}
        res["val_scoring_seconds"] = round(time.time() - t0, 1)
        samples, speeds = [], []
        for prompt in SAMPLE_PROMPTS:
            enc = tok(prompt, return_tensors="pt", add_special_tokens=False)
            torch.manual_seed(42)
            t0 = time.time()
            with torch.inference_mode():
                out = model.generate(**enc, do_sample=True, max_new_tokens=80, temperature=0.8, top_p=0.92,
                                     repetition_penalty=1.15, no_repeat_ngram_size=4,
                                     pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            n_new = out.shape[1] - enc["input_ids"].shape[1]
            speeds.append(n_new / (time.time() - t0))
            samples.append(tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True))
        res["cpu_tokens_per_second"] = round(sum(speeds) / len(speeds), 1)
        res["samples"] = [{"prompt": p, "output": s} for p, s in zip(SAMPLE_PROMPTS, samples)]
        results[name] = res
        print(json.dumps(res, ensure_ascii=False, indent=1))
        del model

    out = PROJECT_ROOT / "reports" / "model_selection_results.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    main()
