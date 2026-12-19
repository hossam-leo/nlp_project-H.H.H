"""Repetition ablation: how much do the models repeat themselves WITHOUT the anti-repetition guards?

The main evaluation decodes with repetition_penalty=1.05 (first run: 1.15) and no_repeat_ngram_size=4, which make
repeated 3-grams almost impossible by construction. This script switches both guards off
(penalty 1.0, no n-gram block) and keeps everything else equal (same 10 topic prompts, seeds,
temperature, top-p), for the baseline and the fine-tuned model. Compare with the "generate"
rows of reports/evaluation_results.json (guards on).

    python scripts/repetition_ablation.py      ->  reports/repetition_ablation.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_preprocessing import load_split          # noqa: E402
from src.evaluation import (EVAL_SEED, CopyDetector, evaluation_prompts, run_generations,  # noqa: E402
                            summarise)
from src.generate import GenerationSettings, StoryGenerator  # noqa: E402


def main() -> None:
    prompts = [p for p in evaluation_prompts() if p["mode"] == "generate"]
    copy = CopyDetector(load_split("train")["cleaned_text"].tolist())
    out = {"note": "Guards OFF: repetition_penalty=1.0, no_repeat_ngram_size=0; other settings as in the main evaluation.",
           "eval_seed": EVAL_SEED, "n_prompts": len(prompts)}
    for key, adapter in (("baseline", None), ("finetuned", "auto")):
        gen = StoryGenerator.load(adapter_path=adapter)
        s = GenerationSettings(repetition_penalty=1.0, no_repeat_ngram_size=0)
        print(f"{gen.model_label} | guards off")
        out[f"{key}_guards_off"] = summarise(run_generations(gen, prompts, s, copy))["all"]
        del gen
        import torch
        torch.cuda.empty_cache()
    path = ROOT / "reports" / "repetition_ablation.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
