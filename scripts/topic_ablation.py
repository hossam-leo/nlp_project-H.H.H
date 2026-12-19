"""Pilot ablation for topic conditioning (run BEFORE the full v2 training).

Three small LoRA runs on the same 2,000 v2 training narratives (1 epoch, identical settings),
differing only in the topic line:

    A  keywords / dropout 0.5   v1-style TF-IDF keywords (but from the narrative only)
    B  natural  / dropout 0.5   TopicBuilder phrases ("كلب كبير وقوي والشامبو")
    C  natural  / dropout 0.25  more topic-conditioned examples

Each pilot adapter is then evaluated with src.evaluate_v2 on the same prompts and seeds
(topic identification by the neutral judge, keyword recall, continuation quality).

    python scripts/topic_ablation.py            # ~1.5 h on a 4 GB GPU
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "topic_ablation"
PILOTS = {
    "A_keywords_d0.5": ["--topic-style", "keywords", "--topic-dropout", "0.5"],
    "B_natural_d0.5": ["--topic-style", "natural", "--topic-dropout", "0.5"],
    "C_natural_d0.25": ["--topic-style", "natural", "--topic-dropout", "0.25"],
}
COMMON = ["--limit-train", "2000", "--limit-val", "300", "--epochs", "1", "--batch-size", "1",
          "--grad-accum", "16", "--data-version", "v2"]


def main() -> None:
    EXP.mkdir(parents=True, exist_ok=True)
    for name, args in PILOTS.items():
        out = EXP / name
        if (out / "adapter_config.json").exists():
            print("skip (exists):", name)
            continue
        cmd = [sys.executable, "-m", "src.train", *COMMON, *args, "--output-dir", str(out),
               "--loss-figure", str(EXP / f"loss_{name}.png")]
        print(">>", " ".join(cmd), flush=True)
        with open(EXP / f"train_{name}.log", "w", encoding="utf-8") as log:
            subprocess.run(cmd, cwd=ROOT, check=True, stdout=log, stderr=subprocess.STDOUT)
    cmd = [sys.executable, "-m", "src.evaluate_v2", "--no-likelihood", "--tag", "topic_ablation",
           "--models", *[str(EXP / n) for n in PILOTS]]
    print(">>", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)
    summ = {n: json.loads((EXP / n / "training_summary.json").read_text(encoding="utf-8")) for n in PILOTS}
    (EXP / "pilot_training_summaries.json").write_text(json.dumps(
        {n: {k: s[k] for k in ("val_loss_before", "val_loss_after", "train_minutes", "global_steps", "data")}
         for n, s in summ.items()}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("done")


if __name__ == "__main__":
    main()
