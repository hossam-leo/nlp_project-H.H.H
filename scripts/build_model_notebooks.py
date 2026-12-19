"""Builds notebooks/Model_Training.ipynb and notebooks/Model_Evaluation.ipynb.

    python scripts/build_model_notebooks.py
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]


def md(cells, s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(cells, s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


SETUP_MD = r'''
## 0. Setup: get the project code

The notebook uses the project's own modules in `src/` (the same code as the command line and the app). Pick **one** option:

| Where you run it | What to do |
|---|---|
| **Inside the project folder** (local Jupyter) | Nothing. The cell finds `src/` automatically |
| **Google Colab + Google Drive** | Upload the whole project folder to Drive, then set `DRIVE_PROJECT_DIR` below |
| **Google Colab, no Drive** | Run `python scripts/make_colab_bundle.py` locally and upload `colab_bundle.zip` when the cell asks |
'''

SETUP_CODE = r'''
import os, sys, subprocess, zipfile
from pathlib import Path

DRIVE_PROJECT_DIR = "/content/drive/MyDrive/Arabic_Story_Generation"   # used only in Colab + Drive
IN_COLAB = "google.colab" in sys.modules

def find_project_root():
    for p in (Path.cwd(), Path.cwd().parent):
        if (p / "src" / "generate.py").exists():
            return p
    return None

root = find_project_root()
if root is None and IN_COLAB:
    from google.colab import drive
    try:
        drive.mount("/content/drive")
        if (Path(DRIVE_PROJECT_DIR) / "src").exists():
            root = Path(DRIVE_PROJECT_DIR)
    except Exception as exc:
        print("Drive not used:", exc)
    if root is None:
        from google.colab import files
        print("Upload colab_bundle.zip (created with: python scripts/make_colab_bundle.py)")
        uploaded = files.upload()
        zipfile.ZipFile(next(iter(uploaded))).extractall("/content/Arabic_Story_Generation")
        root = Path("/content/Arabic_Story_Generation")
assert root is not None, "Project code (src/) not found - see the table above."
os.chdir(root)
sys.path.insert(0, str(root))
print("Project root:", root)
'''

INSTALL_CODE = r'''
# Colab already has torch; this installs only what is missing (pinned minimums in requirements.txt).
REQUIRED = {"transformers": "transformers>=4.51", "peft": "peft>=0.13", "accelerate": "accelerate>=1.0",
            "datasets": "datasets", "pandas": "pandas", "matplotlib": "matplotlib"}
import importlib.util
missing = [pkg for mod, pkg in REQUIRED.items() if importlib.util.find_spec(mod) is None]
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])

import torch, transformers, peft
print("torch", torch.__version__, "| transformers", transformers.__version__, "| peft", peft.__version__)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU only - training will be slow)")
'''

DATA_CODE = r'''
# v2 data (data/v2/*.csv) is built from ALL 30,000 raw stories by src/dataset_v2.py. The CSVs are
# shipped with the project/bundle; rebuild only if missing. NOTE: the exact split depends on
# data/v2/narrative_perplexity.csv (base-model fluency flag, ~1 h on a GPU via
# scripts/score_perplexity.py); without it the build still works but REVIEW-s slightly fewer stories.
from src.dataset_v2 import V2_DIR, load_split_v2
if not (V2_DIR / "train.csv").exists():
    subprocess.check_call([sys.executable, "-m", "src.dataset_v2"])
train_df, val_df = load_split_v2("train"), load_split_v2("validation")
print(f"train: {len(train_df):,} narratives | validation: {len(val_df):,} narratives")
train_df[["story_id", "cleaned_text", "science_subject"]].head(3)
'''


def training_notebook():
    c = []
    md(c, r'''
# Arabic Short Story Generation: Model Fine-Tuning (v2)

**Goal:** fine-tune a pretrained decoder-only language model so that it writes short Arabic stories, either from a **topic** or by **continuing** a story beginning.

| Item | Choice |
|---|---|
| Base model | [`Qwen/Qwen3-0.6B-Base`](https://huggingface.co/Qwen/Qwen3-0.6B-Base): 0.6B parameters, Apache-2.0, multilingual (incl. Arabic). See `reports/model_selection.md` |
| Technique | Causal language modeling with **LoRA** (PEFT): ~1.7% of the weights are trained |
| Data (v2) | 12,000 quality-checked narratives from the full 30,000-story dataset (`reports/v2/dataset_inspection_report.md`) |
| Hardware | Any CUDA GPU. Colab T4: *Runtime → Change runtime type → T4 GPU*. 4 GB GPUs: batch 1 × 16 |

**What changed from v1 (see `reports/v2/project_audit_report.md`):** every raw story ends with an unrelated, templated science fact; v2 trains on the **narrative only** and uses **natural topic phrases** built from the narrative instead of TF-IDF keywords of the whole text.

**Outputs:** `models/arabic-story-qwen3-lora-v2/` (adapter, tokenizer, `training_summary.json`, `log_history.json`) and `reports/figures/training_loss.png`.
''')
    md(c, SETUP_MD)
    code(c, SETUP_CODE)
    md(c, "### 0.1 Packages and GPU check")
    code(c, INSTALL_CODE)
    md(c, "## 1. Data\nThe `cleaned_text` column is the story narrative with the appended science fact removed (the fact is kept in `science_subject` / `science_fact`).")
    code(c, DATA_CODE)
    md(c, r'''
## 2. How the stories are turned into training examples

```
الموضوع: كلب كبير وقوي والشامبو        ← topic line for a share of the stories (topic dropout)
القصة: ذات مرة كان هناك كلب كبير وقوي يدعى ماكس ...<EOS>
```

- **Topic line:** the dataset has no topic labels. `TopicBuilder` derives one from the narrative only: the character introduced by the opening sentence and/or definite nouns the story repeats (names excluded), in the forms users type («قطة صغيرة»، «النحلة والعسل»). Stories without a topic line teach the same model to *continue* a story.
- **Loss masking:** the prompt part gets label `-100`; only story tokens and EOS are learned.
- **EOS** is appended so the model learns where a story ends.
- **Truncation:** `max_length = 256`; the next cell shows that no example is truncated.
''')
    code(c, r'''
import numpy as np
from src.model_loader import load_tokenizer, DEFAULT_BASE_MODEL
from src.prompting import build_training_text
from src.train import TrainConfig, encode_example, make_topics

cfg = TrainConfig()
tok = load_tokenizer(DEFAULT_BASE_MODEL)
print("EOS:", repr(tok.eos_token), "| PAD:", repr(tok.pad_token))
stories = train_df["cleaned_text"].tolist()
topics = make_topics(cfg, stories, stories[:500], seed=cfg.seed)
for s, t in list(zip(stories, topics))[:6]:
    print(f"topic: {t!s:<35} | story: {s[:70]}...")
ex = [encode_example(tok, *build_training_text(s, t), cfg.max_length) for s, t in zip(stories[:500], topics)]
lengths = [len(e["input_ids"]) for e in ex]
print(f"tokens per example (first 500): median {np.median(lengths):.0f}, max {max(lengths)}, "
      f"truncated {sum(e['truncated'] for e in ex)}")
''')
    md(c, r'''
## 3. Training configuration

The values are printed from `TrainConfig` (single source of truth). Why they were chosen:

| Setting | Why |
|---|---|
| LoRA r=16, α=32, dropout 0.05, all attention + MLP projections | standard, stable for small models; kept from v1 |
| lr 2e-4, cosine, 5% warm-up | typical for LoRA; kept from v1 |
| 2 epochs, evaluation every half epoch, best checkpoint kept, early stopping | 4.8× more data than v1, whose 3rd epoch barely helped |
| topic style / dropout | chosen by the pilot ablation in `reports/v2/evaluation_report.md` §3 |
| batch 8 × 2 (T4) or 1 × 16 (4 GB GPU) | same effective batch of 16 |
| chunked cross-entropy, padding to ×32 | exact same loss with much lower memory (fits 4 GB) |
''')
    code(c, r'''
from dataclasses import asdict
import torch
if torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 8e9:
    cfg.batch_size, cfg.grad_accum = 1, 16          # small GPU
else:
    cfg.batch_size, cfg.grad_accum = 8, 2
print(asdict(cfg))
''')
    md(c, "## 4. Fine-tune\nTime: about 3–4 h on a 4 GB Quadro P620 (measured, see `training_summary.json`); much less on a T4.")
    code(c, r'''
from src.train import train
summary = train(cfg)
''')
    md(c, "## 5. Training and validation loss")
    code(c, r'''
import json, pandas as pd
from IPython.display import Image, display
display(Image("reports/figures/training_loss.png"))
hist = pd.DataFrame(json.load(open(f"{cfg.output_dir}/log_history.json")))
display(hist[[c for c in ["epoch", "step", "loss", "eval_loss"] if c in hist]].dropna(how="all", subset=[c for c in ["loss", "eval_loss"] if c in hist]))
print(f"validation loss: {summary['val_loss_before']} (pretrained) -> {summary['val_loss_after']} (fine-tuned)")
''')
    md(c, "## 6. Quick check: generate with the fine-tuned model")
    code(c, r'''
from src.generate import StoryGenerator, GenerationSettings
gen = StoryGenerator.load(cfg.output_dir)
print(gen.model_label, "\n")
for topic in ["قطة صغيرة تحب البحر", "النحلة والعسل"]:
    r = gen.generate_story(topic, GenerationSettings(seed=1))
    print(f"[{topic}]\n{r.text}")
    if r.science_fact:
        print(f"  🔬 {r.science_subject}: {r.science_fact}")
    print()
r = gen.continue_story("ذات مرة، كان هناك ولد صغير يحب النجوم.", GenerationSettings(seed=1))
print("[continuation]\n" + r.text)
''')
    md(c, "## 7. (Colab) Download the trained adapter\nExtract the zip into the project's `models/` folder so that `models/arabic-story-qwen3-lora-v2/adapter_config.json` exists; the app then uses it automatically.")
    code(c, r'''
import shutil
archive = shutil.make_archive("arabic-story-qwen3-lora-v2", "zip", root_dir="models",
                              base_dir="arabic-story-qwen3-lora-v2")
print("created", archive)
if IN_COLAB:
    from google.colab import files
    files.download(archive)
''')
    return c


def evaluation_notebook():
    c = []
    md(c, r'''
# Arabic Short Story Generation: Model Evaluation (baseline vs v1 vs v2)

Three models, **same prompts, same seeds, same decoding settings**:

| Model | What it is |
|---|---|
| baseline | `Qwen/Qwen3-0.6B-Base`, not fine-tuned |
| v1 | LoRA on 2,500 raw stories (incl. the appended science facts), TF-IDF keyword topics |
| v2 | LoRA on 12,000 quality-checked narratives (science tail removed), natural topic phrases |

There is no single correct story for a prompt, so **BLEU is not used**. Metrics (all implemented in `src/evaluate_v2.py`):

1. **Likelihood** on the 1,200 held-out v2 validation narratives (none of them seen by v1 or v2): loss, perplexity, bits/char.
2. **Topic relevance:** keyword recall (surface) and **topic identification** — the *untuned* base model acts as a neutral judge and must pick the story's topic out of all 16 topics (chance = 1/16).
3. **Completeness:** stopped by itself (EOS), ends with a full sentence.
4. **Science-tail rate:** raw outputs that end with an appended science-fact template.
5. **Repetition / diversity:** repeated 3-grams, distinct-1/2, corpus distinct-2.
6. **Fluency proxy:** judge perplexity (rewards bland text too — reported, not optimised).
7. **Copying:** 8-gram overlap with the v2 training narratives. **Speed:** seconds, tokens/s.

The manual reading and the interpretation are in `reports/v2/evaluation_report.md`.
''')
    md(c, SETUP_MD)
    code(c, SETUP_CODE)
    code(c, INSTALL_CODE)
    code(c, DATA_CODE)
    md(c, "## 1. Run (or load) the evaluation\nA full run generates 3 × 56 stories and scores 1,200 validation stories per model: about 1 h on a 4 GB GPU. `RERUN = False` loads the saved results.")
    code(c, r'''
import json
from src.evaluate_v2 import OUT_DIR, run
RERUN = False
path = OUT_DIR / "evaluation_results.json"
results = run() if RERUN or not path.exists() else json.loads(path.read_text(encoding="utf-8"))
models = [m for m in ("baseline", "v1", "v2") if m in results]
''')
    md(c, "## 2. Likelihood on held-out narratives")
    code(c, r'''
import pandas as pd
rows = []
for m in models:
    for key, fmt in [("validation_likelihood_with_topic", "with v2 topic line"), ("validation_likelihood_story_prefix_only", "story prefix only")]:
        if key in results[m]:
            r = results[m][key]
            rows.append({"model": m, "format": fmt, "loss": round(r["loss"], 4), "perplexity": round(r["perplexity"], 3),
                         "bits/char": round(r["bits_per_char"], 4)})
pd.DataFrame(rows)
''')
    md(c, "## 3. Generation metrics")
    code(c, r'''
cols = ["topic_top1", "topic_rank", "keyword_recall", "stopped_by_eos", "complete_ending", "science_tail_in_raw",
        "repeated_trigram_ratio", "distinct_2", "corpus_distinct_2", "judge_perplexity", "train_8gram_copy_rate",
        "words", "seconds", "tokens_per_second"]
table = [{"model": m, "mode": mode, **{c: results[m]["generation"][mode].get(c) for c in cols}}
         for m in models for mode in ("generate", "continue")]
pd.DataFrame(table).round(3)
''')
    md(c, "## 4. Examples (same prompt and seed)")
    code(c, r'''
gens = pd.read_csv(OUT_DIR / "evaluation_generations.csv", encoding="utf-8-sig")
first_seed = gens.groupby("prompt")["seed"].transform("min") == gens["seed"]
for prompt, g in list(gens[first_seed].groupby("prompt", sort=False))[:10]:
    print("=" * 100, f"\n[{g['mode'].iloc[0]}] {prompt}")
    for _, r in g.iterrows():
        print(f"\n--- {r['model']}\n{r['continuation']}")
''')
    md(c, "## 5. Interpretation\nSee **`reports/v2/evaluation_report.md`** (results, decoding study, topic ablation, manual reading, limitations).")
    return c


def write(cells, name):
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                      "language_info": {"name": "python"}, "accelerator": "GPU",
                      "colab": {"provenance": [], "gpuType": "T4"}}
    path = ROOT / "notebooks" / name
    nbf.write(nb, path)
    print("wrote", path, len(cells), "cells")


if __name__ == "__main__":
    write(training_notebook(), "Model_Training.ipynb")
    write(evaluation_notebook(), "Model_Evaluation.ipynb")
