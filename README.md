# 📖 Arabic Short Story Generator

**Project 5: Arabic Short Story Generation.** An end-to-end NLP project that fine-tunes a pretrained GPT-style language model to **write new short Arabic stories from a topic** or **continue a story** from its opening lines, served through an Arabic (RTL) web application.

| | |
|---|---|
| Dataset | [`AtheerSky/ArabicSci_Story`](https://huggingface.co/datasets/AtheerSky/ArabicSci_Story): 30,000 Arabic children's stories with science-fact endings |
| Base model | [`Qwen/Qwen3-0.6B-Base`](https://huggingface.co/Qwen/Qwen3-0.6B-Base): decoder-only, 0.6B parameters, Apache-2.0 |
| Technique | Causal language modeling with **LoRA** (PEFT), Hugging Face Transformers |
| App | Gradio, Arabic right-to-left interface, two modes, generation controls |

> All numbers in this README come from actual runs in this repository. v1 was fine-tuned on the local GPU (NVIDIA Quadro P620, 4 GB). v2, the current model, was fine-tuned on a Kaggle Tesla T4. `notebooks/Model_Training.ipynb` runs the same training on a Colab or Kaggle GPU.

## ⭐ Current version: v2 (audit and repair)
Sections 3–6 below describe **v1**, kept for reference. v2 fixed the problems found in a full audit of v1. Full write-ups:
- [`reports/v2/project_audit_report.md`](reports/v2/project_audit_report.md): root causes and fixes
- [`reports/v2/dataset_inspection_report.md`](reports/v2/dataset_inspection_report.md): the 30k dataset and the KEEP/REVIEW/REMOVE filter
- [`reports/v2/dataset_selection.md`](reports/v2/dataset_selection.md): why 12,000 stories
- [`reports/v2/evaluation_report.md`](reports/v2/evaluation_report.md): all results

**Main finding.** Every one of the 30,000 stories ends with a science fact from one of 15 templates, and the fact's subject is unrelated to the story (it matches in only 0.46% of stories). v1 learned to append that tail, and its TF-IDF topics were often taken from it.

**What v2 does differently:**
- **Data:** 12,000 stories, 10,800 train and 1,200 validation, filtered by quality.
  - Each story's narrative and science tail are separated exactly, and the model trains on the narrative only.
  - No story text is rewritten.
  - The validation stories share no story with v1's training set.
- **Topics:** natural topics in the form users actually type («قطة صغيرة», «المرآة، المقص»), taken from the narrative, with no character names.
- **Science facts:** a fact is shown in a separate box, verbatim from the dataset, and only when its subject matches the topic or story.

| (held-out v2 validation, 1,200 stories) | Base model | v1 | **v2** |
|---|---:|---:|---:|
| Perplexity | 14.08 | 6.97 | **5.16** |
| Unrelated science tail in raw output | 0% | 97% | **0%** |
| Topic ranked 1st of 16 by a judge model (v1 vs v2: same genre and judge)* | 91%* | 66% | **81%** |
| Topic keyword recall | 0.41 | 0.45 | **0.58** |
| Story ended by itself (EOS) | 19% | 100% | **100%** |
| Seconds per story (T4) | 8.9 | 7.6 | **5.1** |

\*The judge is the base model itself, which favours its own text. The base model's output is essays and Q&A, not stories; see the evaluation report §4.

v2 commands:

| Step | Command |
|---|---|
| Build the v2 data (needs `data/v2/narrative_perplexity.csv` from `scripts/score_perplexity.py`). This also re-creates `data/v2/all_stories_classified.csv` (74 MB, not in the repository) | `python -m src.dataset_v2` |
| Train v2 (16 GB GPU; on a 4 GB GPU add `--batch-size 1 --grad-accum 16`) | `python -m src.train --batch-size 8 --grad-accum 2` |
| Topic-conditioning ablation / decoding sweep | `python scripts/topic_ablation.py` · `python scripts/decoding_sweep.py` |
| Evaluate base, v1 and v2 | `python -m src.evaluate_v2` |
| App (uses v2 automatically when `models/arabic-story-qwen3-lora-v2/` exists) | `python -m app.app` |

**Running on Kaggle:**
1. Upload `colab_bundle.zip` (from `python scripts/make_colab_bundle.py`) as a dataset.
2. Run `pip uninstall -y torchao` first. Kaggle's old torchao breaks peft ≥ 0.21.
3. Run the commands above. Our run took 0.5 + 46 + 87 + 30 + 24 min (smoke test, ablation, training, sweep, evaluation); the logs are in `logs/kaggle/`.

---

## Contents
1. [Problem statement](#1-problem-statement)
2. [Project structure](#2-project-structure)
3. [Dataset and preprocessing](#3-dataset-and-preprocessing)
4. [Model selection](#4-model-selection)
5. [Fine-tuning](#5-fine-tuning)
6. [Evaluation](#6-evaluation)
7. [The application](#7-the-application)
8. [Installation and commands](#8-installation-and-commands)
9. [Testing](#9-testing)
10. [Limitations and future work](#10-limitations-and-future-work)

---

## 1. Problem statement
Given **a topic** (e.g. «قطة صغيرة تحب البحر») or **the opening of a story**, generate a short, coherent story in Modern Standard Arabic that stays relevant to the input.

Writing from scratch requires a model that already knows Arabic, so we **fine-tune a pretrained causal language model**; training a GPT from scratch is out of scope. The model then learns the style and structure of short children's stories from the dataset.

## 2. Project structure
```
nlp_task/                         (project root)
├── data/
│   ├── raw/                      raw snapshot of all 30,000 stories
│   ├── processed/                v1: Cleaned_Arabic_Stories.csv, train.csv, validation.csv
│   └── v2/                       v2: classified/removed/review stories, train/validation, science_facts.csv
├── notebooks/
│   ├── Data_Preprocessing.ipynb  Phase 1-7 data pipeline + EDA (Colab-ready, executed)
│   ├── Model_Training.ipynb      LoRA fine-tuning (Colab GPU-ready)
│   └── Model_Evaluation.ipynb    Baseline vs fine-tuned evaluation (executed)
├── src/
│   ├── data_preprocessing.py     cleaning rules R01-R15, dedup, sampling, splitting (= notebook)
│   ├── prompting.py              prompt format + TF-IDF topic keywords
│   ├── model_loader.py           base model / LoRA adapter / tokenizer loading
│   ├── train.py                  fine-tuning (CLI + used by the training notebook)
│   ├── generate.py               StoryGenerator: validation, sampling controls, post-processing
│   ├── evaluation.py             v1 evaluation: perplexity, bits/char, generation-quality metrics
│   ├── data_quality.py           v2: science-tail split, quality signals, KEEP/REVIEW/REMOVE, MinHash
│   ├── dataset_v2.py             v2: audit of all 30k stories, selection and split
│   ├── science_facts.py          v2: topic-matched verbatim science facts
│   └── evaluate_v2.py            v2: base vs v1 vs v2 evaluation with a topic judge
├── app/app.py                    Gradio web application
├── models/                       fine-tuned LoRA adapters v1 and v2 (see models/README.md)
├── experiments/topic_ablation/   v2 topic-conditioning pilot adapters and logs (Kaggle)
├── logs/kaggle/                  logs of the Kaggle v2 run
├── backups/                      full backup of v1 before the audit (git-ignored)
├── tests/                        pytest suite
├── scripts/                      model comparison, notebook builders, Colab bundle
├── eda_plots/                    9 EDA charts
├── reports/                      v1: evaluation_report.md, model_selection.md, figures/ · v2: reports/v2/
├── requirements.txt
└── .gitignore
```

## 3. Dataset and preprocessing
Full details: [`reports/data_preparation_README.md`](reports/data_preparation_README.md) and `notebooks/Data_Preprocessing.ipynb`.

| Stage | Rows |
|---|---:|
| Raw Hugging Face `train` split (one column: `text`) | 30,000 |
| After removing empty records and exact duplicates | 30,000 |
| After cleaning (non-empty, unique by normalized key) | 30,000 |
| Reproducible sample (`random_state=42`) | 2,500 |
| **Train / validation** (90/10, `random_state=42`, no overlap) | **2,250 / 250** |

- **Stories** are 47–106 words long (median 86) and 263–574 characters (median 482). Each is a simple story followed by a science-fact ending.
- **Cleaning is conservative and documented rule by rule (R01–R15).** It keeps diacritics, digits, quotation marks, «النهاية» and the science-fact sections. It removes tatweel (rejoining «لـ تيمي» → «لتيمي») and translation artifacts, and fixes punctuation spacing.
- **It is checked story by story:** quotes, digits, diacritics and letters are verified to be preserved.
- **What is deliberately not done:** stemming, lemmatization, stopword removal and letter normalization. They would hurt *generation*.
- **The notebook and `src/data_preprocessing.py` produce byte-identical CSVs** (verified by a test).

## 4. Model selection
Full comparison: [`reports/model_selection.md`](reports/model_selection.md).

Both finalists were measured on our own validation stories before fine-tuning:

| | AraGPT2-base | **Qwen3-0.6B-Base** |
|---|---:|---:|
| Bits per character (lower is better; comparable across tokenizers) | 2.338 | **1.603** |
| Tokens per Arabic word | **1.52** | 2.21 |
| License | not stated | **Apache-2.0** |
| Parameters | 135 M | 596 M |

Other candidates were ruled out:
- **Jais-590m** needs remote code.
- **BLOOM-560m** has RAIL use restrictions.
- **Qwen3.5-0.8B** is multimodal.
- **Gemma-3-270m** is gated.
- **SmolLM2** needs 5.4 tokens per Arabic word.

Qwen3-0.6B-Base gives the best Arabic modelling and has a clear license. It is trainable on a free Colab T4, and even on the local 4 GB GPU with LoRA.

## 5. Fine-tuning
Code: `src/train.py`, run directly or through `notebooks/Model_Training.ipynb`.

**Training format.** The app needs a "write about a topic" mode, but the dataset has no topic labels. Each story's 3 most distinctive words (TF-IDF fitted on the training set) therefore serve as its topic:
```
الموضوع: الضفدع، للمستنقع، والطاقة        ← kept for 50% of stories (topic mode)
القصة: كان هناك ولد صغير يدعى هاري ...<EOS>  ← the other 50% have only this line (continuation mode)
```
- **Causal LM loss on the story tokens only.** The prompt part is masked with `-100`.
- **EOS** is appended so the model learns where a story ends.
- **Right padding**, with the pad token masked out.
- **`max_length` 384 tokens.** No story is truncated: the longest is 241 tokens.

| Setting | Value |
|---|---|
| LoRA | r=16, alpha=32, dropout 0.05, all attention and MLP projections: **10.1 M trainable params (1.67%)** |
| Optimisation | AdamW, lr 2e-4, cosine schedule, 5% warm-up, 3 epochs, effective batch 16 |
| Model selection | Validation loss every epoch; the best checkpoint is kept |
| Reproducibility | `seed=42` for data order, topic assignment and LoRA initialisation |
| Memory savings | Exact chunked cross-entropy (no full 151,936-word logits), padding to multiples of 32 |
| Hardware used | NVIDIA Quadro P620 (4 GB, fp32), micro-batch 1 × 16 accumulation steps, 423 optimizer steps, **111.6 min** |

**Results** (from `models/arabic-story-qwen3-lora/training_summary.json`, 250 validation stories):

| | Before fine-tuning | After 3 epochs |
|---|---:|---:|
| Validation loss (story tokens) | 2.781 | **1.342** |
| Validation perplexity | 16.13 | **3.83** |

Validation loss was 1.465 after epoch 1, 1.350 after epoch 2 and 1.342 after epoch 3. Epoch 3 was best and is the saved adapter. The training loss ended at ~1.2, so the train/validation gap stayed small (0.1–0.15).

![Training loss](reports/figures/training_loss.png)

## 6. Evaluation
Full report: [`reports/evaluation_report.md`](reports/evaluation_report.md). Code: `src/evaluation.py` and `notebooks/Model_Evaluation.ipynb`.

The baseline is the same base model without the adapter. Both are evaluated with the same prompts, seeds and sampling settings. BLEU is **not** used, because a story has no single correct reference.

**Likelihood on the 250 held-out validation stories**

| | Baseline | **Fine-tuned** |
|---|---:|---:|
| Perplexity | 15.98 | **3.85** |
| Bits per character | 1.577 | **0.768** |

**Generation:** 20 fixed prompts (10 topics + 10 story openings), one sample per prompt and model.

| | Baseline | **Fine-tuned** |
|---|---:|---:|
| Topic keyword recall (relevance, topic mode) | 0.34 | **0.65** |
| Stopped by itself, a complete story (end-of-story token) | 0 / 20 | **18 / 20** |
| Has the dataset's science-fact ending | 0 / 20 | 19 / 20 |
| Repeated 3-grams **with the repetition guards off** (10 topic prompts) | 18.6% | **1.7%** |
| Training 8-gram copy rate (real validation stories: 0.177) | 0.000 | 0.193 |

**Main findings**
- **The fine-tuned model writes in the dataset's genre:** a short children's story with a science-fact ending, and it stops on its own.
- **The baseline does not:** it produces fluent-looking but off-genre text (news, blog, Q&A) and never finishes.
- **No wholesale memorisation:** the copy rate matches the dataset's own formulaic overlap.
- **Weaknesses:** grammatical agreement errors, thin or drifting plots, and science facts that are wrong in about 1 in 3 endings (6 of 19).
- **Who judged that:** the AI assistant that built the project, in a manual reading that the report labels as such. It is not a panel of human raters.

**Decoding study.** The repetition penalty also counts the prompt's own words, so the first setting (1.15) suppressed the topic words: keyword recall was 0.34. Lowering it to 1.05 raised recall to 0.65 with no repetition. Foreign-script tokens are blocked because they never occur in the training data. Both changes are now the defaults, and the final evaluation uses them.

![Generation metrics](reports/figures/generation_metrics.png)

## 7. The application
`app/app.py` is built with **Gradio**. It was chosen over Streamlit because it is designed for model demos:
- loading indicators for each request
- a request queue for a slow model
- toast-style error messages
- the model stays loaded between clicks (Streamlit re-runs the whole script)
- `share=True` works from Colab, and the app deploys directly to Hugging Face Spaces

Features:
- Arabic **right-to-left** interface, titled *Arabic Short Story Generator / مولّد القصص العربية القصيرة*
- Two modes: **✨ توليد قصة جديدة** (generate a new story from a topic) and **✍️ إكمال قصة** (continue a story)
- **Generation settings:** max new tokens, temperature, top-p, repetition penalty, and an optional fixed seed
- **🔄 Regenerate** (same prompt, new seed), **Clear**, and clickable examples
- **Loading indicator** while generating
- **Clear error messages** for empty, too-long or non-Arabic prompts and out-of-range settings
- A **badge** showing whether the fine-tuned model or the baseline is loaded. The app never presents baseline output as fine-tuned output.

**Decoding safeguards in `src/generate.py`**, measured in the evaluation report:
- **No repeated 4-grams**, and a mild repetition penalty (1.05). Higher penalties suppressed the topic words.
- **Foreign-script tokens are blocked.** 135k Latin, CJK, Cyrillic and other tokens that never occur in the training data are suppressed, so stray English or Chinese fragments cannot appear.
- **An unfinished last sentence is trimmed,** and format markers are never shown.

The real app with the fine-tuned model, a topic prompt and its generated story (197 new tokens in 11.7 s on the P620):

![App screenshot](reports/figures/app_generate.jpg)

## 8. Installation and commands
All commands run from the project root.

### 8.1 Install
```bash
python -m venv .venv
.venv\Scripts\activate                 # Windows   (macOS/Linux: source .venv/bin/activate)

# PyTorch first. NVIDIA GPU (the CUDA 12.6 build also supports older GPUs such as Pascal):
pip install torch --index-url https://download.pytorch.org/whl/cu126
#   or CPU only:  pip install torch --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt
```

### 8.2 Run everything
| Step | Command |
|---|---|
| 1. Data preparation (CSV files) | `python -m src.data_preprocessing` |
| 1b. Same, as the executed notebook with EDA | `jupyter nbconvert --to notebook --execute --inplace notebooks/Data_Preprocessing.ipynb` |
| 2. Model comparison (optional) | `python scripts/compare_models.py` |
| 3. Fine-tuning, local GPU with 4 GB (what we ran, ~1 h 50 min) | `python -m src.train --batch-size 1 --grad-accum 16` |
| 3b. Fine-tuning, GPU with 16 GB or more (e.g. Colab T4) | `python -m src.train` |
| 3c. Quick smoke test (a few steps) | `python -m src.train --max-steps 3 --limit-train 16 --limit-val 8 --output-dir models/smoke_test` |
| 4. Evaluation (baseline vs fine-tuned) | `python -m src.evaluation` (or run `notebooks/Model_Evaluation.ipynb`) |
| 4b. Repetition / decoding-settings study (optional) | `python scripts/repetition_ablation.py` |
| 5. Generate from the command line | `python -m src.generate --mode generate --prompt "قطة صغيرة تحب البحر" --seed 1` |
| 6. Web application | `python -m app.app` → http://127.0.0.1:7860 |
| 7. Tests | `python -m pytest` (fast subset: `python -m pytest -m "not model and not network"`) |

### 8.3 Google Colab (GPU training)
1. Locally, run `python scripts/make_colab_bundle.py`. It creates `colab_bundle.zip` (code + processed data, a few MB). Alternatively, copy the project folder to Google Drive.
2. Open `notebooks/Model_Training.ipynb` in Colab and choose *Runtime → Change runtime type → T4 GPU*. Then run all cells. The first cell asks for the zip (or mounts Drive).
3. Download `arabic-story-qwen3-lora.zip` from the last cell and extract it into `models/`.
4. Run the app with `python -m app.app`, or in Colab with `!python -m app.app --share`.

### 8.4 Use the generator in Python
```python
from src.generate import StoryGenerator, GenerationSettings
gen = StoryGenerator.load()                    # fine-tuned adapter if present, else the baseline
print(gen.generate_story("رحلة إلى القمر", GenerationSettings(seed=1)).text)
print(gen.continue_story("ذات مرة، كان هناك ولد صغير يحب النجوم.").text)
```

## 9. Testing
`tests/` holds **91 tests** (`pytest`):

| File | Covers |
|---|---|
| `test_data.py` | CSV loading, BOM encoding, split sizes, no cross-split duplicates. **network:** the HF dataset download, and the module reproducing the notebook's CSVs exactly |
| `test_preprocessing.py` | Every cleaning rule, idempotence on real data, preservation of diacritics and quotes, the dedup key |
| `test_tokenization.py` | Prompt format, TF-IDF topics, Arabic tokenizer round-trip, label masking, EOS, truncation, padding collator, all stories fitting in `max_length`, and that the memory-saving chunked loss equals the standard loss and gradients |
| `test_model_loading.py` | Device and dtype selection, missing-adapter errors. **model:** real baseline and fine-tuned loading |
| `test_generation.py` | Empty, invalid, non-Arabic and too-long prompts; prompt-injection markers; settings validation; post-processing; the foreign-script block list (never EOS, never a token the data uses). **model:** real generation, seed reproducibility, fine-tuned output quality, no foreign script |
| `test_app.py` | UI handlers, error handling, HTML escaping, model badge, and an end-to-end test that launches the Gradio server and calls it over HTTP |

The interface tests use a clearly labelled **mock generator** (`tests/conftest.py`), so the UI can be tested without loading the model. Mock text is used only inside these tests and is never shown as a model result.

v2 added `test_v2_pipeline.py`, which covers tail splitting, quality classes, MinHash, topics, fact matching and the absence of split leakage.

Result of the last full run (`python -m pytest`, local P620 GPU, with the v2 adapter loaded by default):
```
110 passed in 150.75s (0:02:30)
```
After the science-fact matching fix, `test_v2_pipeline.py`, `test_app.py` and `test_generation.py` were re-run: 67 passed.

v1's earlier result was `91 passed`.
- **Fast subset** (`-m "not model and not network"`): 83 tests, ~20 s, CPU only, no downloads.
- **`model`:** 7 tests that load the real base model and the fine-tuned adapter.
- **`network`:** 1 test that downloads the dataset from Hugging Face and checks that `src/data_preprocessing.py` reproduces the processed CSVs exactly.
- The fine-tuned tests are **skipped**, never faked, when no adapter is present.

## 10. Limitations and future work
**Limitations**
- **Model size.** A 0.6B-parameter model writes fluent sentences, but long-range coherence is limited. Plots can drift or repeat ideas, and characters can change names.
- **"Science facts" are not verified (v1).** v1 imitates the dataset's science endings and can state false facts. v2 never generates facts; it shows a dataset fact only when its subject matches the topic or story.
- **Topics are approximated.** The dataset has no topic labels, so a story's "topic" during training is 3 TF-IDF keywords. The model learns to *include* the topic words; it has no deeper understanding of abstract topics (e.g. «الأمانة»).
- **Translated-style data.** Many source stories are translations (names like تيمي، ليلي، بوب), and the generated stories inherit that style.
- **Automatic metrics are proxies.** Keyword recall, repetition and perplexity do not fully capture coherence or creativity. The qualitative judgements in the evaluation report come from one reviewer (the AI assistant that built the project), not a panel of human raters.
- **Hardware.** Training on the 4 GB local GPU needed micro-batch 1 and took 1 h 52 min. On CPU only, generation is slow (~5 tokens/s); on the P620 it is ~15–18 tokens/s.

**Future work**
- Train on the full 30,000 stories (only 2,500 were used, by design) and for more epochs on a larger GPU.
- Try larger Arabic-capable models (e.g. Qwen3-1.7B-Base) with QLoRA.
- Use real topic labels, or instruction-style prompts generated with a stronger model.
- Run a human evaluation with several native-speaker raters (fluency, coherence, relevance, age-appropriateness).
- Add a fact-checking or safety filter for the science sentences, and stream tokens in the app as they are generated.
- Quantize the merged model (int8/GGUF) for faster CPU inference.

---
*Course project. The generated stories are machine-written and may contain grammatical errors or inaccurate "science facts". Review them before any use with children.*
