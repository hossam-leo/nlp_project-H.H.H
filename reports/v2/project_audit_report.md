# Project audit: Arabic Short Story Generation (v1 → v2)

Scope: the whole pipeline — raw dataset → preprocessing → split → prompt construction →
tokenisation → LoRA fine-tuning → model loading → generation → evaluation → app.
Every finding below was **verified by running code** (commands and outputs are reproducible with
the scripts named). A complete backup of the v1 project was made first:
`backups/v1_2500_qwen3_lora_2026-12-19/` (91 files incl. the v1 adapter and checkpoints; the
adapter's SHA-256 was checked against the original).

## 1. Root causes of the reported problems

| Reported symptom | Verified cause | Evidence | Fix in v2 |
|---|---|---|---|
| Unrelated scientific information mixed into stories; jumps between subjects | **Every one of the 30,000 raw stories** ends with a science fact from one of **15 fixed templates**, whose subject was attached at random (subject occurs in its own narrative in 138 stories = 0.46%) | `src/data_quality.py: split_story` matches 30,000/30,000; `reports/v2/dataset_inspection_report.md` §2 | Narrative and tail separated without editing text; the model is trained on narratives only; science facts are shown separately and only when they match the topic (`src/science_facts.py`) |
| Topic ignored, unrelated characters/events | (a) v1 topic keywords were TF-IDF words of the **whole** text including the tail: 51.6% of v1 topic lines contained a keyword found **only** in the unrelated tail; (b) 36.9% of topic lines contained a character name (ليلي، تيم…); (c) topics were bags of 3 words incl. adjectives/verbs/attached forms («متسلطة»، «ضغط»، «والتنظيف») — unlike real user topics | `scripts/report_dataset_v2.py` (v1 topic analysis); see §2 below | `TopicBuilder`: topics from the narrative only, phrased like user requests (character phrase and/or definite nouns the story repeats), names excluded. Trained with dropout 0.5 (set before the pilots); the pilot ablation then mildly favoured dropout 0.25 (`reports/v2/evaluation_report.md` §3) — optional retrain |
| Unnatural Arabic sentences | The template sentences are ungrammatical («وتذكروا أن يطلق الحبار …», «اعرفوا أن تعد أشجار …») and were 100% of training targets' endings | §2 of the dataset report | Removed from training targets; displayed facts have the lead-in stripped («يطلق الحبار …») |
| Incomplete stories | (a) The source narratives were cut at a ~80-word budget, some mid-plot; (b) v1 generation length 200 tokens vs. stories needing up to ~260 tokens with the tail | Narrative max = 84 words; 1,974 long narratives whose last sentence has no closing cue | Such stories are REVIEW-ed (excluded from training); v2 stories need ≤ 196 tokens and `max_new_tokens` = 220 |
| Repetition | v1 was already fine (0 repeated 3-grams with guards) — confirmed again in v2 evaluation | `reports/v2/evaluation_report.md` | Kept `no_repeat_ngram_size=4` and repetition penalty 1.05 after a decoding sweep on v2 (no setting was better on every measure) |
| Small, low-diversity sample | 2,500 of 30,000 stories (8.3%) | — | 12,000 KEEP stories (10,800 train / 1,200 validation) |

## 2. Stage-by-stage audit

### Dataset and preprocessing (`src/data_preprocessing.py`, unchanged; `src/data_quality.py`, `src/dataset_v2.py`, new)
* v1 cleaning rules R01–R15 are sound and conservative (no letter normalisation in training text,
  diacritics kept, tatweel removed, punctuation spacing). **Kept unchanged** and reused on the
  narrative; their unit tests still pass.
* Missing in v1: detection of the appended tail (the dominant problem), near-duplicate detection,
  corruption/garbling checks, and a record of what was excluded and why. Added (KEEP/REVIEW/REMOVE
  with reasons; removed and review stories saved with their original text).
* Exact duplicates: 0; near-duplicates (MinHash ≥ 0.6): 0; empty: 0 — the dataset is clean at that
  level, and the real quality issues are structural (tail) and truncation.

### Split
* v1: 90/10, seed 42, no cross-split duplicates — correct.
* v2: 90/10 from KEEP, seed 42; **the validation split contains no story the v1 model was trained
  on**, so v1 and v2 can be compared on the same held-out stories.

### Prompt construction and tokenisation (`src/prompting.py`, `src/train.py`)
* Prompt format `الموضوع: …\nالقصة:` + ` story` + EOS is identical in training, validation,
  evaluation and inference (unit-tested). Kept, so both adapters run with the same code.
* Label masking: prompt tokens are -100, story tokens + EOS are trained; padding labels are -100
  while the EOS label is kept (pad token = EOS token, masking is positional) — **correct**.
* Truncation: v1 max 259 of 384 tokens, 0 truncated; v2 max 211 of 256, 0 truncated (checked at
  run time and recorded in `training_summary.json`).

### Training (`src/train.py`)
* LoRA r=16/α=32/dropout 0.05 on all projections, lr 2e-4 cosine, warm-up 5%: standard and stable;
  kept. Epochs reduced 3 → 2 for 4.8× more data (v1's 3rd epoch gave only 1.350 → 1.342).
* Added: data version switch (v1 reproducible), topic style and dropout switches, optional early
  stopping (`--early-stopping-patience`, off by default) and an optional `--eval-steps`. The v2 run
  evaluated once per epoch (val loss 2.645 → 1.693 → 1.640) and kept the best checkpoint (the last).
* Memory work from v1 (exact chunked loss, padding to ×32, allocator settings) kept — still required
  on the 4 GB P620. The v2 training itself ran on a Kaggle Tesla T4 (fp16 mixed, batch 8 × 2,
  83 min), since the P620 would have needed about 5 h.

### Generation (`src/generate.py`)
* Added: removal of any appended science-tail template from the output (this alone fixes the
  v1 adapter's tail without retraining), raw-output and EOS tracking for evaluation, optional
  related science fact, longer default length (220).
* Decoding checked with a 6-setting sweep on v2; defaults kept (`reports/v2/evaluation_report.md` §5).
* Science-fact matching tightened after the evaluation showed false matches (ذهبية/ذهبوا → الذهب);
  see `reports/v2/evaluation_report.md` §8.

### Evaluation (`src/evaluate_v2.py`, new; `src/evaluation.py` kept for v1 reproducibility)
* v1 evaluation used 10 topics × 1 seed and only surface keyword recall for relevance.
* v2: 16 topics (the 8 requested + 8 more) and 12 openings × 2 seeds; adds topic identification by
  a neutral judge (base model), EOS/complete-ending rates, science-tail rate, corpus diversity,
  judge perplexity (fluency proxy), speed; likelihood on held-out v2 narratives for all models.

### App (`app/app.py`)
* Shows which adapter version is loaded; the science fact is displayed in a separate box with an
  on/off switch; defaults read from `GenerationSettings` (single source of truth).

## 3. What was not changed, and why
* **Base model** (Qwen3-0.6B-Base): no evidence that the model is the bottleneck — the problems were
  in the data and labels. It also fits the 4 GB GPU.
* **Cleaning rules**: correct and tested; changing them would make v1/v2 incomparable.
* **No LLM rewriting** of stories, no paraphrasing: v2 only *selects* and *splits* original text.
