# Evaluation report: v2 vs v1 vs the base model

All numbers below were produced by actually running the code on Kaggle (Tesla T4, fp16 mixed
precision; torch 2.11.0, transformers 5.20.2, peft 0.21.2). Raw outputs are in this folder:

| File | Contents |
|---|---|
| `evaluation_results.json` / `evaluation_generations.csv` | Final comparison: base model, v1 and v2 (168 generations) |
| `evaluation_results_topic_ablation.json` / `evaluation_generations_topic_ablation.csv` | Topic-conditioning pilots A/B/C |
| `decoding_sweep.csv` + `evaluation_*_sweep_*.{json,csv}` | Decoding sweep on the v2 adapter (6 settings) |

The run logs are in `logs/kaggle/`. The pilot adapters and their logs are in `experiments/topic_ablation/`.

**No human evaluation was carried out.** §7 is a reading of the outputs by the AI assistant that
built the project, and it is labelled as such.

## 1. Setup

**Models**
- **baseline**: Qwen/Qwen3-0.6B-Base with no fine-tuning.
- **v1**: LoRA on 2,250 stories with the science tail attached, 3 epochs.
- **v2**: LoRA on 10,800 narratives (tail removed), natural topics, topic dropout 0.5, 2 epochs.
  - Training ran 1,350 steps at batch 8 × grad-accum 2 and took 83.2 min.
  - No example was truncated (max 208 of 256 tokens).

**Likelihood**
- Measured on the 1,200 v2 validation narratives.
- None of these narratives was in v1's training set, so all three models are compared on unseen text.

**Generation**
- 16 topics: the 8 required ones plus 8 more. 10 of the 16 never occur as a training topic, per `topic_familiarity` in the JSON.
- 12 story openings: 4 hand-written plus 8 from validation.
- Each prompt was run with 2 seeds. That gives 32 "generate" and 24 "continue" samples per model.
- Decoding: T=0.8, top-p 0.92, top-k 50, repetition penalty 1.05, no-repeat-4-gram, max 220 new tokens.

**Topic judge**
- The judge is the untuned base model.
- It ranks the requested topic among all 16 candidates by log P(story | «قصة قصيرة عن {topic}:»).
- `topic_top1` is the share of stories for which the requested topic is ranked first. `topic_rank` is the mean rank, where 1 is best.

## 2. Likelihood on held-out narratives (1,200 stories, 163,425 tokens)

| Model | Loss (with topic) | Perplexity | Bits/char | Perplexity, story only (no topic) |
|---|---|---|---|---|
| baseline | 2.644 | 14.08 | 1.522 | 14.49 |
| v1 | 1.942 | 6.97 | 1.117 | 7.17 |
| **v2** | **1.640** | **5.16** | **0.944** | **5.34** |

- v2 lowers held-out perplexity by 26% relative to v1, and by 63% relative to the base model.
- Training curve: validation loss was 2.645 before training, 1.693 after epoch 1 and 1.640 after epoch 2. It was still falling, so 2 epochs did not overfit. Figure: `figures/training_loss_v2.png`.

## 3. Topic-conditioning ablation (pilots: 2,000 stories, 1 epoch each)

| Pilot | Topic style | Topic dropout | Val loss | topic_top1 | topic_rank | Keyword recall | Judge ppl (gen.) | 8-gram copy |
|---|---|---|---|---|---|---|---|---|
| A | v1-style keywords (from narrative) | 0.5 | 1.957 | 0.844 | 1.69 | 0.516 | 12.22 | 0.021 |
| B | natural | 0.5 | 1.992 | 0.781 | 1.94 | 0.500 | 12.70 | 0.010 |
| C | natural | 0.25 | 1.966 | **0.875** | **1.47** | **0.612** | 12.13 | 0.003 |

**What the data supports**
- Pilot C is best on all three topic measures and has the lowest copy rate.
- The gaps are small: 28 vs 25 vs 27 stories ranked first, out of 32. One seed pair per topic cannot separate them reliably.
- Validation loss is not comparable across pilots, because the share of examples that carry a topic differs (75% for C vs 50% for A and B).

**Decision as executed**
- The full v2 model was trained with setting B (natural, dropout 0.5).
- That was the default chosen before the pilots ran. The pilots and the full training ran in the same Kaggle job, back to back.
- The pilot evidence points mildly toward dropout 0.25. Retraining v2 with 0.25 is a ~1.5 h GPU job, which needs approval; see §9.
- The full v2 model already reaches topic_top1 0.81 and rank 1.44 (§4), between pilots B and C.

## 4. Generation: baseline vs v1 vs v2

### Generate from a topic (32 samples per model)

| Metric | baseline | v1 | **v2** |
|---|---|---|---|
| Stopped by EOS (story ended by itself) | 0.19 | 1.00 | **1.00** |
| Science tail in raw output | 0.00 | **0.97** | **0.00** |
| topic_top1 (judge) | 0.91 * | 0.66 | **0.81** |
| topic_rank (judge, 1 = best) | 1.19 * | 2.03 | **1.44** |
| Keyword recall | 0.41 | 0.45 | **0.58** |
| Requested 8 topics: top1 / recall | 0.94 / 0.53 | 0.75 / 0.52 | 0.81 / **0.65** |
| Extra 8 topics: top1 / recall | 0.88 / 0.30 | 0.56 / 0.39 | **0.81 / 0.51** |
| Words per story | 80 | 58 | 59 |
| New tokens | 210 | 176 | 128 |
| Repeated-trigram ratio | 0.0003 | 0.0004 | **0.0** |
| distinct-2 within a story | 0.990 | 0.997 | 0.996 |
| Corpus distinct-2 across stories | 0.968 | 0.818 | 0.854 |
| Judge perplexity | 12.87 | 12.87 | 12.59 |
| 8-gram copy rate vs v2 train | 0.000 | 0.022 | 0.013 |
| Seconds per story (T4) | 8.9 | 7.6 | **5.1** |

### Continue an opening (24 samples per model)

| Metric | baseline | v1 | v2 |
|---|---|---|---|
| EOS stop | 0.29 | 1.00 | 1.00 |
| Science tail in raw output | 0.00 | 0.96 | **0.00** |
| Words | 75 | 40 | 36 |
| Judge perplexity | 14.33 | 18.55 | 18.31 |
| Corpus distinct-2 | 0.966 | 0.949 | 0.941 |

\* **The baseline's topic scores are not evidence of better stories.**
- The judge *is* the base model, so it is biased toward its own text.
- The base model also writes the topic words literally into essays, Q&A and religious or historical prose; see §6.
- It does not write children's stories: its continuations are not stories, and it stops by itself only 19–29% of the time.
- The fair comparison for topic following is v1 vs v2: same story genre, same judge.

**Findings**
1. **The appended science tail is gone.** v1 produced it in 97% of raw outputs; v2 in 0 of 56. The app also strips any tail from v1 output, so v1 is safe in the app, but v2 does not produce it at all.
2. **Topic following improved over v1 on every measure.** It improved most on topics the model never saw as training topics: top1 rose from 0.56 to 0.81 and keyword recall from 0.39 to 0.51.
3. **Every v2 story ended by itself (EOS).** Story length matches the training narratives (59 words vs a train median of 63). v2 no longer spends tokens on the tail, which also makes generation about 33% faster than v1.
4. **Diversity:**
   - Within-story distinct-2 is about 1.0 for every model, so there is no repetition.
   - Across stories, v2 is more varied than v1 (0.854 vs 0.818) but less varied than the untuned model.
   - Copying of training text is low (1.3% of 8-grams).

## 5. Decoding sweep on v2 (32 generate + 24 continue samples per setting)

| Setting | topic_top1 | topic_rank | Recall | Corpus distinct-2 | Judge ppl (gen / cont) | Copy | Words |
|---|---|---|---|---|---|---|---|
| **T0.8 p0.92 rp1.05 ng4 (default)** | 0.81 | 1.44 | 0.58 | 0.854 | 12.6 / 18.3 | 0.013 | 59 |
| T0.7 p0.90 | 0.88 | 1.53 | 0.63 | 0.804 | 11.8 / 16.3 | 0.022 | 58 |
| T0.9 p0.95 | **0.91** | **1.13** | **0.66** | **0.883** | 14.5 / 23.3 | 0.010 | 60 |
| rp 1.00 | 0.91 | 1.56 | 0.60 | 0.835 | 11.2 / 16.7 | 0.012 | 62 |
| rp 1.10 | 0.88 | 1.34 | 0.55 | 0.853 | 15.4 / 22.6 | 0.020 | 57 |
| no-repeat 3-gram | 0.78 | 1.84 | 0.49 | 0.855 | 14.3 / 20.4 | 0.015 | 58 |

All six settings scored the same on EOS stop (1.0), complete ending (1.0), repeated trigrams (0.0) and science tail (0.0).

**Decision: keep the default (T0.8, top-p 0.92, rp 1.05, no-repeat-4).**
- T0.9/p0.95 scores best on topic measures and diversity, but it raises judge perplexity by about 15% on generation and about 27% on continuation.
- In the sample pairs I read, its stories wandered more often.
- No setting wins on every measure, and with 32 samples per setting the topic differences amount to 2–3 stories. They are not a reliable basis for changing the default.
- no-repeat-3 is clearly worse on topic following, so the current 4-gram guard is right.
- T0.9/p0.95 is a reasonable "more varied" setting. The app sliders allow it.

## 6. Examples (seed 1234 / 1236, same prompt for all three models)

**«رحلة إلى القمر»**
- *baseline*: «يحاول شاعر كاتدرائية في تريليس أوروبا بريجنتا خدمة واسعة للملايين من النساء…». This is an essay, not a story.
- *v1*: «ذات مرة كان هناك صبي. كان يحب الركوب في قاربه…». The story never mentions the moon, and the raw output ended with the science tail.
- *v2*: «ذات مرة كان هناك رجل. أراد أن يرحلة إلى القمم…». It is on topic, with grammar slips.

**«الصداقة بين فيل وفأر»**
- *v1*: «ذات مرة كان هناك فؤر كبير…». It garbles the characters.
- *v2*: «ذات مرة كان هناك فيل وفتى… أدرك أنه يريد أن يكون صديقاً للفأر… كان الفيل والفأر سعداء جداً لكونهم صديقين معاً.». Both characters appear and the friendship ending is on topic.

All 168 final outputs are in `evaluation_generations.csv`, including the raw output before post-processing.

## 7. Reading of the outputs by the AI assistant (not a human evaluation)

I read all 56 v2 outputs from the final run and the matching v1 and baseline outputs. These are
observations, not scores.

- **Genre:** every v2 output is a short children's story («ذات مرة…», a small event, a happy ending, often «النهاية.»). The baseline never writes in this genre.
- **Topic:** v2 usually puts the requested character or object in the first sentence («كان هناك ذات مرة قطة صغيرة…», «كان هناك شجرة تفاحة كبيرة في حديقة»). Abstract topics are the weak point:
  - «الأمانة» produced an unrelated Lily story in both v1 and v2.
  - «الكذب» was mentioned once in passing.
  - The dataset has almost no stories about abstract values, so this is a data limitation.
- **Language:** sentences are mostly grammatical Modern Standard Arabic. There are frequent small errors that came from the machine-translated source: invented or misspelled words («يرحلة إلى القمم», «سمكة ذبابة», «الحديقية»), gender agreement slips, and occasional illogical events.
- **Coherence:** the plots are simple but mostly consistent. A few stories introduce a random element (a crocodile, a rocket).
- **Science:** v2 never invents science in the story. The fact box shows a verbatim dataset fact only when the subject matches (see §8).

## 8. Bug found during this evaluation and fixed: science-fact matching

**The problem**
- The final run attached a fact to 39 of 56 v2 stories, and many were wrong.
- The cause was free prefix matching. «سمكة ذهبية» (golden fish) and «ذهبوا» (they went) both matched the subject «الذهب» (gold).
- A single passing mention in a story was also enough, for example «الأشجار» in a story about a boy afraid of the dark.

**The fix (`src/science_facts.py`)**
- A word now matches a subject only exactly or with a plural or dual ending.
- A subject found only in the story, not in the topic, must be mentioned at least twice.

**Result:** re-scoring the same 56 outputs locally (no GPU needed) gives 16 facts attached instead of 39. All the spurious «الذهب» matches are gone, and the required-topic matches are unchanged (القمر، القط، الفيل، النحلة، المطر). Unit tests were updated.

## 9. Limitations and what remains

- **Small samples:** 32 or 24 generations per model or setting, from one seed pair per prompt. Differences of 2–3 stories are within noise.
- **Judge bias:** the topic judge is a 0.6B model and the same base model. It measures topical likelihood, not story quality.
- **No human evaluation.** A short human rating (topic relevance, fluency, coherence; 1–5) of `evaluation_generations.csv` by the team is the recommended next step.
- **Topic dropout:** the pilot favours 0.25 over the trained 0.5 (§3). Retraining v2 with `--topic-dropout 0.25` (~1.5 h on a T4) is optional and was not run.
- **Data:** the language errors and the near-total absence of abstract-value stories come from the dataset. They cannot be fixed by fine-tuning a 0.6B model on it.
