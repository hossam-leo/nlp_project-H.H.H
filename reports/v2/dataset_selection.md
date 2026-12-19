# Final dataset selection (v2): why 12,000 stories

Inputs (all measured, see `reports/v2/dataset_inspection_report.md` and `data/v2/build_summary.json`):

| Fact | Value |
|---|---|
| Raw stories | 30,000 |
| KEEP after mechanical checks + perplexity check | 24,389 (REVIEW 5,540, REMOVE 71) |
| Training speed on the 4 GB Quadro P620 (batch 1 × 16, v2 examples ≈ 147 tokens) | ≈ 0.8 s per story (12.8 s per optimiser step of 16 stories, pilot run) |
| v1 validation loss per epoch (2,250 stories) | 1.465 → 1.350 → 1.342: the 3rd pass over the same stories gave almost nothing |
| Diversity (distinct opening characters / words in ≥ 2 stories) | v1 2,500: 1,228 / 7,052 · v2 12,000: 4,617 / 16,953 · all KEEP: 8,317 / 23,697 |

## Decision

**12,000 stories** = 10,800 train + 1,200 validation, drawn reproducibly (seed 42) from the
KEEP stories of a 13,000-story candidate pool that was also checked with base-model perplexity.

Why not more:
* **Quality first.** All KEEP stories are equally clean by our checks; the next quality signal we
  have (perplexity) was computed for the candidate pool. Drawing beyond the pool would add stories
  that were not checked for fluency.
* **Training feasibility.** 10,800 stories × 2 epochs ≈ 4–5 h on the P620; all 24,389 KEEP stories
  for 2 epochs would take ≈ 11 h. Since the data is homogeneous (one generator style: translated
  TinyStories-like narratives), returns diminish faster than time grows.
* The dataset is templated and narrow in style; 4.8× more unique stories than v1 is enough to
  stop the model from memorising v1's small set (v1 copied 0.19 of its 8-grams from training).

Why not fewer (2,500 / 5,000):
* v1's learning curve shows that more passes over the same 2,250 stories stopped helping; more
  *different* stories is the remaining lever. Diversity of characters grows 3.8× from 2,500 to 12,000.

Why the validation set is 1,200 (10%): it keeps the agreed 90/10 rule; it also guarantees that no
validation story was in v1's training data, so baseline, v1 and v2 are compared on the same unseen
stories.

## What is excluded and where it is recorded
* `data/v2/removed_stories.csv` – 71 stories, original text + reasons (too short, garbled).
* `data/v2/review_stories.csv` – 5,540 stories, original text + reasons (short, possibly cut ending,
  unbalanced quotes, run-on text, repeated sentence, very high perplexity). Not deleted; not used
  for training because each flag is uncertain.
* `data/v2/all_stories_classified.csv` – all 30,000 stories with narrative, tail, fact subject,
  every signal, class and reasons.
* The original 2,500-story v1 data is untouched in `data/processed/` (and in the backup).
