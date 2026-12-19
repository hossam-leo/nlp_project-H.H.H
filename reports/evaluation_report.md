# Evaluation report: Arabic Short Story Generator

**Models compared**
- **Baseline:** `Qwen/Qwen3-0.6B-Base`, the pretrained model with no adapter.
- **Fine-tuned:** the same model plus our LoRA adapter (`models/arabic-story-qwen3-lora`, 3 epochs on 2,250 stories).

**Where everything comes from:** `notebooks/Model_Evaluation.ipynb` (executed), `src/evaluation.py`, `scripts/repetition_ablation.py`.

**Raw results**
- `reports/evaluation_results.json`: final decoding settings
- `reports/evaluation_generations.csv`: all 40 generated texts with their per-text metrics
- `reports/evaluation_results_rp1.15.json` and `reports/evaluation_generations_rp1.15.csv`: first run, with the previous setting `repetition_penalty=1.15`
- `reports/evaluation_results_rp1.05_no_script_filter.json` and its `.csv`: second run, before foreign-script tokens were blocked
- `reports/repetition_ablation.json`
- `reports/repetition_penalty_sweep_finetuned.json`

Every number below is copied from those files. Nothing was estimated or typed in by hand. Section 6 is a manual reading and says so.

---

## 1. Setup

| | |
|---|---|
| Validation data | The 250 held-out stories (`data/processed/validation.csv`). No story, and no normalized duplicate, appears in training. |
| Likelihood metrics | Token-weighted negative log-likelihood of the story tokens, giving loss, **perplexity** and **bits per character** |
| Generation prompts | **20 fixed prompts:** 10 hand-written topics (*topic mode*) and the opening ~25 words of 10 validation stories (*continuation mode*) |
| Decoding (both models) | temperature 0.8, top-p 0.92, top-k 50, **repetition penalty 1.05**, no repeated 4-grams, **foreign-script tokens blocked**, max 200 new tokens, seed `1234 + i` per prompt |
| Hardware | NVIDIA Quadro P620 (4 GB), fp32 |

- **Same conditions:** both models get *identical* prompts, seeds and settings, so differences come from the adapter alone.
- **Why no BLEU/ROUGE:** they need a single correct reference story, and a topic like «رحلة إلى القمر» has endlessly many good stories.
- **What we use instead:** likelihood on real held-out stories, plus reference-free checks of the generated text (language, repetition, diversity, relevance, copying, ending), plus a manual reading.

### Automatic generation metrics
| Metric | Meaning |
|---|---|
| `keyword_recall` | Share of the prompt's content words (≥3 letters, ignoring «ال») that appear in the generated text. A proxy for **relevance**. |
| `distinct_1` / `distinct_2` | Unique words / unique word pairs ÷ total. A **diversity** measure. |
| `repeated_trigram_ratio` | Share of word 3-grams that occur more than once. Measures **repetition**. |
| `arabic_share` | Arabic letters ÷ all letters. Catches foreign-script drift. |
| `train_8gram_copy_rate` | Share of the generated 8-word sequences found verbatim in the 2,250 training stories. Measures **memorisation**. |
| `complete_ending` | Text ends with sentence punctuation (after post-processing). |

---

## 2. Likelihood on the 250 validation stories

| | Baseline | **Fine-tuned** |
|---|---:|---:|
| Loss (nats / story token) | 2.771 | **1.349** |
| **Perplexity** | 15.98 | **3.85** |
| **Bits per character** | 1.577 | **0.768** |

- **Size of the gain:** perplexity falls **4.1×** and bits per character are halved. The adapter has learned the vocabulary, style and structure of these stories rather than memorising the training set: the validation stories were never seen in training.
- **Is the comparison fair to the baseline?** The table scores stories after our training prompt (`الموضوع: … / القصة:`), a format only the fine-tuned model has seen. We therefore also scored every story after the plain prefix `القصة:`, which should suit the baseline better:

  | Plain `القصة:` prefix | Baseline | Fine-tuned |
  |---|---:|---:|
  | Perplexity | 16.73 | **4.05** |

  The baseline does slightly *worse* there, so the gap is not an artefact of the prompt format.
- **Why the numbers differ slightly from training:** `training_summary.json` reports 2.781 → 1.342. The Trainer averages the loss per story (eval batch size 1), while `src/evaluation.py` weights each story by its token count. Both measurements agree on the size of the improvement.
- **The training curve** (`reports/figures/training_loss.png`): validation loss was 2.781 before training, then 1.465 / 1.350 / 1.342 after epochs 1 / 2 / 3. It flattens in epoch 3 while training loss keeps falling to ~1.2. More epochs on these 2,250 stories would mostly add over-fitting; more *data* is the better lever.

## 3. Generation metrics (20 prompts, final settings)

| Mean over 10 prompts per mode | Baseline (topic) | **Fine-tuned (topic)** | Baseline (continue) | **Fine-tuned (continue)** |
|---|---:|---:|---:|---:|
| Words generated | 79.0 | 73.4 | 84.0 | 51.9 |
| **Keyword recall** (relevance) | 0.342 | **0.650** | 0.160 | 0.141 |
| distinct-1 / distinct-2 | 0.887 / 0.996 | 0.899 / 0.997 | 0.869 / 0.986 | 0.941 / 1.000 |
| Repeated 3-grams | 0.000 | 0.000 | 0.000 | 0.000 |
| Arabic share | 1.000 | 1.000 | 1.000 | 1.000 |
| Training 8-gram copy rate | 0.000 | 0.109 | 0.000 | 0.278 |

![Generation metrics](figures/generation_metrics.png)

**Structural checks** (counted in `evaluation_generations.csv`; the ending check was done by reading the texts):

| Out of 20 generations | Baseline | Fine-tuned |
|---|---:|---:|
| Stopped by itself (end-of-story token) before 200 tokens | **0** | **18** |
| Ends with a science-fact sentence, like the dataset | 0 | 19 |
| Contains Markdown or a Q&A / article layout (`**`, «الإجابة:», «المقدمة:», «القصة السابقة:») | 4 | 0 |
| Contains a non-Arabic fragment (before blocking foreign-script tokens: 1 and 1) | 0 | 0 |
| Mean new tokens | 200.0 | 140.2 |
| Speed on the P620 | see note | ~15–16 tokens/s |

**How to read this**
- **Relevance:** in topic mode the fine-tuned model uses about **twice as many of the topic words** (0.65 vs 0.34).
- **Continuation mode:** keyword recall is low for both models and is not a good relevance measure there. The prompt is a whole paragraph of words, and a good continuation should not repeat most of them.
- **Structure is the clearest change.** The baseline never finished a story: it always ran to the 200-token limit, and its text had to be cut back to the last full sentence. Its output reads like blog posts, encyclopaedia text, Q&A answers or forum lists. The fine-tuned model writes *a story*: «ذات مرة…», a short plot, then a science-fact ending, and it stops by itself.
- **Speed:** both models have the same architecture. The baseline's measured speed varied between runs (5.5–15.7 tokens/s) because of GPU memory pressure on the 4 GB card; a spill into shared memory was observed during the final run.
- **Repetition is 0 for both** because the decoder forbids repeated 4-grams. Section 4 measures repetition with the guards turned off.
- **The copy rate needs a reference point.** Real validation stories, which were not generated, share **0.177** of their 8-grams with the training set: the dataset reuses a small set of fixed science-fact sentences and story formulas. The fine-tuned model's overall copy rate is **0.193**, about the same level, so it is not reproducing training stories wholesale. The copied 8-grams are almost all in the science-fact sentence. In one continuation (prompt 17) the model skipped the story and output a training-set science sentence verbatim (copy rate 1.00).

## 4. Repetition and the choice of decoding settings

The first evaluation run used `repetition_penalty=1.15` (`reports/evaluation_results_rp1.15.json`). We then measured each guard's effect on the 10 topic prompts, using the same seeds:

| Fine-tuned model, topic mode | Keyword recall | Repeated 3-grams | distinct-2 |
|---|---:|---:|---:|
| Penalty 1.15 + no-repeat-4-gram (first run) | 0.342 | 0.000 | 0.998 |
| **Penalty 1.05 + no-repeat-4-gram (final default)** | **0.650** | **0.000** | 0.997 |
| Penalty 1.00 + no-repeat-4-gram | 0.717 | 0.002 | 0.987 |
| Both guards off | 0.767 | 0.017 | 0.957 |
| *Baseline, both guards off* | *0.375* | *0.186* | *0.774* |

*Note:* all rows except the final default were measured before foreign-script tokens were blocked (sources: `evaluation_results_rp1.15.json`, `repetition_penalty_sweep_finetuned.json`, `repetition_ablation.json`). Blocking only changes the texts that sample such a token: 5 of 40 in the main evaluation.

- **Fine-tuning itself removed most repetition.** With no guards at all, the baseline repeated 18.6% of its 3-grams, and one of its texts was just «أحب أحب أحب …». The fine-tuned model repeated 1.7%.
- **The penalty was suppressing the topic.** Hugging Face's repetition penalty also counts the *prompt* tokens, so at 1.15 it pushed the model *away from the topic words*. Lowering it to 1.05 nearly doubled topic relevance (0.34 → 0.65), with no measurable repetition. We made 1.05 the default (`src/generate.py`, and the app's slider) and re-ran the whole evaluation; sections 2–3 use those settings.
- **Foreign-script tokens are also blocked now.** The second run (penalty 1.05) still produced one stray non-Arabic fragment per model, and a manual app test produced «movement» plus a Chinese phrase. None of the 2,500 dataset stories contains a Latin, CJK, Cyrillic or other foreign-script letter, and none of the 2,312 vocabulary tokens they use contains one. So every such token (135,546 of 151,669, excluding the end-of-story and other special tokens) is now suppressed during generation (`arabic_only=True`). The final run changed only the 5 of 40 texts that had sampled such a token; the other 35 are identical. Foreign fragments: 0 of 40.
- **Caveat:** the settings were compared on the same 20 evaluation prompts that are reported here. That is a small risk of over-fitting the decoding settings to these prompts. The direction of the effect also follows from how the penalty works, so we expect it to generalise.

## 5. Example outputs (unedited, final settings)

**Topic «رحلة إلى القمر», fine-tuned** (keyword recall 0.5):
> ذات مرة، كان هناك صبي يدعى تيمي. كانت لديه فكرة. أراد أن يذهب إلى القمر في اليوم التالي. حاولت والدته أن تكون لديه شيء لامع للطعام، لكنها لم تستطع فعل ذلك. في يوم من الأيام، قرر تيمي رحلته إلى القمر. كان سعيداً جداً لأنها كانت متحمسة للغاية. عندما وصلوا إلى القمر، شعر تيمي بالفخر بالسفر إلى هناك بنفسه. وفي كتاب العلوم الذي يحبونه، كانت هناك صفحة عن البطريق تقول: يعيش البطريق في المناطق الباردة جداً، وريشه الكثيف يحميه من البرد القارس.

**Same topic, baseline:**
> رحلة الى القمر كانت قصة رجل من عائلة يهودية متواجدة في مدينة بيروت. لقد تزوج ونشأتهما، لكنها كان لها العديد من المشاكل الخاصة بالزواج والآلام. تعلمت أنه في أقرب وقت ممكن يمكن أن تصبح رأساً على طاولة، ولكنها لم تكن محصورة في ذلك. … *(continues to the 200-token limit)*

**Topic «المطر والغيوم», fine-tuned:** the story itself drifts off-topic, but the ending is on topic and correct.
> كان يوماً ما مزرعة. كانت هناك فتاة صغيرة تدعى ليلي. كانت تحب اللعب في المزرعة مع أمها وصديقتها. … وفي اليوم التالي، سألت المعلمة الجميع عن المطر والغيوم، فأجاب أحدهم بثقة: يتكون المطر عندما يتبخر ماء البحار بفعل الشمس ويصعد للسماء ليشكل سحباً ثم يعود قطرات ماء.

**Topic «النحلة والعسل», fine-tuned:** one of the weaker outputs. The story is very short and the "fact" is wrong. Before foreign-script tokens were blocked, this text ended in «ب.retroat».
> ذات مرة، كانت هناك نحلة حريصة. كان لديها أفكار مثيرة ومغامرات رائعة. كانت سعيدة جداً لرؤيتها. وفي كتاب العلوم الذي يحبونه، كانت هناك صفحة عن العسل تقول: يحتوي العسل على مضادات الأكسدة، ولهذا يساعده على تنقية الهواء بتسخين الماء.

**Continuation, fine-tuned.** The prompt ended with «… قالت مولي: "أنا خائفة من». The model continued:
> المدخنة". ابتسم جاك وقال: "دعونا نحاول حتى نصل إلى هناك". استمروا في التسلق، ولكن على صورة. كان الأمر عالياً جداً! ركضوا لينزل، لكن المدخنة كانت خرة. وفي نهاية القصة، أضافت الجدة: وتذكروا دائماً أن الفطر ليس نباتاً ولا حيواناً، بل ينتمي إلى مجموعة مختلفة تماماً من الكائنات الحية. كانت تتحدث عن الفطر.

All 40 texts are in `reports/evaluation_generations.csv`.

## 6. Manual reading of the 20 fine-tuned outputs (fluency, coherence, relevance)

> **Who judged this:** one reviewer, the AI assistant that built this project, reading the 20 fine-tuned texts in `evaluation_generations.csv`. It is not a panel of independent native-speaker raters, and it should be repeated by humans before strong claims are made (see Limitations).

| Aspect | Observation (count out of the texts concerned) |
|---|---|
| **Relevance, topic mode (10)** | **6** clearly about the topic: cat and sea, elephant and mouse, moon trip, bee, apple tree, dinosaurs. **3** only partly: rain, the dark and the volcano appear mainly in the ending or in passing. **1** off topic: the abstract topic «الأمانة» was ignored. |
| **Coherence, continuation mode (10)** | **5** continue the opening's characters and situation sensibly. **4** keep the characters but drift into loosely connected events. **1** skipped the story and jumped straight to a science fact. |
| **Story structure (20)** | 19 follow the dataset's pattern: an opening formula, a mini-plot, then a closing science fact. The plots are simple and often lack a clear conflict and resolution. |
| **Science facts (19 endings)** | **13** state a correct, simple fact, often a sentence the dataset already contains. **6** are wrong or garbled: honey "cleans the air", a magnet "attracts stars", invented animals. The fact is often unrelated to the story (a penguin fact after a moon story). |
| **Fluency** | Sentences are mostly well-formed Modern Standard Arabic. Common errors: gender and number agreement («كان سعيداً جداً لأنها كانت»), misspelt or invented words («فوأر», «الديناكور», «الحائوط»), and occasional odd word choices. No foreign-script fragments remain since those tokens are blocked. |
| **Repetition** | No repeated phrases were noticed in any of the 20 texts. |
| **Baseline, for contrast** | 0 of 20 baseline texts read as a children's story. They are fluent-looking but are news-, blog- or Q&A-style text, often off-topic and sometimes inappropriate for children (e.g. «انتحار»). |

## 7. Conclusions
1. **Fine-tuning worked.** Validation perplexity fell from **15.98 to 3.85**. The model learned the dataset's genre: a children's story with a science-fact ending that stops by itself (18/20 vs 0/20 for the baseline).
2. **Relevance to the topic improved**, with keyword recall going from 0.34 to 0.65. It is still the weakest aspect: abstract topics and the science sentence are often not tied to the story.
3. **Repetition is not a problem** for the fine-tuned model, even without decoding guards (1.7% repeated 3-grams vs 18.6% for the baseline). The repetition penalty was lowered to 1.05 because higher values suppress topic words.
4. **No wholesale memorisation.** The copy rate (0.19) is close to the dataset's own formulaic overlap (0.18). The memorised parts are the dataset's stock science sentences.
5. **Main weaknesses:** grammatical agreement errors, plots that are thin or drift, and science facts that are not always true. These are typical for a 0.6B model trained on 2,250 stories.

## 8. Limitations of this evaluation
- **Small sample.** 20 prompts × 1 sample per model: metric differences of a few hundredths are not meaningful. The large differences (perplexity, keyword recall in topic mode, self-stopping, structure) are.
- **Proxy metrics.** Keyword recall measures word overlap, not understanding, and it rewards copying the topic words.
- **One reviewer.** The manual judgements were made by the AI assistant, not by independent human raters, and there is no inter-rater agreement.
- **Decoding settings were chosen on these prompts** (section 4).
- **Facts were checked manually,** sentence by sentence, against general knowledge, without a formal reference source.
