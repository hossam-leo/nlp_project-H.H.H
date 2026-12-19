# Model Selection: Pretrained Arabic GPT-style Model

**Decision: `Qwen/Qwen3-0.6B-Base`** (0.6B parameters, decoder-only, Apache-2.0), fine-tuned with LoRA.

Every measurement below was run on this project's own data by `scripts/compare_models.py`. Raw numbers are in [`model_selection_results.json`](model_selection_results.json). Licenses, sizes and file lists come from the Hugging Face Hub API (checked 2026-12-19).

## 1. Requirements
1. Autoregressive (decoder-only) generation. No BERT or other encoder-only models.
2. Good Arabic.
3. Fine-tunable with Hugging Face Transformers (and PEFT/LoRA).
4. Trainable on a free **Google Colab T4 (16 GB)**. The local machine has only a Quadro P620 (4 GB, Pascal) and a 4-core CPU.
5. A clear license that allows use and modification.
6. No training from scratch.

## 2. Candidates considered

| Model | Params | Weights | License | Arabic | Notes |
|---|---:|---:|---|---|---|
| **Qwen/Qwen3-0.6B-Base** | 596 M | 1.2 GB | **Apache-2.0** | ✓ (119 languages) | Standard `Qwen3ForCausalLM`; no custom code; 32k context |
| aubmindlab/aragpt2-base | 135 M | 0.53 GB | **not stated** (no license tag on the model card; the GitHub repo has no detected license) | ✓ Arabic-only | GPT-2 architecture. Pretraining text used AraBERT preprocessing (spaced punctuation) |
| aubmindlab/aragpt2-medium | 370 M | 1.4 GB | not stated | ✓ | Same caveats as base |
| inceptionai/jais-family-590m | 771 M | 3.1 GB | Apache-2.0 | ✓ Arabic-English | Requires `trust_remote_code` (custom modeling code), which risks breaking with new Transformers versions |
| bigscience/bloom-560m | 559 M | 2.2 GB | BigScience **RAIL** 1.0 | ✓ | License carries use-based restrictions |
| Qwen/Qwen2.5-0.5B | 494 M | 1.0 GB | Apache-2.0 | ✓ | Older generation of the selected model family (same tokenizer) |
| Qwen/Qwen3.5-0.8B-Base | 873 M | – | Apache-2.0 | ✓ | Multimodal (`image-text-to-text`), 248k vocabulary: unnecessary weight for a text task |
| google/gemma-3-270m | 268 M | 0.54 GB | Gemma terms, gated | ~ | Requires accepting a gated license |
| HuggingFaceTB/SmolLM2-360M | 362 M | 0.72 GB | Apache-2.0 | ✗ | English-centric. Its tokenizer needs 5.4 tokens per Arabic word (see below) |

## 3. Measurements on our stories

### 3.1 Tokenizer efficiency (2,250 training stories)
| Tokenizer | Tokens / word | Median tokens / story | Max | Fits in 384 tokens |
|---|---:|---:|---:|---:|
| AraGPT2 | **1.52** | 129 | 194 | 100% |
| BLOOM | 1.59 | 136 | 179 | 100% |
| Qwen3 / Qwen2.5 (same tokenizer) | 2.21 | 190 | 241 | 100% |
| SmolLM2 | 5.42 | 468 | 574 | **10%** |

Arabic-specific tokenizers are more compact, but Qwen's 2.2 tokens/word is still efficient enough: every story fits comfortably in a 384-token window.

### 3.2 Zero-shot likelihood on the 250 held-out validation stories (before fine-tuning)
Perplexity cannot be compared across different tokenizers, so we compare **bits per character** (total negative log-likelihood ÷ characters ÷ ln 2):

| Model | Loss / token | Perplexity (own tokenizer) | **Bits per character** ↓ |
|---|---:|---:|---:|
| AraGPT2-base | 5.928 | 375.4 | 2.338 |
| **Qwen3-0.6B-Base** | 2.817 | 16.7 | **1.603** |

Before any fine-tuning, Qwen3 already models our stories **31% better per character** than AraGPT2-base.

### 3.3 Zero-shot samples (CPU, same sampling settings)
- **AraGPT2-base** continues the story prompts in a **news style**, with dates and places («وكان ذلك في عام 2010… في مدينة سان دييغو»). It also reproduces its pretraining preprocessing artifacts (` . . `, spaces before commas).
- **Qwen3-0.6B-Base** writes fluent Modern Standard Arabic. It drifts in topic, though, and in one sample switched into a quiz format («ما هي خيارات الاستراتيجيات…؟ أ. …»). Fine-tuning is meant to fix this drift.

Neither base model writes children's stories on its own; that is the job of fine-tuning.

### 3.4 Speed and memory
| | AraGPT2-base | Qwen3-0.6B-Base |
|---|---:|---:|
| CPU generation (fp32, 4-core i5) | 20.2 tokens/s | 5.1 tokens/s |
| Local P620 GPU generation (fp32) | – | ≈16 tokens/s |
| Training on a Colab T4 (LoRA, fp16) | easy | easy (~1.2 GB weights + LoRA) |
| Local P620 training, LoRA + gradient checkpointing, batch 4 | – | 1.87 s/step (measured) |

## 4. Why Qwen3-0.6B-Base
1. **Best measured Arabic language modelling** on our data: 1.60 vs 2.34 bits/char.
2. **Clear, permissive license** (Apache-2.0). AraGPT2's license is not stated, which matters for a project that redistributes a derived adapter.
3. **Standard architecture** (`AutoModelForCausalLM`, no remote code), **first-class PEFT/LoRA support**, and a 32k context.
4. **Size fits the hardware**: trainable on a free Colab T4, and (as measured) even on the local 4 GB P620 with LoRA, gradient checkpointing and batch 4.
5. **Base (not instruct) model:** it is a pure continuation model, which suits both of our modes (continue a story, or write one after a topic header). There is no chat template to work against.

**Trade-offs accepted:** the larger multilingual tokenizer uses ~45% more tokens per Arabic word than AraGPT2, and CPU generation is about 4× slower than AraGPT2-base. With a GPU (local P620 or Colab), generation takes a few seconds per story.

## 5. Why LoRA rather than full fine-tuning
- It trains only **10.1 M of 606 M parameters (1.67%)**: r=16, alpha=32, on all attention and MLP projections.
- It fits the small local GPU and a free Colab T4 with a large margin.
- The adapter is small (~40 MB), so it is easy to share and version.
- It also limits catastrophic forgetting of the base model's general Arabic, which matters with only 2,250 training stories.
