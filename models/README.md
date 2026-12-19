# models/

This folder holds the **fine-tuned LoRA adapters** for the story generator.

| Path | Content |
|---|---|
| `arabic-story-qwen3-lora-v2/` | **v2 (current, used by default)**: adapter, tokenizer, `training_summary.json`, `log_history.json` |
| `arabic-story-qwen3-lora/` | v1: LoRA adapter (`adapter_model.safetensors`, `adapter_config.json`), tokenizer files, `training_summary.json`, `log_history.json` |

## v2 adapter
- **How it was trained:** on Kaggle (Tesla T4, fp16 mixed) with `python -m src.train --batch-size 8 --grad-accum 2`.
- **Data and settings:** 10,800 narratives (science tail removed), natural topics, topic dropout 0.5, `max_length` 256.
- **Training run:** 2 epochs, 1,350 steps, 83.2 min.
  - Validation loss went from 2.645 to 1.693 after epoch 1 and 1.640 after epoch 2 (perplexity 14.08 → 5.16).
  - The epoch-2 checkpoint is kept.
- **SHA-256** of `adapter_model.safetensors`: `072B2A70DDE7CF1D015FCC839F4D91834A0927602843518D2DAD8E5866650187`
- **Which adapter is loaded:** `src/model_loader.py` uses v2 when `arabic-story-qwen3-lora-v2/adapter_config.json` exists, and falls back to v1 otherwise.
- **Results:** see `reports/v2/evaluation_report.md`.

## v1 adapter
| `arabic-story-qwen3-lora/checkpoints/` | Intermediate Trainer checkpoints (not needed to run the app; git-ignored) |

The **base model** (`Qwen/Qwen3-0.6B-Base`, Apache-2.0, ~1.2 GB) is *not* stored here. Hugging Face downloads it automatically on first use and caches it in `~/.cache/huggingface/`.

- **How it was trained:** locally on an NVIDIA Quadro P620 (4 GB) with `python -m src.train --batch-size 1 --grad-accum 16`.
- **Training run:** 3 epochs, 423 optimizer steps, 111.6 min. Validation loss went from 2.781 to 1.342 (perplexity 16.13 → 3.83).
- **Size:** `adapter_model.safetensors` is ~40 MB, with 10.1 M trainable parameters.
- **Details:** `training_summary.json`, `log_history.json` and `train_stdout.log`.
- **Checkpoints:** `checkpoints/` (~230 MB, epochs 2 and 3) is not needed to run the app and can be deleted.

## How the adapter gets here
- **Trained locally:** `python -m src.train` writes directly to `models/arabic-story-qwen3-lora/`.
- **Trained on Google Colab:** run `notebooks/Model_Training.ipynb`. Its last cell zips the adapter. Download the zip and extract it into this folder, so that `models/arabic-story-qwen3-lora/adapter_config.json` exists.

## How it is used
`src/model_loader.py` looks for `models/arabic-story-qwen3-lora/adapter_config.json`:
- **If found:** the base model is loaded and the adapter is merged in. The app shows *"Fine-tuned"*.
- **If not found:** the app falls back to the **pretrained baseline** and says so clearly in the interface. It never presents baseline output as fine-tuned output.
