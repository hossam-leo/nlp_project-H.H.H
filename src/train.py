"""Fine-tune the base model on the Arabic stories with causal language modeling (LoRA).

Examples::

    # v2 (default): improved dataset data/v2, natural topics, narrative-only targets
    python -m src.train --batch-size 1 --grad-accum 16          # 4 GB GPU
    python -m src.train --batch-size 8 --grad-accum 2           # Colab T4 / larger GPUs

    # reproduce the v1 model (data/processed, TF-IDF keywords over the full text incl. science tail)
    python -m src.train --data-version v1 --max-length 384 --epochs 3 --output-dir models/arabic-story-qwen3-lora

    # quick smoke test: a few optimisation steps on a few stories
    python -m src.train --max-steps 3 --limit-train 16 --limit-val 8 --output-dir models/smoke_test

Outputs (in --output-dir): LoRA adapter, tokenizer, ``training_summary.json`` and
``log_history.json``; the loss curve is saved to ``reports/figures/training_loss.png``.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from src.data_preprocessing import load_split
from src.model_loader import DEFAULT_BASE_MODEL, PROJECT_ROOT, V2_ADAPTER_DIR, load_tokenizer, pick_dtype, resolve_device
from src.prompting import (KeywordExtractor, TopicBuilder, assign_topics, assign_topics_v2, build_training_text,
                           normalize_keyword)

FIG_DIR = PROJECT_ROOT / "reports" / "figures"


@dataclass
class TrainConfig:
    base_model: str = DEFAULT_BASE_MODEL
    output_dir: str = str(V2_ADAPTER_DIR)
    data_version: str = "v2"            # "v2": data/v2 narratives (science tail removed); "v1": data/processed
    topic_style: str = "natural"        # v2 only: "natural" (TopicBuilder) or "keywords" (TF-IDF, ablation)
    topic_dropout: float = 0.5          # share of training stories WITHOUT a topic line (continuation format)
    max_length: int = 256               # tokens; v2 narratives (<= 84 words) are never truncated (checked)
    epochs: float = 2.0
    learning_rate: float = 2e-4
    batch_size: int = 8
    grad_accum: int = 2                 # effective batch = batch_size * grad_accum
    warmup_ratio: float = 0.05
    weight_decay: float = 0.0
    lr_scheduler: str = "cosine"
    lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_targets: list[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj",
                                                             "gate_proj", "up_proj", "down_proj"])
    gradient_checkpointing: bool = False
    chunked_loss: bool = True           # memory-saving exact loss (see chunked_lm_loss_sum)
    seed: int = 42
    max_steps: int = -1                 # >0 overrides epochs (smoke tests)
    limit_train: int | None = None
    limit_val: int | None = None
    eval_steps: int | None = None       # None -> evaluate once per epoch
    early_stopping_patience: int = 0    # >0: stop after this many evaluations without improvement
    loss_figure: str | None = None      # default: reports/figures/training_loss[_v1|_smoke].png
    device: str = "auto"


# ----------------------------------------------------------------------------- data
def encode_example(tokenizer, prompt: str, story: str, max_length: int) -> dict:
    """Token ids with labels masked (-100) on the prompt part; EOS appended to the story."""
    p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    s_ids = tokenizer(story, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    ids = (p_ids + s_ids)[:max_length]
    labels = ([-100] * len(p_ids) + s_ids)[:max_length]
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels,
            "truncated": len(p_ids) + len(s_ids) > max_length}


def build_examples(tokenizer, stories: list[str], topics: list, max_length: int) -> list[dict]:
    return [encode_example(tokenizer, *build_training_text(s, t), max_length) for s, t in zip(stories, topics)]


class PadCollator:
    """Right-pad a batch: pad id for inputs, 0 for attention, -100 for labels.

    Lengths are rounded up to a multiple of ``pad_to_multiple_of`` so that only a few tensor
    shapes occur, which keeps the CUDA memory allocator from fragmenting on small GPUs.
    """

    def __init__(self, pad_id: int, pad_to_multiple_of: int = 1):
        self.pad_id = pad_id
        self.multiple = max(1, pad_to_multiple_of)

    def __call__(self, batch: list[dict]) -> dict:
        import torch

        n = max(len(b["input_ids"]) for b in batch)
        n = -(-n // self.multiple) * self.multiple
        out = {"input_ids": [], "attention_mask": [], "labels": []}
        for b in batch:
            pad = n - len(b["input_ids"])
            out["input_ids"].append(b["input_ids"] + [self.pad_id] * pad)
            out["attention_mask"].append(b["attention_mask"] + [0] * pad)
            out["labels"].append(b["labels"] + [-100] * pad)
        return {k: torch.tensor(v) for k, v in out.items()}


def make_topics(cfg: "TrainConfig", fit_stories: list[str], stories: list[str], seed: int) -> list:
    """Topic line (or None) for each story, exactly as used in training / validation."""
    if cfg.data_version == "v1":
        return assign_topics(stories, KeywordExtractor(fit_stories), seed=seed)
    if cfg.topic_style == "keywords":     # ablation: v1-style TF-IDF keywords, but narrative only
        ex = KeywordExtractor(fit_stories)
        topics = assign_topics(stories, ex, seed=seed, dropout=cfg.topic_dropout)
        return [None if t is None else [normalize_keyword(w) for w in t] for t in topics]
    if cfg.topic_style != "natural":
        raise ValueError(f"Unknown topic_style {cfg.topic_style!r}")
    return assign_topics_v2(stories, TopicBuilder(fit_stories), seed=seed, dropout=cfg.topic_dropout)


def load_data(cfg: "TrainConfig"):
    if cfg.data_version == "v1":
        return load_split("train"), load_split("validation")
    if cfg.data_version == "v2":
        from src.dataset_v2 import load_split_v2
        return load_split_v2("train"), load_split_v2("validation")
    raise ValueError(f"Unknown data_version {cfg.data_version!r}")


def prepare_data(tokenizer, cfg: TrainConfig):
    full_train_df, val_df = load_data(cfg)
    train_df = full_train_df.head(cfg.limit_train) if cfg.limit_train else full_train_df
    if cfg.limit_val:
        val_df = val_df.head(cfg.limit_val)
    fit = full_train_df["cleaned_text"].tolist()          # topic statistics fitted on train only
    train_topics = make_topics(cfg, fit, train_df["cleaned_text"].tolist(), seed=cfg.seed)
    val_topics = make_topics(cfg, fit, val_df["cleaned_text"].tolist(), seed=cfg.seed + 1)
    train_ex = build_examples(tokenizer, train_df["cleaned_text"].tolist(), train_topics, cfg.max_length)
    val_ex = build_examples(tokenizer, val_df["cleaned_text"].tolist(), val_topics, cfg.max_length)
    lengths = sorted(len(e["input_ids"]) for e in train_ex)
    stats = {
        "train_examples": len(train_ex), "val_examples": len(val_ex),
        "train_with_topic": sum(t is not None for t in train_topics),
        "token_length_median": lengths[len(lengths) // 2], "token_length_max": lengths[-1],
        "truncated_train": sum(e["truncated"] for e in train_ex),
        "truncated_val": sum(e["truncated"] for e in val_ex),
        "train_target_tokens": sum(sum(1 for x in e["labels"] if x != -100) for e in train_ex),
        "example_topics": [t if isinstance(t, str) or t is None else "، ".join(t) for t in train_topics[:8]],
    }
    for e in train_ex + val_ex:
        e.pop("truncated")
    return train_ex, val_ex, stats


# ----------------------------------------------------------------------------- model
def build_model(cfg: TrainConfig, device: str):
    from transformers import AutoModelForCausalLM

    # Weights in fp32 on GPUs without bf16: mixed precision (fp16 autocast) is handled by the Trainer.
    import torch
    dtype = torch.bfloat16 if pick_dtype(device) == torch.bfloat16 else torch.float32
    model = AutoModelForCausalLM.from_pretrained(cfg.base_model, dtype=dtype)
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    if cfg.lora:
        from peft import LoraConfig, get_peft_model

        if cfg.gradient_checkpointing:
            model.enable_input_require_grads()
        model = get_peft_model(model, LoraConfig(
            r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
            target_modules=cfg.lora_targets, bias="none", task_type="CAUSAL_LM"))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return model, trainable, total


def chunked_lm_loss_sum(model, input_ids, attention_mask, labels, chunk_size: int = 64):
    """Sum of next-token cross-entropy over unmasked labels, without materialising full logits.

    The vocabulary projection (151,936 classes for Qwen3) is applied 64 tokens at a time
    under activation checkpointing, so only one small logits chunk exists at any moment. The
    result equals the standard causal-LM loss; it only lowers peak memory (needed on 4 GB GPUs).
    """
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    inner = model.get_base_model() if hasattr(model, "get_base_model") else model   # unwrap PEFT
    decoder = inner.get_decoder() if hasattr(inner, "get_decoder") else inner.model
    head = inner.get_output_embeddings()
    hidden = decoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
    h, y = hidden[:, :-1], labels[:, 1:]
    keep = y != -100
    h, y = h[keep], y[keep]

    def ce_sum(h_chunk, y_chunk):
        logits = head(h_chunk).float()
        return F.cross_entropy(logits, y_chunk, reduction="sum")

    total = h.new_zeros((), dtype=torch.float32)
    for i in range(0, h.shape[0], chunk_size):
        total = total + checkpoint(ce_sum, h[i:i + chunk_size], y[i:i + chunk_size], use_reentrant=False)
    return total, int(y.numel())


def make_trainer_class(chunked_loss: bool):
    from transformers import Trainer

    if not chunked_loss:
        return Trainer

    class ChunkedLossTrainer(Trainer):
        """Trainer whose loss is computed with chunked_lm_loss_sum (same value, lower memory)."""

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            total, n = chunked_lm_loss_sum(model, inputs["input_ids"], inputs["attention_mask"], inputs["labels"])
            # Same convention as Transformers: with num_items_in_batch the loss is normalised over
            # the whole accumulated batch (token-weighted), otherwise over this micro-batch.
            denom = num_items_in_batch if (num_items_in_batch is not None and self.model_accepts_loss_kwargs) else n
            loss = total / max(1, denom)
            return (loss, {"loss": loss}) if return_outputs else loss

    return ChunkedLossTrainer


def plot_losses(log_history: list[dict], path: Path, val_loss_before: float | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tr = [(h["epoch"], h["loss"]) for h in log_history if "loss" in h]
    ev = [(h["epoch"], h["eval_loss"]) for h in log_history if "eval_loss" in h and h.get("epoch")]
    if val_loss_before is not None:          # pretrained model, before any update
        ev = [(0.0, val_loss_before)] + ev
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if tr:
        ax.plot(*zip(*tr), color="#257de0", linewidth=2, label="Training loss")
    if ev:
        ax.plot(*zip(*ev), color="#f47230", linewidth=2, marker="o", markersize=8, label="Validation loss")
    ax.set(xlabel="Epoch", ylabel="Cross-entropy loss (story tokens)", title="Fine-tuning loss")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6")
    ax.legend(frameon=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def train(cfg: TrainConfig) -> dict:
    import os
    # Reduce CUDA allocator fragmentation (variable sequence lengths); harmless on large GPUs.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128,garbage_collection_threshold:0.6")
    import torch
    import transformers
    from transformers import TrainingArguments, set_seed

    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    tokenizer = load_tokenizer(cfg.base_model)
    train_ex, val_ex, data_stats = prepare_data(tokenizer, cfg)
    print("Data:", json.dumps(data_stats, ensure_ascii=False))

    model, trainable, total = build_model(cfg, device)
    print(f"Trainable parameters: {trainable:,} / {total:,} ({trainable / total:.2%})")

    mp = pick_dtype(device)
    out = Path(cfg.output_dir)
    eval_strategy = "steps" if cfg.eval_steps else "epoch"
    # Transformers 5 folded warmup_ratio into a float warmup_steps and removed group_by_length;
    # pick the right argument names so the same code runs on Colab's (possibly older) version.
    import inspect
    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    version_kwargs = ({"warmup_ratio": cfg.warmup_ratio} if "warmup_ratio" in ta_params
                      else {"warmup_steps": cfg.warmup_ratio})
    if "group_by_length" in ta_params:
        version_kwargs["group_by_length"] = True
    if device == "cuda" and "torch_empty_cache_steps" in ta_params:
        version_kwargs["torch_empty_cache_steps"] = 4   # limits allocator fragmentation on small GPUs
    args = TrainingArguments(
        output_dir=str(out / "checkpoints"),
        num_train_epochs=cfg.epochs, max_steps=cfg.max_steps,
        per_device_train_batch_size=cfg.batch_size, per_device_eval_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        learning_rate=cfg.learning_rate, lr_scheduler_type=cfg.lr_scheduler,
        weight_decay=cfg.weight_decay, **version_kwargs,
        eval_strategy=eval_strategy, save_strategy=eval_strategy,
        eval_steps=cfg.eval_steps, save_steps=cfg.eval_steps,
        logging_steps=max(1, min(10, cfg.max_steps if cfg.max_steps > 0 else 10)),
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        save_total_limit=2, report_to="none", seed=cfg.seed, data_seed=cfg.seed,
        fp16=(device == "cuda" and mp == torch.float16), bf16=(device == "cuda" and mp == torch.bfloat16),
        use_cpu=(device == "cpu"), dataloader_num_workers=0, remove_unused_columns=False,
    )
    trainer_cls = make_trainer_class(cfg.chunked_loss)
    callbacks = []
    if cfg.early_stopping_patience > 0:
        from transformers import EarlyStoppingCallback
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=cfg.early_stopping_patience))
    trainer = trainer_cls(model=model, args=args, train_dataset=train_ex, eval_dataset=val_ex,
                          data_collator=PadCollator(tokenizer.pad_token_id, pad_to_multiple_of=32),
                          callbacks=callbacks)

    base_eval = trainer.evaluate()   # validation loss BEFORE fine-tuning (same format, same masking)
    print("Validation loss before fine-tuning:", round(base_eval["eval_loss"], 4))
    if device == "cuda":             # release evaluation buffers before training (matters on small GPUs)
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    t0 = time.time()
    result = trainer.train()
    minutes = (time.time() - t0) / 60
    final_eval = trainer.evaluate()

    out.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(out))
    tokenizer.save_pretrained(str(out))
    history = trainer.state.log_history
    (out / "log_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    fig_name = cfg.loss_figure or ("training_loss_smoke.png" if cfg.max_steps > 0 else
                                   "training_loss_v1.png" if cfg.data_version == "v1" else "training_loss.png")
    plot_losses(history, FIG_DIR / fig_name, val_loss_before=base_eval["eval_loss"])

    summary = {
        "config": asdict(cfg), "data": data_stats,
        "trainable_params": trainable, "total_params": total,
        "device": device, "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "precision": "bf16" if args.bf16 else "fp16-mixed" if args.fp16 else "fp32",
        "torch": torch.__version__, "transformers": transformers.__version__, "python": platform.python_version(),
        "train_minutes": round(minutes, 2), "global_steps": result.global_step,
        "final_train_loss": round(result.training_loss, 4),
        "val_loss_before": round(base_eval["eval_loss"], 4),
        "val_loss_after": round(final_eval["eval_loss"], 4),
        "val_perplexity_before": round(math.exp(base_eval["eval_loss"]), 3),
        "val_perplexity_after": round(math.exp(final_eval["eval_loss"]), 3),
        "best_checkpoint": trainer.state.best_model_checkpoint,
    }
    (out / "training_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("config",)}, indent=2, ensure_ascii=False))
    return summary


def parse_args() -> TrainConfig:
    cfg = TrainConfig()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name, value in asdict(cfg).items():
        if isinstance(value, bool):
            p.add_argument(f"--{name.replace('_', '-')}", type=lambda x: x.lower() in ("1", "true", "yes"),
                           default=value, metavar="BOOL")
        elif isinstance(value, list):
            p.add_argument(f"--{name.replace('_', '-')}", nargs="+", default=value)
        else:
            optional_types = {"loss_figure": str}          # None defaults: int unless listed here
            typ = type(value) if value is not None else optional_types.get(name, int)
            p.add_argument(f"--{name.replace('_', '-')}", type=typ, default=value)
    return TrainConfig(**vars(p.parse_args()))


if __name__ == "__main__":
    train(parse_args())
