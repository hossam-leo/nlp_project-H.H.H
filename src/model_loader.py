"""Load the pretrained base model, the fine-tuned LoRA adapter and the tokenizer.

Selected base model: ``Qwen/Qwen3-0.6B-Base`` (Apache-2.0, decoder-only, multilingual
including Arabic). See ``reports/model_selection.md`` for the comparison.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path

# Transformers >= 5 downloads and runs optimised "hub kernels" (e.g. Liger) by default when the
# `kernels` package is installed. They need Triton (unavailable on Windows) and fetch remote code,
# so we use the standard PyTorch layers everywhere. Set USE_HUB_KERNELS=1 to opt back in.
os.environ.setdefault("USE_HUB_KERNELS", "0")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"

DEFAULT_BASE_MODEL = "Qwen/Qwen3-0.6B-Base"
V1_ADAPTER_DIR = MODELS_DIR / "arabic-story-qwen3-lora"          # first model (2,500 stories incl. science tail)
V2_ADAPTER_DIR = MODELS_DIR / "arabic-story-qwen3-lora-v2"       # improved model (see reports/v2/)
# The app/CLI use v2 once it has been trained, otherwise v1.
DEFAULT_ADAPTER_DIR = V2_ADAPTER_DIR if (V2_ADAPTER_DIR / "adapter_config.json").exists() else V1_ADAPTER_DIR

# Prompt format shared by training, evaluation and generation.
TOPIC_PREFIX = "الموضوع: "
STORY_PREFIX = "القصة:"   # the story itself starts with a space (BPE-friendly)

log = logging.getLogger(__name__)


@dataclass
class LoadedModel:
    model: "object"
    tokenizer: "object"
    device: str
    base_model_name: str
    adapter_path: str | None

    @property
    def is_finetuned(self) -> bool:
        return self.adapter_path is not None


def resolve_device(preferred: str = "auto") -> str:
    """Return 'cuda' when a usable GPU is present, otherwise 'cpu'."""
    import torch

    if preferred != "auto":
        return preferred
    if torch.cuda.is_available():
        try:
            torch.zeros(1, device="cuda")
            return "cuda"
        except Exception as exc:  # e.g. a GPU architecture the installed build does not support
            log.warning("CUDA is present but unusable (%s); using CPU", exc)
    return "cpu"


def pick_dtype(device: str):
    """bf16 on GPUs that support it, fp16 on other modern GPUs, fp32 on CPU and old GPUs."""
    import torch

    if device != "cuda":
        return torch.float32
    major, _ = torch.cuda.get_device_capability(0)
    if torch.cuda.is_bf16_supported() and major >= 8:
        return torch.bfloat16
    if major >= 7:          # e.g. Colab T4 (sm_75)
        return torch.float16
    return torch.float32    # Pascal and older: fp16 is slow and unstable


def load_tokenizer(name_or_path: str = DEFAULT_BASE_MODEL):
    """Load the tokenizer and make sure EOS and padding are defined."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name_or_path)
    if tok.eos_token is None:
        raise ValueError(f"Tokenizer of {name_or_path} has no EOS token")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"   # training; generation switches to left for batches
    return tok


def find_adapter(path: str | Path | None = None) -> Path | None:
    """Return the adapter directory if it exists and contains a trained adapter."""
    p = Path(path) if path else DEFAULT_ADAPTER_DIR
    return p if (p / "adapter_config.json").exists() else None


def adapter_base_model(adapter_dir: Path) -> str:
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    return cfg.get("base_model_name_or_path") or DEFAULT_BASE_MODEL


def load_model(adapter_path: str | Path | None = "auto", base_model: str | None = None,
               device: str = "auto", merge: bool = True) -> LoadedModel:
    """Load the base model, plus the LoRA adapter when one is available.

    adapter_path: "auto" -> use models/arabic-story-qwen3-lora if trained;
                  None   -> base (pretrained, not fine-tuned) model only;
                  a path -> that adapter (raises if missing).
    """
    import torch
    from transformers import AutoModelForCausalLM

    if adapter_path == "auto":
        adapter_dir = find_adapter()
    elif adapter_path is None:
        adapter_dir = None
    else:
        adapter_dir = find_adapter(adapter_path)
        if adapter_dir is None:
            raise FileNotFoundError(f"No trained adapter (adapter_config.json) found in {adapter_path}")

    base_name = base_model or (adapter_base_model(adapter_dir) if adapter_dir else DEFAULT_BASE_MODEL)
    device = resolve_device(device)
    dtype = pick_dtype(device)

    tokenizer = load_tokenizer(str(adapter_dir) if adapter_dir and (adapter_dir / "tokenizer_config.json").exists()
                               else base_name)
    model = AutoModelForCausalLM.from_pretrained(base_name, dtype=dtype)
    if adapter_dir is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_dir))
        if merge:
            model = model.merge_and_unload()
    model.to(device).eval()
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    return LoadedModel(model, tokenizer, device, base_name, str(adapter_dir) if adapter_dir else None)
