"""Model / tokenizer loading."""
import pytest

from src.model_loader import (DEFAULT_BASE_MODEL, find_adapter, load_model, pick_dtype, resolve_device)


def test_resolve_device_returns_known_value():
    assert resolve_device() in ("cpu", "cuda")
    assert resolve_device("cpu") == "cpu"


def test_cpu_uses_float32():
    import torch
    assert pick_dtype("cpu") == torch.float32


def test_find_adapter_on_empty_dir(tmp_path):
    assert find_adapter(tmp_path) is None


def test_load_model_with_missing_adapter_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(adapter_path=tmp_path)


@pytest.mark.model
def test_load_baseline_model(baseline_generator):
    loaded = baseline_generator.loaded
    assert loaded.base_model_name == DEFAULT_BASE_MODEL and not loaded.is_finetuned
    assert loaded.tokenizer.pad_token_id is not None
    assert not loaded.model.training


@pytest.mark.model
def test_load_finetuned_adapter(finetuned_generator):
    assert finetuned_generator.loaded.is_finetuned
    assert finetuned_generator.loaded.base_model_name == DEFAULT_BASE_MODEL
