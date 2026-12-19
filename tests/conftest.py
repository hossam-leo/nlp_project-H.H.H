"""Shared test fixtures.

The MockStoryGenerator is used ONLY by the web-interface tests, so the UI can be
exercised without a 1.2 GB model. Its output is clearly labelled as mock text and is
never presented as a model result anywhere in the project.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.generate import GenerationResult, validate_prompt  # noqa: E402

MOCK_TEXT = "[نص تجريبي وهمي - MOCK OUTPUT, NOT A MODEL RESULT] كانت هناك قطة صغيرة."


@dataclass
class _MockLoaded:
    is_finetuned: bool = False


class MockStoryGenerator:
    """Deterministic stand-in for StoryGenerator (interface tests only)."""

    def __init__(self, finetuned: bool = False, fail: Exception | None = None):
        self.loaded = _MockLoaded(finetuned)
        self.model_label = "MOCK generator (tests only)"
        self.fail = fail
        self.calls = []

    def generate(self, mode, prompt, settings=None):
        self.calls.append((mode, prompt, settings))
        if self.fail:
            raise self.fail
        text = validate_prompt(prompt)          # same validation path as the real generator
        settings = settings.validate() if settings else None
        seed = settings.seed if settings and settings.seed is not None else 999
        story = MOCK_TEXT if mode == "generate" else f"{text} {MOCK_TEXT}"
        return GenerationResult(text=story, continuation=MOCK_TEXT, prompt=text, mode=mode,
                                settings=settings.as_dict() if settings else {}, seed=seed, new_tokens=12,
                                seconds=0.01, model_label=self.model_label, warnings=[])


@pytest.fixture
def mock_generator():
    return MockStoryGenerator()


@pytest.fixture(scope="session")
def base_tokenizer():
    from src.model_loader import DEFAULT_BASE_MODEL, load_tokenizer
    return load_tokenizer(DEFAULT_BASE_MODEL)


@pytest.fixture(scope="session")
def baseline_generator():
    """The real pretrained model (downloads ~1.2 GB on first use)."""
    from src.generate import StoryGenerator
    return StoryGenerator.load(adapter_path=None)


@pytest.fixture(scope="session")
def finetuned_generator():
    from src.generate import StoryGenerator
    from src.model_loader import find_adapter
    if find_adapter() is None:
        pytest.skip("No fine-tuned adapter in models/arabic-story-qwen3-lora (train first)")
    return StoryGenerator.load(adapter_path="auto")
