"""Generation engine: input validation, settings, post-processing, and real-model generation."""
import pytest

from src.evaluation import arabic_share, keyword_recall, repetition_metrics
from src.generate import (GenerationSettings, InvalidPromptError, InvalidSettingsError, postprocess,
                          validate_prompt)


# --------------------------------------------------------------------------- prompt validation
@pytest.mark.parametrize("bad", [None, "", "   ", "\n\t", 123, ["قصة"],
                                 "Once upon a time there was a cat", "12345 !!!", "x" * 50,
                                 "قصة " * 400])
def test_invalid_prompts_rejected(bad):
    with pytest.raises(InvalidPromptError):
        validate_prompt(bad)


def test_valid_prompt_is_cleaned():
    assert validate_prompt("  قطة   صغيرة ، تحب البحر  ") == "قطة صغيرة، تحب البحر"


def test_format_markers_cannot_be_injected():
    assert "الموضوع" not in validate_prompt("الموضوع: البحر القصة: قطة")


def test_mixed_language_prompt_with_mostly_arabic_is_accepted():
    assert validate_prompt("قصة عن روبوت اسمه Robo يحب الزهور")


# --------------------------------------------------------------------------- settings
def test_default_settings_valid():
    s = GenerationSettings().validate()
    assert s.max_new_tokens == 220 and s.repetition_penalty > 1.0 and s.no_repeat_ngram_size >= 3


@pytest.mark.parametrize("field,value", [("max_new_tokens", 0), ("max_new_tokens", 5000), ("temperature", 0),
                                         ("temperature", 3.0), ("top_p", 0.0), ("top_p", 1.5),
                                         ("repetition_penalty", 0.5), ("seed", -1), ("seed", "abc"),
                                         ("temperature", "hot")])
def test_invalid_settings_rejected(field, value):
    with pytest.raises(InvalidSettingsError):
        GenerationSettings(**{field: value}).validate()


# --------------------------------------------------------------------------- post-processing
def test_postprocess_trims_unfinished_sentence():
    text, warnings = postprocess(" ذهبت القطة إلى البحر. ثم رأت سمكة! وبعد ذلك كانت")
    assert text == "ذهبت القطة إلى البحر. ثم رأت سمكة!" and "trimmed_unfinished_sentence" in warnings


def test_postprocess_keeps_closing_quote_and_cuts_format_leak():
    text, _ = postprocess(' قالت: "مرحبا!" ثم ضحكت.\nالموضوع: شيء آخر')
    assert text == 'قالت: "مرحبا!" ثم ضحكت.'


def test_metrics_helpers():
    m = repetition_metrics("قطة قطة قطة قطة قطة قطة")
    assert m["repeated_trigram_ratio"] > 0.5 and m["distinct_1"] < 0.2
    assert arabic_share("قصة story") == pytest.approx(3 / 8)
    assert keyword_recall("قطة صغيرة تحب البحر", "ذهبت القطة إلى البحر") == pytest.approx(2 / 3)


# --------------------------------------------------------------------------- real model
@pytest.mark.model
def test_baseline_model_generates_arabic(baseline_generator):
    s = GenerationSettings(max_new_tokens=40, seed=7)
    r = baseline_generator.generate_story("قطة صغيرة تحب البحر", s)
    assert r.new_tokens <= 40 and r.seed == 7 and "Baseline" in r.model_label
    assert r.text == r.continuation


@pytest.mark.model
def test_generation_is_reproducible_with_seed(baseline_generator):
    s = GenerationSettings(max_new_tokens=30, seed=123)
    a = baseline_generator.continue_story("ذات مرة، كان هناك ولد صغير", s)
    b = baseline_generator.continue_story("ذات مرة، كان هناك ولد صغير", s)
    assert a.text == b.text and a.text.startswith("ذات مرة، كان هناك ولد صغير")


@pytest.mark.model
def test_empty_prompt_rejected_by_real_generator(baseline_generator):
    with pytest.raises(InvalidPromptError):
        baseline_generator.generate_story("   ")


@pytest.mark.model
def test_finetuned_model_generates_arabic_story(finetuned_generator):
    r = finetuned_generator.generate_story("قطة صغيرة تحب البحر", GenerationSettings(seed=1))
    assert "Fine-tuned" in r.model_label
    assert len(r.continuation.split()) >= 20
    assert arabic_share(r.continuation) > 0.9
    assert repetition_metrics(r.continuation)["repeated_trigram_ratio"] < 0.2


def test_settings_reject_non_bool_arabic_only():
    with pytest.raises(InvalidSettingsError):
        GenerationSettings(arabic_only="yes").validate()


def test_foreign_script_ids_exclude_special_and_arabic_tokens(base_tokenizer):
    """Blocked ids: tokens with foreign letters only, never EOS/special tokens or tokens our data uses."""
    from src.data_preprocessing import load_split
    from src.generate import foreign_script_token_ids

    blocked = set(foreign_script_token_ids(base_tokenizer))
    assert len(blocked) > 1000
    assert base_tokenizer.eos_token_id not in blocked
    assert not blocked & set(base_tokenizer.all_special_ids)
    used = set()
    for story in load_split("train")["cleaned_text"].head(300):
        used.update(base_tokenizer(" " + story, add_special_tokens=False)["input_ids"])
    assert not blocked & used
    assert base_tokenizer("hello", add_special_tokens=False)["input_ids"][0] in blocked


@pytest.mark.model
def test_finetuned_output_contains_no_foreign_script(finetuned_generator):
    from src.generate import FOREIGN_SCRIPT_RE

    for seed in range(3):
        r = finetuned_generator.continue_story("ذات مرة، كان هناك ولد صغير يحب النجوم. كل ليلة كان يصعد إلى سطح البيت.",
                                               GenerationSettings(seed=seed, max_new_tokens=120))
        assert not FOREIGN_SCRIPT_RE.search(r.continuation), r.continuation
