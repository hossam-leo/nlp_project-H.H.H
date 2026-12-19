"""Prompt format, keyword topics and tokenization for causal LM training."""
import pytest

from src.data_preprocessing import load_split
from src.model_loader import STORY_PREFIX, TOPIC_PREFIX
from src.prompting import KeywordExtractor, assign_topics, build_prompt, build_training_text, tokenize_words
from src.train import PadCollator, encode_example

STORY = "ذات مرة، كانت هناك قطة صغيرة تحب البحر. في يوم من الأيام، ذهبت إلى الشاطئ."


def test_build_prompt_modes():
    assert build_prompt("generate", "البحر") == f"{TOPIC_PREFIX}البحر\n{STORY_PREFIX}"
    assert build_prompt("continue", "ذات مرة") == f"{STORY_PREFIX} ذات مرة"
    with pytest.raises(ValueError):
        build_prompt("translate", "x")


def test_training_text_story_starts_with_space():
    prompt, story = build_training_text(STORY, ["البحر", "قطة"])
    assert prompt == f"{TOPIC_PREFIX}البحر، قطة\n{STORY_PREFIX}" and story == " " + STORY
    prompt, _ = build_training_text(STORY, None)
    assert prompt == STORY_PREFIX


def test_keywords_and_topic_assignment_are_reproducible():
    docs = load_split("train")["cleaned_text"].tolist()
    ke = KeywordExtractor(docs)
    kws = ke.keywords(docs[1])
    assert len(kws) == 3 and set(kws) <= set(tokenize_words(docs[1]))
    a, b = assign_topics(docs, ke, seed=42), assign_topics(docs, ke, seed=42)
    assert a == b
    assert 0.4 < sum(t is not None for t in a) / len(a) < 0.6     # ~50% topic dropout


def test_arabic_roundtrip(base_tokenizer):
    ids = base_tokenizer(" " + STORY, add_special_tokens=False)["input_ids"]
    assert base_tokenizer.decode(ids) == " " + STORY
    assert base_tokenizer.eos_token is not None and base_tokenizer.pad_token is not None


def test_encode_example_masks_prompt_and_appends_eos(base_tokenizer):
    prompt, story = build_training_text(STORY, ["البحر"])
    ex = encode_example(base_tokenizer, prompt, story, max_length=384)
    n_prompt = len(base_tokenizer(prompt, add_special_tokens=False)["input_ids"])
    assert ex["labels"][:n_prompt] == [-100] * n_prompt
    assert ex["labels"][n_prompt:] == ex["input_ids"][n_prompt:]
    assert ex["input_ids"][-1] == base_tokenizer.eos_token_id
    assert len(ex["input_ids"]) == len(ex["attention_mask"]) == len(ex["labels"]) and not ex["truncated"]


def test_truncation(base_tokenizer):
    ex = encode_example(base_tokenizer, STORY_PREFIX, " " + STORY * 20, max_length=64)
    assert len(ex["input_ids"]) == 64 and ex["truncated"]


def test_pad_collator(base_tokenizer):
    exs = [encode_example(base_tokenizer, STORY_PREFIX, s, 384) for s in (" قصة قصيرة.", " " + STORY)]
    for e in exs:
        e.pop("truncated")
    batch = PadCollator(base_tokenizer.pad_token_id)(exs)
    n = max(len(e["input_ids"]) for e in exs)
    assert batch["input_ids"].shape == batch["labels"].shape == batch["attention_mask"].shape == (2, n)
    short = len(exs[0]["input_ids"])
    assert (batch["labels"][0, short:] == -100).all() and (batch["attention_mask"][0, short:] == 0).all()


def test_all_training_stories_fit_max_length(base_tokenizer):
    stories = load_split("train")["cleaned_text"].tolist()
    lengths = [len(base_tokenizer(" " + s, add_special_tokens=False)["input_ids"]) + 20 for s in stories]
    assert sum(l <= 384 for l in lengths) / len(lengths) > 0.99


def test_pad_collator_rounds_length_to_multiple(base_tokenizer):
    ex = encode_example(base_tokenizer, STORY_PREFIX, " " + STORY, 384)
    ex.pop("truncated")
    batch = PadCollator(base_tokenizer.pad_token_id, pad_to_multiple_of=32)([ex])
    assert batch["input_ids"].shape[1] % 32 == 0 and batch["input_ids"].shape[1] >= len(ex["input_ids"])
    assert int(batch["attention_mask"].sum()) == len(ex["input_ids"])


def test_chunked_loss_equals_builtin_loss_and_gradients():
    """Memory-saving chunked loss must give the same loss and gradients as the model's own loss."""
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from src.train import chunked_lm_loss_sum

    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=500, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, tie_word_embeddings=True)
    model = Qwen3ForCausalLM(cfg).eval()
    ids = torch.randint(0, 500, (2, 150))
    mask = torch.ones_like(ids)
    mask[1, 120:] = 0
    labels = ids.clone()
    labels[:, :10] = -100
    labels[1, 120:] = -100

    ref = model(input_ids=ids, attention_mask=mask, labels=labels).loss
    ref.backward()
    g_ref = [p.grad.clone() for p in model.parameters()]
    model.zero_grad()
    total, n = chunked_lm_loss_sum(model, ids, mask, labels, chunk_size=37)
    (total / n).backward()
    assert torch.allclose(total / n, ref, atol=1e-5)
    for a, b in zip(g_ref, (p.grad for p in model.parameters())):
        assert torch.allclose(a, b, atol=1e-5)
