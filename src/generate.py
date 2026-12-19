"""Reusable Arabic story generation engine.

    from src.generate import StoryGenerator, GenerationSettings
    gen = StoryGenerator.load()                      # fine-tuned adapter if trained, else base model
    gen.generate_story("قطة تحب البحر").text         # mode 1: new story from a topic
    gen.continue_story("ذات مرة، كان هناك ولد صغير").text   # mode 2: continue a beginning

Command line::

    python -m src.generate --mode generate --prompt "الصداقة والشجاعة"
    python -m src.generate --mode continue --prompt "ذات مرة، كانت هناك فتاة" --seed 7
"""
from __future__ import annotations

import argparse
import re
import time
from dataclasses import asdict, dataclass, field

from src.data_preprocessing import AR_LETTER, clean_arabic_text
from src.data_quality import find_tail_opener
from src.model_loader import STORY_PREFIX, TOPIC_PREFIX, LoadedModel, load_model
from src.prompting import build_prompt

MAX_PROMPT_CHARS = 1000
MIN_ARABIC_SHARE = 0.5          # at least half of the letters in a prompt must be Arabic
MODES = ("generate", "continue")


class InvalidPromptError(ValueError):
    """Raised for empty, too long or non-Arabic prompts. The message is user-facing (Arabic + English)."""


class InvalidSettingsError(ValueError):
    """Raised when a generation setting is out of range."""


@dataclass
class GenerationSettings:
    max_new_tokens: int = 220         # v2 training stories need at most 196 tokens: room to finish
    temperature: float = 0.8
    top_p: float = 0.92
    top_k: int = 50
    repetition_penalty: float = 1.05   # 1.15 measurably suppressed topic words (see reports/evaluation_report.md)
    no_repeat_ngram_size: int = 4
    seed: int | None = None
    arabic_only: bool = True           # block tokens written in foreign scripts (Latin, CJK, Cyrillic, ...)
    science_fact: bool = True          # attach a dataset fact whose subject matches the topic/story (shown apart)

    LIMITS = {"max_new_tokens": (16, 512), "temperature": (0.1, 2.0), "top_p": (0.1, 1.0),
              "top_k": (0, 200), "repetition_penalty": (1.0, 2.0), "no_repeat_ngram_size": (0, 10)}

    def validate(self) -> "GenerationSettings":
        for name, (lo, hi) in self.LIMITS.items():
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not lo <= value <= hi:
                raise InvalidSettingsError(f"{name} must be between {lo} and {hi} (got {value!r})")
        if self.seed is not None and (not isinstance(self.seed, int) or isinstance(self.seed, bool)
                                      or not 0 <= self.seed < 2**32):
            raise InvalidSettingsError(f"seed must be an integer between 0 and 2^32-1 (got {self.seed!r})")
        for flag in ("arabic_only", "science_fact"):
            if not isinstance(getattr(self, flag), bool):
                raise InvalidSettingsError(f"{flag} must be true or false (got {getattr(self, flag)!r})")
        self.max_new_tokens = int(self.max_new_tokens)
        return self

    def as_dict(self) -> dict:
        d = asdict(self)
        d.pop("LIMITS", None)
        return d


@dataclass
class GenerationResult:
    text: str                 # the generated story (for 'continue': prompt + continuation)
    continuation: str         # only the newly generated part
    prompt: str
    mode: str
    settings: dict
    seed: int
    new_tokens: int
    seconds: float
    model_label: str
    warnings: list[str] = field(default_factory=list)
    raw_continuation: str = ""          # decoded model output before post-processing
    stopped_by_eos: bool = False        # the model ended the story itself
    science_subject: str | None = None  # a related dataset fact, shown separately from the story
    science_fact: str | None = None


def validate_prompt(prompt: object) -> str:
    """Return a cleaned prompt or raise InvalidPromptError with a bilingual message."""
    if prompt is None or not isinstance(prompt, str):
        raise InvalidPromptError("الرجاء إدخال نص. / Please enter some text.")
    text = prompt.strip()
    if not text:
        raise InvalidPromptError("النص فارغ، الرجاء كتابة موضوع أو بداية قصة. / The prompt is empty.")
    if len(text) > MAX_PROMPT_CHARS:
        raise InvalidPromptError(f"النص طويل جدًا (الحد الأقصى {MAX_PROMPT_CHARS} حرف). / "
                                 f"The prompt is too long (max {MAX_PROMPT_CHARS} characters).")
    letters = [c for c in text if c.isalpha()]
    arabic = re.findall(r"[" + AR_LETTER + r"]", text)
    if not letters or len(arabic) / len(letters) < MIN_ARABIC_SHARE:
        raise InvalidPromptError("الرجاء الكتابة باللغة العربية. / Please write the prompt in Arabic.")
    cleaned = clean_arabic_text(text)
    # the prompt must not inject our own format markers
    cleaned = cleaned.replace(TOPIC_PREFIX.strip(), "").replace(STORY_PREFIX, "").strip()
    if not cleaned:
        raise InvalidPromptError("النص لا يحتوي على كلمات صالحة. / The prompt contains no usable words.")
    return cleaned


_SENTENCE_END = re.compile(r"[.!؟?]")

# Letters of scripts that never occur in the training stories (checked: 0 of 2,500 stories).
FOREIGN_SCRIPT_RE = re.compile(
    r"[A-Za-z\u00C0-\u024F\u0370-\u03FF\u0400-\u04FF\u0590-\u05FF\u0900-\u0DFF\u0E00-\u0E7F"
    r"\u1100-\u11FF\u3040-\u30FF\u3400-\u9FFF\uAC00-\uD7AF\uF900-\uFAFF]")


def foreign_script_token_ids(tokenizer) -> list[int]:
    """Vocabulary ids whose text contains a foreign-script letter, excluding special tokens (EOS etc.).

    Byte-fragment tokens are NOT included: some of them are needed for Arabic text.
    """
    special = set(tokenizer.all_special_ids)
    pieces = tokenizer.batch_decode([[i] for i in range(len(tokenizer))])
    return [i for i, piece in enumerate(pieces) if i not in special and FOREIGN_SCRIPT_RE.search(piece)]


def postprocess(continuation: str) -> tuple[str, list[str]]:
    """Cut at format markers and at an appended science-fact template, trim an unfinished last
    sentence, normalise spacing.

    The template cut matters for the v1 adapter, which learned from the raw data to end stories
    with an unrelated fact ("وفي كتاب العلوم الذي يحبونه...") ; v2 was trained without it.
    """
    warnings = []
    tail = find_tail_opener(continuation)
    if tail >= 0:
        continuation = continuation[:tail]
        warnings.append("removed_science_tail")
    for marker in (f"\n{TOPIC_PREFIX.strip()}", TOPIC_PREFIX.strip(), f"\n{STORY_PREFIX}", STORY_PREFIX):
        idx = continuation.find(marker)
        if idx != -1:
            continuation = continuation[:idx]
    continuation = continuation.replace("\n", " ")
    ends = [m.end() for m in _SENTENCE_END.finditer(continuation)]
    if ends and ends[-1] < len(continuation.rstrip()):
        # drop the unfinished tail, but keep a closing quote that belongs to the last sentence
        cut = ends[-1] + (1 if continuation[ends[-1]:ends[-1] + 1] == '"' else 0)
        continuation = continuation[:cut]
        warnings.append("trimmed_unfinished_sentence")
    elif not ends:
        warnings.append("no_complete_sentence")
    return re.sub(r"\s+", " ", continuation).strip(), warnings


class _NoFacts:
    def find(self, *args, **kwargs):
        return None


class StoryGenerator:
    def __init__(self, loaded: LoadedModel):
        self.loaded = loaded
        self.model_label = (f"Fine-tuned: {loaded.base_model_name} + LoRA ({loaded.adapter_path})"
                            if loaded.is_finetuned else f"Baseline (not fine-tuned): {loaded.base_model_name}")
        self._foreign_ids = None
        self._fact_bank = None

    def fact_bank(self):
        if self._fact_bank is None:
            from src.science_facts import FactBank
            try:
                self._fact_bank = FactBank.load()
            except FileNotFoundError:        # data/v2 not built: run without science facts
                self._fact_bank = _NoFacts()
        return self._fact_bank

    def foreign_ids(self) -> list[int]:
        if self._foreign_ids is None:          # computed once (~1 s)
            self._foreign_ids = foreign_script_token_ids(self.loaded.tokenizer)
        return self._foreign_ids

    @classmethod
    def load(cls, adapter_path="auto", base_model=None, device="auto") -> "StoryGenerator":
        return cls(load_model(adapter_path=adapter_path, base_model=base_model, device=device))

    def generate_story(self, topic: str, settings: GenerationSettings | None = None) -> GenerationResult:
        return self.generate("generate", topic, settings)

    def continue_story(self, opening: str, settings: GenerationSettings | None = None) -> GenerationResult:
        return self.generate("continue", opening, settings)

    def generate(self, mode: str, prompt: str, settings: GenerationSettings | None = None) -> GenerationResult:
        import torch

        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        settings = (settings or GenerationSettings()).validate()
        text = validate_prompt(prompt)
        seed = settings.seed if settings.seed is not None else int(torch.randint(0, 2**31 - 1, (1,)).item())
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        tok, model = self.loaded.tokenizer, self.loaded.model
        full_prompt = build_prompt(mode, text)
        enc = tok(full_prompt, return_tensors="pt", add_special_tokens=False).to(self.loaded.device)
        extra = {"suppress_tokens": self.foreign_ids()} if settings.arabic_only else {}
        t0 = time.time()
        with torch.inference_mode():
            out = model.generate(
                **enc, do_sample=True, max_new_tokens=settings.max_new_tokens,
                temperature=settings.temperature, top_p=settings.top_p, top_k=settings.top_k,
                repetition_penalty=settings.repetition_penalty,
                no_repeat_ngram_size=settings.no_repeat_ngram_size,
                eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, **extra)
        new_ids = out[0, enc["input_ids"].shape[1]:]
        stopped = bool((new_ids == tok.eos_token_id).any())
        raw = tok.decode(new_ids, skip_special_tokens=True)
        continuation, warnings = postprocess(raw)
        if not continuation:
            warnings.append("empty_output")
        story = continuation if mode == "generate" else f"{text} {continuation}".strip()
        subject = fact = None
        if settings.science_fact:
            found = self.fact_bank().find(topic=text if mode == "generate" else "", story=story, seed=seed)
            if found:
                subject, fact = found.subject, found.fact
        return GenerationResult(text=story, continuation=continuation, prompt=text, mode=mode,
                                settings=settings.as_dict(), seed=seed, new_tokens=int(new_ids.shape[0]),
                                seconds=round(time.time() - t0, 2), model_label=self.model_label,
                                warnings=warnings, raw_continuation=raw, stopped_by_eos=stopped,
                                science_subject=subject, science_fact=fact)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=MODES, default="generate")
    p.add_argument("--prompt", required=True)
    p.add_argument("--adapter", default="auto", help='"auto", "none" (baseline) or a path')
    for name, value in GenerationSettings().as_dict().items():
        if isinstance(value, bool):
            p.add_argument(f"--{name.replace('_', '-')}", type=lambda v: v.lower() in ("1", "true", "yes"),
                           default=value, help="true/false")
        else:
            p.add_argument(f"--{name.replace('_', '-')}", type=float if isinstance(value, float) else int,
                           default=value)
    a = p.parse_args()
    settings = GenerationSettings(**{k: getattr(a, k) for k in GenerationSettings().as_dict()})
    gen = StoryGenerator.load(adapter_path=None if a.adapter == "none" else a.adapter)
    r = gen.generate(a.mode, a.prompt, settings)
    print(f"[{r.model_label} | seed={r.seed} | {r.new_tokens} tokens | {r.seconds}s]\n")
    print(r.text)
    if r.science_fact:
        print(f"\nمعلومة علمية عن {r.science_subject}: {r.science_fact}")


if __name__ == "__main__":
    main()
