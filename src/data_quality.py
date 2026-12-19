"""Dataset audit for ArabicSci_Story: science-tail segmentation, quality checks and KEEP/REVIEW/REMOVE.

Finding that motivates this module (verified on all 30,000 raw stories, see
``reports/v2/dataset_inspection_report.md``): every story is a short narrative followed by
ONE appended science fact written from one of 15 fixed templates, e.g.

    ... أكلت التفاحة بأكملها وشعرت بالسعادة. النهاية. وهمس أحدهم للآخر بفخر: أتعرف أن يتكون
    الضوء الأبيض من كل ألوان الطيف مجتمعة...؟ وكانا يتحدثان عن الألوان.

The fact's subject is chosen independently of the narrative, so training on the raw text
teaches the model to end every story by jumping to an unrelated subject. ``split_story``
separates the two parts without changing a single character of either.

Nothing here rewrites story text. Quality classification is conservative: a story is only
REMOVE-d for clear, mechanical reasons (duplicates, corruption, garbling, too short); anything
uncertain goes to REVIEW and is excluded from training but kept in the reports.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import numpy as np

from src.data_preprocessing import AR_LETTER, DIACRITICS_RE, TATWEEL, normalized_key

# ----------------------------------------------------------------------------- science-tail templates
# (template id, regex). Every pattern must run to the end of the text. Groups: subj, fact.
_S = r"(?P<subj>[^.:؟!]+?)"
_F = r"(?P<fact>.+?)"
TAIL_TEMPLATES: list[tuple[str, str]] = [
    ("science_lesson", r"وفي درس العلوم ذلك الأسبوع، تعلموا عن " + _S + r" حقيقة مهمة: " + _F),
    ("teacher_question", r"وفي اليوم التالي، سألت المعلمة الجميع عن " + _S + r"، فأجاب أحدهم بثقة: " + _F),
    ("end_of_day", r"وفي نهاية اليوم، تذكروا معلومة جميلة عن " + _S + r": " + _F),
    ("looking_around", r"وبينما ينظرون حولهم، لاحظوا " + _S + r"، فقال أحدهم بفرح: " + _F),
    ("science_book", r"وفي كتاب العلوم الذي يحبونه، كانت هناك صفحة عن " + _S + r" تقول: " + _F),
    ("after_play", r"وبعد انتهاء اللعب، جلسوا يتأملون " + _S + r"، وتذكروا أن " + _F),
    ("from_afar", r"ومن بعيد، نظروا إلى " + _S + r" وتذكروا حقيقة ممتعة: " + _F),
    ("remembered_school", r"وفجأة تذكروا شيئاً تعلموه عن " + _S + r" في المدرسة: " + _F),
    ("before_sleep", r"وقبل أن ينام الجميع، حكى أحدهم حقيقة عن " + _S + r": " + _F),
    ("way_back", r"وفي طريق العودة، تحدثوا معاً عن " + _S + r"، وتذكروا أن " + _F),
    ("laughed", r"وضحكوا معاً عندما تذكروا أن " + _F + r"، وكانوا يتحدثون عن " + _S + r"\.?"),
    ("resting_question", r"وبينما كانوا يستريحون، سأل أحدهم: " + _F + r" فسُرّوا جميعاً بهذه المعلومة عن " + _S + r"\.?"),
    ("whisper", r"وهمس أحدهم للآخر بفخر: " + _F + r" وكانا يتحدثان عن " + _S + r"\.?"),
    ("grandmother", r"وفي نهاية القصة، أضافت الجدة: " + _F + r" كانت تتحدث عن " + _S + r"\.?"),
    ("mother_goodbye", r"وقالت الأم وهي تودعهم: " + _F + r" كانت تتحدث عن " + _S + r"\.?"),
]
_TAIL_RES = [(name, re.compile(r"(?:^|(?<=\s))" + pat + r"\s*$", re.DOTALL)) for name, pat in TAIL_TEMPLATES]
# The opening words of every template; used to detect a science tail inside generated text.
TAIL_OPENERS = [re.split(r"\(\?P", pat)[0].rstrip(" :،") for _, pat in TAIL_TEMPLATES]
_TAIL_OPENER_RE = re.compile("|".join(re.escape(o) for o in sorted(set(TAIL_OPENERS), key=len, reverse=True)))


@dataclass
class SplitStory:
    narrative: str
    tail: str
    template: str | None
    subject: str | None
    fact: str | None


def split_story(text: str) -> SplitStory:
    """Separate the narrative from the appended science-fact tail (exact substrings, no edits)."""
    text = text.strip()
    best = None
    for name, rx in _TAIL_RES:
        m = rx.search(text)
        if m and (best is None or m.start() > best[1].start()):
            best = (name, m)
    if best is None:
        return SplitStory(text, "", None, None, None)
    name, m = best
    return SplitStory(text[:m.start()].rstrip(), text[m.start():].strip(), name,
                      m.group("subj").strip(), m.group("fact").strip())


def find_tail_opener(text: str) -> int:
    """Index where a templated science tail starts in (generated) text, or -1."""
    m = _TAIL_OPENER_RE.search(text)
    return m.start() if m else -1


def strip_science_tail(text: str) -> str:
    """Cut generated text at the first science-tail template opener (used for the v1 model)."""
    i = find_tail_opener(text)
    return text[:i].rstrip() if i >= 0 else text


# ----------------------------------------------------------------------------- word helpers
_AR_WORD_RE = re.compile(r"[" + AR_LETTER + r"]+")
_AL_PREFIXES = ("وال", "بال", "فال", "كال", "لل", "ال")


def plain(s: str) -> str:
    return DIACRITICS_RE.sub("", s).replace(TATWEEL, "")


def strip_al(w: str) -> str:
    for p in _AL_PREFIXES:
        if w.startswith(p) and len(w) - len(p) >= 2:
            return w[len(p):]
    return w


def subject_in_narrative(subject: str | None, narrative: str) -> bool:
    """True when every content word of the fact's subject occurs in the narrative (light stemming)."""
    if not subject:
        return False
    subj = [strip_al(w) for w in _AR_WORD_RE.findall(plain(subject)) if len(w) >= 2]
    words = {strip_al(w) for w in _AR_WORD_RE.findall(plain(narrative))}
    norm = lambda w: w.replace("ة", "ه").replace("ى", "ي")  # noqa: E731
    words = {norm(w) for w in words}
    return bool(subj) and all(any(norm(s) == w or (len(s) >= 4 and w.startswith(norm(s))) for w in words)
                              for s in subj)


# ----------------------------------------------------------------------------- quality signals
_SENT_SPLIT_RE = re.compile(r"(?<=[.!؟?])\s+")
_LATIN_WORD_RE = re.compile(r"[A-Za-z]{2,}")
_FOREIGN_LETTER_RE = re.compile(r"[A-Za-z\u00C0-\u024F\u0370-\u03FF\u0400-\u04FF\u0590-\u05FF\u3040-\u30FF\u3400-\u9FFF]")
_REPEATED_WORD_RE = re.compile(r"(?<!\S)(\S+)(?:\s+\1){3,}(?!\S)")   # same word 4+ times in a row
_FRAGMENT_START_RE = re.compile(r"^(?:مرة[،,]|[،,.!؟:؛)\]»\-])")       # e.g. " مرة، كان هناك" (lost "ذات")
# Closing words/phrases that typically appear in a finished children's story's last sentence.
_ENDING_CUE_RE = re.compile(
    r"النهاية|منذ ذلك|ومنذ|من ذلك اليوم|بعد ذلك اليوم|عاشوا|بسعادة|سعيد|سعداء|تعلم|أدرك|فرح|ابتسم|شكر|"
    r"أصدقاء|في النهاية|مرة أخرى|معا|معاً|أبدا|أبداً|دائما|دائماً|عاد|عادت|عادوا|نام|نامت|حزين|فخور|ممتن|أحب|"
    r"استمتع|ضحك|عانق|المنزل|البيت")
_CORRUPT_RE = re.compile("[\ufffd\u00c3\u00d8\u00d9]")               # replacement char / UTF-8 mojibake


def sentences(text: str) -> list[str]:
    return [s for s in _SENT_SPLIT_RE.split(text.strip()) if s.strip()]


def quality_signals(narrative: str) -> dict:
    words = narrative.split()
    sents = sentences(narrative)
    letters = [c for c in narrative if c.isalpha()]
    arabic = len(re.findall(r"[" + AR_LETTER + r"]", narrative))
    norm_sents = [normalized_key(s) for s in sents]
    dup_sents = len(norm_sents) - len(set(norm_sents))
    # longest stretch of words without sentence-final punctuation
    longest_run = max((len(s.split()) for s in sents), default=0)
    return {
        "narrative_words": len(words),
        "narrative_sentences": len(sents),
        "arabic_letter_share": arabic / len(letters) if letters else 0.0,
        "latin_words": len(_LATIN_WORD_RE.findall(narrative)),
        "foreign_letters": len(_FOREIGN_LETTER_RE.findall(narrative)),
        "repeated_word_run": bool(_REPEATED_WORD_RE.search(narrative)),
        "duplicate_sentences": dup_sents,
        "longest_sentence_words": longest_run,
        "fragment_start": bool(_FRAGMENT_START_RE.match(narrative.strip())),
        "ending_cue": bool(_ENDING_CUE_RE.search(plain(sents[-1]))) if sents else False,
        "odd_quotes": (narrative.count('"') % 2 == 1) or (narrative.count("«") != narrative.count("»")),
        "ends_with_punct": bool(re.search(r"[.!؟?][\"»)]?\s*$", narrative.strip())),
        "corrupted_chars": bool(_CORRUPT_RE.search(narrative)),
        "control_chars": any(unicodedata.category(c) == "Cc" and c not in "\n\t" for c in narrative),
    }


# Thresholds (documented in the report). REMOVE = clearly unusable; REVIEW = uncertain.
MIN_WORDS_REMOVE = 25
MIN_WORDS_REVIEW = 45
MAX_WORDS_REVIEW = 330          # far above the observed maximum (84); kept as a safety net
CAP_WORDS = 70                  # the source stories were cut at ~80 words: at/above this length a
                                # last sentence without any closing cue suggests a lost ending
RUN_ON_WORDS_REVIEW = 70        # a "sentence" this long means missing punctuation
NEAR_DUP_REMOVE = 0.80          # MinHash-estimated Jaccard of word 3-grams
NEAR_DUP_REVIEW = 0.60
PPL_REVIEW_QUANTILE = 0.97      # highest-perplexity 3% (if perplexity was computed)


def classify(sig: dict, tail_found: bool, exact_dup: bool, near_dup_sim: float,
             ppl_flag: bool = False) -> tuple[str, list[str]]:
    """Return ("KEEP" | "REVIEW" | "REMOVE", reasons)."""
    remove, review = [], []
    if exact_dup:
        remove.append("exact duplicate narrative (normalized)")
    if near_dup_sim >= NEAR_DUP_REMOVE:
        remove.append(f"near-duplicate narrative (est. Jaccard {near_dup_sim:.2f})")
    elif near_dup_sim >= NEAR_DUP_REVIEW:
        review.append(f"similar to another narrative (est. Jaccard {near_dup_sim:.2f})")
    if sig["narrative_words"] < MIN_WORDS_REMOVE:
        remove.append(f"narrative too short ({sig['narrative_words']} words)")
    elif sig["narrative_words"] < MIN_WORDS_REVIEW:
        review.append(f"short narrative ({sig['narrative_words']} words)")
    if sig["narrative_words"] > MAX_WORDS_REVIEW:
        review.append(f"very long narrative ({sig['narrative_words']} words)")
    if sig["corrupted_chars"] or sig["control_chars"]:
        remove.append("corrupted characters")
    if sig["arabic_letter_share"] < 0.90:
        remove.append(f"not mainly Arabic ({sig['arabic_letter_share']:.0%} Arabic letters)")
    elif sig["latin_words"] > 0:
        review.append(f"untranslated Latin words ({sig['latin_words']})")
    if sig["repeated_word_run"]:
        remove.append("garbled: same word repeated 4+ times in a row")
    if sig["duplicate_sentences"] >= 2:
        remove.append(f"garbled: {sig['duplicate_sentences']} repeated sentences")
    elif sig["duplicate_sentences"] == 1:
        review.append("one sentence repeated")
    if sig["fragment_start"]:
        review.append("opening looks cut off")
    if sig.get("odd_quotes"):
        review.append("unbalanced quotation marks (dialogue may be cut)")
    if not sig.get("ending_cue", True) and sig["narrative_words"] >= CAP_WORDS:
        review.append("long narrative whose last sentence has no closing cue (ending possibly cut)")
    if not sig["ends_with_punct"]:
        review.append("narrative does not end with sentence punctuation")
    if sig["longest_sentence_words"] > RUN_ON_WORDS_REVIEW:
        review.append(f"run-on text without punctuation ({sig['longest_sentence_words']} words)")
    if not tail_found:
        review.append("science-tail template not found (narrative boundary uncertain)")
    if ppl_flag:
        review.append("very high base-model perplexity (possibly unnatural Arabic)")
    if remove:
        return "REMOVE", remove + review
    if review:
        return "REVIEW", review
    return "KEEP", []


# ----------------------------------------------------------------------------- near duplicates
def _shingles(text: str, n: int = 3) -> set[str]:
    w = normalized_key(text).split()
    return {" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}


def minhash_near_duplicates(texts: list[str], num_perm: int = 64, bands: int = 16, seed: int = 0
                            ) -> tuple[np.ndarray, np.ndarray]:
    """For each text, the best estimated Jaccard similarity to an EARLIER text and that text's index.

    MinHash with LSH banding (16 bands x 4 rows): pairs above ~0.5 Jaccard are found with high
    probability; similarity is then estimated from the full 64-value signatures. Earlier texts
    win, so the first occurrence is always kept.
    """
    import zlib

    rng = np.random.default_rng(seed)
    prime = np.uint64((1 << 61) - 1)
    a = rng.integers(1, (1 << 61) - 1, size=num_perm, dtype=np.uint64)
    b = rng.integers(0, (1 << 61) - 1, size=num_perm, dtype=np.uint64)
    sigs = np.empty((len(texts), num_perm), dtype=np.uint64)
    for i, t in enumerate(texts):
        h = np.fromiter((zlib.crc32(s.encode("utf-8")) for s in _shingles(t)), dtype=np.uint64)
        with np.errstate(over="ignore"):
            sigs[i] = ((np.outer(h, a) + b) % prime).min(axis=0)
    rows = num_perm // bands
    best = np.zeros(len(texts))
    best_idx = np.full(len(texts), -1)
    for band in range(bands):
        buckets: dict[bytes, list[int]] = {}
        for i in range(len(texts)):
            buckets.setdefault(sigs[i, band * rows:(band + 1) * rows].tobytes(), []).append(i)
        for members in buckets.values():
            if len(members) < 2:
                continue
            for k, j in enumerate(members[1:], start=1):
                earlier = np.array(members[:k])
                sims = (sigs[earlier] == sigs[j]).mean(axis=1)
                m = int(sims.argmax())
                if sims[m] > best[j]:
                    best[j], best_idx[j] = sims[m], earlier[m]
    return best, best_idx
