"""Topic-matched science facts taken verbatim from the dataset (no generated science).

In the raw dataset every story ends with a science fact whose subject is unrelated to the story
(0.46% match, see reports/v2/dataset_inspection_report.md). v2 trains the model on narratives
only and keeps the project's "science story" identity differently: after a story is generated,
a fact is shown *separately* only when its subject actually matches the topic or the story.
The facts are the dataset's own sentences with the template lead-in ("أتعرف أن ...") removed, so
no factual content is invented by the 0.6B model (the v1 model garbled 6 of 19 such endings).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pandas as pd

from src.data_preprocessing import AR_LETTER, CSV_ENCODING
from src.data_quality import plain, strip_al

FACTS_CSV = Path(__file__).resolve().parents[1] / "data" / "v2" / "science_facts.csv"
_LEAD_IN_RE = re.compile(r"^(?:أتعرف|هل تعلمون|هل تعلم|اعرفوا|وتذكروا دائماً|وتذكروا دائما|تذكروا)\s+أن\s+")
_WORD_RE = re.compile(r"[" + AR_LETTER + r"]+")


def clean_fact(fact: str) -> str:
    """Drop the template lead-in and turn the quiz question mark into a full stop."""
    f = _LEAD_IN_RE.sub("", fact.strip())
    f = re.sub(r"\s*[؟?]\s*$", ".", f)
    return f if f.endswith((".", "!")) else f + "."


def _stem_list(text: str) -> list[str]:
    out = []
    for w in _WORD_RE.findall(plain(text)):
        s = strip_al(w).replace("ة", "ه").replace("ى", "ي")
        if len(s) >= 2:
            out.append(s[:-1] if s.endswith("ه") and len(s) >= 3 else s)   # قطه -> قط (feminine ending)
    return out


def _stems(text: str) -> set[str]:
    return set(_stem_list(text))


# A word matches a subject stem only if it is the stem itself or the stem plus a plural/dual
# ending (نحل -> نحلات). Free prefix matching let unrelated words through in the Kaggle
# evaluation: ذهبية (golden) and ذهبوا (they went) both matched the subject الذهب (gold).
_PLURAL_SUFFIXES = ("", "ات", "ان", "ين", "ون")
# A subject found only in the story must be mentioned at least this often, so a passing mention
# (one "الأشجار" in a story about a boy afraid of the dark) does not attach an off-topic fact.
STORY_MIN_MENTIONS = 2


@dataclass(frozen=True)
class ScienceFact:
    subject: str
    fact: str
    matched_in: str        # "topic" or "story"


class FactBank:
    def __init__(self, facts: pd.DataFrame):
        bank: dict[str, list[str]] = {}
        for subj, fact in zip(facts["science_subject"], facts["science_fact"]):
            f = clean_fact(str(fact))
            if f not in bank.setdefault(str(subj), []):
                bank[str(subj)].append(f)
        self.facts = bank
        self._subject_stems = {s: _stems(s) for s in bank}

    @classmethod
    @lru_cache(maxsize=1)
    def load(cls, path: Path = FACTS_CSV) -> "FactBank":
        return cls(pd.read_csv(path, encoding=CSV_ENCODING))

    def _matches(self, text: str, min_mentions: int = 1) -> list[str]:
        words = _stem_list(text)

        def mentions(stem: str) -> int:   # النحلة ~ نحله -> نحل ; النحلات ~ نحل + ات
            return sum(1 for w in words
                       if any(w == stem + suf for suf in _PLURAL_SUFFIXES if suf == "" or len(stem) >= 3))

        found = [s for s, stems in self._subject_stems.items()
                 if stems and all(mentions(x) >= min_mentions for x in stems)]
        return sorted(found, key=lambda s: (-len(self._subject_stems[s]), s))   # most specific first

    def find(self, topic: str = "", story: str = "", seed: int = 0) -> ScienceFact | None:
        """A fact whose subject appears in the topic (preferred) or is repeated in the story, else None."""
        for where, text, need in (("topic", topic, 1), ("story", story, STORY_MIN_MENTIONS)):
            subjects = self._matches(text, need) if text else []
            if subjects:
                subj = subjects[0]
                options = self.facts[subj]
                return ScienceFact(subj, options[seed % len(options)], where)
        return None
