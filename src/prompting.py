"""Prompt format and keyword extraction shared by training, evaluation and generation.

Training examples look like this (the topic line is present for ~50% of stories):

    الموضوع: الحبار، الجدة، الركض
    القصة: كان هناك كوكب فريد من نوعه ...<EOS>

* Topic mode (generate a new story) prompts with  "الموضوع: <topic>\\nالقصة:"
* Continuation mode prompts with                  "القصة: <beginning of the story>"

The prompt part ends at "القصة:" and the story part starts with a space, which matches how
BPE tokenizers attach a leading space to the next word.

The dataset has no topic labels, so topics are approximated by the 3 most
distinctive words of each story (TF-IDF over the training set). This is
documented as a limitation: the model learns "write a story containing these
key words", not a semantic topic classifier.
"""
from __future__ import annotations

import math
import random
import re
from collections import Counter

from src.data_preprocessing import AR_LETTER, DIACRITICS_RE, TATWEEL
from src.model_loader import STORY_PREFIX, TOPIC_PREFIX

TOPIC_DROPOUT = 0.5          # share of training stories without a topic line
N_KEYWORDS = 3

# Function words and formulaic story words that would make poor "topics".
STOPWORDS = set("""
في من على إلى الى عن مع ب ل و ف ثم أو او أم بل لكن لكنه لكنها حتى إذا اذا إن ان أن إنه انه أنه أنها انها
لأن لان لا لم لن ما ماذا قد لقد كان كانت كانوا يكون تكون كنت أصبح أصبحت كل بعض أي هذا هذه ذلك تلك هؤلاء
هناك هنا الذي التي الذين هو هي هم هما نحن أنا انا أنت انت له لها لهم به بها بهم منه منها عنه عنها فيه فيها
عليه عليها إليه إليها اليه معه معها عند عندما بين قبل بعد أيضا ايضا جدا كما مثل يا نعم وكان وكانت وقد وقال وقالت
فقال فقالت قال قالت وهو وهي وهم ولكن لذلك وفي ومن وعلى وأن وان فكان فكانت أكثر إلا غير كي كيف لماذا متى
ذات مرة يوم الأيام اليوم يوما النهاية القصة وفي وبينما بينما أحدهم أحد لاحظوا فقال وتذكروا تذكروا دائما
حولهم ينظرون وكانا يتحدثون يتحدثان تتحدث يتحدث كانا الجميع سعيدا سعيدة جدا كثيرا صغير صغيرة كبير كبيرة
أراد أرادت شيء شيئا أيضا معا فجأة لديه لديها لدى عليهم إليهم بعيدا قليلا الكثير أكثر أن
""".split())

_WORD_RE = re.compile(r"[" + AR_LETTER + r"]{3,}")


def _plain(s: str) -> str:
    return DIACRITICS_RE.sub("", s).replace(TATWEEL, "")


def tokenize_words(text: str) -> list[str]:
    """Arabic words (3+ letters, diacritics removed) used for keywords and metrics."""
    return _WORD_RE.findall(_plain(text))


def content_words(text: str) -> list[str]:
    return [w for w in tokenize_words(text) if w not in STOPWORDS]


class KeywordExtractor:
    """TF-IDF keyword extractor fitted on the training stories."""

    def __init__(self, documents: list[str]):
        self.n_docs = len(documents)
        df = Counter()
        for doc in documents:
            df.update(set(content_words(doc)))
        self.idf = {w: math.log((1 + self.n_docs) / (1 + n)) + 1 for w, n in df.items()}

    def keywords(self, text: str, k: int = N_KEYWORDS) -> list[str]:
        tf = Counter(content_words(text))
        default_idf = math.log(1 + self.n_docs) + 1
        scored = sorted(tf, key=lambda w: (-tf[w] * self.idf.get(w, default_idf), w))
        return scored[:k]


def format_topic(keywords: list[str] | str) -> str:
    return keywords if isinstance(keywords, str) else "، ".join(keywords)


def build_training_text(story: str, keywords: list[str] | None) -> tuple[str, str]:
    """Return (prompt_part, story_part). Loss is computed on story_part (+ EOS) only."""
    if keywords:
        prompt = f"{TOPIC_PREFIX}{format_topic(keywords)}\n{STORY_PREFIX}"
    else:
        prompt = STORY_PREFIX
    return prompt, " " + story.strip()


def assign_topics(stories: list[str], extractor: KeywordExtractor, seed: int = 42,
                  dropout: float = TOPIC_DROPOUT) -> list[list[str] | None]:
    """Deterministically decide which stories get a topic line (reproducible with the seed)."""
    rng = random.Random(seed)
    return [None if rng.random() < dropout else extractor.keywords(s) for s in stories]


def build_prompt(mode: str, text: str) -> str:
    """Inference prompt for 'generate' (topic) or 'continue' (story beginning)."""
    if mode == "generate":
        return f"{TOPIC_PREFIX}{text}\n{STORY_PREFIX}"
    if mode == "continue":
        return f"{STORY_PREFIX} {text}"
    raise ValueError(f"Unknown mode '{mode}'. Use 'generate' or 'continue'.")


# ============================================================================= v2 topics
# v1 drew 3 TF-IDF keywords from the whole text, including the appended science tail (51.6% of
# v1 topic lines contained a word that occurs ONLY in that unrelated tail). v2 builds topics from
# the narrative alone and phrases them like real user requests: a character phrase
# ("فتاة صغيرة"), a character with a key word ("كلب كبير والشامبو"), or 1-2 key words.
_CHAR_OPENER_RE = re.compile(
    r"^(?:ذات مرة،?\s*|ذات يوم،?\s*|في يوم من الأيام،?\s*|في أحد الأيام،?\s*)?"
    r"(?:كان|كانت)\s+(?:هناك\s+|يوما ما،?\s+|يومًا ما،?\s+|ذات مرة،?\s+|في يوم من الأيام،?\s+)?"
    r"(?:ذات مرة،?\s+|مرة واحدة،?\s+|مرة،?\s+|هناك\s+)?"
    r"(?P<np>.+)$")
# A character phrase ends before a name, a relative clause, a verb or punctuation.
_NP_STOP = set("""يدعى تدعى يسمى تسمى اسمه اسمها يُدعى تُدعى الذي التي الذين كان كانت كانوا يحب تحب يحبون
يعيش تعيش يعيشون عاش عاشت في مع لديه لديها له لها من على عن إلى الى يريد تريد أراد أرادت وكان وكانت يلعب تلعب
اسمهما واسمه واسمها يدعيان""".split())
_NAME_AFTER_RE = re.compile(r"(?:يدعى|تدعى|يُدعى|تُدعى|يسمى|تسمى|اسمه|اسمها|واسمه|واسمها)\s+([" + AR_LETTER + r"]+)")
TOPIC_FORMATS = (("character", 0.20), ("character_keyword", 0.35), ("keywords", 0.30), ("keyword", 0.15))


def normalize_keyword(w: str) -> str:
    """Attached prepositions/conjunctions + article -> bare article: بالشامبو -> الشامبو."""
    for p in ("وبال", "فبال", "وال", "بال", "فال", "كال"):
        if w.startswith(p) and len(w) - len(p) >= 2:
            return "ال" + w[len(p):]
    if w.startswith("لل") and len(w) > 4:
        return "ال" + w[2:]
    return w


GENERIC_NOUNS = set("""اليوم الأيام الجميع الوقت النهاية الآخر الآخرين الأشياء الشيء الكثير المرة الطريقة
الحقيقة الأمر الأخرى الآخرون الأفضل الأول الأولى الصغير الصغيرة الكبير الكبيرة الجديد الجديدة السعادة الأرض""".split())


def character_names(stories: list[str], min_count: int = 1) -> set[str]:
    """Names introduced as 'يدعى X' / 'اسمها X' anywhere in the corpus (excluded from keywords)."""
    c = Counter(m for s in stories for m in _NAME_AFTER_RE.findall(_plain(s)))
    return {n for n, k in c.items() if k >= min_count}


def main_character(story: str, max_words: int = 4) -> str | None:
    """The noun phrase introduced by the opening sentence, e.g. 'كلب كبير وقوي', or None."""
    first = re.split(r"[.!؟?]", _plain(story).strip(), maxsplit=1)[0]
    m = _CHAR_OPENER_RE.match(first.strip())
    if not m:
        return None
    words = []
    for w in m.group("np").split():
        bare = w.strip("،,:\"'«»")
        if bare in _NP_STOP or not bare:
            break
        words.append(bare)
        if w.endswith(("،", ",")) or len(words) >= max_words:
            break
    while words and words[-1] in ("و", "أو"):
        words.pop()
    if not words or words[0] in STOPWORDS or not re.fullmatch(r"[" + AR_LETTER + r"]+", words[0]):
        return None
    return " ".join(words)


class TopicBuilder:
    """Natural-language pseudo-topics built from the narrative only (fitted on training narratives).

    Key words are definite nouns (``ال...``) after folding attached و/ب/ف/ك + ال; nouns that occur
    at least twice in the story are preferred (the story is about them), ties broken by IDF.
    """

    def __init__(self, narratives: list[str]):
        self.names = character_names(narratives)
        raw_vocab = Counter(w for doc in narratives for w in content_words(doc))
        self._vocab = set(raw_vocab)
        df = Counter()
        for doc in narratives:
            df.update(set(self._nouns(doc)))
        self.n_docs = len(narratives)
        self.idf = {w: math.log((1 + self.n_docs) / (1 + n)) + 1 for w, n in df.items()}

    def _fold(self, w: str) -> str:
        nw = normalize_keyword(w)
        return nw if nw == w or nw in self._vocab else w   # 'والدتها' is not و+ال+دتها

    def _nouns(self, story: str) -> list[str]:
        out = []
        for w in content_words(story):
            nw = self._fold(w)
            if (nw.startswith("ال") and len(nw) >= 5 and nw not in GENERIC_NOUNS
                    and nw[2:] not in self.names and w not in self.names):
                out.append(nw)
        return out

    def keywords(self, story: str, k: int, exclude: set[str] = frozenset()) -> list[str]:
        tf = Counter(self._nouns(story))
        default_idf = math.log(1 + self.n_docs) + 1

        def related(n: str) -> bool:   # same word as part of the character phrase
            stem = n[2:]
            return any(c == stem or c.startswith(stem) or stem.startswith(c.rstrip("اً")) for c in exclude)

        ranked = sorted(tf, key=lambda w: (-min(tf[w], 2), -self.idf.get(w, default_idf), w))
        return [w for w in ranked if not related(w)][:k]

    def topic(self, story: str, rng: random.Random) -> str | None:
        r, acc, fmt = rng.random(), 0.0, TOPIC_FORMATS[-1][0]
        for name, p in TOPIC_FORMATS:
            acc += p
            if r < acc:
                fmt = name
                break
        char = main_character(story)
        if char and any(w in self.names for w in char.split()):
            char = None
        if fmt.startswith("character") and not char:
            fmt = "keywords"
        exclude = set(char.split()) if char else set()
        if fmt == "character":
            return char
        if fmt == "character_keyword":
            kw = self.keywords(story, 1, exclude)
            return f"{char} و{kw[0]}" if kw else char
        kws = self.keywords(story, 2 if fmt == "keywords" else 1, exclude)
        if not kws:
            return char
        return kws[0] if len(kws) == 1 else rng.choice(["، ", " و"]).join(kws)


def assign_topics_v2(stories: list[str], builder: TopicBuilder, seed: int = 42,
                     dropout: float = 0.5) -> list[str | None]:
    """Reproducibly give each story a natural topic line, or None (continuation format)."""
    rng = random.Random(seed)
    out = []
    for s in stories:
        drop = rng.random() < dropout
        out.append(None if drop else builder.topic(s, rng))
    return out
