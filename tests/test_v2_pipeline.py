"""Tests for the v2 data pipeline: tail segmentation, quality classes, topics, facts, splits."""
from __future__ import annotations

import random

import pandas as pd
import pytest

from src.data_quality import (TAIL_TEMPLATES, classify, find_tail_opener, minhash_near_duplicates,
                              quality_signals, split_story, strip_science_tail, subject_in_narrative)
from src.generate import postprocess
from src.prompting import (TopicBuilder, assign_topics_v2, build_prompt, build_training_text, main_character,
                           normalize_keyword)
from src.science_facts import FactBank, clean_fact

NARRATIVE = ("ذات مرة كان هناك كلب كبير وقوي يدعى ماكس. ماكس كان يحب اللعب في الحديقة مع أصدقائه. "
             "في يوم من الأيام، أعطاه مالك ماكس حماماً بالشامبو. ماكس لم يحب الشامبو لأنه كان رائحته غريبة. "
             "لكن بعد حمامه، كان فرو ماكس لامعاً ونظيفاً. النهاية.")
TAILS = {
    "science_book": "وفي كتاب العلوم الذي يحبونه، كانت هناك صفحة عن الهجرة عند الطيور تقول: تهاجر بعض الطيور مسافات طويلة جداً.",
    "whisper": "وهمس أحدهم للآخر بفخر: أتعرف أن يتكون الضوء الأبيض من كل ألوان الطيف مجتمعة؟ وكانا يتحدثان عن الألوان.",
    "grandmother": "وفي نهاية القصة، أضافت الجدة: وتذكروا دائماً أن يطلق الحبار سائلاً داكن اللون. كانت تتحدث عن الحبار.",
    "laughed": "وضحكوا معاً عندما تذكروا أن النعامة أكبر طائر في العالم، وكانوا يتحدثون عن النعامة.",
    "resting_question": "وبينما كانوا يستريحون، سأل أحدهم: هل تعلمون أن تتشكل رقائق الثلج على هيئة أشكال سداسية؟ فسُرّوا جميعاً بهذه المعلومة عن رقائق الثلج.",
}


@pytest.mark.parametrize("template", list(TAILS))
def test_split_story_separates_tail_without_editing_text(template):
    text = NARRATIVE + " " + TAILS[template]
    sp = split_story(text)
    assert sp.template == template
    assert sp.narrative == NARRATIVE                      # exact substring, nothing rewritten
    assert sp.tail == TAILS[template]
    assert sp.narrative + " " + sp.tail == text
    assert sp.subject and sp.fact


def test_split_story_without_tail_keeps_text():
    sp = split_story(NARRATIVE)
    assert sp.template is None and sp.narrative == NARRATIVE and sp.tail == ""


def test_fifteen_templates_and_tail_opener_detection():
    assert len(TAIL_TEMPLATES) == 15
    generated = "لعب الكلب في الحديقة. وفي نهاية اليوم، تذكروا معلومة جميلة عن الشمس: الشمس نجم."
    assert find_tail_opener(generated) > 0
    assert strip_science_tail(generated) == "لعب الكلب في الحديقة."
    assert find_tail_opener(NARRATIVE) == -1


def test_postprocess_removes_science_tail_and_flags_it():
    text, warnings = postprocess(" لعب الكلب في الحديقة. وهمس أحدهم للآخر بفخر: أتعرف أن الشمس نجم؟")
    assert text == "لعب الكلب في الحديقة."
    assert "removed_science_tail" in warnings


def test_subject_in_narrative():
    assert subject_in_narrative("الشامبو", NARRATIVE)
    assert not subject_in_narrative("الحبار", NARRATIVE)


def test_quality_classes():
    sig = quality_signals(NARRATIVE.replace(" النهاية.", " ثم لعب ماكس مع أصدقائه في الحديقة حتى المساء، وعاد إلى البيت سعيداً جداً. النهاية."))
    assert sig["narrative_words"] >= 45
    assert classify(sig, True, False, 0.0) == ("KEEP", [])
    cls, reasons = classify(sig, True, True, 0.0)
    assert cls == "REMOVE" and "exact duplicate" in reasons[0]
    short = quality_signals("كان هناك ولد. ذهب إلى البيت.")
    assert classify(short, True, False, 0.0)[0] == "REMOVE"
    garbled = quality_signals(NARRATIVE + " جدا جدا جدا جدا جدا.")
    assert classify(garbled, True, False, 0.0)[0] == "REMOVE"
    cls, reasons = classify(sig, False, False, 0.0)       # uncertain boundary -> REVIEW, never REMOVE
    assert cls == "REVIEW" and any("template not found" in r for r in reasons)
    cls, _ = classify(sig, True, False, 0.0, ppl_flag=True)
    assert cls == "REVIEW"


def test_minhash_finds_near_duplicates_and_keeps_first():
    a = NARRATIVE
    b = NARRATIVE.replace("غريبة", "سيئة")
    c = "كانت هناك فتاة صغيرة تحب التفاح كثيرا وتأكله كل يوم في الصباح مع أمها الجميلة في البيت."
    sim, idx = minhash_near_duplicates([a, c, b])
    assert sim[0] == 0 and sim[1] < 0.5
    assert sim[2] > 0.8 and idx[2] == 0


def test_main_character_and_keyword_normalisation():
    assert main_character(NARRATIVE) == "كلب كبير وقوي"
    assert main_character("ذات مرة، كانت هناك فتاة صغيرة تدعى ليلي. كانت جائعة.") == "فتاة صغيرة"
    assert main_character("ذهب الولد إلى السوق.") is None
    assert normalize_keyword("بالشامبو") == "الشامبو"
    assert normalize_keyword("والحديقة") == "الحديقة"


def test_topic_builder_uses_narrative_only_and_is_reproducible():
    stories = [NARRATIVE, "ذات مرة، كانت هناك فتاة صغيرة تدعى ليلي. أكلت ليلي التفاحة. كانت التفاحة لذيذة جداً."] * 3
    b = TopicBuilder(stories)
    assert "ماكس" in b.names and "ليلي" in b.names
    t1 = assign_topics_v2(stories, b, seed=1, dropout=0.0)
    t2 = assign_topics_v2(stories, b, seed=1, dropout=0.0)
    assert t1 == t2 and all(t1)
    for topic in t1:
        assert "ماكس" not in topic and "ليلي" not in topic          # names are not topics
    kws = b.keywords(NARRATIVE, 2, exclude=set("كلب كبير وقوي".split()))
    assert kws and all(k.startswith("ال") for k in kws)
    assert all(t is None for t in assign_topics_v2(stories, b, seed=1, dropout=1.0))


def test_training_and_inference_prompts_match():
    prompt, story = build_training_text("قصة.", "قطة صغيرة")
    assert prompt == build_prompt("generate", "قطة صغيرة")
    prompt, _ = build_training_text("قصة.", None)
    assert build_prompt("continue", "بداية").startswith(prompt)


def test_fact_bank_matches_topic_or_returns_none():
    facts = pd.DataFrame({"science_subject": ["النحلة", "النحلة", "القمر", "القط"],
                          "science_fact": ["أتعرف أن تصنع النحلة العسل؟", "تصنع النحلة العسل.",
                                           "هل تعلمون أن القمر يدور حول الأرض؟", "يرى القط في الظلام."]})
    bank = FactBank(facts)
    assert bank.facts["النحلة"] == ["تصنع النحلة العسل."]          # lead-in removed, duplicates merged
    assert bank.find("النحلة والعسل").subject == "النحلة"
    assert bank.find("قطة صغيرة تحب البحر").subject == "القط"
    assert bank.find("رحلة إلى القمر").matched_in == "topic"
    assert bank.find("الأمانة") is None                            # never forces an unrelated fact
    assert bank.find("", "نظر الولد إلى القمر في الليل. كان القمر كبيراً.").matched_in == "story"
    assert bank.find("", "نظر الولد إلى القمر في الليل.") is None   # one passing mention is not enough
    assert clean_fact("اعرفوا أن تعد أشجار السكويا طويلة") == "تعد أشجار السكويا طويلة."


def test_select_and_split_has_no_leakage():
    from src.dataset_v2 import select_and_split
    rng = random.Random(0)
    df = pd.DataFrame({"story_id": range(200), "quality": ["KEEP"] * 180 + ["REVIEW"] * 20,
                       "dedup_key": [f"k{i}" for i in range(200)]})
    excluded = set(range(0, 200, 3))
    train, val = select_and_split(df, 100, seed=42, exclude_from_validation=excluded)
    assert len(train) + len(val) == 100 and len(val) == 10
    assert not set(train.story_id) & set(val.story_id)
    assert not set(val.story_id) & excluded
    assert set(train.story_id) | set(val.story_id) <= set(range(180))       # KEEP only
    t2, v2 = select_and_split(df, 100, seed=42, exclude_from_validation=excluded)
    assert list(t2.story_id) == list(train.story_id) and rng                 # reproducible


def test_selection_uses_only_perplexity_checked_candidates():
    from src.dataset_v2 import candidate_pool, select_and_split
    df = pd.DataFrame({"story_id": range(100), "quality": ["KEEP"] * 100, "dedup_key": [f"k{i}" for i in range(100)],
                       "perplexity": [10.0] * 40 + [float("nan")] * 60})
    train, val = select_and_split(df, 30, seed=1)
    assert set(train.story_id) | set(val.story_id) <= set(range(40))
    pool = candidate_pool(df.assign(perplexity=float("nan")), size=50, seed=1)
    assert len(pool) == 50 and list(pool.story_id) == list(candidate_pool(df, size=50, seed=1).story_id)
