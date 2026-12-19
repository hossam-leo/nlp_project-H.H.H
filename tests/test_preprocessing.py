"""Arabic text-cleaning rules (same cases as the preprocessing notebook, plus edge cases)."""
import pytest

from src.data_preprocessing import clean_arabic_text, load_split, normalized_key

CASES = [
    ("كان يومًا ممتعًا لـ ميل وأمها.", "كان يومًا ممتعًا لميل وأمها."),
    ('أعطى الكرة بـ "قفز" كبيرة.', 'أعطى الكرة ب"قفز" كبيرة.'),
    ("قال: \"دعنا نتخيل رحلة!\"ابتسمت زوجته.", "قال: \"دعنا نتخيل رحلة!\" ابتسمت زوجته."),
    ('قال:"مرحبا" ثم ذهب.', 'قال: "مرحبا" ثم ذهب.'),
    ("قالت \"واو ، هذا عالي!", "قالت \"واو، هذا عالي!"),
    ("قفز من الماء و صرّق بأسنانه*. فر بعيدا.", "قفز من الماء و صرّق بأسنانه. فر بعيدا."),
    ("مثل هذا [يعزف بوقًا] الآن.", "مثل هذا (يعزف بوقًا) الآن."),
    ("شكر الدب [الصورة في الصفحة ٢٦]. وفي النهاية", "شكر الدب. وفي النهاية"),
    ("أرنب صغير اسمه فلوپي.", "أرنب صغير اسمه فلوپي."),
    ("قَلبَتْه وَكشفتْ a نجمة بحرِ.", "قَلبَتْه وَكشفتْ نجمة بحرِ."),
    ("ووضع علامة X في التراب.", "ووضع علامة X في التراب."),
    ("في يوم من الايام, صاد جو 1,000 سمكة.", "في يوم من الايام، صاد جو 1,000 سمكة."),
    ("كانت لذيذة جداً!أكلت التفاحة. النهاية.", "كانت لذيذة جداً! أكلت التفاحة. النهاية."),
    ("عمره 3 سنوات\u200b فقط   هنا.", "عمره 3 سنوات فقط هنا."),
    ("زيارة <b>الموقع</b> https://example.com اليوم.", "زيارة الموقع اليوم."),
    ("", ""),
]


@pytest.mark.parametrize("raw,expected", CASES)
def test_cleaning_rules(raw, expected):
    assert clean_arabic_text(raw) == expected


def test_cleaning_rejects_non_string():
    with pytest.raises(TypeError):
        clean_arabic_text(None)


def test_cleaning_is_idempotent_on_real_data():
    for text in load_split("full")["cleaned_text"].head(300):
        assert clean_arabic_text(text) == text


def test_diacritics_and_quotes_preserved():
    text = 'قالَ الولدُ: "شكراً جزيلاً!" وابتسمَ.'
    out = clean_arabic_text(text)
    assert out.count('"') == text.count('"')
    assert sum(1 for c in out if "\u064B" <= c <= "\u0652") == sum(1 for c in text if "\u064B" <= c <= "\u0652")


def test_normalized_key_ignores_diacritics_punctuation_and_alef_forms():
    assert normalized_key("أحمدُ ذهبَ إلى المدرسة!") == normalized_key("احمد ذهب الي المدرسه")
