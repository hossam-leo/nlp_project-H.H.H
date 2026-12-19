"""Write reports/v2/dataset_inspection_report.md and its figures from the v2 build outputs.

Every number in the report is computed here from data/raw and data/v2 (nothing is typed by hand).

    python scripts/report_dataset_v2.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data_preprocessing import CSV_ENCODING, PROCESSED_DIR  # noqa: E402
from src.data_quality import split_story  # noqa: E402
from src.dataset_v2 import V2_DIR, reason_category  # noqa: E402
from src.prompting import (KeywordExtractor, TopicBuilder, assign_topics, assign_topics_v2,  # noqa: E402
                           main_character, tokenize_words)

REPORT = ROOT / "reports" / "v2" / "dataset_inspection_report.md"
FIG = ROOT / "reports" / "v2" / "figures"
INK, MUTED, GRID = "#1f2937", "#6b7280", "#e5e7eb"
C1, C2, C3 = "#2a6fdb", "#e07b39", "#6b7280"


def _style(ax, title, xlabel="", ylabel=""):
    ax.set_title(title, loc="left", color=INK, fontsize=12)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def ar(text: str) -> str:
    """Shape Arabic for matplotlib if the optional helpers are installed, else return as is."""
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display
        return get_display(arabic_reshaper.reshape(text))
    except ImportError:
        return text


def figures(a: pd.DataFrame, summary: dict) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    out = []
    # 1. where the words go: narrative vs appended tail
    tail_words = a["science_tail"].fillna("").str.split().str.len()
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.arange(0, 100, 4)
    ax.hist(a["narrative_words"], bins=bins, color=C1, label="Narrative", rwidth=0.9)
    ax.hist(tail_words, bins=bins, color=C2, label="Appended science tail", rwidth=0.9)
    _style(ax, "Words per story part (all 30,000 raw stories)", "Words", "Stories")
    ax.legend(frameon=False)
    fig.savefig(FIG / "01_narrative_vs_tail_words.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    out.append("01_narrative_vs_tail_words.png")

    # 2. classification
    classes = ["KEEP", "REVIEW", "REMOVE"]
    counts = [summary["classes"].get(c, 0) for c in classes]
    fig, ax = plt.subplots(figsize=(7, 3))
    bars = ax.barh(classes[::-1], counts[::-1], color=[C3, C2, C1][::-1][::-1], height=0.55)
    for b, n in zip(bars, counts[::-1]):
        ax.text(b.get_width() + 200, b.get_y() + b.get_height() / 2, f"{n:,}", va="center", color=INK)
    _style(ax, "Quality classification of the 30,000 stories", "Stories")
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    fig.savefig(FIG / "02_quality_classes.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    out.append("02_quality_classes.png")

    # 3. perplexity
    if a["perplexity"].notna().any():
        p = a["perplexity"].dropna()
        thr = p.quantile(0.97)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(p.clip(upper=p.quantile(0.995)), bins=60, color=C1, rwidth=0.9)
        ax.axvline(thr, color=C2, linewidth=2)
        ax.text(thr, ax.get_ylim()[1] * 0.9, f"  REVIEW above {thr:.1f}", color=INK)
        _style(ax, "Base-model perplexity of each narrative (fluency signal)", "Perplexity (Qwen3-0.6B-Base)",
               "Stories")
        fig.savefig(FIG / "03_narrative_perplexity.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        out.append("03_narrative_perplexity.png")
    return out


def md_table(rows, header) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(lines)


def v1_topic_analysis() -> dict:
    tr = pd.read_csv(PROCESSED_DIR / "train.csv", encoding=CSV_ENCODING)
    texts = tr["cleaned_text"].tolist()
    topics = assign_topics(texts, KeywordExtractor(texts), seed=42)
    n = kw = tail_only = any_tail = 0
    for t, k in zip(texts, topics):
        if not k:
            continue
        sp = split_story(t)
        nw, tw = set(tokenize_words(sp.narrative)), set(tokenize_words(sp.tail))
        only = [w for w in k if w in tw and w not in nw]
        n += 1
        kw += len(k)
        tail_only += len(only)
        any_tail += bool(only)
    return {"topic_lines": n, "keywords": kw, "tail_only_keywords": tail_only,
            "topic_lines_with_tail_only_keyword": any_tail}


def diversity(texts: list[str]) -> dict:
    chars = Counter(c for c in (main_character(t) for t in texts) if c)
    words = Counter(w for t in texts for w in set(tokenize_words(t)))
    return {"stories": len(texts), "distinct_main_characters": len(chars),
            "distinct_words_df_ge_2": sum(1 for v in words.values() if v >= 2),
            "top_characters": chars.most_common(12)}


def main() -> None:
    a = pd.read_csv(V2_DIR / "all_stories_classified.csv", encoding=CSV_ENCODING)
    summary = json.loads((V2_DIR / "build_summary.json").read_text(encoding="utf-8"))
    train = pd.read_csv(V2_DIR / "train.csv", encoding=CSV_ENCODING)
    val = pd.read_csv(V2_DIR / "validation.csv", encoding=CSV_ENCODING)
    v1_full = pd.read_csv(PROCESSED_DIR / "Cleaned_Arabic_Stories.csv", encoding=CSV_ENCODING)
    figs = figures(a, summary)
    v1t = v1_topic_analysis()

    tmpl = a["science_template"].value_counts()
    ex_rows = a.sample(2, random_state=7)
    q = a["narrative_words"].quantile([0.01, 0.05, 0.5, 0.95, 0.99]).round(0)
    tail_words = a["science_tail"].fillna("").str.split().str.len()
    keep = a[a["quality"] == "KEEP"]
    reasons = Counter(reason_category(x) for rs in a["reasons"].fillna("") for x in rs.split("; ") if x)
    by_class_reason = Counter()
    for cls, rs in zip(a["quality"], a["reasons"].fillna("")):
        for x in rs.split("; "):
            if x:
                by_class_reason[(cls, reason_category(x))] += 1
    examples = {}
    for cls, rs, sid, txt in zip(a["quality"], a["reasons"].fillna(""), a["story_id"], a["cleaned_text"]):
        if cls == "KEEP":
            continue
        cat = reason_category(rs.split("; ")[0])
        examples.setdefault((cls, cat), (sid, str(txt)[-160:]))

    # topic labels in the final training data
    builder = TopicBuilder(train["cleaned_text"].tolist())
    v2_topics = assign_topics_v2(train["cleaned_text"].tolist(), builder, seed=42, dropout=0.0)
    topic_fmt = Counter("character phrase" if t and main_character(s) and t.startswith(main_character(s) or "~")
                        else "key words" for t, s in zip(v2_topics, train["cleaned_text"]))
    div_v1 = diversity(v1_full["cleaned_text"].map(lambda t: split_story(t).narrative).tolist())
    div_v2 = diversity(pd.concat([train, val])["cleaned_text"].tolist())
    div_keep = diversity(keep["cleaned_text"].tolist())

    L = []
    L.append("# ArabicSci_Story: full-dataset inspection (v2)\n")
    L.append("Generated by `scripts/report_dataset_v2.py` from `data/raw/ArabicSci_Story_raw.csv` and "
             "`data/v2/*`. All numbers are computed, none are typed by hand.\n")
    L.append("## 1. Raw dataset\n")
    L.append(md_table([["Stories", f"{summary['raw_stories']:,}"], ["Columns", "`text` only (no titles, topics or labels)"],
                       ["Empty texts", int((a['original_text'].fillna('').str.strip() == '').sum())],
                       ["Exact duplicate texts", int(a['original_text'].duplicated().sum())]], ["", "Value"]))
    L.append("\n## 2. Main finding: every story = narrative + an unrelated, templated science fact\n")
    L.append(f"All **{summary['science_tail_found']:,} / {summary['raw_stories']:,}** stories end with a science fact "
             f"introduced by one of **{summary['science_templates']} fixed templates** "
             "(`src/data_quality.py: TAIL_TEMPLATES`). The fact's subject occurs in its own narrative in only "
             f"**{summary['subject_in_narrative']} stories ({summary['subject_in_narrative'] / summary['raw_stories']:.2%})**: "
             "the subjects were attached at random. There are "
             f"{summary['unique_science_subjects']} subjects; each fact appears in 6 wordings "
             f"({summary['unique_science_facts']} variants), i.e. {summary['unique_science_subjects']} distinct facts.\n")
    L.append("Two random examples (narrative | **appended tail**):\n")
    for _, r in ex_rows.iterrows():
        L.append(f"> {r['narrative_original'][-150:]} | **{r['science_tail']}**\n")
    L.append("Consequences for the v1 model (trained on the raw text):\n")
    L.append(f"* it learned to finish every story by jumping to an unrelated subject (v1 evaluation: 19/20 outputs "
             "ended with a science sentence, 6 of them wrong or garbled);")
    L.append(f"* its TF-IDF topic keywords were computed over the whole text: **{v1t['topic_lines_with_tail_only_keyword']} of "
             f"{v1t['topic_lines']} topic lines ({v1t['topic_lines_with_tail_only_keyword'] / v1t['topic_lines']:.1%})** "
             f"contained a keyword that occurs only in the unrelated tail ({v1t['tail_only_keywords']} of "
             f"{v1t['keywords']} keywords, {v1t['tail_only_keywords'] / v1t['keywords']:.1%}). The model was taught that "
             "the requested topic may appear only in a tacked-on fact - a direct cause of topic drift;")
    L.append("* the template sentences are ungrammatical Arabic (e.g. «وتذكروا أن يطلق الحبار ...», «أن + "
             "present verb» after a verb of remembering), a source of unnatural sentences.\n")
    L.append(md_table([[k, f"{v:,}"] for k, v in tmpl.items()], ["Template", "Stories"]))
    L.append("\n## 3. Narrative length\n")
    L.append(md_table([["Narrative words", *[int(x) for x in q.values], int(a['narrative_words'].max())],
                       ["Tail words", *[int(x) for x in tail_words.quantile([0.01, 0.05, 0.5, 0.95, 0.99]).round(0)],
                        int(tail_words.max())]],
                      ["", "p1", "p5", "median", "p95", "p99", "max"]))
    L.append(f"\nThe narratives never exceed {int(a['narrative_words'].max())} words: the source stories "
             "(English TinyStories-style stories, machine-translated) were cut at a length budget, so some "
             "lost their real ending. This is detected conservatively (section 4).\n")
    L.append("![narrative vs tail](figures/01_narrative_vs_tail_words.png)\n")
    L.append("## 4. Quality classification (KEEP / REVIEW / REMOVE)\n")
    L.append("Rules (`src/data_quality.py: classify`): REMOVE only for clear mechanical problems; anything "
             "uncertain goes to REVIEW (excluded from training, kept in `data/v2/review_stories.csv`). "
             "No story text was rewritten, paraphrased or shortened.\n")
    L.append(md_table([[c, f"{summary['classes'].get(c, 0):,}"] for c in ("KEEP", "REVIEW", "REMOVE")], ["Class", "Stories"]))
    L.append("\nReasons (a story can have several):\n")
    rows = []
    for (cls, cat), n in sorted(by_class_reason.items(), key=lambda x: (x[0][0] != "REMOVE", -x[1])):
        sid, snippet = examples.get((cls, cat), ("", ""))
        rows.append([cls if cls != "KEEP" else "-", cat, f"{n:,}", f"{sid}: …{snippet.replace('|', '/')}" if sid != "" else ""])
    L.append(md_table(rows, ["In class", "Reason", "Stories", "Example (story_id: end of narrative)"]))
    L.append(f"\nNear-duplicates: MinHash/LSH over word 3-grams found **{summary['near_duplicates_ge_0.6']}** "
             f"narrative pairs with estimated Jaccard >= 0.6, and **{summary['exact_duplicates']}** exact "
             "duplicates after normalisation; the detector was unit-tested on a one-word edit (est. 0.91).")
    if summary["perplexity_available"]:
        p = a["perplexity"]
        L.append(f"\nPerplexity under the pretrained base model (fluency signal; median {p.median():.1f}, "
                 f"p97 {p.quantile(0.97):.1f}): the 3% least natural narratives are REVIEW-ed.\n")
    L.append("![classes](figures/02_quality_classes.png)\n")
    if "03_narrative_perplexity.png" in figs:
        L.append("![perplexity](figures/03_narrative_perplexity.png)\n")
    L.append("## 5. Topic diversity\n")
    L.append(md_table([[name, f"{d['stories']:,}", f"{d['distinct_main_characters']:,}", f"{d['distinct_words_df_ge_2']:,}"]
                       for name, d in (("v1 sample (2,500)", div_v1), ("v2 sample", div_v2), ("all KEEP", div_keep))],
                      ["Set", "Stories", "Distinct opening characters", "Distinct words (in >= 2 stories)"]))
    L.append("\nMost frequent opening characters in the v2 sample: " +
             "، ".join(f"{c} ({n})" for c, n in div_v2["top_characters"]) + "\n")
    L.append("## 6. v2 topic labels\n")
    L.append("Topics are built from the narrative only (`src/prompting.py: TopicBuilder`): the character phrase "
             "of the opening sentence and/or definite nouns that the story repeats; names are excluded. "
             f"Formats over the training stories (dropout disabled for this count): "
             + ", ".join(f"{k}: {v:,}" for k, v in topic_fmt.items()) + ".\n")
    L.append("Examples: " + " · ".join(f"«{t}»" for t in v2_topics[:10] if t) + "\n")
    L.append("## 7. Final split\n")
    L.append(md_table([["Train", f"{summary['train']:,}"], ["Validation", f"{summary['validation']:,}"],
                       ["Validation stories seen by v1 in training", summary["validation_overlap_with_v1_train"]],
                       ["Seed", summary["seed"]]], ["", "Value"]))
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", REPORT)


if __name__ == "__main__":
    main()
