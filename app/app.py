"""Arabic Short Story Generator: Gradio web application.

Run from the project root:

    python -m app.app                 # http://127.0.0.1:7860
    python -m app.app --share         # temporary public link (e.g. from Colab)
    python -m app.app --baseline      # force the pretrained (not fine-tuned) model

Why Gradio rather than Streamlit: Gradio is built for model demos. It gives
per-event loading indicators, a request queue for a slow model, and toast
error messages. It also keeps the model loaded between clicks without re-running
the whole script (Streamlit's execution model), runs unchanged in Colab with
``share=True``, and deploys directly to Hugging Face Spaces.
"""
from __future__ import annotations

import argparse
import html
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gradio as gr  # noqa: E402

from src.generate import (GenerationSettings, InvalidPromptError, InvalidSettingsError,  # noqa: E402
                          StoryGenerator)

TITLE = "Arabic Short Story Generator"
SUBTITLE = "مولّد القصص العربية القصيرة"
MODE_GENERATE = "✨ توليد قصة جديدة"
MODE_CONTINUE = "✍️ إكمال قصة"
MODE_MAP = {MODE_GENERATE: "generate", MODE_CONTINUE: "continue"}
PLACEHOLDERS = {
    MODE_GENERATE: "اكتب موضوع القصة، مثل: قطة صغيرة تحب البحر",
    MODE_CONTINUE: "اكتب بداية القصة، مثل: ذات مرة، كان هناك ولد صغير يحب النجوم...",
}
EXAMPLES = [
    [MODE_GENERATE, "قطة صغيرة تحب البحر"],
    [MODE_GENERATE, "الصداقة بين فيل وفأر"],
    [MODE_GENERATE, "رحلة إلى القمر"],
    [MODE_CONTINUE, "ذات مرة، كانت هناك فتاة صغيرة اسمها ليلى تحب الزهور كثيرًا."],
    [MODE_CONTINUE, "في يوم من الأيام، وجد ولد صغير صندوقًا قديمًا في الحديقة."],
]

CSS = """
.gradio-container {max-width: 980px !important; margin: auto;}
#app-root, #app-root * {direction: rtl; text-align: right;}
#app-root .ltr, #app-root .ltr * {direction: ltr; text-align: left;}
#header {text-align: center !important; padding: 8px 0 4px;}
#header h1 {font-size: 2rem; margin-bottom: 0; text-align: center !important;}
#header p {font-size: 1.25rem; opacity: .8; margin-top: 4px; text-align: center !important;}
#story-box {min-height: 220px; padding: 22px 26px; border-radius: 14px;
            border: 1px solid var(--border-color-primary); background: var(--background-fill-secondary);
            font-size: 1.3rem; line-height: 2.1;}
#story-box p {margin: 0 0 .6em;}
.model-badge {display:inline-block; padding:3px 12px; border-radius:999px; font-size:.85rem;}
.badge-ft {background:#e3f6ea; color:#0b6b2b;}
.badge-base {background:#fff3dc; color:#8a5300;}
#meta {font-size: .9rem; opacity: .75;}
.science-fact {margin-top: 1em; padding: 12px 16px; border-radius: 10px; font-size: 1.05rem; line-height: 1.9;
               background: var(--background-fill-primary); border-inline-start: 4px solid #2a9d8f;}
.science-fact b {color: #1f7a6f;}
textarea, input {font-size: 1.1rem !important;}
"""

EMPTY_STORY = "<div style='opacity:.55'>ستظهر القصة هنا…</div>"


def story_html(text: str) -> str:
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()] or [text]
    return "".join(f"<p>{html.escape(p)}</p>" for p in paragraphs)


def fact_html(subject: str | None, fact: str | None) -> str:
    """The related science fact, shown apart from the story (taken verbatim from the dataset)."""
    if not fact:
        return ""
    return (f"<div class='science-fact'><b>🔬 معلومة علمية عن {html.escape(subject or '')}:</b> "
            f"{html.escape(fact)}</div>")


def model_badge(generator) -> str:
    if generator is None:
        return "<span class='model-badge badge-base'>⚠️ لم يتم تحميل النموذج</span>"
    finetuned = getattr(getattr(generator, "loaded", None), "is_finetuned", False)
    adapter = str(getattr(getattr(generator, "loaded", None), "adapter_path", "") or "")
    version = " v2" if adapter.rstrip("/\\").endswith("-v2") else " v1" if adapter else ""
    cls, label = ("badge-ft", f"✅ النموذج المدرَّب (Fine-tuned{version})") if finetuned else \
                 ("badge-base", "⚠️ النموذج الأساسي غير المدرَّب (Baseline)")
    return f"<span class='model-badge {cls}' title='{html.escape(generator.model_label)}'>{label}</span>"


def run_generation(generator, mode_label, prompt, max_new_tokens, temperature, top_p,
                   repetition_penalty, seed, fixed_seed, science_fact=True):
    """Core handler (UI-independent, used by tests). Returns (story_html, meta_markdown, used_seed).

    Raises gr.Error with a user-facing Arabic message on invalid input or failures.
    """
    if generator is None:
        raise gr.Error("النموذج غير محمَّل. / The model is not loaded.")
    if mode_label not in MODE_MAP:
        raise gr.Error("الرجاء اختيار نوع المهمة. / Please choose a mode.")
    try:
        settings = GenerationSettings(
            max_new_tokens=int(max_new_tokens), temperature=float(temperature), top_p=float(top_p),
            repetition_penalty=float(repetition_penalty), science_fact=bool(science_fact),
            seed=int(seed) if fixed_seed and seed is not None else None)
        result = generator.generate(MODE_MAP[mode_label], prompt, settings)
    except (InvalidPromptError, InvalidSettingsError) as exc:
        raise gr.Error(str(exc))
    except (TypeError, ValueError) as exc:
        raise gr.Error(f"قيمة غير صالحة في الإعدادات. / Invalid setting: {exc}")
    except Exception as exc:  # model/runtime failure: report it, do not crash the server
        raise gr.Error(f"حدث خطأ أثناء التوليد. / Generation failed: {type(exc).__name__}")

    if not result.continuation:
        raise gr.Error("لم يتمكن النموذج من توليد نص مكتمل، جرّب مرة أخرى أو غيّر الإعدادات.")
    note = " · ⚠️ تم حذف جملة غير مكتملة في النهاية" if "trimmed_unfinished_sentence" in result.warnings else ""
    meta = (f"البذرة (seed): `{result.seed}` · رموز جديدة: {result.new_tokens} · "
            f"الزمن: {result.seconds} ث{note}")
    return (story_html(result.text) + fact_html(getattr(result, "science_subject", None),
                                                getattr(result, "science_fact", None)), meta, result.seed)


def build_app(generator) -> gr.Blocks:
    with gr.Blocks(title=TITLE) as demo:
        last_request = gr.State(None)
        with gr.Column(elem_id="app-root"):
            gr.HTML(f"<div id='header'><h1>📖 {TITLE}</h1><p>{SUBTITLE}</p></div>")
            gr.HTML(f"<div style='text-align:center'>{model_badge(generator)}</div>")
            with gr.Row(equal_height=False):
                with gr.Column(scale=5):
                    mode = gr.Radio([MODE_GENERATE, MODE_CONTINUE], value=MODE_GENERATE, label="نوع المهمة")
                    prompt = gr.Textbox(label="الموضوع أو بداية القصة", lines=4, max_lines=10,
                                        placeholder=PLACEHOLDERS[MODE_GENERATE], rtl=True)
                    with gr.Row():
                        generate_btn = gr.Button("توليد القصة", variant="primary", scale=2)
                        regen_btn = gr.Button("🔄 إعادة التوليد", scale=1)
                        clear_btn = gr.Button("مسح", scale=1)
                    with gr.Accordion("⚙️ إعدادات التوليد", open=False):
                        max_tokens = gr.Slider(32, 512, value=GenerationSettings.max_new_tokens, step=8, label="الحد الأقصى للرموز الجديدة (max new tokens)")
                        temperature = gr.Slider(0.1, 1.5, value=GenerationSettings.temperature, step=0.05,
                                                label="درجة الإبداع (temperature)")
                        top_p = gr.Slider(0.5, 1.0, value=GenerationSettings.top_p, step=0.01, label="Top-p")
                        rep_pen = gr.Slider(1.0, 1.6, value=GenerationSettings.repetition_penalty, step=0.01,
                                            label="عقوبة التكرار (repetition penalty)")
                        science = gr.Checkbox(value=True, label="🔬 إظهار معلومة علمية مرتبطة بالموضوع (من مجموعة البيانات)")
                        with gr.Row():
                            fixed_seed = gr.Checkbox(value=False, label="استخدام بذرة ثابتة (لنتائج قابلة للتكرار)")
                            seed = gr.Number(value=42, precision=0, minimum=0, label="البذرة (seed)")
                    gr.Examples(EXAMPLES, inputs=[mode, prompt], label="أمثلة")
                with gr.Column(scale=6):
                    story = gr.HTML(EMPTY_STORY, elem_id="story-box", label="القصة")
                    meta = gr.Markdown("", elem_id="meta")
            gr.Markdown("النموذج: Qwen3-0.6B-Base مضبوط بدقة (LoRA) على مجموعة بيانات ArabicSci_Story. "
                        "قد تحتوي القصص المولَّدة على أخطاء لغوية أو معلومات غير دقيقة.", elem_id="meta")

        settings_inputs = [max_tokens, temperature, top_p, rep_pen, seed, fixed_seed, science]

        def on_generate(mode_label, text, *settings):
            story_out, meta_out, used_seed = run_generation(generator, mode_label, text, *settings)
            return story_out, meta_out, {"mode": mode_label, "prompt": text}

        def on_regenerate(state, *settings):
            if not state:
                raise gr.Error("لا يوجد طلب سابق لإعادة توليده. اكتب نصًا واضغط «توليد القصة» أولًا.")
            *other, _seed, _fixed, with_fact = settings
            story_out, meta_out, _ = run_generation(generator, state["mode"], state["prompt"], *other, None, False,
                                                    with_fact)
            return story_out, meta_out

        mode.change(lambda m: gr.update(placeholder=PLACEHOLDERS[m]), mode, prompt)
        generate_btn.click(on_generate, [mode, prompt, *settings_inputs], [story, meta, last_request],
                           concurrency_limit=1)
        prompt.submit(on_generate, [mode, prompt, *settings_inputs], [story, meta, last_request],
                      concurrency_limit=1)
        regen_btn.click(on_regenerate, [last_request, *settings_inputs], [story, meta], concurrency_limit=1)
        clear_btn.click(lambda: ("", EMPTY_STORY, "", None), None, [prompt, story, meta, last_request])
    return demo


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--adapter", default="auto",
                   help='LoRA adapter path ("auto" = models/arabic-story-qwen3-lora-v2, else the v1 adapter)')
    p.add_argument("--baseline", action="store_true", help="use the pretrained model without the adapter")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true")
    a = p.parse_args()
    print("Loading model ...")
    generator = StoryGenerator.load(adapter_path=None if a.baseline else a.adapter)
    print("Loaded:", generator.model_label)
    demo = build_app(generator)
    demo.queue(max_size=16).launch(server_name=a.host, server_port=a.port, share=a.share,
                                   css=CSS, theme=gr.themes.Soft(primary_hue="teal"))


if __name__ == "__main__":
    main()
