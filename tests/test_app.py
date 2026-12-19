"""Web application tests. They use the MockStoryGenerator (interface only, clearly labelled)."""
import gradio as gr
import pytest

from app.app import (EMPTY_STORY, MODE_CONTINUE, MODE_GENERATE, build_app, model_badge, run_generation,
                     story_html)
from tests.conftest import MOCK_TEXT, MockStoryGenerator

DEFAULTS = (220, 0.8, 0.92, 1.05, 42, False)


def test_build_app_returns_blocks(mock_generator):
    assert isinstance(build_app(mock_generator), gr.Blocks)


def test_generate_mode(mock_generator):
    html_out, meta, seed = run_generation(mock_generator, MODE_GENERATE, "قطة تحب البحر", *DEFAULTS)
    assert "MOCK OUTPUT" in html_out and "البذرة" in meta
    assert mock_generator.calls[0][0] == "generate"


def test_continue_mode_includes_prompt(mock_generator):
    html_out, _, _ = run_generation(mock_generator, MODE_CONTINUE, "ذات مرة، كان هناك ولد", *DEFAULTS)
    assert html_out.startswith("<p>ذات مرة، كان هناك ولد")
    assert mock_generator.calls[0][0] == "continue"


def test_fixed_seed_is_passed_through(mock_generator):
    _, _, seed = run_generation(mock_generator, MODE_GENERATE, "البحر", 200, 0.8, 0.92, 1.15, 77, True)
    assert seed == 77 and mock_generator.calls[0][2].seed == 77


@pytest.mark.parametrize("prompt", ["", "   ", "hello world", None])
def test_invalid_prompts_show_error(mock_generator, prompt):
    with pytest.raises(gr.Error):
        run_generation(mock_generator, MODE_GENERATE, prompt, *DEFAULTS)


def test_invalid_settings_show_error(mock_generator):
    with pytest.raises(gr.Error):
        run_generation(mock_generator, MODE_GENERATE, "البحر", 200, 9.0, 0.92, 1.15, 42, False)


def test_unknown_mode_and_missing_model(mock_generator):
    with pytest.raises(gr.Error):
        run_generation(mock_generator, "translate", "البحر", *DEFAULTS)
    with pytest.raises(gr.Error):
        run_generation(None, MODE_GENERATE, "البحر", *DEFAULTS)


def test_runtime_failure_is_reported_not_raised():
    gen = MockStoryGenerator(fail=RuntimeError("CUDA out of memory"))
    with pytest.raises(gr.Error):
        run_generation(gen, MODE_GENERATE, "البحر", *DEFAULTS)


def test_html_is_escaped():
    assert "<script>" not in story_html("<script>alert(1)</script>")


def test_model_badge_distinguishes_baseline_and_finetuned():
    assert "Baseline" in model_badge(MockStoryGenerator(finetuned=False))
    assert "Fine-tuned" in model_badge(MockStoryGenerator(finetuned=True))


def test_app_serves_and_handles_requests_end_to_end(mock_generator):
    """Launch the real Gradio server (mock model) and call it like a browser would."""
    from gradio_client import Client

    demo = build_app(mock_generator)
    demo.queue().launch(prevent_thread_lock=True, server_port=7899, quiet=True)
    try:
        client = Client("http://127.0.0.1:7899/", verbose=False)
        names = list(client.view_api(return_format="dict")["named_endpoints"])
        endpoint = next(n for n in names if n == "/on_generate")   # gr.State outputs are not returned to API clients
        story, meta = client.predict(MODE_GENERATE, "قطة تحب البحر", *DEFAULTS, api_name=endpoint)
        assert MOCK_TEXT.split("]")[0] in story and "البذرة" in meta
        with pytest.raises(Exception):
            client.predict(MODE_GENERATE, "   ", *DEFAULTS, api_name=endpoint)
    finally:
        demo.close()
    assert EMPTY_STORY


def test_science_fact_is_shown_separately_and_escaped():
    from app.app import fact_html
    out = fact_html("القمر", "القمر يدور حول الأرض <b>.")
    assert "science-fact" in out and "القمر" in out and "<b>." not in out
    assert fact_html(None, None) == ""


def test_science_fact_toggle_is_passed_through(mock_generator):
    run_generation(mock_generator, MODE_GENERATE, "البحر", *DEFAULTS, False)
    assert mock_generator.calls[0][2].science_fact is False
