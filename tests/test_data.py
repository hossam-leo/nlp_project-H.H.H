"""Dataset loading and processed-data integrity."""
import pandas as pd
import pytest

from src.data_preprocessing import (OUTPUT_COLUMNS, PROCESSED_DIR, SAMPLE_SIZE, load_raw_dataset, load_split,
                                    normalized_key, run_pipeline)


@pytest.mark.parametrize("split,rows", [("full", SAMPLE_SIZE), ("train", 2250), ("validation", 250)])
def test_processed_csv_loads(split, rows):
    df = load_split(split)
    assert list(df.columns) == OUTPUT_COLUMNS
    assert len(df) == rows
    assert df.isna().sum().sum() == 0
    assert (df["cleaned_text"].str.strip() != "").all()
    assert not df["cleaned_text"].duplicated().any()


def test_csv_encoding_has_bom():
    for name in ["Cleaned_Arabic_Stories.csv", "train.csv", "validation.csv"]:
        assert (PROCESSED_DIR / name).read_bytes()[:3] == b"\xef\xbb\xbf"


def test_no_story_in_both_splits():
    tr, va = load_split("train"), load_split("validation")
    assert not set(tr["story_id"]) & set(va["story_id"])
    assert not set(tr["cleaned_text"].map(normalized_key)) & set(va["cleaned_text"].map(normalized_key))
    assert set(tr["story_id"]) | set(va["story_id"]) == set(load_split("full")["story_id"])


def test_unknown_split_raises():
    with pytest.raises(ValueError):
        load_split("test")


@pytest.mark.network
def test_hf_dataset_and_module_reproduce_notebook_outputs():
    """Downloads the HF dataset and checks the module reproduces the notebook's CSVs exactly."""
    raw = load_raw_dataset()
    assert len(raw) == 30_000 and {"story_id", "original_text"} <= set(raw.columns)
    result = run_pipeline(raw)
    for name, frame in [("full", result.full), ("train", result.train), ("validation", result.validation)]:
        saved = load_split(name)
        pd.testing.assert_frame_equal(frame.reset_index(drop=True), saved, check_dtype=False)
    assert [n for _, n in result.counts] == [30_000, 30_000, 30_000, 2_500, 2_250, 250]
