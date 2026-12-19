"""Zip the code and data needed to run the notebooks on Google Colab (no Drive needed).

    python scripts/make_colab_bundle.py      # -> colab_bundle.zip (a few MB)
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ["src", "app", "scripts", "notebooks", "data/processed", "requirements.txt", "README.md",
           # v2 data needed to train/evaluate (the large audit CSVs are rebuilt by src.dataset_v2 if wanted)
           "data/v2/train.csv", "data/v2/validation.csv", "data/v2/Cleaned_Arabic_Stories_v2.csv",
           "data/v2/science_facts.csv", "data/v2/narrative_perplexity.csv", "data/v2/build_summary.json"]


def main():
    out = ROOT / "colab_bundle.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for item in INCLUDE:
            p = ROOT / item
            if not p.exists():
                print("missing (skipped):", item)
                continue
            files = [p] if p.is_file() else [f for f in p.rglob("*") if f.is_file() and "__pycache__" not in f.parts]
            for f in files:
                z.write(f, f.relative_to(ROOT))
    print(f"created {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
