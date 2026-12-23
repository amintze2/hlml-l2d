"""Rebuild hlml_l2d_colab.ipynb from config.yaml, src/ and tests/."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})


def files(*names):
    for n in names:
        code(f"%%writefile {n}\n" + (ROOT / n).read_text())


md("# Learning to defer to a population of hate speech annotators\n\n"
   "Run the cells from top to bottom (Runtime > Run all). CPU is enough. Finished stages are cached, so cells can be re-run.\n\n"
   "**LLM labels (sources B and C):** these are made with the Claude Code CLI on Anna's computer, not in Colab. "
   "To include them, upload `outputs/llm_cache.jsonl` from the project to Colab's Files panel before running Step 5. "
   "Without that file, the notebook runs source A only.")
md("## Step 1: Setup")
code("%pip install -q datasets sentence-transformers pyyaml pyarrow scikit-learn matplotlib pytest")
code("import os\nfor d in ('src', 'tests', 'outputs'):\n    os.makedirs(f'hlml-l2d/{d}', exist_ok=True)\n%cd hlml-l2d")
files("config.yaml", "src/common.py")
md("## Step 2: Load the data, encode annotators, find targeted groups")
files("src/data.py"); code("!python src/data.py")
md("## Step 3: Split annotators and comments")
files("src/split.py"); code("!python src/split.py")
md("## Step 4: Ground truth A, the crowd (EM)")
files("src/crowd_truth.py"); code("!python src/crowd_truth.py")
md("## Steps 5 to 7: LLM labels (B and C) and comparison of the sources\n\n"
   "The labeling code is included for reference. This cell only reads the saved labels and sends nothing.")
files("src/llm_labels.py", "src/compare_truths.py")
code("import os, shutil\nif os.path.exists('../llm_cache.jsonl'):\n    shutil.copy('../llm_cache.jsonl', 'outputs/llm_cache.jsonl')\n"
     "if os.path.exists('outputs/llm_cache.jsonl'):\n    !python src/llm_labels.py --finalize\n    !python src/compare_truths.py\n"
     "else:\n    print('No llm_cache.jsonl found: continuing with source A only.')")
md("## Step 8: Embed the comments")
files("src/embed.py"); code("!python src/embed.py")
md("## Step 9: Train the L2D models")
files("src/model.py", "src/train.py"); code("!python src/train.py")
md("### Tests")
files("tests/conftest.py", "tests/test_crowd_truth.py", "tests/test_model.py", "tests/test_split.py")
code("!python -m pytest -q tests")
md("## Step 10: Evaluate")
files("src/evaluate.py"); code("!python src/evaluate.py")
md("## Figures")
files("src/figures.py")
code("!python src/figures.py\nfrom pathlib import Path\nfrom IPython.display import Image, display\n"
     "for p in sorted(Path('outputs/figures').glob('*.png')):\n    display(Image(str(p)))")
md("## Download the results")
code("import shutil\nshutil.make_archive('results', 'zip', 'outputs')\ntry:\n    from google.colab import files\n    files.download('results.zip')\n"
     "except ImportError:\n    print('Saved results.zip')")
for i, c in enumerate(cells):
    c["id"] = f"cell-{i}"
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
(ROOT / "hlml_l2d_colab.ipynb").write_text(json.dumps(nb, indent=1))
