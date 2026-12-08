# Scrape & Classify

> An offline Vietnamese news headline classifier with a repeatable evaluation and a baseline for comparison.

The current CLI trains from a UTF-8 CSV you already have. It does not fetch news or require Colab. The original notebooks are retained as research history.

## Quick start

**Requires:** Python 3.11+ and a CSV with `title` and `category` columns. Use text you are allowed to process and enough examples per category for a stratified split.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python classify.py path/to/headlines.csv
python classify.py path/to/headlines.csv --details --test-fraction 0.2
python -m unittest -v
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.

## Pipeline

| Stage | What happens |
| --- | --- |
| Prepare | Normalize Vietnamese Unicode and whitespace, remove duplicate headlines, and reject conflicting category labels. |
| Train | Make a stratified holdout before fitting character-level TF-IDF and a linear SVM. |
| Evaluate | Compare accuracy and macro F1 with a majority-class baseline on the same holdout. |

Use `--details` to see per-category precision, recall, F1 and sample count, plus confusion matrices in `category_order` (rows are actual categories, columns are predictions). The CLI rejects a split that drops a category from either partition instead of silently omitting it from the analysis.

## Repository guide

- [classify.py](classify.py): CSV validation, feature pipeline, and evaluation CLI.
- [test_classify.py](test_classify.py): normalization, duplicate-label handling, and synthetic metric tests.
- [Web_Scraping.ipynb](Web_Scraping.ipynb) and [main.ipynb](main.ipynb): historical collection and research notebooks that may reference older website structure or Colab paths.

The CLI and regression tests ran offline on synthetic headlines. The original data was not recopied or crawled, and historical scores are not presented as current performance.
