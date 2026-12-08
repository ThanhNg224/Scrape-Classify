# Scrape & Classify

A Vietnamese news headline classification experiment. The original scraping and training notebooks remain as historical examples. The supported offline entry point uses a CSV that you are allowed to process and never requests articles.

## Reproduce an evaluation

With Python 3.11+, install the dependencies and pass a UTF-8 CSV containing `title` and `category`.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python classify.py path/to/headlines.csv
python -m unittest -v
```

The evaluator normalizes Vietnamese Unicode, removes duplicate titles before splitting, and rejects labels that conflict for the same normalized title. It uses a stratified holdout and fits TF-IDF only on the training set. It reports accuracy and macro F1 for a linear model and a majority-class baseline. Measure performance on your dataset rather than treating the archived notebook's metrics as a guarantee.

The notebooks may refer to Colab paths, dependencies and historical website structure. They are not needed for the local workflow. Test data in this repository is synthetic.
