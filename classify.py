"""Evaluate a Vietnamese headline classifier from a local CSV."""
import argparse
import json
import unicodedata

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC


def normalize_title(title):
    return " ".join(unicodedata.normalize("NFC", title).casefold().split())


def prepare_titles(rows):
    if not {"title", "category"}.issubset(rows.columns):
        raise ValueError("CSV must have title and category columns")
    named = rows[["title", "category"]].dropna().copy()
    named["title"] = named["title"].astype(str).map(normalize_title)
    named["category"] = named["category"].astype(str).str.strip()
    named = named[(named["title"] != "") & (named["category"] != "")]
    if (named.groupby("title")["category"].nunique() > 1).any():
        raise ValueError("A normalized title has conflicting categories; resolve the labels first")
    return named.drop_duplicates(subset="title", keep="first")


def evaluate(rows, test_fraction=0.2, details=False):
    titles = prepare_titles(rows)
    if titles["category"].nunique() < 2:
        raise ValueError("At least two categories are required")
    x_train, x_test, y_train, y_test = train_test_split(
        titles["title"], titles["category"], test_size=test_fraction,
        stratify=titles["category"], random_state=42,
    )
    labels = sorted(titles["category"].unique())
    if set(y_train) != set(labels) or set(y_test) != set(labels):
        raise ValueError("Every category must appear in both training and holdout; adjust the split or add examples")
    model = make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), lowercase=False),
        LinearSVC(random_state=42),
    )
    report = {"train_rows": len(x_train), "test_rows": len(x_test)}
    if details:
        report["category_order"] = labels
    for name, classifier in [
        ("headline_model", model),
        ("majority_class", DummyClassifier(strategy="most_frequent")),
    ]:
        prediction = classifier.fit(x_train, y_train).predict(x_test)
        report[name] = {
            "accuracy": accuracy_score(y_test, prediction),
            "macro_f1": f1_score(y_test, prediction, average="macro", zero_division=0),
        }
        if details:
            precision, recall, f1, support = precision_recall_fscore_support(
                y_test, prediction, labels=labels, zero_division=0,
            )
            report[name]["by_category"] = [
                {"category": label, "precision": float(p), "recall": float(r),
                 "f1": float(f), "support": int(n)}
                for label, p, r, f, n in zip(labels, precision, recall, f1, support)
            ]
            report[name]["confusion_matrix"] = confusion_matrix(
                y_test, prediction, labels=labels,
            ).tolist()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", help="Local CSV with title and category columns")
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--details", action="store_true",
                        help="Include per-category metrics and confusion matrices")
    args = parser.parse_args()
    try:
        result = evaluate(pd.read_csv(args.csv, encoding="utf-8-sig"), args.test_fraction, details=args.details)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
