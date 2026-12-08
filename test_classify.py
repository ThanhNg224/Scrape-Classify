import unittest
import unicodedata

import pandas as pd

from classify import evaluate, prepare_titles


class ClassifierTests(unittest.TestCase):
    def test_normalizes_and_deduplicates_vietnamese_titles(self):
        title = "Đội tuyển thắng trận"
        rows = pd.DataFrame({
            "title": [title, unicodedata.normalize("NFD", "  ĐỘI TUYỂN   THẮNG TRẬN ")],
            "category": ["Sports", "Sports"],
        })
        clean = prepare_titles(rows)
        self.assertEqual(clean["title"].tolist(), [title.casefold()])

    def test_rejects_conflicting_labels(self):
        rows = pd.DataFrame({"title": ["Một tin", "MỘT TIN"], "category": ["A", "B"]})
        with self.assertRaisesRegex(ValueError, "conflicting"):
            prepare_titles(rows)

    def test_metrics_run_on_local_synthetic_data(self):
        rows = pd.DataFrame([
            {"title": f"{phrase} bản tin số {i}", "category": category}
            for category, phrase in [("Sports", "bóng đá đội tuyển"), ("Business", "ngân hàng cổ phiếu")]
            for i in range(10)
        ])
        result = evaluate(rows)
        self.assertEqual((result["train_rows"], result["test_rows"]), (16, 4))
        self.assertEqual(result["majority_class"]["accuracy"], 0.5)
        self.assertGreater(result["headline_model"]["macro_f1"], 0.5)
