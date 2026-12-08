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


    def test_detailed_report_orders_categories_and_counts_holdout(self):
        rows = pd.DataFrame([
            {"title": f"{phrase} bản tin {i}", "category": label}
            for label, phrase in [("Thể thao", "bóng đá"), ("Kinh doanh", "chứng khoán")]
            for i in range(10)
        ])
        detailed = evaluate(rows, details=True)
        labels = ["Kinh doanh", "Thể thao"]
        self.assertEqual(detailed["category_order"], labels)
        for name in ("headline_model", "majority_class"):
            report = detailed[name]
            self.assertEqual([v["category"] for v in report["by_category"]], labels)
            self.assertEqual([v["support"] for v in report["by_category"]], [2, 2])
            self.assertEqual([sum(r) for r in report["confusion_matrix"]], [2, 2])
        self.assertNotIn("category_order", evaluate(rows))

    def test_rejects_holdout_missing_a_rare_category(self):
        rows = pd.DataFrame([
            {"title": f"{label} tin {i}", "category": label}
            for label, size in [("frequent", 32), ("rare", 2)]
            for i in range(size)
        ])
        with self.assertRaisesRegex(ValueError, "Every category"):
            evaluate(rows, test_fraction=0.2)
