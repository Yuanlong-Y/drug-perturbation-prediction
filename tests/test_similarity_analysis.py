"""检查相似度边界与重复签名的等权汇总，避免分组结果被误读。"""

import unittest

import numpy as np
import pandas as pd

from src.analyze_similarity import BIN_LABELS, aggregate_by_similarity, similarity_bins
from src.evaluation_metrics import METRIC_COLUMNS


class SimilarityAnalysisTests(unittest.TestCase):
    def fixture(self):
        """A 有三条签名、B 只有一条；两种药物必须在组内等权。"""
        rows = []
        for model in ["TrainMean", "Ridge"]:
            for i, structure in enumerate(["A", "A", "A", "B"]):
                mse = (2 if structure == "A" else 3) if model == "TrainMean" else (0 if structure == "A" else 4)
                row = {"model": model, "rdkit_smiles": structure, "sig_id": str(i),
                       "pert_iname": structure, "tanimoto_similarity": 0.5}
                row.update({metric: 0.1 for metric in METRIC_COLUMNS})
                row["MSE"] = mse
                rows.append(row)
        return pd.DataFrame(rows)

    def test_boundaries(self):
        result = list(similarity_bins([0, .3, .30001, .5, .50001, .7, .70001, 1]))
        self.assertEqual(result, [BIN_LABELS[0], BIN_LABELS[0], BIN_LABELS[1], BIN_LABELS[1],
                                  BIN_LABELS[2], BIN_LABELS[2], BIN_LABELS[3], BIN_LABELS[3]])

    def test_invalid_similarity_is_rejected(self):
        for values in [[-.1], [1.1], [np.nan]]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                similarity_bins(values)

    def test_each_drug_has_equal_weight_and_gains_use_matched_baseline(self):
        per_drug, summary, _ = aggregate_by_similarity(self.fixture())
        ridge = summary.loc[summary["model"].eq("Ridge")].iloc[0]
        self.assertEqual(ridge["n_drugs"], 2)
        self.assertEqual(ridge["n_signatures"], 4)
        self.assertEqual(ridge["MSE"], 2)
        self.assertEqual(ridge["MSE_gain_vs_mean"], .5)
        self.assertEqual(len(per_drug), 4)

    def test_inconsistent_similarity_within_structure_is_rejected(self):
        rows = self.fixture()
        rows.loc[0, "tanimoto_similarity"] = .8
        with self.assertRaisesRegex(ValueError, "同一种药物"):
            aggregate_by_similarity(rows)


if __name__ == "__main__":
    unittest.main()
