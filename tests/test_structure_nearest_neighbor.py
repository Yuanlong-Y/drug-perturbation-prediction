"""用已知答案检查相似度、训练重复合并、并列规则和数据分离。"""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from src.evaluation_metrics import signature_metrics
from src.structure_nearest_neighbor import StructureNearestNeighbor, validate_partitions


def samples(structures, split="train"):
    """构造很小的样本说明表，不依赖项目真实数据。"""
    return pd.DataFrame({
        "sig_id": [f"{split}_{i}" for i in range(len(structures))],
        "pert_id": [f"drug_{structure}" for structure in structures],
        "rdkit_smiles": structures, "split": split,
    })


class NearestNeighborTests(unittest.TestCase):
    def test_tanimoto_and_training_response_mean(self):
        # 查询与 A 共有 1 位，合并有 3 位：相似度为 1/3。
        x = np.array([[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 0, 1]])
        y = np.array([[1., 3.], [3., 5.], [9., 9.]])
        model = StructureNearestNeighbor().fit(x, y, samples(["A", "A", "B"]))
        predicted, neighbors = model.predict(np.array([[1, 0, 1, 0]]))
        np.testing.assert_allclose(predicted, [[2., 4.]])
        self.assertAlmostEqual(neighbors.loc[0, "tanimoto_similarity"], 1 / 3)
        self.assertEqual(neighbors.loc[0, "neighbor_n_signatures"], 2)
        self.assertEqual(len(model.reference_table), 2)

    def test_tie_is_independent_of_training_row_order(self):
        # 不同结构具有相同指纹时，固定按结构字典序选择 A。
        x = np.array([[1, 0, 1], [1, 0, 1]])
        y = np.array([[9.], [2.]])
        first = StructureNearestNeighbor().fit(x, y, samples(["B", "A"]))
        second = StructureNearestNeighbor().fit(x[::-1], y[::-1], samples(["A", "B"]))
        p1, neighbors = first.predict(x[:1])
        p2, _ = second.predict(x[:1])
        np.testing.assert_array_equal(p1, [[2.]])
        np.testing.assert_array_equal(p1, p2)
        self.assertEqual(neighbors.loc[0, "n_tied_neighbors"], 2)

    def test_inconsistent_fingerprint_for_same_structure_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "同一结构"):
            StructureNearestNeighbor().fit(
                np.array([[1, 0], [0, 1]]), np.array([[1.], [2.]]), samples(["A", "A"]))

    def test_serialized_reference_reproduces_predictions(self):
        model = StructureNearestNeighbor().fit(
            np.array([[1, 0], [0, 1]]), np.array([[1., 2.], [3., 4.]]), samples(["A", "B"]))
        query = np.array([[1, 1]])
        with TemporaryDirectory() as directory:
            prefix = Path(directory) / "reference"
            model.save(prefix)
            restored = StructureNearestNeighbor.load(prefix)
            np.testing.assert_array_equal(model.predict(query)[0], restored.predict(query)[0])

    def test_structure_overlap_between_splits_is_rejected(self):
        data = {}
        for split in ["train", "test"]:
            data[split] = (np.array([[1, 0]]), np.array([[1.]]), samples(["A"], split))
        with self.assertRaisesRegex(ValueError, "结构重叠"):
            validate_partitions(data)

    def test_nonbinary_and_empty_fingerprints_are_rejected(self):
        for x in [np.array([[0.5, 1]]), np.array([[0, 0]])]:
            with self.subTest(x=x.tolist()), self.assertRaises(ValueError):
                StructureNearestNeighbor().fit(x, np.array([[1.]]), samples(["A"]))


class MetricTests(unittest.TestCase):
    def test_gene_selection_and_sign_are_separate(self):
        actual = np.arange(1, 31, dtype=float)[None, :]
        scores = signature_metrics(actual, -actual)
        self.assertEqual(scores.loc[0, "Precision@20"], 1)
        self.assertEqual(scores.loc[0, "SignAccuracy_TrueTop20"], 0)
        self.assertAlmostEqual(scores.loc[0, "Pearson"], -1)

    def test_zero_has_undefined_correlation_and_ranking(self):
        actual = np.arange(1, 31, dtype=float)[None, :]
        scores = signature_metrics(actual, np.zeros_like(actual))
        self.assertTrue(np.isnan(scores.loc[0, "Pearson"]))
        self.assertTrue(np.isnan(scores.loc[0, "Precision@20"]))
        self.assertEqual(scores.loc[0, "SignAccuracy_TrueTop20"], 0)


if __name__ == "__main__":
    unittest.main()
