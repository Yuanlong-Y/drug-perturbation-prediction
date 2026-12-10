"""只用训练集建立结构最近邻参考库，以 Tanimoto 相似度检索一个药物。"""

from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import DataStructs


def validate_fingerprints(fingerprints):
    """检查输入确实是非空的二维二进制指纹矩阵。"""
    array = np.asarray(fingerprints)
    if array.ndim != 2 or not array.shape[0] or not array.shape[1]:
        raise ValueError("指纹必须是非空二维矩阵。")
    if not np.isfinite(array).all() or not np.isin(array, [0, 1]).all():
        raise ValueError("指纹必须只包含有限的 0/1 数值。")
    if (array.sum(axis=1) == 0).any():
        raise ValueError("发现全零指纹，请先检查分子结构与指纹生成。")
    return array.astype(np.uint8, copy=False)


def to_bit_vectors(fingerprints):
    """将每行 0/1 转为 RDKit 的位向量，交给官方相似度函数计算。"""
    vectors = []
    for row in fingerprints:
        vector = DataStructs.ExplicitBitVect(len(row))
        for position in np.flatnonzero(row):
            vector.SetBit(int(position))
        vectors.append(vector)
    return vectors


def validate_partitions(partitions):
    """检查矩阵、样本清单及训练/验证/测试的结构分离。"""
    structures = {}
    signature_ids = set()
    dimensions = set()
    for split, (x, y, samples) in partitions.items():
        validate_fingerprints(x)
        if y.ndim != 2 or len(x) != len(y) or len(x) != len(samples):
            raise ValueError(f"{split} 的输入、响应、样本清单维度不一致。")
        if not np.isfinite(y).all():
            raise ValueError(f"{split} 的真实响应包含异常数值。")
        columns = ["sig_id", "pert_id", "rdkit_smiles", "split"]
        if samples[columns].isna().any().any():
            raise ValueError(f"{split} 的关键样本信息缺失。")
        if not samples["sig_id"].is_unique or not samples["split"].eq(split).all():
            raise ValueError(f"{split} 存在重复签名或错误的集合标签。")
        ids = set(samples["sig_id"])
        if signature_ids & ids:
            raise ValueError("不同集合出现了同一签名。")
        signature_ids.update(ids)
        structures[split] = set(samples["rdkit_smiles"])
        dimensions.add((x.shape[1], y.shape[1]))
    if len(dimensions) != 1:
        raise ValueError("不同集合的特征数或基因数不一致。")
    names = list(structures)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            if structures[first] & structures[second]:
                raise ValueError(f"结构重叠：{first} 与 {second}，存在数据泄漏。")


class StructureNearestNeighbor:
    """同结构训练响应等权平均，再复制 Tanimoto 最近邻的响应。

    没有可训练权重，也不选择 k。相似度并列时，选择 rdkit_smiles
    字典序最前的结构，并记录并列数量；不使用待预测样本的真实响应。
    """

    def fit(self, fingerprints, responses, samples):
        """训练参考库：(签名数, 特征数) → (训练结构数, 特征数)。"""
        x = validate_fingerprints(fingerprints)
        y = np.asarray(responses)
        if y.ndim != 2 or len(x) != len(y) or len(x) != len(samples):
            raise ValueError("参考指纹、响应和样本清单的行数不一致。")
        if not np.isfinite(y).all() or samples["rdkit_smiles"].isna().any():
            raise ValueError("参考数据包含缺失值或异常数值。")
        frame = samples.reset_index(drop=True).copy()
        reference_x, reference_y, records = [], [], []
        for structure, group in frame.groupby("rdkit_smiles", sort=True):
            positions = group.index.to_numpy()
            if not np.all(x[positions] == x[positions[0]]):
                raise ValueError("同一结构出现不同指纹，请检查特征与清单的行对齐。")
            reference_x.append(x[positions[0]])
            # 每条现有 Level 5 训练签名等权平均，只在训练集内合并。
            reference_y.append(y[positions].mean(axis=0, dtype=np.float64))
            names = group["pert_iname"] if "pert_iname" in group else pd.Series([], dtype=str)
            records.append({
                "rdkit_smiles": structure,
                "pert_ids": "|".join(sorted(group["pert_id"].unique())),
                "pert_iname": "|".join(sorted(names.dropna().unique())),
                "n_signatures": len(group),
                "sig_ids": "|".join(sorted(group["sig_id"])),
            })
        self.reference_x = np.asarray(reference_x, dtype=np.uint8)
        self.reference_y = np.asarray(reference_y, dtype=np.float32)
        self.reference_table = pd.DataFrame(records)
        self._bit_vectors = to_bit_vectors(self.reference_x)
        return self

    def predict(self, fingerprints):
        """返回预测矩阵和逐条检索记录；输入中不接收真实响应。"""
        if not hasattr(self, "reference_x"):
            raise ValueError("请先建立或加载训练参考库。")
        x = validate_fingerprints(fingerprints)
        if x.shape[1] != self.reference_x.shape[1]:
            raise ValueError("查询指纹长度与参考库不一致。")
        selected, similarities, tie_counts = [], [], []
        for vector in to_bit_vectors(x):
            values = np.asarray(DataStructs.BulkTanimotoSimilarity(vector, self._bit_vectors))
            best_index = int(values.argmax())
            selected.append(best_index)
            similarities.append(float(values[best_index]))
            tie_counts.append(int((values == values[best_index]).sum()))
        neighbors = self.reference_table.iloc[selected].reset_index(drop=True).add_prefix("neighbor_")
        neighbors.insert(0, "neighbor_index", selected)
        neighbors.insert(1, "tanimoto_similarity", similarities)
        neighbors.insert(2, "n_tied_neighbors", tie_counts)
        return self.reference_y[selected].copy(), neighbors

    def save(self, prefix):
        """保存参考指纹、平均响应与来源表，供以后直接加载。"""
        prefix = Path(prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(prefix.with_suffix(".npz"),
                            fingerprints=self.reference_x, responses=self.reference_y)
        self.reference_table.to_csv(prefix.with_suffix(".tsv"), sep="\t", index=False)

    @classmethod
    def load(cls, prefix):
        """从文件恢复参考库，不需要重新计算训练响应。"""
        prefix = Path(prefix)
        with np.load(prefix.with_suffix(".npz"), allow_pickle=False) as arrays:
            reference_x = validate_fingerprints(arrays["fingerprints"])
            reference_y = arrays["responses"].copy()
        table = pd.read_csv(prefix.with_suffix(".tsv"), sep="\t", keep_default_na=False)
        if len(reference_x) != len(reference_y) or len(table) != len(reference_x):
            raise ValueError("参考库矩阵和来源表的行数不一致。")
        instance = cls()
        instance.reference_x = reference_x
        instance.reference_y = reference_y
        instance.reference_table = table
        instance._bit_vectors = to_bit_vectors(reference_x)
        return instance
