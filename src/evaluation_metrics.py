"""按实验签名计算误差、相关性和强响应基因指标，沿用现有评价定义。"""

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


METRIC_COLUMNS = [
    "MSE", "MAE", "Pearson", "Spearman", "overlap_genes",
    "Precision@20", "SignAccuracy_TrueTop20",
]


def signature_metrics(y_true, y_pred):
    """输入两份 (签名数, 基因数) 矩阵，输出每条签名的指标。"""
    actual, predicted = np.asarray(y_true, dtype=np.float64), np.asarray(y_pred, dtype=np.float64)
    if actual.ndim != 2 or actual.shape != predicted.shape or not len(actual):
        raise ValueError("真实与预测矩阵必须是同形状的非空二维矩阵。")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("真实与预测矩阵必须包含有限数值。")
    k = 20
    if actual.shape[1] < k:
        raise ValueError("本次评价需要至少 20 个基因。")
    errors = predicted - actual
    true_top = np.argsort(-np.abs(actual), axis=1, kind="stable")[:, :k]
    pred_top = np.argsort(-np.abs(predicted), axis=1, kind="stable")[:, :k]
    pearsons, spearmans, overlaps = [], [], []
    for i, (a, b) in enumerate(zip(actual, predicted)):
        # 常数向量没有相关系数，也没有有意义的强响应基因排序。
        if np.ptp(a) == 0 or np.ptp(b) == 0:
            pearsons.append(np.nan)
            spearmans.append(np.nan)
            overlaps.append(np.nan)
        else:
            pearsons.append(pearsonr(a, b).statistic)
            spearmans.append(spearmanr(a, b).statistic)
            overlaps.append(len(set(true_top[i]) & set(pred_top[i])))
    true_values = np.take_along_axis(actual, true_top, axis=1)
    pred_values = np.take_along_axis(predicted, true_top, axis=1)
    return pd.DataFrame({
        "MSE": (errors ** 2).mean(axis=1),
        "MAE": np.abs(errors).mean(axis=1),
        "Pearson": pearsons,
        "Spearman": spearmans,
        "overlap_genes": overlaps,
        "Precision@20": np.asarray(overlaps) / k,
        "SignAccuracy_TrueTop20": (np.sign(true_values) == np.sign(pred_values)).mean(axis=1),
    })


def summarize_metrics(scores, samples):
    """同时给出按签名平均与按药物结构等权平均的成绩。"""
    if len(scores) != len(samples):
        raise ValueError("指标与样本清单行数不一致。")
    per_drug = scores.assign(
        rdkit_smiles=samples["rdkit_smiles"].to_numpy()
    ).groupby("rdkit_smiles")[METRIC_COLUMNS].mean()
    summary = pd.DataFrame({
        "signature_mean": scores[METRIC_COLUMNS].mean(),
        "drug_mean": per_drug.mean(),
    }).T
    return summary, per_drug
