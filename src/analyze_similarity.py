"""固定模型后，分析测试药物与训练集相似程度对应的预测效果。"""

import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .evaluation_metrics import METRIC_COLUMNS, signature_metrics
from .run_structure_nearest_neighbor import file_hash, load_split
from .structure_nearest_neighbor import validate_partitions


MODELS = ["TrainMean", "Ridge", "MLP", "StructureNN"]
BIN_EDGES = [0.0, 0.3, 0.5, 0.7, 1.0]
BIN_LABELS = ["[0,0.3]", "(0.3,0.5]", "(0.5,0.7]", "(0.7,1]"]
GAIN_COLUMNS = ["MSE_gain_vs_mean", "Pearson_gain_vs_mean"]
COLORS = {"TrainMean": "#4C78A8", "Ridge": "#59A14F", "MLP": "#B279A2", "StructureNN": "#F28E2B"}


def similarity_bins(values):
    """使用预先固定的边界分组；0.3、0.5、0.7 归入左边一档。"""
    array = np.asarray(values, dtype=float)
    if not np.isfinite(array).all() or ((array < 0) | (array > 1)).any():
        raise ValueError("相似度必须是 0 到 1 之间的有限数值。")
    return pd.cut(array, BIN_EDGES, labels=BIN_LABELS, include_lowest=True, right=True)


def load_fixed_predictions(root):
    """恢复既有模型的测试预测；本函数不执行 fit 或参数更新。"""
    import joblib
    import torch
    from torch import nn

    root = Path(root)
    partitions = {name: load_split(root, name) for name in ["train", "val", "test"]}
    validate_partitions(partitions)
    manifest = json.loads((root / "results/metrics/structure_nn_manifest.json").read_text())
    for name, expected in manifest["input_sha256"].items():
        if file_hash(root / name) != expected:
            raise ValueError(f"输入文件已改变，旧最近邻相似度不可直接沿用：{name}")

    x_test, y_test, samples = partitions["test"]
    neighbors = pd.read_csv(root / "results/metrics/structure_nn_test_neighbors.tsv", sep="\t")
    for column in ["sig_id", "rdkit_smiles", "pert_id"]:
        if not neighbors[column].equals(samples[column]):
            raise ValueError(f"最近邻记录与测试矩阵行顺序不一致：{column}")
    nn_prediction = np.load(root / "results/predictions/structure_nn_test.npy")
    with np.load(root / "results/models/structure_nn_reference.npz", allow_pickle=False) as bank:
        reference_prediction = bank["responses"][neighbors["neighbor_index"].to_numpy()]
    if not np.array_equal(nn_prediction, reference_prediction):
        raise ValueError("最近邻预测与参考库不一致。")

    torch.set_num_threads(2)
    mlp = nn.Sequential(nn.Linear(1024, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 978))
    mlp.load_state_dict(torch.load(root / "results/models/mlp_best.pt", map_location="cpu", weights_only=True))
    mlp.eval()
    with torch.no_grad():
        mlp_prediction = mlp(torch.from_numpy(x_test)).numpy()
    ridge = joblib.load(root / "results/models/ridge_alpha_100.joblib")
    predictions = {
        "TrainMean": np.broadcast_to(partitions["train"][1].mean(axis=0), y_test.shape),
        "Ridge": ridge.predict(x_test), "MLP": mlp_prediction, "StructureNN": nn_prediction,
    }
    return y_test, neighbors, predictions


def collect_signature_scores(y_true, neighbors, predictions):
    """每行是一个方法对一条测试签名的评价，另附最高训练相似度。"""
    reference = neighbors[["sig_id", "pert_id", "rdkit_smiles", "pert_iname", "tanimoto_similarity"]]
    if len(reference) != len(y_true):
        raise ValueError("真实响应与来源清单行数不一致。")
    similarity_bins(reference["tanimoto_similarity"])
    frames = []
    for name in MODELS:
        scores = signature_metrics(y_true, predictions[name])
        frame = pd.concat([reference.reset_index(drop=True), scores], axis=1)
        frame.insert(0, "model", name)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def aggregate_by_similarity(signature_scores):
    """先对同药物的签名取平均，再在各相似度组内对药物等权平均。"""
    keys = ["model", "rdkit_smiles"]
    if signature_scores.groupby(keys)["tanimoto_similarity"].nunique().gt(1).any():
        raise ValueError("同一种药物的最高训练相似度不一致，请检查行对齐。")
    aggregation = {metric: (metric, "mean") for metric in METRIC_COLUMNS}
    per_drug = signature_scores.groupby(keys).agg(
        pert_iname=("pert_iname", "first"), n_signatures=("sig_id", "size"),
        tanimoto_similarity=("tanimoto_similarity", "first"), **aggregation,
    ).reset_index()
    per_drug["similarity_bin"] = similarity_bins(per_drug["tanimoto_similarity"])
    mean_rows = per_drug.loc[per_drug["model"].eq("TrainMean")].set_index("rdkit_smiles")
    for name, group in per_drug.groupby("model"):
        if set(group["rdkit_smiles"]) != set(mean_rows.index):
            raise ValueError(f"{name} 与均值预测的药物范围不一致。")
    # 正数表示该方法优于同一药物的均值预测，不改变任何模型。
    per_drug["MSE_gain_vs_mean"] = per_drug["rdkit_smiles"].map(mean_rows["MSE"]) - per_drug["MSE"]
    per_drug["Pearson_gain_vs_mean"] = per_drug["Pearson"] - per_drug["rdkit_smiles"].map(mean_rows["Pearson"])
    fields = METRIC_COLUMNS + GAIN_COLUMNS
    summary = per_drug.groupby(["model", "similarity_bin"], observed=True).agg(
        n_drugs=("rdkit_smiles", "size"), n_signatures=("n_signatures", "sum"),
        mean_similarity=("tanimoto_similarity", "mean"),
        **{metric: (metric, "mean") for metric in fields},
    ).reset_index()

    trends = []
    for name, group in per_drug.groupby("model"):
        for metric in ["Pearson", "Precision@20", "MSE_gain_vs_mean"]:
            values = group[metric].to_numpy()
            valid = np.isfinite(values)
            coefficient = np.nan
            if (valid.sum() > 1 and np.ptp(values[valid]) > 0
                    and np.ptp(group.loc[valid, "tanimoto_similarity"].to_numpy()) > 0):
                coefficient = spearmanr(group.loc[valid, "tanimoto_similarity"], values[valid]).statistic
            trends.append({"model": name, "metric": metric, "n_drugs": int(valid.sum()),
                           "spearman_with_similarity": coefficient})
    return per_drug, summary, pd.DataFrame(trends)


def plot_similarity(per_drug, summary, output):
    """展示固定分组数量及三种效果指标，所有药物在组内等权。"""
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "drug_perturb_matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    counts = per_drug.loc[per_drug["model"].eq("MLP")].groupby("similarity_bin", observed=True).size().reindex(BIN_LABELS, fill_value=0)
    axes[0, 0].bar(BIN_LABELS, counts, color="#999999")
    for i, number in enumerate(counts):
        axes[0, 0].annotate(str(number), (i, number), xytext=(0, 4), textcoords="offset points", ha="center")
    axes[0, 0].set_title("Number of test drug structures")
    axes[0, 0].set_ylim(0, max(counts.max() * 1.2, 1))
    for ax, metric, title in [
        (axes[0, 1], "Pearson", "Mean per-signature Pearson (drug-weighted)"),
        (axes[1, 0], "Precision@20", "Precision@20 (drug-weighted)"),
        (axes[1, 1], "MSE_gain_vs_mean", "MSE reduction versus TrainMean"),
    ]:
        for name in MODELS:
            values = summary.loc[summary["model"].eq(name)].set_index("similarity_bin").reindex(BIN_LABELS)[metric]
            ax.plot(BIN_LABELS, values, marker="o", color=COLORS[name], label=name)
        ax.axhline(0, color="gray", linewidth=0.7, linestyle="--")
        ax.set_title(title)
        ax.legend(fontsize=8)
    for ax in axes.flat:
        ax.set_xlabel("Maximum Tanimoto similarity to training structures")
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    fig.suptitle("Similarity and prediction quality: fixed models, 312 test structures")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(output, dpi=180)
    plt.close(fig)


def run_analysis(root):
    """执行描述性分析：只读取固定模型，不用测试结果调参。"""
    root = Path(root).resolve()
    y_true, neighbors, predictions = load_fixed_predictions(root)
    signatures = collect_signature_scores(y_true, neighbors, predictions)
    per_drug, summary, trends = aggregate_by_similarity(signatures)
    metrics_dir = root / "results/metrics"
    old = pd.read_csv(metrics_dir / "test_metrics_with_structure_nn.csv", index_col="model")
    for name in MODELS:
        current = signatures.loc[signatures["model"].eq(name), ["MSE", "MAE", "Pearson", "Spearman"]].mean()
        if not np.allclose(current, old.loc[name], atol=1e-6, rtol=1e-6, equal_nan=True):
            raise ValueError(f"{name} 重算的指标与已有固定模型成绩不一致。")
    signatures.to_csv(metrics_dir / "similarity_test_per_signature.csv", index=False)
    per_drug.to_csv(metrics_dir / "similarity_test_per_drug.csv", index=False)
    summary.to_csv(metrics_dir / "similarity_test_bin_summary.csv", index=False)
    trends.to_csv(metrics_dir / "similarity_test_trends.csv", index=False)
    plot_similarity(per_drug, summary, root / "results/figures/similarity_test_analysis.png")

    inputs = [root / "results/models/ridge_alpha_100.joblib", root / "results/models/mlp_best.pt",
              root / "results/models/structure_nn_reference.npz", root / "results/metrics/structure_nn_manifest.json",
              root / "results/metrics/structure_nn_test_neighbors.tsv", root / "results/predictions/structure_nn_test.npy"]
    manifest = {"split": "test", "models": MODELS, "bin_edges": BIN_EDGES,
                "bin_closed": "right; zero included", "aggregation": "signatures within structure, then structures within bin",
                "fit_or_tuning": False, "n_test_structures": int(neighbors["rdkit_smiles"].nunique()),
                "input_sha256": {str(p.relative_to(root)): file_hash(p) for p in inputs},
                "source_sha256": {"src/analyze_similarity.py": file_hash(Path(__file__)),
                                  "src/evaluation_metrics.py": file_hash(Path(__file__).with_name("evaluation_metrics.py"))}}
    (metrics_dir / "similarity_analysis_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return {"per_signature": signatures, "per_drug": per_drug, "summary": summary, "trends": trends, "manifest": manifest}


def main():
    parser = argparse.ArgumentParser(description="分析结构相似度与固定模型预测效果的关系")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    result = run_analysis(args.project_root)
    print(result["summary"][["model", "similarity_bin", "n_drugs", "Pearson", "Precision@20", "MSE_gain_vs_mean"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
