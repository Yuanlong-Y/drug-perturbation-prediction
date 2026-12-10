"""运行固定的结构最近邻实验：训练库建库、检索、评价、保存和画图。

在项目根目录运行：python -m src.run_structure_nearest_neighbor
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import tempfile

import numpy as np
import pandas as pd
import scipy
from rdkit import rdBase

from .evaluation_metrics import signature_metrics, summarize_metrics
from .structure_nearest_neighbor import StructureNearestNeighbor, validate_partitions


def load_split(root, split):
    """读取同一集合的 X、Y 和样本清单；三者按行对应。"""
    directory = Path(root) / "data/processed"
    return (
        np.load(directory / f"X_{split}.npy"),
        np.load(directory / f"Y_{split}.npy"),
        pd.read_csv(directory / f"samples_{split}.tsv", sep="\t"),
    )


def file_hash(path):
    """记录输入文件指纹，便于检查实验是否使用了同一份数据。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def plot_comparison(table, metrics, output, title, columns):
    """绘制从零开始的指标柱状图，保留数值标签，避免夸大小幅差异。"""
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "drug_perturb_matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = (len(metrics) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(6 * columns, 4 * rows), squeeze=False)
    colors = {"Zero": "#999999", "TrainMean": "#4C78A8", "Ridge": "#59A14F",
              "MLP": "#B279A2", "StructureNN": "#F28E2B"}
    for ax, metric in zip(axes.flat, metrics):
        values = table[metric].to_numpy(dtype=float)
        correlation = metric in ["Pearson", "Spearman"]
        upper = 1.0 if correlation or "Accuracy" in metric or "Precision" in metric else np.nanmax(values) * 1.22
        lower = -1.0 if correlation and np.nanmin(values) < 0 else 0.0
        for i, value in enumerate(values):
            if np.isfinite(value):
                ax.bar(i, value, color=colors.get(str(table.index[i]), "#999999"))
                ax.annotate(f"{value:.4f}", (i, value), xytext=(0, 4),
                            textcoords="offset points", ha="center", fontsize=9)
            else:
                ax.text(i, 0.03, "Undefined", rotation=90, ha="center", va="bottom", color="gray")
        ax.set_xticks(range(len(table)), table.index, rotation=15)
        ax.set_xlim(-0.6, len(table) - 0.4)
        ax.set_ylim(lower, upper)
        direction = "lower is better" if metric in ["MSE", "MAE"] else "higher is better"
        ax.set_title(f"{metric} ({direction})")
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    for ax in list(axes.flat)[len(metrics):]:
        ax.set_visible(False)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output, dpi=180)
    plt.close(fig)


def run_experiment(root):
    """执行一个预先固定的 1-NN 实验，不调 k，也不修改既有模型和结果。"""
    root = Path(root).resolve()
    partitions = {split: load_split(root, split) for split in ["train", "val", "test"]}
    validate_partitions(partitions)
    genes = pd.read_csv(root / "data/processed/genes.tsv", sep="\t", dtype=str)
    if len(genes) != partitions["train"][1].shape[1] or not genes["pr_gene_id"].is_unique:
        raise ValueError("基因列对应表与响应矩阵不一致。")

    # 药物名称仅用于展示，不参与距离计算或模型拟合。
    info = pd.read_csv(root / "data/interim/mcf7_drug_structures.tsv", sep="\t")
    name_map = info.set_index("pert_id")["pert_iname"]
    for x, y, samples in partitions.values():
        samples["pert_iname"] = samples["pert_id"].map(name_map)

    directories = {name: root / "results" / name for name in ["models", "metrics", "predictions", "figures"]}
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)
    model_prefix = directories["models"] / "structure_nn_reference"
    x_train, y_train, train_samples = partitions["train"]
    model = StructureNearestNeighbor().fit(x_train, y_train, train_samples)
    model.save(model_prefix)
    genes.to_csv(directories["models"] / "structure_nn_genes.tsv", sep="\t", index=False)

    # 检查序列化后的库，后续预测直接使用重新加载的版本。
    restored = StructureNearestNeighbor.load(model_prefix)
    if not np.array_equal(model.reference_x, restored.reference_x) or not np.array_equal(model.reference_y, restored.reference_y):
        raise ValueError("参考库保存与加载结果不一致。")
    all_summaries, split_metadata = [], {}
    for split in ["val", "test"]:
        x_query, y_query, samples = partitions[split]
        predicted, neighbors = restored.predict(x_query)
        matches = pd.concat([samples.reset_index(drop=True), neighbors], axis=1)
        # 再次确认实际选中的供体结构确实都来自训练集，并且不等于查询结构。
        if not matches["neighbor_rdkit_smiles"].isin(train_samples["rdkit_smiles"]).all():
            raise ValueError("检索到了训练集以外的供体。")
        if matches["neighbor_rdkit_smiles"].eq(matches["rdkit_smiles"]).any():
            raise ValueError("查询与供体出现相同结构。")
        scores = signature_metrics(y_query, predicted)
        summary, per_drug = summarize_metrics(scores, samples)
        summary = summary.rename_axis("aggregation").reset_index()
        summary.insert(0, "split", split)
        summary.insert(1, "model", "StructureNN")
        all_summaries.append(summary)
        np.save(directories["predictions"] / f"structure_nn_{split}.npy", predicted)
        matches.to_csv(directories["metrics"] / f"structure_nn_{split}_neighbors.tsv", sep="\t", index=False)
        pd.concat([matches, scores], axis=1).to_csv(
            directories["metrics"] / f"structure_nn_{split}_per_signature.csv", index=False)
        per_drug.to_csv(directories["metrics"] / f"structure_nn_{split}_per_drug.csv")
        split_metadata[split] = {
            "n_signatures": len(samples), "n_structures": int(samples["rdkit_smiles"].nunique()),
            "n_tied_signatures": int(matches["n_tied_neighbors"].gt(1).sum()),
            "n_similarity_one_signatures": int(matches["tanimoto_similarity"].eq(1).sum()),
        }

    metric_table = pd.concat(all_summaries, ignore_index=True)
    metric_table.to_csv(directories["metrics"] / "structure_nn_metrics.csv", index=False)
    test = metric_table.loc[metric_table["split"].eq("test")].set_index("aggregation")
    basic = ["MSE", "MAE", "Pearson", "Spearman"]
    top20 = ["overlap_genes", "Precision@20", "SignAccuracy_TrueTop20"]
    comparison = pd.read_csv(directories["metrics"] / "test_metrics.csv", index_col="model")
    comparison.loc["StructureNN", basic] = test.loc["signature_mean", basic].to_numpy(dtype=float)
    comparison.to_csv(directories["metrics"] / "test_metrics_with_structure_nn.csv", index_label="model")
    top_comparison = pd.read_csv(directories["metrics"] / "test_top20_summary.csv", index_col="model")
    top_comparison.loc["StructureNN", top20] = test.loc["drug_mean", top20].to_numpy(dtype=float)
    top_comparison.to_csv(directories["metrics"] / "test_top20_with_structure_nn.csv", index_label="model")

    plot_comparison(comparison, basic, directories["figures"] / "structure_nn_test_comparison.png",
                    "Test metrics: signature-weighted means, fixed models", 2)
    plot_comparison(top_comparison, top20[1:], directories["figures"] / "structure_nn_top20_comparison.png",
                    "Strong-response genes: drug-weighted means", 2)

    inputs = [root / "data/processed" / f"{prefix}_{split}.{suffix}"
              for split in ["train", "val", "test"]
              for prefix, suffix in [("X", "npy"), ("Y", "npy"), ("samples", "tsv")]]
    inputs += [root / "data/processed/genes.tsv", directories["metrics"] / "test_metrics.csv",
               directories["metrics"] / "test_top20_summary.csv", root / "data/interim/mcf7_drug_structures.tsv"]
    sources = [Path(__file__), Path(__file__).with_name("structure_nearest_neighbor.py"),
               Path(__file__).with_name("evaluation_metrics.py")]
    manifest = {
        "model": "StructureNN", "k": 1, "distance": "binary Tanimoto similarity",
        "reference": "training structures only; equal mean of Level 5 signatures within structure",
        "tie_rule": "first rdkit_smiles in lexical order; independent of query labels",
        "ranking_tie_rule": "stable gene-column order", "fingerprint_bits": int(x_train.shape[1]),
        "n_genes": int(y_train.shape[1]), "n_train_signatures": len(train_samples),
        "n_reference_structures": len(model.reference_table), "query_splits": split_metadata,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scipy": scipy.__version__, "rdkit": rdBase.rdkitVersion},
        "input_sha256": {str(p.relative_to(root)): file_hash(p) for p in inputs},
        "source_sha256": {str(p.resolve().relative_to(root)): file_hash(p) for p in sources},
    }
    manifest_path = directories["metrics"] / "structure_nn_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return {"metrics": metric_table, "test_comparison": comparison,
            "top20_comparison": top_comparison, "manifest": manifest}


def main():
    parser = argparse.ArgumentParser(description="运行只检索训练集的结构最近邻基线")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    outputs = run_experiment(args.project_root)
    print("测试集四项指标（按签名平均）：")
    print(outputs["test_comparison"].round(6).to_string())
    print("\n强响应基因指标（按药物结构平均）：")
    print(outputs["top20_comparison"].round(6).to_string())
    print("\n参考库结构数：", outputs["manifest"]["n_reference_structures"])


if __name__ == "__main__":
    main()
