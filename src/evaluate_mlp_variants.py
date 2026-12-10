"""补齐固定 MLP 版本的测试指标，不训练、不选择新的模型设置。

在项目根目录运行：python -m src.evaluate_mlp_variants
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import scipy
import torch
from torch import nn

from .evaluation_metrics import signature_metrics, summarize_metrics
from .structure_nearest_neighbor import validate_partitions


def file_hash(path):
    """记录文件内容指纹，便于复核使用的数据和模型参数。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_model(path):
    """恢复原始大小的网络，只加载保存的参数，并关闭梯度。"""
    model = nn.Sequential(
        nn.Linear(1024, 256), nn.ReLU(),
        nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 978),
    )
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    model.requires_grad_(False)
    return model


def run_evaluation(root):
    """计算两种平均方式的成绩，核对旧结果后更新统一实验表。"""
    root = Path(root).resolve()
    torch.set_num_threads(2)
    metrics_dir = root / "results/metrics"
    partitions = {}
    input_paths = []
    for split in ["train", "val", "test"]:
        paths = [root / "data/processed" / name for name in (
            f"X_{split}.npy", f"Y_{split}.npy", f"samples_{split}.tsv")]
        partitions[split] = (
            np.load(paths[0]), np.load(paths[1]), pd.read_csv(paths[2], sep="\t"))
        input_paths.extend(paths)
    validate_partitions(partitions)
    x_val, y_val, _ = partitions["val"]
    x_test, y_test, samples = partitions["test"]
    if x_test.shape != (365, 1024) or y_test.shape != (365, 978):
        raise ValueError("本次实验的测试矩阵应为 (365, 1024) 和 (365, 978)。")

    # L2 系数只读取已完成的验证集选择结果，绝不根据测试成绩选择。
    l2_search_path = metrics_dir / "mlp_l2/validation_comparison.csv"
    l2_search = pd.read_csv(l2_search_path)
    chosen_l2 = l2_search.loc[l2_search["val_MSE"].idxmin()]
    if float(chosen_l2["l2_strength"]) != 0.001:
        raise ValueError("已选 L2 系数与本轮固定方案 0.001 不一致。")
    checkpoints = {
        "MLP": root / "results/models/mlp_best.pt",
        "MLP_L2": root / "results/models/mlp_l2/lambda_0.001.pt",
        "MLP_DrugWeighted": root / "results/models/mlp_drug_weighted_best.pt",
    }
    input_paths.append(l2_search_path)

    # 历史结果用于核对参数恢复和指标实现，不用于调整模型。
    history_paths = {
        "MLP": metrics_dir / "mlp_training_history.csv",
        "MLP_L2": metrics_dir / "mlp_l2/lambda_0.001_history.csv",
        "MLP_DrugWeighted": metrics_dir / "mlp_drug_weighted_training_history.csv",
    }
    old_metrics = pd.read_csv(metrics_dir / "test_metrics.csv", index_col="model")
    old_top20 = pd.read_csv(metrics_dir / "test_top20_summary.csv", index_col="model")
    old_weighted = pd.read_csv(
        metrics_dir / "mlp_drug_weighted_test_mse_comparison.csv", index_col="模型")
    input_paths.extend([*history_paths.values(), metrics_dir / "test_metrics.csv",
                        metrics_dir / "test_top20_summary.csv",
                        metrics_dir / "mlp_drug_weighted_test_mse_comparison.csv"])

    tables, signature_tables, drug_tables, predictions, checks = [], [], [], {}, {}
    for name, checkpoint in checkpoints.items():
        model = load_model(checkpoint)
        with torch.inference_mode():
            predicted = model(torch.from_numpy(x_test).float()).numpy()
            val_predicted = model(torch.from_numpy(x_val).float()).numpy()
        scores = signature_metrics(y_test, predicted)
        summary, per_drug = summarize_metrics(scores, samples)
        if not np.isfinite(summary.to_numpy()).all() or len(per_drug) != 312:
            raise ValueError(f"{name} 的测试指标或药物数量异常。")

        history = pd.read_csv(history_paths[name])
        best = history.loc[history["val_mse"].idxmin()]
        val_mse = np.mean((val_predicted.astype(np.float64) - y_val) ** 2)
        np.testing.assert_allclose(val_mse, best["val_mse"], rtol=0, atol=1e-6)
        if name == "MLP":
            for metric in ["MSE", "MAE", "Pearson", "Spearman"]:
                np.testing.assert_allclose(
                    summary.loc["signature_mean", metric], old_metrics.loc["MLP", metric],
                    rtol=0, atol=1e-6)
            for metric in ["overlap_genes", "Precision@20", "SignAccuracy_TrueTop20"]:
                np.testing.assert_allclose(
                    summary.loc["drug_mean", metric], old_top20.loc["MLP", metric],
                    rtol=0, atol=1e-6)
        elif name == "MLP_L2":
            # 原记录来自用户截图，只有六位小数。
            np.testing.assert_allclose(
                summary.loc["signature_mean", "MSE"], 1.533214, rtol=0, atol=1e-6)
        else:
            for aggregation, column in [("signature_mean", "按签名平均的 MSE"),
                                        ("drug_mean", "按药物平均的 MSE")]:
                np.testing.assert_allclose(
                    summary.loc[aggregation, "MSE"], old_weighted.loc["药物等权 MLP", column],
                    rtol=0, atol=1e-6)
        checks[name] = {"best_epoch": int(best["epoch"]),
                        "recomputed_val_MSE": float(val_mse),
                        "historical_metrics_match_atol": 1e-6}
        tables.append(summary.rename_axis("aggregation").reset_index().assign(model=name))
        signature_tables.append(pd.concat([samples.reset_index(drop=True), scores], axis=1).assign(model=name))
        drug_tables.append(per_drug.reset_index().assign(model=name))
        predictions[name] = predicted

    # 所有核对通过后再保存，避免把不一致的结果填入主表。
    complete = pd.concat(tables, ignore_index=True)
    complete.to_csv(metrics_dir / "mlp_variants_test_metrics.csv", index=False)
    pd.concat(signature_tables, ignore_index=True).to_csv(
        metrics_dir / "mlp_variants_test_per_signature.csv", index=False)
    pd.concat(drug_tables, ignore_index=True).to_csv(
        metrics_dir / "mlp_variants_test_per_drug.csv", index=False)
    prediction_dir = root / "results/predictions/mlp_variants"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    for name, predicted in predictions.items():
        np.save(prediction_dir / f"{name}_test.npy", predicted)

    main_path = metrics_dir / "experiment_summary.csv"
    with main_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns, rows = reader.fieldnames, list(reader)
    field_mapping = {
        "测试集MSE_按签名平均": ("signature_mean", "MSE"),
        "测试集MSE_按药物平均": ("drug_mean", "MSE"),
        "测试集MAE_按签名平均": ("signature_mean", "MAE"),
        "测试集Pearson_按签名平均": ("signature_mean", "Pearson"),
        "测试集Spearman_按签名平均": ("signature_mean", "Spearman"),
        "测试集Precision@20_按药物平均": ("drug_mean", "Precision@20"),
        "测试集强响应方向准确率_按药物平均": ("drug_mean", "SignAccuracy_TrueTop20"),
    }
    row_names = {"MLP_L2": "MLP_L2", "MLP_药物等权": "MLP_DrugWeighted"}
    for row in rows:
        if row["实验"] in row_names:
            result = complete.loc[complete["model"].eq(row_names[row["实验"]])].set_index("aggregation")
            for field, (aggregation, metric) in field_mapping.items():
                row[field] = float(result.loc[aggregation, metric])
            row["测试状态"] = "已补齐测试指标（两种平均方式）"
    with main_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    # 同步说明来源：L2 不再只依赖截图，现有完整的参数复算记录。
    source_path = metrics_dir / "experiment_summary_sources.json"
    sources = json.loads(source_path.read_text(encoding="utf-8"))
    sources["scope"] = "汇总已有实验，并用已选定的最佳参数补齐测试评价；未训练或调整模型设置"
    sources["updated_date"] = "2026-12-10"
    sources["definitions"]["L2测试精度"] = "现由已保存的lambda_0.001.pt完整复算；与用户截图1.533214在1e-6内一致。"
    for row_name in row_names:
        sources["sources_by_experiment"][row_name] = [
            source for source in sources["sources_by_experiment"][row_name]
            if not source.startswith("用户在本次对话")]
        for filename in ["mlp_variants_test_metrics.csv", "mlp_variants_evaluation_manifest.json"]:
            relative = f"results/metrics/{filename}"
            if relative not in sources["sources_by_experiment"][row_name]:
                sources["sources_by_experiment"][row_name].append(relative)
    source_path.write_text(json.dumps(sources, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "date": "2026-12-10", "device": "cpu", "threads": 2,
        "operation": "只恢复已选定参数并评估；没有优化器、反向传播或测试集调参",
        "model_sha256": {str(path.relative_to(root)): file_hash(path) for path in checkpoints.values()},
        "input_sha256": {str(path.relative_to(root)): file_hash(path) for path in input_paths},
        "source_sha256": {str(path.relative_to(root)): file_hash(path) for path in
                          [Path(__file__).resolve(), root / "src/evaluation_metrics.py"]},
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scipy": scipy.__version__, "torch": torch.__version__},
        "n_test_signatures": len(samples), "n_test_structures": samples["rdkit_smiles"].nunique(),
        "checks": checks,
        "aggregations": {"signature_mean": "365条签名等权", "drug_mean": "同药物签名先平均，再对312种结构等权平均"},
        "top20": "真实与预测按绝对值取前20；并列时按固定基因列顺序；方向准确率在真实前20基因上计算",
    }
    (metrics_dir / "mlp_variants_evaluation_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return complete


def main():
    parser = argparse.ArgumentParser(description="补齐固定MLP版本的测试评价")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    result = run_evaluation(parser.parse_args().project_root)
    print(result.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
