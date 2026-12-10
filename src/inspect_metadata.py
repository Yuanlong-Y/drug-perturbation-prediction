# 导入表格处理工具
import pandas as pd

# 读取完整的样本说明表，这次去掉 nrows=5
metadata_path = "data/raw/lincs_gse92742/GSE92742_Broad_LINCS_sig_info.txt.gz"
metadata = pd.read_csv(metadata_path, sep="\t", low_memory=False)

# 将原始剂量从文本转换成数字；无法转换的内容记为空值
metadata["pert_dose"] = pd.to_numeric(metadata["pert_dose"], errors="coerce")

# 每个条件都会产生 True 或 False；& 表示所有条件必须同时满足
mask = (
    (metadata["pert_type"] == "trt_cp")
    & (metadata["cell_id"] == "MCF7")
    & (metadata["pert_time"] == 24)
    & (metadata["pert_time_unit"] == "h")
    & (metadata["pert_dose"] == 10)
    & (metadata["pert_dose_unit"] == "µM")
)

# 保留满足条件的记录，复制为一张候选样本表
candidates = metadata.loc[mask].copy()

# 统计总记录数、候选签名数和不同药物 ID 数量
print("原始记录数：", len(metadata))
print("候选签名数：", len(candidates))
print("不同药物 ID 数量：", candidates["pert_id"].nunique())

# 展示前 5 条候选记录，检查筛选结果
columns = ["pert_id", "cell_id", "pert_dose", "pert_dose_unit", "pert_time"]
print(candidates[columns].head(5).to_string(index=False))





# 检查同一个签名编号是否重复出现
print("\n重复的签名编号数量：",
      candidates["sig_id"].duplicated().sum())

# 统计每个药物编号出现几次，即每种药物对应几条签名
signature_counts = candidates["pert_id"].value_counts()

# 分别统计只有一条签名、具有多条签名的药物数量
print("只有一条签名的药物数：", (signature_counts == 1).sum())
print("具有多条签名的药物数：", (signature_counts > 1).sum())

# 查看签名数量最多的 5 种药物
print("\n签名数量最多的 5 种药物：")
print(signature_counts.head(5).to_string())

# 选取签名最多的药物，查看它的具体记录
example_drug = signature_counts.index[0]
example_rows = candidates.loc[
    candidates["pert_id"] == example_drug,
    ["sig_id", "pert_id"],
]

# 展示这个药物的前 3 条签名，观察签名编号有什么不同
print("\n示例药物的前 3 条签名：")
print(example_rows.head(3).to_string(index=False))



# 质量表的位置
quality_path = "data/raw/lincs_gse92742/GSE92742_Broad_LINCS_sig_metrics.txt.gz"

# 只读取签名编号和两个质量指标
quality_columns = ["sig_id", "distil_nsample", "distil_cc_q75"]
quality = pd.read_csv(quality_path, sep="\t", usecols=quality_columns)

# 官方文件用 -666 表示缺失，将它转成真正的空值
quality["distil_cc_q75"] = quality["distil_cc_q75"].replace(
    -666, float("nan")
)

# 按签名编号关联两张表，保留全部候选记录
# one_to_one 要求两张表的签名编号各自唯一，避免关联后行数膨胀
# indicator 新增一列，记录每条候选签名是否匹配成功
candidates_qc = candidates.merge(
    quality,
    on="sig_id",
    how="left",
    validate="one_to_one",
    indicator=True,
)

# 检查关联后的记录数量，以及是否存在未匹配记录
print("\n关联后记录数：", len(candidates_qc))
print("未匹配到质量表的记录数：",
      (candidates_qc["_merge"] == "left_only").sum())

# 查看每条签名汇总的原始重复数量分布
print("\n原始重复数分布：")
print(candidates_qc["distil_nsample"].value_counts().sort_index().to_string())

# 查看前 5 条签名的质量信息
columns = ["pert_id", "distil_nsample", "distil_cc_q75"]
print("\n前 5 条质量记录：")
print(candidates_qc[columns].head(5).to_string(index=False))




# 设置第一版质控门槛，后续实验统一使用这套规则
min_replicates = 2
min_cc = 0.2

# 同时满足重复数量和一致性要求的签名才能保留
qc_mask = (
    (candidates_qc["distil_nsample"] >= min_replicates)
    & (candidates_qc["distil_cc_q75"] >= min_cc)
)

# 提取通过质控的记录
filtered = candidates_qc.loc[qc_mask].copy()

# 删除此前用于检查关联状态的辅助列
filtered = filtered.drop(columns="_merge")

# 检查筛选后的签名数量和药物数量
print("\n质控后签名数：", len(filtered))
print("质控后药物 ID 数量：", filtered["pert_id"].nunique())

# 保存通过质控的签名清单，供后续提取表达数据使用
# 将质控后的样本清单保存为中间数据
output_path = "data/interim/mcf7_24h_10um_qc_metadata.tsv"
filtered.to_csv(output_path, sep="\t", index=False)

# 显示保存位置
print("签名清单已保存至：", output_path)