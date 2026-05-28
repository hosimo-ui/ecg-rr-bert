# 数据统计分析脚本
import pandas as pd
from pathlib import Path
from collections import Counter
import joblib
from datasets import load_from_disk
import numpy as np

# ========== 1. 分析 preprocess 中的原始RR间期数据 ==========
print("=" * 60)
print("1. 分析 data/preprocess/ 中的原始RR间期数据")
print("=" * 60)

PREPROCESS_DIR = Path("../data/preprocess")
csv_files = sorted(PREPROCESS_DIR.glob("*_rr.csv"))
print(f"共找到 {len(csv_files)} 个CSV文件\n")

all_labels = []
all_is_anomaly = []
for csv_file in csv_files:
    df = pd.read_csv(csv_file)
    all_labels.extend(df["label"].tolist())
    all_is_anomaly.extend(df["is_anomaly"].tolist())

label_counts = Counter(all_labels)
print("Label 分布 (多分类):")
for label, count in sorted(label_counts.items(), key=lambda x: -x[1]):
    print(f"  {label}: {count}")

print(f"\n总计: {sum(label_counts.values())} 条记录")

anomaly_counts = Counter(all_is_anomaly)
print("\nis_anomaly 分布 (二分类):")
print(f"  正常(0): {anomaly_counts.get(0, 0)}")
print(f"  异常(1): {anomaly_counts.get(1, 0)}")
print(f"  异常占比: {anomaly_counts.get(1, 0) / sum(anomaly_counts.values()) * 100:.2f}%")

# ========== 2. 分析 datasets_multiclass 多分类数据集 ==========
print("\n" + "=" * 60)
print("2. 分析 data/datasets_multiclass/ 中的多分类数据集")
print("=" * 60)

DATASETS_DIR = Path("../data/datasets_multiclass")
label_encoder_path = DATASETS_DIR / "label_encoder.pkl"
try:
    dataset = load_from_disk(str(DATASETS_DIR / "rr_binned_bert_dataset"))
    config = joblib.load(DATASETS_DIR / "config.pkl")

    print(f"训练集样本数: {len(dataset['train'])}")
    print(f"验证集样本数: {len(dataset['validation'])}")
    print(f"标签数: {config['num_labels']}")
    print(f"任务类型: {config['task_type']}")

    if label_encoder_path.exists():
        label_encoder = joblib.load(label_encoder_path)
        print(f"标签类别: {label_encoder.classes_.tolist()}")

    # 统计训练集中各标签数量（注意过滤掉-100和负数）
    train_labels = []
    for sample in dataset["train"]:
        train_labels.extend([l for l in sample["labels"] if l != -100 and l >= 0])
    train_labels = []
    for sample in dataset["train"]:
        train_labels.extend([l for l in sample["labels"] if l != -100 and l >= 0])

    train_label_counts = Counter(train_labels)
    print("\n训练集 Label 分布 (label_id -> count):")
    for label_id, count in sorted(train_label_counts.items()):
        print(f"  label_id={label_id}: {count}")

except Exception as e:
    print(f"加载失败: {e}")

# ========== 3. 分析 datasets_binary 二分类数据集 ==========
print("\n" + "=" * 60)
print("3. 分析 data/datasets_binary/ 中的二分类数据集")
print("=" * 60)

DATASETS_BINARY_DIR = Path("../data/datasets_binary")
try:
    dataset = load_from_disk(str(DATASETS_BINARY_DIR / "rr_binned_bert_dataset"))
    config = joblib.load(DATASETS_BINARY_DIR / "config.pkl")

    print(f"训练集样本数: {len(dataset['train'])}")
    print(f"验证集样本数: {len(dataset['validation'])}")
    print(f"标签数: {config['num_labels']}")
    print(f"任务类型: {config['task_type']}")

    # 统计训练集中各标签数量（注意过滤掉-100和负数）
    train_labels = []
    for sample in dataset["train"]:
        train_labels.extend([l for l in sample["labels"] if l != -100 and l >= 0])
    train_labels = []
    for sample in dataset["train"]:
        train_labels.extend([l for l in sample["labels"] if l != -100])

    train_label_counts = Counter(train_labels)
    print("\n训练集 Label 分布:")
    for label_id, count in sorted(train_label_counts.items(), key=lambda x: -x[1]):
        label_name = "normal" if label_id == 0 else "anomaly"
        print(f"  {label_name} ({label_id}): {count}")

    # 计算正负样本比例
    neg_count = train_label_counts.get(0, 0)
    pos_count = train_label_counts.get(1, 0)
    total = neg_count + pos_count
    print(f"\n正负样本比例: {pos_count}/{total} = {pos_count/total*100:.2f}% (异常)")

except Exception as e:
    print(f"加载失败: {e}")

print("\n" + "=" * 60)
print("分析完成")
print("=" * 60)