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

    train_count = len(dataset['train'])
    val_count = len(dataset['validation'])
    total_count = train_count + val_count

    print(f"训练集样本数: {train_count} ({train_count/total_count*100:.1f}%)")
    print(f"验证集样本数: {val_count} ({val_count/total_count*100:.1f}%)")
    print(f"总样本数: {total_count}")
    print(f"标签数: {config['num_labels']}")
    print(f"任务类型: {config['task_type']}")

    if label_encoder_path.exists():
        label_encoder = joblib.load(label_encoder_path)
        print(f"标签类别: {label_encoder.classes_.tolist()}")

    # 统计各集合中各标签数量
    def get_label_counts(dataset_split):
        labels = []
        for sample in dataset_split:
            labels.extend([l for l in sample["labels"] if l != -100 and l >= 0])
        return Counter(labels)

    train_counts = get_label_counts(dataset["train"])
    val_counts = get_label_counts(dataset["validation"])

    print("\n训练集各标签分布:")
    for label_id, count in sorted(train_counts.items()):
        pct = count / sum(train_counts.values()) * 100
        label_name = label_encoder.classes_[label_id] if label_id < len(label_encoder.classes_) else f"?({label_id})"
        print(f"  {label_name}: {count} ({pct:.1f}%)")

    print("\n验证集各标签分布:")
    for label_id, count in sorted(val_counts.items()):
        pct = count / sum(val_counts.values()) * 100
        label_name = label_encoder.classes_[label_id] if label_id < len(label_encoder.classes_) else f"?({label_id})"
        print(f"  {label_name}: {count} ({pct:.1f}%)")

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

    train_count = len(dataset['train'])
    val_count = len(dataset['validation'])
    total_count = train_count + val_count

    print(f"训练集样本数: {train_count} ({train_count/total_count*100:.1f}%)")
    print(f"验证集样本数: {val_count} ({val_count/total_count*100:.1f}%)")
    print(f"总样本数: {total_count}")
    print(f"标签数: {config['num_labels']}")
    print(f"任务类型: {config['task_type']}")

    # 统计各集合中各标签数量
    def get_label_counts(dataset_split):
        labels = []
        for sample in dataset_split:
            labels.extend([l for l in sample["labels"] if l != -100])
        return Counter(labels)

    train_counts = get_label_counts(dataset["train"])
    val_counts = get_label_counts(dataset["validation"])

    print("\n训练集各标签分布:")
    total_train = sum(train_counts.values())
    for label_id, count in sorted(train_counts.items()):
        pct = count / total_train * 100
        label_name = "normal" if label_id == 0 else "anomaly"
        print(f"  {label_name}: {count} ({pct:.1f}%)")

    print("\n验证集各标签分布:")
    total_val = sum(val_counts.values())
    for label_id, count in sorted(val_counts.items()):
        pct = count / total_val * 100
        label_name = "normal" if label_id == 0 else "anomaly"
        print(f"  {label_name}: {count} ({pct:.1f}%)")

    # 总体统计
    neg_count = train_counts.get(0, 0)
    pos_count = train_counts.get(1, 0)
    total = neg_count + pos_count
    print(f"\n正负样本比例: {pos_count}/{total} = {pos_count/total*100:.2f}% (异常)")

except Exception as e:
    print(f"加载失败: {e}")

print("\n" + "=" * 60)
print("分析完成")
print("=" * 60)