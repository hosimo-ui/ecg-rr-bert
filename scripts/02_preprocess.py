import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from datasets import Dataset, DatasetDict
from transformers import BertTokenizer
import joblib

# ========== 参数 ==========
# 任务类型: "multiclass"(多分类) 或 "binary"(二分类：正常vs异常)
TASK_TYPE = "binary"  # 修改这里切换任务类型

DATA_DIR = Path("../data/preprocess")
OUTPUT_DIR = Path("../data/datasets_multiclass")
if TASK_TYPE == "binary":
    OUTPUT_DIR = Path("../data/datasets_binary")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
print(f"任务类型: {TASK_TYPE}, 输出目录: {OUTPUT_DIR}")

N_BINS = 1024
WINDOW_SIZE = 128
STRIDE = 64
LOW_CLIP = 0.0
HIGH_CLIP = 10.0

N_CSV_FILES = None 

MODEL_NAME = "../models/bert-tiny"  # 使用本地模型
IGNORE_LABEL_ID = -100

# ========== 1. 创建并扩充 tokenizer ==========
tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)

# 定义新 token，并加入词表
bin_tokens = [f"[BIN_{i}]" for i in range(N_BINS)]
tokenizer.add_special_tokens({"additional_special_tokens": bin_tokens})

# 获得每个 bin token 的 ID（扩充后 ID 在原 vocab_size 之后）
bin_ids = tokenizer.convert_tokens_to_ids(bin_tokens)
print(f"原词表大小: {tokenizer.vocab_size - N_BINS}, 新词表大小: {tokenizer.vocab_size}")
print(f"BIN token ID 范围: {bin_ids[0]} ~ {bin_ids[-1]}")

# 获取特殊 token 的 ID（CLS, SEP, PAD 保持不变）
CLS_TOKEN_ID = tokenizer.cls_token_id
SEP_TOKEN_ID = tokenizer.sep_token_id
PAD_TOKEN_ID = tokenizer.pad_token_id

# ========== 2. 读取数据，拟合 LabelEncoder ==========
all_csv_files = sorted(DATA_DIR.glob("*_rr.csv"))
if N_CSV_FILES is not None:
    all_csv_files = all_csv_files[:N_CSV_FILES]
print(f"将使用 {len(all_csv_files)} 个 CSV 文件")

if TASK_TYPE == "binary":
    # 二分类：直接使用 is_anomaly 字段 (0=正常, 1=异常)
    # 不需要 LabelEncoder，直接用 0/1
    num_labels = 2
    label_encoder = None
    print(f"二分类: 正常(0) vs 异常(1)")
else:
    all_labels = []
    for csv_file in all_csv_files:
        df = pd.read_csv(csv_file)
        all_labels.extend(df["label"].tolist())

    label_encoder = LabelEncoder()
    label_encoder.fit(all_labels)
    num_labels = len(label_encoder.classes_)
    print(f"标签类别数: {num_labels}")

# ========== 3. 滑动窗口生成样本 ==========
train_files, val_files = train_test_split(
    all_csv_files, 
    test_size=0.2, 
    random_state=42,
    shuffle=True
)

print(f"训练文件数: {len(train_files)}, 验证文件数: {len(val_files)}")

# 分别生成样本的函数
def generate_samples_from_files(csv_files, label_encoder, bin_ids, IGNORE_LABEL_ID):
    samples = []
    for csv_file in csv_files:
        df = pd.read_csv(csv_file)
        rr_values = df["rr_ms"].values.astype(np.float64)
        labels = df["label"].values
        is_anomaly = df["is_anomaly"].values

        if TASK_TYPE == "binary":
            label_ids = is_anomaly.tolist()
        else:
            label_ids = label_encoder.transform(labels)

        # 缩放（记录内归一化）
        mean_abs = np.mean(np.abs(rr_values))
        if mean_abs == 0:
            mean_abs = 1.0
        scaled_rr = rr_values / mean_abs

        total_len = len(scaled_rr)
        for start in range(0, total_len - WINDOW_SIZE + 1, STRIDE):
            end = start + WINDOW_SIZE
            rr_window = scaled_rr[start:end]
            label_window = label_ids[start:end]

            clipped = np.clip(rr_window, LOW_CLIP, HIGH_CLIP)
            bin_idx = np.floor((clipped - LOW_CLIP) / (HIGH_CLIP - LOW_CLIP) * N_BINS)
            bin_idx = np.clip(bin_idx, 0, N_BINS - 1).astype(np.int64)
            token_ids = [bin_ids[i] for i in bin_idx]

            input_ids = [CLS_TOKEN_ID] + token_ids + [SEP_TOKEN_ID]
            attention_mask = [1] * len(input_ids)
            labels_aligned = [IGNORE_LABEL_ID] + label_window + [IGNORE_LABEL_ID]

            samples.append({
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels_aligned
            })
    return samples


# ========== 4. 构建并保存 Dataset ==========

train_samples = generate_samples_from_files(train_files, label_encoder, bin_ids, IGNORE_LABEL_ID)
val_samples = generate_samples_from_files(val_files, label_encoder, bin_ids, IGNORE_LABEL_ID)

print(f"训练样本数: {len(train_samples)}, 验证样本数: {len(val_samples)}")

dataset_dict = DatasetDict({
    "train": Dataset.from_list(train_samples),
    "validation": Dataset.from_list(val_samples)
})

dataset_dict.save_to_disk(str(OUTPUT_DIR / "rr_binned_bert_dataset"))

# 保存 tokenizer, 编码器等
tokenizer.save_pretrained(OUTPUT_DIR / "tokenizer")

# 保存配置信息
config = {
    "task_type": TASK_TYPE,
    "n_bins": N_BINS,
    "low": LOW_CLIP,
    "high": HIGH_CLIP,
    "ignore_label_id": IGNORE_LABEL_ID,
    "num_labels": num_labels
}
joblib.dump(config, OUTPUT_DIR / "config.pkl")

if label_encoder is not None:
    joblib.dump(label_encoder, OUTPUT_DIR / "label_encoder.pkl")

print(f"预处理完成，任务类型: {TASK_TYPE}, 标签数: {num_labels}")