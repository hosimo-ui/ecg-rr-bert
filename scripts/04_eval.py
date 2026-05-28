from transformers import AutoModelForTokenClassification, Trainer, TrainingArguments, AutoTokenizer
from datasets import load_from_disk
import joblib
import numpy as np
from sklearn.metrics import classification_report, accuracy_score, f1_score, precision_score, recall_score

# ========== 参数 ==========
# 任务类型: "multiclass"(多分类) 或 "binary"(二分类)
TASK_TYPE = "multiclass"  # 修改这里切换任务类型

DATA_DIR = "../data/datasets_multiclass" if TASK_TYPE == "multiclass" else "../data/datasets_binary"
OUTPUT_DIR = "../output/bert_multiclass" if TASK_TYPE == "multiclass" else "../output/bert_binary"

print(f"任务类型: {TASK_TYPE}")
print(f"数据目录: {DATA_DIR}")
print(f"模型目录: {OUTPUT_DIR}")

# 加载数据集、分词器和配置
dataset = load_from_disk(f"{DATA_DIR}/rr_binned_bert_dataset")
tokenizer = AutoTokenizer.from_pretrained(f"{DATA_DIR}/tokenizer")
config_data = joblib.load(f"{DATA_DIR}/config.pkl")
num_labels = config_data["num_labels"]

# 根据任务类型加载或定义标签名
if TASK_TYPE == "binary":
    label_names = ["normal", "anomaly"]
else:
    label_encoder = joblib.load(f"{DATA_DIR}/label_encoder.pkl")
    label_names = label_encoder.classes_.tolist()

model = AutoModelForTokenClassification.from_pretrained(f"{OUTPUT_DIR}/final_model")

trainer = Trainer(model=model, processing_class=tokenizer)  # 只用于预测
predictions = trainer.predict(dataset["validation"])
pred_ids = np.argmax(predictions.predictions, axis=-1)

# 过滤掉 IGNORE_LABEL_ID（-100）的位置
true_labels = predictions.label_ids
mask = true_labels != -100

# 获取实际出现的类别
unique_true = np.unique(true_labels[mask])
unique_pred = np.unique(pred_ids[mask])
all_unique = np.union1d(unique_true, unique_pred)

# 如果是二分类，计算额外指标
if TASK_TYPE == "binary":
    y_true = true_labels[mask]
    y_pred = pred_ids[mask]
    print("\n二分类评估结果:")
    print(f"Accuracy: {accuracy_score(y_true, y_pred):.4f}")
    print(f"Precision: {precision_score(y_true, y_pred):.4f}")
    print(f"Recall: {recall_score(y_true, y_pred):.4f}")
    print(f"F1: {f1_score(y_true, y_pred):.4f}")
    print("\n详细报告:")
    print(classification_report(y_true, y_pred, target_names=label_names))
else:
    # 使用实际出现的类别名称
    if label_encoder is not None:
        present_labels = [label_encoder.classes_[i] for i in all_unique if i < len(label_encoder.classes_)]
    else:
        present_labels = [str(i) for i in all_unique]
    print(classification_report(true_labels[mask], pred_ids[mask], labels=all_unique, target_names=present_labels))