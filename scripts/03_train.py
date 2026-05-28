# train_bert_tiny.py
from datasets import load_from_disk
from transformers import (
    AutoTokenizer, BertConfig, AutoModelForTokenClassification,
    Trainer, TrainingArguments, DataCollatorForTokenClassification
)
import joblib
from pathlib import Path

# ========== 参数 ==========
# 任务类型: "multiclass"(多分类) 或 "binary"(二分类)
TASK_TYPE = "binary"  # 修改这里切换任务类型

DATA_DIR = "../data/datasets_multiclass"
if TASK_TYPE == "binary":
    DATA_DIR = "../data/datasets_binary"

OUTPUT_DIR = "../output/bert_tiny" if TASK_TYPE == "multiclass" else "../output/bert_binary"
MODEL_NAME = "../models/bert-tiny"
BATCH_SIZE = 32
EPOCHS = 16

print(f"任务类型: {TASK_TYPE}")
print(f"数据目录: {DATA_DIR}")

# 加载数据集、分词器和配置
dataset = load_from_disk(f"{DATA_DIR}/rr_binned_bert_dataset")
tokenizer = AutoTokenizer.from_pretrained(f"{DATA_DIR}/tokenizer")
config_data = joblib.load(f"{DATA_DIR}/config.pkl")
num_labels = config_data["num_labels"]
print(f"标签数: {num_labels}")


config = BertConfig.from_pretrained(MODEL_NAME)
config.model_type = "bert"          
config.num_labels = num_labels

model = AutoModelForTokenClassification.from_pretrained(
    MODEL_NAME,
    config=config,
    ignore_mismatched_sizes=True,   # 允许 embedding 层大小不匹配
)
# 调整词表嵌入大小，匹配扩充了 [BIN_*] token 的分词器
model.resize_token_embeddings(len(tokenizer))
# -----------------------------------

# 训练参数
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    num_train_epochs=EPOCHS,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_steps=50,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
)

# 数据整理器（标签填充值 -100 会被模型忽略）
data_collator = DataCollatorForTokenClassification(tokenizer, label_pad_token_id=-100)

# 训练器
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
    processing_class=tokenizer,
    data_collator=data_collator,
)

# 开始训练
trainer.train()

# 保存最终模型
trainer.save_model(f"{OUTPUT_DIR}/final_model")
print("Done!")