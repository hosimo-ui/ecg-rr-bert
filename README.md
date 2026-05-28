# BERT心率异常检测

基于BERT微调的心电图RR间期心律分类系统（Token Classification）。

## 项目简介

本项目使用MIT-BIH心律失常数据库，通过BERT模型对心电图RR间期序列进行心律分类。支持两种模式：
- **多分类(multiclass)**：识别16种心律类型
- **二分类(binary)**：判断是否异常（正常vs异常）

## 功能

- **RR间期提取**：从MIT-BIH标注文件中提取R峰位置，计算RR间期
- **数据预处理**：离散化处理，滑动窗口生成训练样本
- **模型训练**：BERT Token Classification微调
- **评估预测**：对心电信号进行分类预测
- **数据分析**：统计各类别分布

## 数据说明

### 目录结构

```
data/
├── row/                    # MIT-BIH原始数据
├── preprocess/             # 预处理后的RR间期 (*_rr.csv)
├── datasets_multiclass/     # 多分类数据集
├── datasets_binary/        # 二分类数据集
├── models/               # 预训练模型
└── output/              # 训练输出
```

### 标注标签 (is_anomaly字段)

| is_anomaly | 说明 |
|------------|------|
| 0 | 正常心搏 (N, PACED, AESC, JESC, VESC等) |
| 1 | 异常 (LBB, RBB, APC, PVC, FUS等) |

### 多分类标签 (16类)

| 标签 | 说明 |
|------|------|
| N | 正常心搏 |
| LBB | 左束支传导阻滞 |
| RBB | 右束支传导阻滞 |
| PACED | 起搏心搏 |
| PVC | 室性早搏 |
| APC | 房性早搏 |
| FUS | 室性融合波 |
| PACED_FUS | 起搏融合波 |
| ... | 其他 |

## 快速开始

### 配置说明

在脚本开头修改 `TASK_TYPE` 切换任务类型：
- `"multiclass"` - 多分类
- `"binary"` - 二分类

### 执行流程

```bash
# 1. 提取RR间期 (如需重新处理原始数据)
python scripts/01_extract_rr.py

# 2. 生成数据集 (根据TASK_TYPE生成对应数据集)
python scripts/02_preprocess.py

# 3. 训练模型
python scripts/03_train.py

# 4. 评估模型
python scripts/04_eval.py
```

### 数据分析

```bash
python scripts/05_analyze_data.py
```

## 项目结构

```
Bert_Tuning/
├── data/
│   ├── row/              # MIT-BIH原始数据
│   ├── preprocess/      # RR间期数据
│   ├── datasets_multiclass/
│   ├── datasets_binary/
│   └── models/        # bert-tiny模型
├── scripts/
│   ├── 01_extract_rr.py   # 提取RR间期
│   ├── 02_preprocess.py    # 数据预处理
│   ├── 03_train.py        # 模型训练
│   ├── 04_eval.py        # 模型评估
│   └── 05_analyze_data.py # 数据分析
├── output/
└── README.md
```

## 配置参数

在脚本中修改：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| TASK_TYPE | "binary" | 任务类型 |
| N_BINS | 1024 | 离散化分箱数 |
| WINDOW_SIZE | 256 | 滑动窗口大小 |
| STRIDE | 32 | 滑动步长 |
| HIGH_CLIP | 10.0 | 归一化上限 |
| BATCH_SIZE | 32 | 批次大小 |
| EPOCHS | 5 | 训练轮数 |

## 模型说明

- **基础模型**：`prajjwal1/bert-tiny`
- **任务类型**：Token Classification
- **输入长度**：256 tokens
- **词表扩充**：添加了1024个 `[BIN_0]` ~ `[BIN_1023]` token

## 环境要求

- Python 3.8+
- PyTorch
- Transformers
- wfdb
- scikit-learn

## 参考

- [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/)