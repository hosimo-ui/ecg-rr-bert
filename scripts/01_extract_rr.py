"""
从MIT-BIH数据库提取RR间期
使用wfdb库读取.atr标注文件，提取R峰位置并计算RR间期
"""
import wfdb
import pandas as pd
from pathlib import Path

DATA_DIR = Path("../data/row")
OUTPUT_DIR = Path("../data/preprocess")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# MIT-BIH标注符号对照
LABELS_MAP = {
    ".": "N",           # 正常心搏
    "N": "N",           # 正常心搏
    "L": "LBB",         # 左束支传导阻滞
    "R": "RBB",         # 右束支传导阻滞
    "A": "APC",         # 房性早搏
    "a": "aAPC",        # 差异性传导房性早搏
    "J": "NPC",         # 交界性早搏
    "S": "SVPB",        # 室上性早搏
    "V": "PVC",         # 室性早搏
    "F": "FUS",         # 室性融合波
    "[": "VFL_ON",      # 室扑/室颤开始
    "!": "VFL_WAVE",    # 室扑波
    "]": "VFL_OFF",     # 室扑/室颤结束
    "e": "AESC",        # 房性逸搏
    "j": "JESC",        # 交界性逸搏
    "E": "VESC",        # 室性逸搏
    "/": "PACED",       # 起搏心搏
    "f": "PACED_FUS",   # 起搏融合波
    "x": "BLK_APC",     # 未下传房性早搏
    "Q": "UNCLASS",     # 无法分类
    "|": "ARTIFACT",    # 伪差
}
# 真正的心搏符号（用于过滤非搏动注释）
BEAT_SYMBOLS = set("NLRBAaJSVFejE/fxQ.")

total_intervals = 0
records_processed = 0

for hea_file in sorted(DATA_DIR.glob("*.hea")):
    record_name = hea_file.stem
    ann_file = DATA_DIR / f"{record_name}.atr"

    if not ann_file.exists():
        print(f"Warning: {record_name}.atr not found, skipping.")
        continue

    try:
        # 读取注释
        ann = wfdb.rdann(str(DATA_DIR / record_name), "atr")

        record_intervals = []  # 当前记录的RR数据

        for i in range(1, len(ann.sample)):
            sym_prev = ann.symbol[i-1]
            sym_curr = ann.symbol[i]

            # 前后都是搏动符号才计算 RR
            if sym_prev not in BEAT_SYMBOLS or sym_curr not in BEAT_SYMBOLS:
                continue

            # 计算RR间期 (样本点转毫秒, 采样率360Hz)
            rr_ms = (ann.sample[i] - ann.sample[i-1]) * 1000 / 360
            
            # 是否为正常心率，用于二分类
            is_anomaly = 1 if sym_curr not in ("N", ".", "L", "R", "e", "j") else 0

            label = LABELS_MAP.get(sym_curr, "OTHER")

            # 只保留有效RR间期: 200-2000ms (心率30-300bpm)
            if 200 <= rr_ms <= 2000:
                record_intervals.append({
                    "record": record_name,      # 取自第几个文件              
                    "rr_ms": round(rr_ms, 2),   # rr间期 单位ms
                    "symbol": sym_curr,         # 原始标签
                    "label": label,             # 经过LABELS_MAP映射的标签
                    "is_anomaly": is_anomaly    # 是否正常搏动 (0 = 正常, 1 = 异常)
                })

        # 将当前记录保存为单独的CSV
        if record_intervals:
            df_record = pd.DataFrame(record_intervals)
            output_path = OUTPUT_DIR / f"{record_name}_rr.csv"
            df_record.to_csv(output_path, index=False)
            print(f"Saved {len(df_record)} RR intervals to {output_path}")
            total_intervals += len(df_record)
            records_processed += 1
        else:
            print(f"No valid RR intervals found for {record_name}")

    except Exception as e:
        print(f"Skipping {record_name}: {e}")

print(f"\nDone. Processed {records_processed} records, total {total_intervals} RR intervals.")