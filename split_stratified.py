# -*- coding: utf-8 -*-
"""
分层划分 train/val/test，保证 is_meme × label 的分布一致
用法：
python split_stratified.py --input all_data.csv --out_dir data/processed --train_ratio 0.75 --val_ratio 0.10 --test_ratio 0.15 --seed 42
"""

import pandas as pd
from sklearn.model_selection import train_test_split
import argparse
import os

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="统一后的全量 CSV（text,image,label,is_meme）")
    ap.add_argument("--out_dir", required=True, help="输出目录")
    ap.add_argument("--train_ratio", type=float, default=0.8)
    ap.add_argument("--val_ratio", type=float, default=0.10)
    ap.add_argument("--test_ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    df["strat_label"] = df["is_meme"].astype(str) + "_" + df["label"].astype(str)

    train_df, temp_df = train_test_split(
        df, test_size=1 - args.train_ratio,
        stratify=df["strat_label"], random_state=args.seed
    )
    rel_val_ratio = args.val_ratio / (args.val_ratio + args.test_ratio)
    val_df, test_df = train_test_split(
        temp_df, test_size=1 - rel_val_ratio,
        stratify=temp_df["strat_label"], random_state=args.seed
    )

    ensure_dir(args.out_dir)
    train_df.drop(columns=["strat_label"]).to_csv(os.path.join(args.out_dir, "train.csv"), index=False)
    val_df.drop(columns=["strat_label"]).to_csv(os.path.join(args.out_dir, "val.csv"), index=False)
    test_df.drop(columns=["strat_label"]).to_csv(os.path.join(args.out_dir, "test.csv"), index=False)

    print(f"Stratified split done: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
