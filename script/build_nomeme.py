import os
import argparse
import pandas as pd
import random

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def split_data(df, train_ratio, val_ratio, test_ratio, seed):
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "比例和必须等于 1"
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    n_total = len(df)
    n_train = int(n_total * train_ratio)
    n_val   = int(n_total * val_ratio)
    train_df = df.iloc[:n_train]
    val_df   = df.iloc[n_train:n_train+n_val]
    test_df  = df.iloc[n_train+n_val:]
    return train_df, val_df, test_df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="all_data.csv 路径")
    ap.add_argument("--out_dir", required=True, help="输出目录")
    ap.add_argument("--total", type=int, default=4000, help="选择多少条 normal 样本")
    ap.add_argument("--train_ratio", type=float, default=0.8)
    ap.add_argument("--val_ratio", type=float, default=0.1)
    ap.add_argument("--test_ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--image_root", required=True, help="图片根目录")
    args = ap.parse_args()

    assert os.path.exists(args.input), f"CSV 不存在：{args.input}"
    ensure_dir(args.out_dir)

    df = pd.read_csv(args.input)
    df_normal = df[df["is_meme"] == 0].copy()

    if args.total > 0:
        df_normal = df_normal.sample(n=args.total, random_state=args.seed)

    train_df, val_df, test_df = split_data(df_normal, args.train_ratio, args.val_ratio, args.test_ratio, args.seed)

    # 保存
    train_df.to_csv(os.path.join(args.out_dir, "train.csv"), index=False, encoding="utf-8")
    val_df.to_csv(os.path.join(args.out_dir, "val.csv"), index=False, encoding="utf-8")
    test_df.to_csv(os.path.join(args.out_dir, "test.csv"), index=False, encoding="utf-8")

    print(f"正常样本 baseline 数据已生成到 {args.out_dir}")
    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

if __name__ == "__main__":
    main()
