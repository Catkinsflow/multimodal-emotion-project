import os
import shutil
import pandas as pd
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = False

DATA_DIR   = "data/processed"
IMAGE_DIRS = ["images", "memeimage"]
CSV_FILES  = ["train.csv", "val.csv", "test.csv"]
BAD_IMG_DIR = os.path.join(DATA_DIR, "bad_images")

os.makedirs(BAD_IMG_DIR, exist_ok=True)

def list_images(dir_path):
    return [f for f in os.listdir(dir_path)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))]

def find_bad_images():
    bad_basenames = []
    for sub in IMAGE_DIRS:
        folder = os.path.join(DATA_DIR, sub)
        if not os.path.isdir(folder):
            continue
        for fname in list_images(folder):
            fpath = os.path.join(folder, fname)
            try:
                with Image.open(fpath) as img:
                    img.verify()  # 只校验，不解码全部像素
            except Exception as e:
                print(f"[损坏] {fpath}: {e}")
                bad_basenames.append(fname)  # 只记录文件名本体
    return sorted(set(bad_basenames))

def remove_from_csvs(bad_basenames):
    if not bad_basenames:
        return
    bad_set = set(bad_basenames)

    def basename_of(val):
        try:
            return os.path.basename(str(val))
        except Exception:
            return str(val)

    for csv_name in CSV_FILES:
        csv_path = os.path.join(DATA_DIR, csv_name)
        if not os.path.exists(csv_path):
            continue
        df = pd.read_csv(csv_path, encoding="utf-8")
        if "image" not in df.columns:
            print(f"[跳过] {csv_name}: 缺少 'image' 列")
            continue

        before = len(df)
        # 基于 basename 过滤
        keep_mask = ~df["image"].map(basename_of).isin(bad_set)
        df_clean = df[keep_mask].reset_index(drop=True)
        removed = before - len(df_clean)

        df_clean.to_csv(csv_path, index=False, encoding="utf-8")
        print(f"[更新] {csv_name}: 删除 {removed} 行 (由 {before} → {len(df_clean)})")

def move_bad_images(bad_basenames):
    for sub in IMAGE_DIRS:
        folder = os.path.join(DATA_DIR, sub)
        if not os.path.isdir(folder):
            continue
        for fname in bad_basenames:
            src = os.path.join(folder, fname)
            if os.path.exists(src):
                dst = os.path.join(BAD_IMG_DIR, fname)
                try:
                    shutil.move(src, dst)
                    print(f"[移动] {src} -> {dst}")
                except Exception as e:
                    print(f"[WARN] 移动失败 {src}: {e}")

if __name__ == "__main__":
    bad = find_bad_images()
    if not bad:
        print("没有发现损坏图片")
    else:
        print(f"发现 {len(bad)} 张损坏图片，开始从 CSV 移除并迁移文件…")
        remove_from_csvs(bad)
        move_bad_images(bad)
        print("清理完成")

