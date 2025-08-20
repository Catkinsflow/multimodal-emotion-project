import os, re, argparse
import pandas as pd
from sklearn.model_selection import train_test_split


def norm_join(*parts) -> str:
    return os.path.join(*parts).replace("\\", "/")

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def read_text(path: str) -> str:
    for enc in ("utf-8","gbk","latin-1"):
        try:
            with open(path,"r",encoding=enc) as f:
                return f.read()
        except:
            pass
    try:
        import chardet
        raw = open(path,"rb").read()
        enc = chardet.detect(raw).get("encoding") or "utf-8"
        return raw.decode(enc, errors="ignore")
    except:
        return open(path,"rb").read().decode("utf-8", errors="ignore")

def clean_text(s: str) -> str:
    s = (s or "").replace("\ufeff","")
    s = s.replace("\r\n","\n").replace("\r","\n")
    s = re.sub(r"\s+\n","\n", s)
    s = re.sub(r"\n+"," ", s)
    return s.strip()

def read_csv_any(path: str) -> pd.DataFrame:
    for enc in ("utf-8","gbk","latin-1"):
        try:
            return pd.read_csv(path, encoding=enc, engine="python")
        except:
            pass
    return pd.read_csv(path)


NORMAL_SENT_MAP = {
    "negative":-1,"neg":-1,"-1":-1,
    "neutral":0,"neu":0,"0":0,
    "positive":1,"pos":1,"1":1
}
def map_normal_label(tokens: str) -> int:
    parts = [p.strip().lower() for p in re.split(r"[,\t ]+", str(tokens)) if p.strip()]
    for p in parts:
        if p in NORMAL_SENT_MAP:
            return NORMAL_SENT_MAP[p]
    return 0

MEME_CAT_ID_MAP = {1:1, 2:-1, 3:-1, 4:-1, 5:0, 6:0, 7:1, 8:0}
def parse_category_id(x: str) -> int:
    s = str(x or "").strip().lower()
    m = re.search(r"(\d+)", s)
    if m: return int(m.group(1))
    if "neutral" in s: return 8
    if "happiness" in s or "joy" in s or "love" in s: return 1
    if "anger" in s: return 2
    if "disgust" in s: return 3
    if "sorrow" in s or "sad" in s: return 4
    if "fear" in s: return 5
    if "surprise" in s: return 6
    return 8
def map_meme_label(cat: str) -> int:
    return MEME_CAT_ID_MAP.get(parse_category_id(cat), 0)


def ocr_easyocr(image_paths, lang_list=('en',)):
    try:
        import easyocr
    except ImportError:
        raise RuntimeError("未安装 easyocr，请先: pip install easyocr")
    reader = easyocr.Reader(lang_list, gpu=False)
    out = {}
    for fn, abs_path in image_paths:
        try:
            txts = reader.readtext(abs_path, detail=False, paragraph=True)
            out[fn] = clean_text(" ".join(txts))
        except Exception:
            out[fn] = ""
    return out

def build_meme_text_map(dataset_dir: str, ocr_langs="en", cache_csv=None):

    meme_text_map = {}

    # 1) E_text.csv
    e_text_csv = norm_join(dataset_dir, "E_text.csv")
    if os.path.exists(e_text_csv):
        df_txt = read_csv_any(e_text_csv)
        cols_t = {str(c).strip().lower(): c for c in df_txt.columns}
        ct_fn = cols_t.get("file_name") or cols_t.get("filename") or list(df_txt.columns)[0]
        ct_tx = cols_t.get("text") or list(df_txt.columns)[1]
        for _, r in df_txt.iterrows():
            meme_text_map[str(r[ct_fn]).strip()] = clean_text(str(r[ct_tx]))
    else:
        print("未找到 E_text.csv。")

    cache = {}
    if cache_csv and os.path.exists(cache_csv):
        try:
            cdf = pd.read_csv(cache_csv)
            for _, r in cdf.iterrows():
                cache[str(r["file_name"])] = str(r.get("text",""))
        except Exception:
            pass

    need = []
    meme_dir = norm_join(dataset_dir, "memeimage")
    if not os.path.exists(meme_dir):
        raise FileNotFoundError(f"缺少目录: {meme_dir}")
    for fn in os.listdir(meme_dir):
        if not fn.lower().endswith((".jpg",".jpeg",".png",".webp",".bmp",".gif")):
            continue
        if fn not in meme_text_map or len(meme_text_map.get(fn,"")) == 0:
            if fn in cache and len(cache[fn]) > 0:
                meme_text_map[fn] = cache[fn]
            else:
                need.append((fn, norm_join(meme_dir, fn)))

    if need:
        print(f"OCR {len(need)} meme images (langs={ocr_langs}) ...")
        lang_list = tuple([x.strip() for x in ocr_langs.split(",") if x.strip()])
        ocr_map = ocr_easyocr(need, lang_list=lang_list)
        for fn, txt in ocr_map.items():
            if len(txt) > 0:
                meme_text_map[fn] = txt
                cache[fn] = txt

        if cache_csv:
            ensure_dir(os.path.dirname(cache_csv))
            rows = [{"file_name": k, "text": v} for k, v in cache.items()]
            pd.DataFrame(rows).to_csv(cache_csv, index=False, encoding="utf-8")
            print(f"OCR 缓存已更新: {cache_csv}")

    return meme_text_map


def try_detect_lang_en(text: str) -> bool:
    try:
        from langdetect import detect, DetectorFactory
        DetectorFactory.seed = 0
    except Exception:
        return True
    try:
        return detect(text) == 'en'
    except Exception:
        return False

def is_low_quality(text: str) -> bool:
   
    if not text or not isinstance(text, str):
        return True
    t = text.strip()
    if len(t) < 6:
        return True
    non_alnum_ratio = sum(1 for c in t if not c.isalnum()) / max(1, len(t))
    if non_alnum_ratio > 0.6:
        return True
    if re.search(r'(.)\1{4,}', t):
        return True
    return False

def apply_text_filter(rows):
    out = []
    for r in rows:
        txt = str(r.get("text","") or "").strip()
        keep = (not is_low_quality(txt)) and try_detect_lang_en(txt)
        if keep:
            r2 = dict(r); r2["text"] = txt; r2["has_comment"] = 1
        else:
            r2 = dict(r); r2["text"] = ""; r2["has_comment"] = 0
        out.append(r2)
    return out


def load_normal_rows(dataset_dir: str):
    images_dir = norm_join(dataset_dir, "images")
    text_dir   = norm_join(dataset_dir, "text")
    label_file = norm_join(dataset_dir, "label.txt")
    if not os.path.exists(label_file):
        raise FileNotFoundError(f"缺少普通标签: {label_file}")

    rows = []
    raw = read_text(label_file)
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue

        if "\t" in line:
            k, v = line.split("\t", 1)
        elif "," in line:
            parts = line.split(",", 1)
            if len(parts) < 2: continue
            k, v = parts[0], parts[1]
        else:
            parts = line.split()
            if len(parts) < 2: continue
            k, v = parts[0], " ".join(parts[1:])

        img_name = f"{k.strip()}.jpg"
        img_rel  = norm_join("images", img_name)
        if not os.path.exists(norm_join(dataset_dir, img_rel)):
            continue

        txt_path = norm_join(text_dir, f"{k.strip()}.txt")
        txt = clean_text(read_text(txt_path)) if os.path.exists(txt_path) else ""
        label = map_normal_label(v)
        rows.append({"text": txt, "image": img_rel, "label": label, "is_meme": 0})
    return rows

def load_meme_rows(dataset_dir: str, ocr_langs: str, cache_csv: str):
    label_csv = norm_join(dataset_dir, "label_E.csv")
    if not os.path.exists(label_csv):
        raise FileNotFoundError(f"缺少 meme 标签: {label_csv}")

    df_lab = read_csv_any(label_csv)
    cols = {str(c).strip().lower(): c for c in df_lab.columns}
    c_fn  = cols.get("file_name") or cols.get("filename") or list(df_lab.columns)[0]
    c_cat = cols.get("sentiment category") or cols.get("sentiment_category") or list(df_lab.columns)[1]
    df_lab = df_lab[[c_fn, c_cat]].copy()
    df_lab[c_fn] = df_lab[c_fn].astype(str).str.strip()

    meme_text_map = build_meme_text_map(dataset_dir, ocr_langs=ocr_langs, cache_csv=cache_csv)

    rows = []
    meme_dir = norm_join(dataset_dir, "memeimage")
    for _, r in df_lab.iterrows():
        fn = str(r[c_fn]).strip()
        abs_p = norm_join(meme_dir, fn)
        if not os.path.exists(abs_p):
            continue
        text = meme_text_map.get(fn, "")  # 可能为空（OCR失败）
        label = map_meme_label(str(r[c_cat]))
        rows.append({"text": text, "image": norm_join("memeimage", fn), "label": label, "is_meme": 1})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_dir", default="dataset")
    ap.add_argument("--out_dir", default="data/processed")
    ap.add_argument("--train_ratio", type=float, default=0.75)
    ap.add_argument("--val_ratio",   type=float, default=0.10)
    ap.add_argument("--test_ratio",  type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ocr_langs", default="en", help="OCR 语言, 逗号分隔, 如 en,zh")
    ap.add_argument("--ocr_cache", default="data/processed/meme_ocr_cache.csv")
    args = ap.parse_args()

    ensure_dir(args.out_dir)

    print("oading normal...")
    normal_rows = load_normal_rows(args.dataset_dir)
    print(f"   normal rows = {len(normal_rows)}")

    print("loading memes with text (E_text + OCR fallback)...")
    meme_rows = load_meme_rows(args.dataset_dir, ocr_langs=args.ocr_langs, cache_csv=args.ocr_cache)
    print(f"   meme rows   = {len(meme_rows)}")

    all_rows_raw = normal_rows + meme_rows
    df_raw = pd.DataFrame(all_rows_raw, columns=["text","image","label","is_meme"])
    raw_path = norm_join(args.out_dir, "all_data_raw.csv")
    df_raw.to_csv(raw_path, index=False, encoding="utf-8")
    print(f"saved: {raw_path} ({len(df_raw)} rows, 未过滤)")

    all_rows = apply_text_filter(all_rows_raw)
    df_all = pd.DataFrame(all_rows, columns=["text","image","label","is_meme","has_comment"])
    all_path = norm_join(args.out_dir, "all_data.csv")
    df_all.to_csv(all_path, index=False, encoding="utf-8")
    print(f"saved: {all_path} ({len(df_all)} rows, 已过滤)")

    df_all = df_all.copy()
    df_all["strat"] = df_all["is_meme"].astype(str) + "_" + df_all["label"].astype(str)

    train_df, tmp_df = train_test_split(
        df_all, test_size=(1 - args.train_ratio),
        stratify=df_all["strat"], random_state=args.seed
    )
    rel_val = args.val_ratio / (args.val_ratio + args.test_ratio)
    val_df, test_df = train_test_split(
        tmp_df, test_size=(1 - rel_val),
        stratify=tmp_df["strat"], random_state=args.seed
    )

    for name, sub in [("train.csv", train_df), ("val.csv", val_df), ("test.csv", test_df)]:
        sub = sub.drop(columns=["strat"])
        sub = sub[["text","image","label","is_meme","has_comment"]]
        outp = norm_join(args.out_dir, name)
        sub.to_csv(outp, index=False, encoding="utf-8")
        print(f"write: {outp} ({len(sub)} rows)")

    print("build finished.")

if __name__ == "__main__":
    main()
