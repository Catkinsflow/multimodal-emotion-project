# predict_compare_test.py — 复用训练同款 Dataset，对 test.csv 做预测并与 label / is_meme 对比
import os, sys, yaml
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from utils.dataset import MMEmotionDataset
from models.text_encoder import TextEncoder
from models.image_encoder import ImageEncoder
from models.fusion import JointGatedMultitask

def load_cfg(path="config.yaml"):
    if not os.path.exists(path):
        raise FileNotFoundError(f"config : {path}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

@torch.no_grad()
def run(cfg_path="config.yaml",
        ckpt_path=None,
        out_csv="outputs/test_compare_predictions.csv",
        meme_thresh=0.5):
    cfg = load_cfg(cfg_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    test_ds = MMEmotionDataset(
        csv_file=cfg["data"]["test_csv"],
        image_root_dir=cfg["data"]["image_root"],
        tokenizer_name=cfg["model"]["text_model"],
        max_length=cfg["data"]["max_length"],
        transform=None,               
    )
    test_dl = DataLoader(
        test_ds,
        batch_size=cfg["eval"]["batch_size"],
        shuffle=False,
        num_workers=cfg["train"].get("num_workers", 0),
        pin_memory=True
    )

    text_enc = TextEncoder(pretrained=cfg["model"]["text_model"]).to(device)
    img_enc  = ImageEncoder(backbone=cfg["model"].get("image_backbone", "resnet18")).to(device)
    fusion   = JointGatedMultitask(
        text_dim=text_enc.bert.config.hidden_size,
        img_dim=img_enc.out_dim,
        txt_proj=cfg["model"]["txt_proj_dim"],
        img_proj=cfg["model"]["img_proj_dim"],
        gate_hidden=cfg["model"]["gate_hidden"],
        num_labels=cfg["data"]["num_labels"],
        dropout=cfg["model"]["dropout"]
    ).to(device)

    if ckpt_path is None:
        ckpt_path = os.path.join(cfg["save"]["out_dir"], cfg["save"]["best_name"])
    ckpt = torch.load(ckpt_path, map_location=device)
    text_enc.load_state_dict(ckpt["text"])
    img_enc.load_state_dict(ckpt["image"])
    fusion.load_state_dict(ckpt["fusion"])

    text_enc.eval(); img_enc.eval(); fusion.eval()
    use_amp = bool(cfg["train"].get("mixed_precision", True)) and (device.type == "cuda")

    y_true_012, y_pred_012 = [], []
    meme_true, meme_pred = [], []
    rows = []

    inv_map = {0: -1, 1: 0, 2: 1}

    df = test_ds.df
    c_img = test_ds.c_image
    c_txt = test_ds.c_text

    sample_start = 0
    for batch in test_dl:
        ids   = batch["input_ids"].to(device, non_blocking=True)
        mask  = batch["attention_mask"].to(device, non_blocking=True)
        imgs  = batch["image"].to(device, non_blocking=True)
        y     = batch["label"].to(device, non_blocking=True)            # 0/1/2（Dataset 已映射）
        mtrue = batch["is_meme"].to(device, non_blocking=True).view(-1) # 0./1. float

        if use_amp and device.type == "cuda":
            with torch.cuda.amp.autocast():
                t = text_enc(ids, mask)
                i = img_enc(imgs)
                out = fusion(t, i)
        else:
            t = text_enc(ids, mask)
            i = img_enc(imgs)
            out = fusion(t, i)

        logits = out["logits_emotion"]                       # [B, 3]
        pred012 = logits.argmax(1)                           # [B]
        p_meme = out["p_meme"].view(-1)                      # [B]
        pred_m = (p_meme >= meme_thresh).long()

        y_true_012 += y.cpu().tolist()
        y_pred_012 += pred012.cpu().tolist()
        meme_true  += mtrue.cpu().long().tolist()
        meme_pred  += pred_m.cpu().tolist()

        B = y.size(0)
        idx_slice = range(sample_start, sample_start + B)
        for j, ridx in enumerate(idx_slice):
            true012 = int(y[j].item()); pred012_j = int(pred012[j].item())
            rows.append({
                "image": str(df.iloc[ridx][c_img]),
                "text": str(df.iloc[ridx][c_txt]) if pd.notna(df.iloc[ridx][c_txt]) else "",
                "emotion_true_012": true012,
                "emotion_pred_012": pred012_j,
                "emotion_true_signed": inv_map[true012],
                "emotion_pred_signed": inv_map[pred012_j],
                "emotion_correct": int(true012 == pred012_j),
                "is_meme_true": int(mtrue[j].item()),
                "p_meme": float(p_meme[j].item()),
                "is_meme_pred": int(pred_m[j].item()),
                "meme_correct": int(int(mtrue[j].item()) == int(pred_m[j].item())),
            })
        sample_start += B

    target_names = ["negative(0)", "neutral(1)", "positive(2)"] if cfg["data"]["num_labels"] == 3 else [str(i) for i in range(cfg["data"]["num_labels"])]
    print("\n=== Emotion — Overall (test) ===")
    print("Accuracy:", accuracy_score(y_true_012, y_pred_012))
    print(classification_report(y_true_012, y_pred_012, target_names=target_names, digits=4))
    print("Confusion matrix:\n", confusion_matrix(y_true_012, y_pred_012))

    print("\n=== Meme Detection — Overall (test) ===")
    print("Accuracy:", accuracy_score(meme_true, meme_pred))
    print(classification_report(meme_true, meme_pred, target_names=["normal(0)", "meme(1)"], digits=4))

    idx_m = [i for i, v in enumerate(meme_true) if v == 1]
    idx_n = [i for i, v in enumerate(meme_true) if v == 0]

    def subset_acc(idx, name):
        if not idx:
            print(f"\n=== {name}: no samples ===")
            return
        yt = [y_true_012[i] for i in idx]; yp = [y_pred_012[i] for i in idx]
        print(f"\n=== Emotion — {name} ===")
        print("Accuracy:", accuracy_score(yt, yp))
        print(classification_report(yt, yp, target_names=target_names, digits=4))
        print("Confusion matrix:\n", confusion_matrix(yt, yp))

    subset_acc(idx_m, "Meme subset (is_meme=1)")
    subset_acc(idx_n, "Normal subset (is_meme=0)")

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8")
    print(f"\nSaved per-sample comparison to {out_csv}")

    # —— 再导出精简版（就你要的 4 项对错）—— #
    brief = [{
        "image": r["image"],
        "text": r["text"],
        "emotion_pred": r["emotion_pred_signed"],   # -1/0/1
        "emotion_true": r["emotion_true_signed"],   # -1/0/1
        "emotion_correct": r["emotion_correct"],    # 0/1
        "is_meme_pred": r["is_meme_pred"],          # 0/1
        "is_meme_true": r["is_meme_true"],          # 0/1
        "meme_correct": r["meme_correct"],          # 0/1
    } for r in rows]
    brief_path = os.path.join(os.path.dirname(out_csv), "test_compare_brief.csv")
    pd.DataFrame(brief).to_csv(brief_path, index=False, encoding="utf-8")
    print(f"Saved brief results to {brief_path}")

if __name__ == "__main__":

    cfg = "config.yaml" if len(sys.argv) < 2 else sys.argv[1]
    ckpt = None if len(sys.argv) < 3 else sys.argv[2]
    outp = "outputs/test_compare_predictions.csv" if len(sys.argv) < 4 else sys.argv[3]
    run(cfg, ckpt, outp)
