import os
import yaml
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from utils.dataset import MMEmotionDataset
from models.text_encoder import TextEncoder
from models.image_encoder import ImageEncoder
from models.fusion import JointGatedMultitask


def load_cfg(path="config.yaml"):
    if not os.path.exists(path):
        raise FileNotFoundError(f"config 文件不存在: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_loader(csv_path, image_root, cfg):
    ds = MMEmotionDataset(
        csv_file=csv_path,
        image_root_dir=image_root,
        tokenizer_name=cfg["model"]["text_model"],
        max_length=cfg["data"]["max_length"],
        transform=None,
    )
    return DataLoader(
        ds,
        batch_size=cfg["eval"]["batch_size"],
        shuffle=False,
        num_workers=cfg["train"].get("num_workers", 0),
        pin_memory=True,
    )

def make_model(cfg, device):
    text_enc = TextEncoder(pretrained=cfg["model"]["text_model"]).to(device)
    img_enc  = ImageEncoder(backbone=cfg["model"].get("image_backbone","resnet18")).to(device)
    fusion   = JointGatedMultitask(
        text_dim=text_enc.bert.config.hidden_size,
        img_dim=img_enc.out_dim,
        txt_proj=cfg["model"]["txt_proj_dim"],
        img_proj=cfg["model"]["img_proj_dim"],
        gate_hidden=cfg["model"]["gate_hidden"],
        num_labels=cfg["data"]["num_labels"],
        dropout=cfg["model"]["dropout"],
    ).to(device)
    return text_enc, img_enc, fusion

@torch.no_grad()
def evaluate(cfg_path="config.yaml", ckpt_path=None):
    cfg = load_cfg(cfg_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    test_loader = build_loader(cfg["data"]["test_csv"], cfg["data"]["image_root"], cfg)

    text_enc, img_enc, fusion = make_model(cfg, device)

    if ckpt_path is None:
        ckpt_path = os.path.join(cfg["save"]["out_dir"], cfg["save"]["best_name"])
    ckpt = torch.load(ckpt_path, map_location=device)
    text_enc.load_state_dict(ckpt["text"])
    img_enc.load_state_dict(ckpt["image"])
    fusion.load_state_dict(ckpt["fusion"])

    text_enc.eval(); img_enc.eval(); fusion.eval()

    use_amp = bool(cfg["train"].get("mixed_precision", True)) and device.type == "cuda"

    y_true, y_pred = [], []
    meme_true, meme_pred = [], []
    is_meme_flags = []  
    texts, images = [], []

    for batch in test_loader:
        ids  = batch["input_ids"].to(device, non_blocking=True)
        mask = batch["attention_mask"].to(device, non_blocking=True)
        imgs = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        is_meme_true = batch["is_meme"].to(device, non_blocking=True).unsqueeze(1)  # [B,1]

        with torch.cuda.amp.autocast(enabled=use_amp):
            tfeat = text_enc(ids, mask)
            ifeat = img_enc(imgs)
            out = fusion(tfeat, ifeat)  # logits_emotion, logits_meme, p_meme

        pred_cls = out["logits_emotion"].argmax(1)        # 0/1/2
        p_meme   = out["p_meme"]                          # [B,1]
        pred_meme = (p_meme >= 0.5).long()                # 0/1

        y_true.extend(labels.cpu().tolist())
        y_pred.extend(pred_cls.cpu().tolist())
        meme_true.extend(is_meme_true.cpu().view(-1).tolist())
        meme_pred.extend(pred_meme.cpu().view(-1).tolist())

        is_meme_flags.extend(is_meme_true.cpu().view(-1).tolist())
        texts.extend(batch.get("text", [""] * labels.size(0)))
        images.extend([str(x) for x in test_loader.dataset.df[test_loader.dataset.c_image].iloc[
            range(len(y_true) - labels.size(0), len(y_true))
        ]])

    target_names = ["negative(0)", "neutral(1)", "positive(2)"] if cfg["data"]["num_labels"] == 3 else [str(i) for i in range(cfg["data"]["num_labels"])]
    print("\n=== Emotion — Overall (test) ===")
    print("Accuracy:", accuracy_score(y_true, y_pred))
    print(classification_report(y_true, y_pred, target_names=target_names, digits=4))
    print("Confusion matrix (rows=true, cols=pred):\n", confusion_matrix(y_true, y_pred))

    idx_meme   = [i for i, f in enumerate(is_meme_flags) if int(f) == 1]
    idx_normal = [i for i, f in enumerate(is_meme_flags) if int(f) == 0]

    def subset_report(idx, name):
        if not idx:
            print(f"\n=== Emotion — {name}: no samples ===")
            return
        yt = [y_true[i] for i in idx]; yp = [y_pred[i] for i in idx]
        print(f"\n=== Emotion — {name} ===")
        print("Accuracy:", accuracy_score(yt, yp))
        print(classification_report(yt, yp, target_names=target_names, digits=4))
        print("Confusion matrix:\n", confusion_matrix(yt, yp))

    subset_report(idx_meme, "Meme subset (is_meme=1)")
    subset_report(idx_normal, "Normal subset (is_meme=0)")

    print("\n=== Meme Detection — Overall ===")
    print("Accuracy:", accuracy_score(meme_true, meme_pred))
    print(classification_report(meme_true, meme_pred, target_names=["normal(0)", "meme(1)"], digits=4))

    inv_map = {0: -1, 1: 0, 2: 1}
    y_true_signed = [inv_map[int(v)] for v in y_true]
    y_pred_signed = [inv_map[int(v)] for v in y_pred]

    os.makedirs("outputs", exist_ok=True)
    out_path = os.path.join("outputs", "test_predictions.csv")
    pd.DataFrame({
        "image": images,
        "text": texts,
        "emotion_true_012": y_true,
        "emotion_pred_012": y_pred,
        "emotion_true_signed": y_true_signed,  # -1/0/1
        "emotion_pred_signed": y_pred_signed,  # -1/0/1
        "is_meme_true": meme_true,             # 0/1 (CSV 真值)
        "is_meme_pred": meme_pred,             # 0/1 (由 p_meme>=0.5)
        "p_meme": np.array(meme_pred, dtype=float),  
    }).to_csv(out_path, index=False, encoding="utf-8")
    print(f"\n Saved predictions to {out_path}")


if __name__ == "__main__":
    import sys
    cfg = "config.yaml" if len(sys.argv) < 2 else sys.argv[1]
    ckpt = None if len(sys.argv) < 3 else sys.argv[2]
    evaluate(cfg, ckpt)
