# train.py
import os, yaml
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from utils.dataset import MMEmotionDataset
from models.text_encoder import TextEncoder
from models.image_encoder import ImageEncoder
from models.fusion import JointGatedMultitask


# Config
def load_cfg(path="config.yaml"):
    if not os.path.exists(path):
        raise FileNotFoundError(f"config 文件不存在: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# Dataloader
def build_loader(csv_path, image_root, cfg, split):
    ds = MMEmotionDataset(
        csv_file=csv_path,
        image_root_dir=image_root,
        tokenizer_name=cfg["model"]["text_model"],
        max_length=cfg["data"].get("max_length", 160),
        transform=None,
    )
    bs = cfg["train"]["batch_size"] if split == "train" else cfg["eval"]["batch_size"]
    dl = DataLoader(
        ds, batch_size=bs, shuffle=(split=="train"),
        num_workers=cfg["train"].get("num_workers", 0),
        pin_memory=True
    )
    return ds, dl

# Class weights from train set
def compute_class_weights(train_df, device):
    label_map = {-1:0, 0:1, 1:2}
    labels = [label_map[v] for v in train_df['label'].tolist() if v in [-1,0,1]]
    counts = np.bincount(labels, minlength=3).astype(np.float32)  # [neg, neu, pos]
    w = 1.0 / (counts + 1e-6)
    w = w / (w.mean() + 1e-6)  
    return torch.tensor(w, dtype=torch.float32, device=device)


# Build model trio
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
        dropout=cfg["model"]["dropout"]
    ).to(device)
    return text_enc, img_enc, fusion


# Eval loop
@torch.no_grad()
def evaluate(cfg, device, text_enc, img_enc, fusion, dl, ce_none, bce_logits, meme_class_boost):
    text_enc.eval(); img_enc.eval(); fusion.eval()
    total=0; correct=0; loss_sum=0.0

    for batch in dl:
        ids   = batch['input_ids'].to(device, non_blocking=True)
        mask  = batch['attention_mask'].to(device, non_blocking=True)
        imgs  = batch['image'].to(device, non_blocking=True)
        y_ce  = batch['label'].to(device, non_blocking=True)            # 0/1/2
        is_mm = batch['is_meme'].to(device, non_blocking=True).view(-1) # 0./1.

        t = text_enc(ids, mask)
        i = img_enc(imgs)
        out = fusion(t, i)

        sample_w = torch.ones_like(y_ce, dtype=torch.float, device=device)
        if meme_class_boost:
            w_neu = meme_class_boost.get("meme_neutral", 2.0)
            w_pos = meme_class_boost.get("meme_positive", 1.5)
            mask_meme_neu = (is_mm == 1) & (y_ce == 1)
            mask_meme_pos = (is_mm == 1) & (y_ce == 2)
            sample_w = sample_w * torch.where(mask_meme_neu, torch.tensor(w_neu, device=device), torch.tensor(1.0, device=device))
            sample_w = sample_w * torch.where(mask_meme_pos, torch.tensor(w_pos, device=device), torch.tensor(1.0, device=device))

        ce_vec = ce_none(out['logits_emotion'], y_ce)        # [B]
        loss_emotion = (ce_vec * sample_w).mean()

        # meme 检测（logits + BCEWithLogits）
        logits_meme = out['logits_meme'].view(-1)            # [B]
        loss_meme = bce_logits(logits_meme, is_mm)

        loss = loss_emotion + float(cfg["train"].get("lambda_meme", 0.2)) * loss_meme
        loss_sum += loss.item() * y_ce.size(0)

        pred = out['logits_emotion'].argmax(1)
        correct += (pred==y_ce).sum().item()
        total += y_ce.size(0)

    acc = correct / max(1,total)
    print(f"[VAL] loss={loss_sum/max(1,total):.4f}  acc={acc:.4f}")
    return acc, loss_sum/max(1,total)


# Train loop
def train(cfg_path="config.yaml"):
    cfg = load_cfg(cfg_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"✅ Device: {device} | CUDA: {torch.cuda.is_available()}")

    train_ds, train_dl = build_loader(cfg["data"]["train_csv"], cfg["data"]["image_root"], cfg, "train")
    val_ds,   val_dl   = build_loader(cfg["data"]["val_csv"],   cfg["data"]["image_root"], cfg, "val")

    class_weights = compute_class_weights(train_ds.df, device)
    print(f"class_weights (neg, neu, pos): {class_weights.detach().cpu().tolist()}")

    text_enc, img_enc, fusion = make_model(cfg, device)

    lr_text = cfg["train"].get("lr_text", 2e-5)
    lr_image= cfg["train"].get("lr_image", 2e-4)
    lr_head = cfg["train"].get("lr_head", 1e-4)
    wd      = cfg["train"].get("weight_decay", 0.01)

    optim = torch.optim.AdamW([
        {'params': text_enc.parameters(), 'lr': lr_text},
        {'params': img_enc.parameters(),  'lr': lr_image},
        {'params': fusion.parameters(),   'lr': lr_head},
    ], weight_decay=wd)

    ce_none     = nn.CrossEntropyLoss(weight=class_weights, reduction='none')
    bce_logits  = nn.BCEWithLogitsLoss()

    use_amp = bool(cfg["train"].get("mixed_precision", True)) and device.type == 'cuda'
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    meme_class_boost = {
        "meme_neutral":  float(cfg["train"].get("meme_neutral_boost", 2.0)),
        "meme_positive": float(cfg["train"].get("meme_positive_boost", 1.5)),
    }
    lambda_meme = float(cfg["train"].get("lambda_meme", 0.2))
    epochs = int(cfg["train"].get("epochs", 8))

    best_val = -1.0
    for epoch in range(1, epochs+1):
        text_enc.train(); img_enc.train(); fusion.train()
        running_loss = 0.0; correct = 0; total = 0

        pbar = tqdm(train_dl, desc=f"Epoch {epoch}/{epochs}")
        for batch in pbar:
            ids   = batch['input_ids'].to(device, non_blocking=True)
            mask  = batch['attention_mask'].to(device, non_blocking=True)
            imgs  = batch['image'].to(device, non_blocking=True)
            y_ce  = batch['label'].to(device, non_blocking=True)            # 0/1/2
            is_mm = batch['is_meme'].to(device, non_blocking=True).view(-1) # 0./1.

            optim.zero_grad(set_to_none=True)

            if use_amp:
                with torch.cuda.amp.autocast():
                    t = text_enc(ids, mask)
                    i = img_enc(imgs)
                    out = fusion(t, i)

                    sample_w = torch.ones_like(y_ce, dtype=torch.float, device=device)
                    w_neu = meme_class_boost["meme_neutral"]
                    w_pos = meme_class_boost["meme_positive"]
                    mask_meme_neu = (is_mm == 1) & (y_ce == 1)
                    mask_meme_pos = (is_mm == 1) & (y_ce == 2)
                    sample_w = sample_w * torch.where(mask_meme_neu, torch.tensor(w_neu, device=device), torch.tensor(1.0, device=device))
                    sample_w = sample_w * torch.where(mask_meme_pos, torch.tensor(w_pos, device=device), torch.tensor(1.0, device=device))

                    ce_vec = ce_none(out['logits_emotion'], y_ce)    # [B]
                    loss_emotion = (ce_vec * sample_w).mean()

                    logits_meme = out['logits_meme'].view(-1)
                    loss_meme = bce_logits(logits_meme, is_mm)

                    loss = loss_emotion + lambda_meme * loss_meme

                scaler.scale(loss).backward()
                scaler.step(optim)
                scaler.update()
            else:
                t = text_enc(ids, mask)
                i = img_enc(imgs)
                out = fusion(t, i)

                sample_w = torch.ones_like(y_ce, dtype=torch.float, device=device)
                w_neu = meme_class_boost["meme_neutral"]
                w_pos = meme_class_boost["meme_positive"]
                mask_meme_neu = (is_mm == 1) & (y_ce == 1)
                mask_meme_pos = (is_mm == 1) & (y_ce == 2)
                sample_w = sample_w * torch.where(mask_meme_neu, torch.tensor(w_neu, device=device), torch.tensor(1.0, device=device))
                sample_w = sample_w * torch.where(mask_meme_pos, torch.tensor(w_pos, device=device), torch.tensor(1.0, device=device))

                ce_vec = ce_none(out['logits_emotion'], y_ce)
                loss_emotion = (ce_vec * sample_w).mean()

                logits_meme = out['logits_meme'].view(-1)
                loss_meme = bce_logits(logits_meme, is_mm)

                loss = loss_emotion + lambda_meme * loss_meme
                loss.backward()
                optim.step()

            running_loss += loss.item() * y_ce.size(0)
            pred = out['logits_emotion'].argmax(1)
            correct += (pred == y_ce).sum().item()
            total   += y_ce.size(0)
            pbar.set_postfix(loss=running_loss/max(1,total), acc=correct/max(1,total))

        val_acc, val_loss = evaluate(cfg, device, text_enc, img_enc, fusion, val_dl, ce_none, bce_logits, meme_class_boost)
        if val_acc > best_val:
            best_val = val_acc
            os.makedirs(cfg["save"]["out_dir"], exist_ok=True)
            save_path = os.path.join(cfg["save"]["out_dir"], cfg["save"]["best_name"])
            torch.save({'text': text_enc.state_dict(),
                        'image': img_enc.state_dict(),
                        'fusion': fusion.state_dict()}, save_path)
            print(f"Saved best to {save_path} (val_acc={best_val:.4f})")

    print(f"Training finished. Best val acc = {best_val:.4f}")

# -----------------------------
if __name__ == "__main__":
    cfg_path = "config.yaml"
    print("Starting training with config:", cfg_path)
    train(cfg_path)
