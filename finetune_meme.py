# -*- coding: utf-8 -*-

import torch
from torch.utils.data import DataLoader, Dataset
import pandas as pd
import os
from train import build_model, build_dataset  

CSV_PATH = "data/processed/train.csv"  
BEST_PATH = "outputs/best.pth"
SAVE_PATH = "outputs/finetune_meme.pth"
BATCH_SIZE = 16
EPOCHS = 5
LR = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

if __name__ == "__main__":
    df = pd.read_csv(CSV_PATH)
    df_meme = df[df["is_meme"] == 1].reset_index(drop=True)

    meme_dataset = build_dataset(df_meme)
    meme_loader = DataLoader(meme_dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = build_model()
    model.load_state_dict(torch.load(BEST_PATH, map_location=DEVICE))
    model.to(DEVICE)

    for name, param in model.named_parameters():
        if "fusion" not in name and "classifier" not in name:
            param.requires_grad = False

    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LR)
    ce_loss_fn = torch.nn.CrossEntropyLoss()

    model.train()
    for epoch in range(EPOCHS):
        total_loss = 0.0
        for batch in meme_loader:
            imgs = batch["image"].to(DEVICE)
            txts = batch["text"].to(DEVICE)
            labels = (batch["label"] + 1).long().to(DEVICE)  # -1/0/1 → 0/1/2

            optimizer.zero_grad()
            logits, _ = model(imgs, txts)
            loss = ce_loss_fn(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
        print(f"[Epoch {epoch+1}] loss={total_loss/len(meme_loader):.4f}")

    torch.save(model.state_dict(), SAVE_PATH)
    print(f"Meme finetune done. Saved to {SAVE_PATH}")
