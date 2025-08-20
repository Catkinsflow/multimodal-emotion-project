# train_baseline.py
import os, yaml, torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import accuracy_score
from baseline_dataset import SimpleMMEDataset
from baseline_model import MultimodalClassifier

def load_cfg(p='baseline_config.yaml'):
    return yaml.safe_load(open(p, 'r', encoding='utf-8').read())

@torch.no_grad()
def evaluate(dl, device, model, use_amp=True):
    model.eval()
    ys, ps = [], []
    ce = nn.CrossEntropyLoss()
    loss_sum=0.0; n=0
    for b in dl:
        ids=b['input_ids'].to(device); mask=b['attention_mask'].to(device); imgs=b['image'].to(device)
        y=b['label'].to(device)
        with torch.cuda.amp.autocast(enabled=use_amp):
            logits = model(imgs, ids, mask)
            loss = ce(logits, y)
        loss_sum += loss.item()*y.size(0); n += y.size(0)
        ys += y.cpu().tolist()
        ps += logits.argmax(1).cpu().tolist()
    return loss_sum/max(1,n), accuracy_score(ys, ps)

def main(cfg_path='baseline_config.yaml'):
    cfg = load_cfg(cfg_path)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(cfg['save']['out_dir'], exist_ok=True)
    print(f"Device: {device}")

    # data
    ds_tr = SimpleMMEDataset(cfg['data']['train_csv'], cfg['data']['image_root'],
                             tokenizer_name=cfg['model']['text_model'],
                             max_length=cfg['data']['max_length'], split='train')
    ds_va = SimpleMMEDataset(cfg['data']['val_csv'], cfg['data']['image_root'],
                             tokenizer_name=cfg['model']['text_model'],
                             max_length=cfg['data']['max_length'], split='val')
    dl_tr = DataLoader(ds_tr, batch_size=cfg['train']['batch_size'], shuffle=True,
                       num_workers=cfg['train']['num_workers'])
    dl_va = DataLoader(ds_va, batch_size=cfg['eval']['batch_size'],  shuffle=False,
                       num_workers=cfg['train']['num_workers'])

    # model
    model = MultimodalClassifier(
        text_model=cfg['model']['text_model'],
        num_classes=cfg['data']['num_labels'],
        dropout=cfg['model']['dropout']
    ).to(device)

    # optim
    optim = torch.optim.AdamW(model.parameters(), lr=cfg['train']['lr'],
                              weight_decay=cfg['train']['weight_decay'])
    ce = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=(cfg['train']['mixed_precision'] and device.type=='cuda'))

    best_acc = -1.0
    for epoch in range(1, cfg['train']['epochs']+1):
        model.train()
        pbar = tqdm(dl_tr, desc=f"Epoch {epoch}/{cfg['train']['epochs']}")
        run_loss = 0.0; seen=0; correct=0
        for b in pbar:
            ids=b['input_ids'].to(device); mask=b['attention_mask'].to(device); imgs=b['image'].to(device)
            y=b['label'].to(device)
            optim.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(cfg['train']['mixed_precision'] and device.type=='cuda')):
                logits = model(imgs, ids, mask)
                loss = ce(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()

            run_loss += loss.item()*y.size(0); seen += y.size(0)
            pred = logits.argmax(1)
            correct += (pred==y).sum().item()
            pbar.set_postfix(loss=f"{run_loss/max(1,seen):.4f}", acc=f"{correct/max(1,seen):.4f}")

        val_loss, val_acc = evaluate(dl_va, device, model,
                                     use_amp=(cfg['train']['mixed_precision'] and device.type=='cuda'))
        print(f"[VAL] epoch={epoch}  loss={val_loss:.4f}  acc={val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            outp = os.path.join(cfg['save']['out_dir'], cfg['save']['best_name'])
            torch.save({'model': model.state_dict(), 'cfg': cfg}, outp)
            print(f"Saved best to {outp} (val_acc={best_acc:.4f})")

    print(f"Training finished. Best val acc = {best_acc:.4f}")

if __name__ == '__main__':
    main()

