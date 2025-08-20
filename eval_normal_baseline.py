# eval_normal_baseline.py
import os, sys, yaml, torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pandas as pd

from baseline_dataset import SimpleMMEDataset
from baseline_model import MultimodalClassifier

def load_cfg(p='normal_baseline_config.yaml'):
    with open(p, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f.read())

@torch.no_grad()
def main(cfg_path='normal_baseline_config.yaml', ckpt_path=None, out_csv='outputs/normal_baseline_test_predictions.csv'):
    cfg = load_cfg(cfg_path)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    print(f"✅Device: {device}")

    ds = SimpleMMEDataset(
        cfg['data']['test_csv'],
        cfg['data']['image_root'],
        tokenizer_name=cfg['model']['text_model'],
        max_length=cfg['data']['max_length'],
        split='test'
    )
    dl = DataLoader(ds, batch_size=cfg['eval']['batch_size'], shuffle=False, num_workers=0)

    model = MultimodalClassifier(
        text_model=cfg['model']['text_model'],
        num_classes=cfg['data']['num_labels'],
        dropout=cfg['model']['dropout']
    ).to(device)

    if ckpt_path is None:
        ckpt_path = os.path.join(cfg['save']['out_dir'], cfg['save']['best_name'])
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt['model'])
    model.eval()

    y_true, y_pred = [], []
    rows = []
    for b in dl:
        ids  = b['input_ids'].to(device)
        mask = b['attention_mask'].to(device)
        imgs = b['image'].to(device)
        logits = model(imgs, ids, mask)
        pred = logits.argmax(1).cpu().tolist()
        y = b['label'].tolist()

        y_true += y
        y_pred += pred

        rows.extend([{'true': yt, 'pred': yp} for yt, yp in zip(y, pred)])

    target_names = ["negative(0)","neutral(1)","positive(2)"]
    print("\n=== Normal-only Baseline — Overall (test) ===")
    print("Accuracy:", accuracy_score(y_true, y_pred))
    print(classification_report(y_true, y_pred, target_names=target_names, digits=4))
    cm = confusion_matrix(y_true, y_pred)
    print("Confusion matrix (rows=true, cols=pred):\n", cm)

    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding='utf-8')
    print(f"\n Saved test predictions to {out_csv}")

if __name__ == '__main__':
    cfg = 'normal_baseline_config.yaml' if len(sys.argv) < 2 else sys.argv[1]
    ckpt = None if len(sys.argv) < 3 else sys.argv[2]
    outp = 'outputs/normal_baseline_test_predictions.csv' if len(sys.argv) < 4 else sys.argv[3]
    main(cfg, ckpt, outp)
