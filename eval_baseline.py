# eval_baseline.py
import os, yaml, torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from baseline_dataset import SimpleMMEDataset
from baseline_model import MultimodalClassifier

def load_cfg(p='baseline_config.yaml'):
    return yaml.safe_load(open(p,'r',encoding='utf-8').read())

@torch.no_grad()
def main(cfg_path='baseline_config.yaml', ckpt_path=None):
    cfg = load_cfg(cfg_path)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # dataset
    ds = SimpleMMEDataset(cfg['data']['test_csv'], cfg['data']['image_root'],
                          tokenizer_name=cfg['model']['text_model'],
                          max_length=cfg['data']['max_length'], split='test')
    dl = DataLoader(ds, batch_size=cfg['eval']['batch_size'], shuffle=False, num_workers=0)

    # model
    model = MultimodalClassifier(
        text_model=cfg['model']['text_model'],
        num_classes=cfg['data']['num_labels'],
        dropout=cfg['model']['dropout']
    ).to(device)

    # load weights
    if ckpt_path is None:
        ckpt_path = os.path.join(cfg['save']['out_dir'], cfg['save']['best_name'])
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt['model'])

    # eval
    model.eval()
    y_true, y_pred, is_meme_flags = [], [], []
    for b in dl:
        ids = b['input_ids'].to(device)
        mask = b['attention_mask'].to(device)
        imgs = b['image'].to(device)
        logits = model(imgs, ids, mask)
        y_true += b['label'].tolist()
        y_pred += logits.argmax(1).cpu().tolist()
        is_meme_flags += b['is_meme'].tolist()  # 需要 dataset 返回 is_meme 标志

    target_names = ["negative(0)", "neutral(1)", "positive(2)"]

    # === Overall ===
    print("\n=== Baseline Emotion — Overall (test) ===")
    print("Accuracy:", accuracy_score(y_true, y_pred))
    print(classification_report(y_true, y_pred, target_names=target_names, digits=4))
    print("Confusion matrix (rows=true, cols=pred):\n", confusion_matrix(y_true, y_pred))

    # === Meme subset ===
    meme_idx = [i for i, flag in enumerate(is_meme_flags) if flag == 1]
    y_true_meme = [y_true[i] for i in meme_idx]
    y_pred_meme = [y_pred[i] for i in meme_idx]
    if meme_idx:
        print("\n=== Baseline Emotion — Meme subset (is_meme=1) ===")
        print("Accuracy:", accuracy_score(y_true_meme, y_pred_meme))
        print(classification_report(y_true_meme, y_pred_meme, target_names=target_names, digits=4))
        print("Confusion matrix (rows=true, cols=pred):\n", confusion_matrix(y_true_meme, y_pred_meme))

    # === Normal subset ===
    normal_idx = [i for i, flag in enumerate(is_meme_flags) if flag == 0]
    y_true_normal = [y_true[i] for i in normal_idx]
    y_pred_normal = [y_pred[i] for i in normal_idx]
    if normal_idx:
        print("\n=== Baseline Emotion — Normal subset (is_meme=0) ===")
        print("Accuracy:", accuracy_score(y_true_normal, y_pred_normal))
        print(classification_report(y_true_normal, y_pred_normal, target_names=target_names, digits=4))
        print("Confusion matrix (rows=true, cols=pred):\n", confusion_matrix(y_true_normal, y_pred_normal))

if __name__ == '__main__':
    main()
