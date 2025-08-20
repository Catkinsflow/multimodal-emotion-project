# utils/dataset.py
import os
import pandas as pd
from PIL import Image, ImageFile
from torch.utils.data import Dataset
from torchvision import transforms
from transformers import BertTokenizer
import torch

ImageFile.LOAD_TRUNCATED_IMAGES = True

class MMEmotionDataset(Dataset):

    def __init__(self,
                 csv_file,
                 image_root_dir,
                 tokenizer_name='bert-base-uncased',
                 max_length=160,
                 transform=None):
        assert os.path.exists(csv_file), f"CSV not found: {csv_file}"
        self.df = pd.read_csv(csv_file)
        self.root = image_root_dir

        cols = {str(c).strip().lower(): c for c in self.df.columns}
        need = ['text','image','label','is_meme']
        for k in need:
            if k not in cols:
                raise ValueError(f"CSV 缺少列 {k}，实际列: {list(self.df.columns)}")
        self.c_text  = cols['text']
        self.c_image = cols['image']
        self.c_label = cols['label']
        self.c_meme  = cols['is_meme']

        self.tok = BertTokenizer.from_pretrained(tokenizer_name)
        self.max_length = max_length

        self.tf = transform or transforms.Compose([
            transforms.Resize(288),
            transforms.CenterCrop(256),
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
        ])

    def __len__(self):
        return len(self.df)

    def _resolve_image_path(self, rel_or_abs: str) -> str:

        p = str(rel_or_abs).strip().replace('\\','/')
        # 绝对路径直接用
        if os.path.isabs(p) and os.path.exists(p):
            return p

        cand = os.path.join(self.root, p)
        if os.path.exists(cand):
            return cand

        base = os.path.basename(p)
        for sub in ("images", "memeimage"):
            c2 = os.path.join(self.root, sub, base)
            if os.path.exists(c2):
                return c2

        return cand

    def __getitem__(self, idx):
        r = self.df.iloc[idx]

        text_raw = "" if pd.isna(r[self.c_text]) else str(r[self.c_text]).strip()
        text_tok = text_raw if text_raw else "[NO_COMMENT]"
        enc = self.tok(text_tok, padding='max_length', truncation=True,
                       max_length=self.max_length, return_tensors='pt')
        input_ids = enc['input_ids'].squeeze(0)
        attention_mask = enc['attention_mask'].squeeze(0)

        img_path = self._resolve_image_path(r[self.c_image])
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Image not found: {img_path}")
        img = Image.open(img_path)

        if img.mode == 'P':
            img = img.convert('RGBA')
        img = img.convert('RGB')
        image = self.tf(img)

        lab_signed = int(r[self.c_label])
        if lab_signed not in (-1,0,1):
            raise ValueError(f"Unexpected label: {lab_signed}")
        lab_ce = lab_signed + 1  # -1->0, 0->1, 1->2

        is_meme = int(r[self.c_meme])

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'image': image,
            'label': torch.tensor(lab_ce, dtype=torch.long),  # 0/1/2
            'is_meme': torch.tensor(is_meme, dtype=torch.float32),
        }


