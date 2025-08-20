# baseline_dataset.py
import os
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image, ImageFile
from transformers import BertTokenizer

ImageFile.LOAD_TRUNCATED_IMAGES = True

class SimpleMMEDataset(Dataset):

    def __init__(self, csv_file, image_root, tokenizer_name='bert-base-uncased',
                 max_length=160, split='train'):
        assert os.path.exists(csv_file), f"CSV not found: {csv_file}"
        self.df = pd.read_csv(csv_file)
        cols = {str(c).strip().lower(): c for c in self.df.columns}

        # 必需列
        for k in ['text','image','label']:
            if k not in cols:
                raise ValueError(f"CSV 缺少列 {k}，实际列: {list(self.df.columns)}")
        self.c_text   = cols['text']
        self.c_image  = cols['image']
        self.c_label  = cols['label']

        self.c_is_meme     = cols.get('is_meme', None)
        self.c_has_comment = cols.get('has_comment', None)

        self.root = image_root
        self.tok = BertTokenizer.from_pretrained(tokenizer_name)
        self.max_length = max_length
        aug = (split=='train')
        self.tf = transforms.Compose([
            transforms.Resize(288),
            transforms.RandomResizedCrop(256, scale=(0.9,1.0)) if aug else transforms.CenterCrop(256),
            transforms.RandomHorizontalFlip() if aug else transforms.Lambda(lambda x:x),
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
        ])

    def __len__(self):
        return len(self.df)

    def _resolve(self, rel):
        p = str(rel).strip().replace('\\','/')
        if os.path.isabs(p):
            return p
        cand = os.path.join(self.root, p)
        if os.path.exists(cand):
            return cand
        base = os.path.basename(p)
        for sub in ('images','memeimage'):
            c2 = os.path.join(self.root, sub, base)
            if os.path.exists(c2):
                return c2
        return cand

    def __getitem__(self, i):
        r = self.df.iloc[i]
        # text
        raw = "" if pd.isna(r[self.c_text]) else str(r[self.c_text]).strip()
        text = raw if raw else "[NO_COMMENT]"
        enc = self.tok(
            text, padding='max_length', truncation=True,
            max_length=self.max_length, return_tensors='pt'
        )
        input_ids = enc['input_ids'].squeeze(0)
        attention_mask = enc['attention_mask'].squeeze(0)

        # image
        img_path = self._resolve(r[self.c_image])
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Image not found: {img_path}")
        img = Image.open(img_path)
        if img.mode == 'P':
            img = img.convert('RGBA')
        img = img.convert('RGB')
        image = self.tf(img)

        # label: -1/0/1 -> 0/1/2
        y_signed = int(r[self.c_label])
        if y_signed not in (-1,0,1):
            raise ValueError(f"Unexpected label: {y_signed}")
        y = y_signed + 1

        is_meme = int(r[self.c_is_meme]) if self.c_is_meme is not None and not pd.isna(r[self.c_is_meme]) else 0
        has_comment = int(r[self.c_has_comment]) if self.c_has_comment is not None and not pd.isna(r[self.c_has_comment]) else 0

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'image': image,
            'label': torch.tensor(y, dtype=torch.long),
            'is_meme': torch.tensor(is_meme, dtype=torch.long),          
            'has_comment': torch.tensor(has_comment, dtype=torch.long),  
        }
