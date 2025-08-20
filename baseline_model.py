# baseline_model.py
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights
from transformers import AutoModel

class ImageEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = resnet18(weights=ResNet18_Weights.DEFAULT)  
        self.cnn = nn.Sequential(*list(backbone.children())[:-1])  
        self.out_dim = backbone.fc.in_features

    def forward(self, x):
        f = self.cnn(x)          # [B, C, 1, 1]
        return f.flatten(1)      # [B, C]

class TextEncoder(nn.Module):
    def __init__(self, model_name='bert-base-uncased'):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.out_dim = self.bert.config.hidden_size

    def forward(self, input_ids, attention_mask):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        return out.last_hidden_state[:, 0, :]  # [CLS]

class MultimodalClassifier(nn.Module):

    def __init__(self, text_model='bert-base-uncased', num_classes=3, dropout=0.2):
        super().__init__()
        self.txt = TextEncoder(text_model)
        self.img = ImageEncoder()
        txt_proj = 512
        img_proj = 512
        self.tproj = nn.Sequential(nn.Linear(self.txt.out_dim, txt_proj), nn.ReLU(), nn.Dropout(dropout))
        self.iproj = nn.Sequential(nn.Linear(self.img.out_dim,  img_proj), nn.ReLU(), nn.Dropout(dropout))
        self.clf = nn.Sequential(
            nn.Linear(txt_proj + img_proj, txt_proj),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(txt_proj, num_classes)
        )

    def forward(self, images, input_ids, attention_mask):
        tf = self.txt(input_ids, attention_mask)
        im = self.img(images)
        t = self.tproj(tf)
        i = self.iproj(im)
        h = torch.cat([t, i], dim=1)
        return self.clf(h)

