# models/fusion.py
import torch
import torch.nn as nn

class JointGatedMultitask(nn.Module):

    def __init__(self,
                 text_dim=768,
                 img_dim=512,
                 txt_proj=512,
                 img_proj=512,
                 gate_hidden=512,
                 num_labels=3,
                 dropout=0.2):
        super().__init__()
        self.tproj = nn.Linear(text_dim, txt_proj)
        self.iproj = nn.Linear(img_dim, img_proj)

        self.gate = nn.Sequential(
            nn.Linear(txt_proj + img_proj, gate_hidden),
            nn.ReLU(),
            nn.Linear(gate_hidden, txt_proj),
            nn.Sigmoid()
        )

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(txt_proj, txt_proj), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(txt_proj, num_labels)
        )

        self.meme_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(txt_proj, txt_proj // 2), nn.ReLU(),
            nn.Linear(txt_proj // 2, 1)  # logits
        )

    def forward(self, text_feat, image_feat):
        t = self.tproj(text_feat)
        i = self.iproj(image_feat)
        g = self.gate(torch.cat([t, i], dim=1))
        fused = g * t + (1.0 - g) * i

        logits_emotion = self.classifier(fused)
        logits_meme = self.meme_head(fused)
        p_meme = torch.sigmoid(logits_meme)

        return {
            "logits_emotion": logits_emotion,
            "logits_meme": logits_meme,
            "p_meme": p_meme,
            "gate": g
        }
