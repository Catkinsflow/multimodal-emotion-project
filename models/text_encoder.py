import torch.nn as nn
from transformers import BertModel

class TextEncoder(nn.Module):
    def __init__(self, pretrained='bert-base-uncased'):
        super().__init__()
        self.bert = BertModel.from_pretrained(pretrained)
    def forward(self, input_ids, attention_mask):
        return self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:,0,:]
