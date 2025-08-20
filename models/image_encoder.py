import torch.nn as nn
from torchvision import models

class ImageEncoder(nn.Module):
    def __init__(self, backbone="resnet18", pretrained=True):
        super().__init__()
        self.backbone_name = backbone.lower()
        weight_class_map = {
            "resnet18": "ResNet18_Weights",
            "resnet50": "ResNet50_Weights"
        }
        if self.backbone_name not in weight_class_map:
            raise ValueError(f"Unsupported backbone: {backbone}")
        wcls = getattr(models, weight_class_map[self.backbone_name])
        weights = wcls.DEFAULT if pretrained else None
        m = getattr(models, self.backbone_name)(weights=weights)
        self.out_dim = m.fc.in_features
        m.fc = nn.Identity()
        self.model = m
    def forward(self, x):
        return self.model(x)


