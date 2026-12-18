import torch
from torch import nn

class SmallCNN(nn.Module):
    """Compact CIFAR-10 classifier with a dropout layer for MC-dropout."""
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.dropout = nn.Dropout(p=0.35)
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x, return_embedding=False):
        z = self.features(x).flatten(1)
        z = self.dropout(z)
        logits = self.classifier(z)
        if return_embedding:
            return logits, z
        return logits
