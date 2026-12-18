import torch
from torch import nn
from torchvision import models


class DeeperCNN(nn.Module):
    """
    Deeper CNN for CIFAR-10.

    Architecture:
    - Three convolutional stages
    - Batch normalization
    - ReLU activations
    - Max pooling
    - Adaptive average pooling
    - Dropout before classification

    The embedding dimension is 256.
    """

    def __init__(self, num_classes=10):
        super().__init__()

        self.features = nn.Sequential(
            # Stage 1: 32 x 32
            nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(2),

            # Stage 2: 16 x 16
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(2),

            # Stage 3: 8 x 8
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.dropout = nn.Dropout(p=0.35)
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x, return_embedding=False):
        embedding = self.features(x).flatten(1)

        logits = self.classifier(self.dropout(embedding))

        if return_embedding:
            return logits, embedding

        return logits


class CifarResNet18(nn.Module):
    """
    ResNet18 adapted for CIFAR-10 images.

    Changes from standard ImageNet ResNet18:
    - First convolution changed to 3x3, stride 1.
    - Initial max pooling removed.
    - Classification head changed to 10 classes.
    - Dropout added before classification.

    The embedding dimension is 512.
    """

    def __init__(self, num_classes=10, dropout_probability=0.35):
        super().__init__()

        self.backbone = models.resnet18(weights=None)

        # Adapt the first convolution for 32x32 CIFAR images.
        self.backbone.conv1 = nn.Conv2d(
            in_channels=3,
            out_channels=64,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )

        # Remove early downsampling.
        self.backbone.maxpool = nn.Identity()

        # Replace the original classification layer with identity.
        self.backbone.fc = nn.Identity()

        self.dropout = nn.Dropout(p=dropout_probability)
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x, return_embedding=False):
        embedding = self.backbone(x)

        logits = self.classifier(self.dropout(embedding))

        if return_embedding:
            return logits, embedding

        return logits