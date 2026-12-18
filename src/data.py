import random
import torch
from torchvision import datasets, transforms
from PIL import Image, ImageEnhance, ImageFilter
import numpy as np

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)
CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]

def tensor_transform():
    return transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])

def get_datasets(root="data"):
    train = datasets.CIFAR10(root=root, train=True, download=True, transform=tensor_transform())
    test = datasets.CIFAR10(root=root, train=False, download=True, transform=tensor_transform())
    return train, test

def corrupt_pil(image, kind=None):
    """Apply one mild-to-moderate synthetic corruption to a PIL image."""
    kind = kind or random.choice(["blur", "brightness", "noise", "contrast"])
    image = image.convert("RGB").resize((32, 32))
    if kind == "blur":
        return image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.6, 1.8)))
    if kind == "brightness":
        return ImageEnhance.Brightness(image).enhance(random.uniform(0.45, 1.7))
    if kind == "contrast":
        return ImageEnhance.Contrast(image).enhance(random.uniform(0.4, 1.8))
    if kind == "noise":
        arr = np.asarray(image).astype(np.float32)
        noise = np.random.normal(0, random.uniform(10, 35), arr.shape)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)
    return image
