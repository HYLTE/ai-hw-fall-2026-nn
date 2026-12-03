"""CIFAR-10 as whole-split tensors on [0, 1] pixels; augmentation runs on the tensors' device."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import datasets
from torchvision.transforms import Normalize

from model import TransformerClassifier

MEAN = (0.4914, 0.4822, 0.4465)  # per-channel statistics of the CIFAR-10 training set
STD = (0.2470, 0.2435, 0.2616)
CLASSES = ("plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")


def load_cifar10(root="data", train=True):
    """x (N, 3, 32, 32) float in [0, 1], y (N,) int64."""
    ds = datasets.CIFAR10(root, train=train, download=True)
    x = torch.from_numpy(ds.data).permute(0, 3, 1, 2).float() / 255
    return x, torch.tensor(ds.targets)


def augment(x, pad=4):
    """Random crop with zero padding + random horizontal flip, per image, on x's device."""
    b, _, h, w = x.shape
    x = F.pad(x, (pad, pad, pad, pad))
    i = torch.randint(0, 2 * pad + 1, (b, 1, 1), device=x.device)
    j = torch.randint(0, 2 * pad + 1, (b, 1, 1), device=x.device)
    rows = i + torch.arange(h, device=x.device).view(1, h, 1)
    cols = j + torch.arange(w, device=x.device).view(1, 1, w)
    batch = torch.arange(b, device=x.device).view(b, 1, 1)
    x = x.permute(0, 2, 3, 1)[batch, rows, cols].permute(0, 3, 1, 2)  # (b, C, h, w)
    flip = torch.rand(b, 1, 1, 1, device=x.device) < 0.5
    return torch.where(flip, x.flip(3), x)


def build_model(**config):
    """Normalization as the first layer, so the model (and attacks, explanations) take [0, 1] pixels.
    The transformer is model[1]."""
    net = TransformerClassifier(img_size=32, in_ch=3, n_classes=10, **config)
    return nn.Sequential(Normalize(MEAN, STD), net)
