"""ImageNet feature and logistic adversarial losses."""
import torch
from torch import Tensor, nn
from torch.nn import functional as F


class AlexFeatures(nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models import AlexNet_Weights, alexnet

        self.features = alexnet(weights=AlexNet_Weights.IMAGENET1K_V1).features[:8]
        self.features.requires_grad_(False).eval()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def forward(self, fake: Tensor, real: Tensor) -> Tensor:
        with torch.no_grad():
            reference = self.features((real - self.mean) / self.std)
        prediction = self.features((fake - self.mean) / self.std)
        return F.l1_loss(prediction, reference)


def discriminator_loss(real_logits: Tensor, fake_logits: Tensor) -> Tensor:
    real = F.binary_cross_entropy_with_logits(real_logits, torch.full_like(real_logits, 0.9))
    fake = F.binary_cross_entropy_with_logits(fake_logits, torch.zeros_like(fake_logits))
    return (real + fake) * 0.5


def generator_adversarial_loss(logits: Tensor) -> Tensor:
    return F.binary_cross_entropy_with_logits(logits, torch.ones_like(logits))
