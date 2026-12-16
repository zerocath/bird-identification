from pathlib import Path

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

SMALL_CNN = "small_cnn"
FROZEN_RESNET = "frozen_resnet18"
FINETUNED_RESNET = "finetuned_resnet18"
MODEL_NAMES = (SMALL_CNN, FROZEN_RESNET, FINETUNED_RESNET)


class SmallCNN(nn.Sequential):
    """A three-block CNN with randomly initialized weights."""

    def __init__(self, num_classes: int) -> None:
        blocks = []
        for inputs, outputs, stride in ((3, 32, 2), (32, 64, 1), (64, 128, 1)):
            blocks.extend((
                nn.Conv2d(inputs, outputs, 3, stride=stride, padding=1, bias=False),
                nn.BatchNorm2d(outputs),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ))
        super().__init__(*blocks, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, num_classes))


def build_model(
    name: str,
    num_classes: int,
    *,
    pretrained: bool = False,
    resnet_weights: Path | None = None,
) -> nn.Module:
    if name == SMALL_CNN:
        return SmallCNN(num_classes)
    if name not in (FROZEN_RESNET, FINETUNED_RESNET):
        raise ValueError(f"Unknown model: {name}")

    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained and resnet_weights is None else None
    model = resnet18(weights=weights)
    if resnet_weights is not None:
        model.load_state_dict(torch.load(resnet_weights, map_location="cpu", weights_only=True))
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    configure_trainable_layers(model, name)
    return model


def configure_trainable_layers(model: nn.Module, name: str) -> None:
    model.requires_grad_(name != FROZEN_RESNET)
    if name == FROZEN_RESNET:
        model.fc.requires_grad_(True)


def set_training_mode(model: nn.Module, name: str) -> None:
    if name == FROZEN_RESNET:
        # Frozen BatchNorm layers must also keep their running statistics fixed.
        model.eval()
        model.fc.train()
    else:
        model.train()
