"""Common runtime utilities for training and inference."""


def select_device(requested: str):
    import torch

    available = {"cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available(), "cpu": True}
    selected = next(name for name, usable in available.items() if usable) if requested == "auto" else requested
    if not available[selected]:
        raise ValueError(f"{selected} is unavailable in this PyTorch environment.")
    return torch.device(selected)
