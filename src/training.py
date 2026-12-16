import csv
import json
import math
from argparse import Namespace
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader

from .analysis import classification_metrics, write_analysis
from .data import CUBDataset, Sample, prepare_cub
from .model import (
    FINETUNED_RESNET,
    FROZEN_RESNET,
    MODEL_NAMES,
    SMALL_CNN,
    build_model,
    configure_trainable_layers,
    set_training_mode,
)


@dataclass
class Evaluation:
    loss: float
    probabilities: torch.Tensor
    targets: torch.Tensor
    image_ids: torch.Tensor


@torch.inference_mode()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Evaluation:
    model.eval()
    loss_sum = torch.zeros((), device=device)
    scores, targets, image_ids = [], [], []
    for images, labels, ids in loader:
        logits = model(images.to(device, non_blocking=True))
        loss_sum += nn.functional.cross_entropy(logits, labels.to(device), reduction="sum")
        scores.append(logits.cpu())
        targets.append(labels)
        image_ids.append(ids)
    all_targets = torch.cat(targets)
    return Evaluation(
        loss_sum.item() / all_targets.numel(),
        torch.cat(scores).softmax(dim=1),
        all_targets,
        torch.cat(image_ids),
    )


def train_epoch(
    model: nn.Module,
    name: str,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler,
) -> float:
    set_training_mode(model, name)
    total_loss = torch.zeros((), device=device)
    count = 0
    for images, labels, _ in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        precision = torch.autocast("cuda", dtype=torch.float16) if scaler.is_enabled() else nullcontext()
        with precision:
            loss = nn.functional.cross_entropy(model(images), labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        count += labels.numel()
        total_loss += loss.detach() * labels.numel()
    return total_loss.item() / count


def select_threshold(
    validation: Evaluation, target_accuracy: float = 0.90, min_coverage: float = 0.50,
) -> dict[str, float | bool]:
    """Take the widest validation coverage that meets the target accuracy."""
    confidence, predicted = validation.probabilities.max(dim=1)
    ranked = sorted(
        zip(confidence.tolist(), predicted.eq(validation.targets).tolist()),
        key=lambda pair: pair[0],
        reverse=True,
    )
    accepted = correct = 0
    candidates = []
    for threshold, tied in groupby(ranked, key=lambda pair: pair[0]):
        for _, is_correct in tied:
            accepted += 1
            correct += is_correct
        coverage = accepted / len(ranked)
        if coverage >= min_coverage:
            candidates.append((correct / accepted, coverage, threshold))
    qualifying = [candidate for candidate in candidates if candidate[0] >= target_accuracy]
    # If the target is infeasible, record the best accuracy among thresholds with enough coverage.
    accuracy, coverage, threshold = qualifying[-1] if qualifying else max(candidates)
    return {
        "confidence_threshold": threshold,
        "validation_accepted_accuracy": accuracy,
        "validation_coverage": coverage,
        "validation_target_met": bool(qualifying),
    }


def fit(
    model: nn.Module,
    name: str,
    *,
    epochs: int,
    learning_rate: float,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    device: torch.device,
    amp: bool,
    class_names: Sequence[str],
    image_size: int,
    model_dir: Path,
) -> None:
    model_dir.mkdir()
    configure_trainable_layers(model, name)
    model.to(device)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad), lr=learning_rate
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    history = []
    best_score = (-1.0, -1.0)
    for epoch in range(1, epochs + 1):
        start = perf_counter()
        train_loss = train_epoch(model, name, train_loader, optimizer, device, scaler)
        validation = evaluate(model, validation_loader, device)
        if not math.isfinite(train_loss) or not math.isfinite(validation.loss):
            raise ValueError(f"{name} produced a non-finite loss in epoch {epoch}.")
        accuracy, macro_f1 = classification_metrics(
            validation.targets.tolist(), validation.probabilities.argmax(dim=1).tolist(), len(class_names)
        )
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation.loss,
            "validation_top1_accuracy": accuracy,
            "validation_macro_f1": macro_f1,
            "epoch_seconds": round(perf_counter() - start, 3),
        }
        history.append(row)
        print(
            f"{name} {epoch}/{epochs} | val top-1 {accuracy:.1%} | "
            f"val macro-F1 {macro_f1:.3f} | {row['epoch_seconds']:.1f}s",
            flush=True,
        )
        if (macro_f1, accuracy) > best_score:
            best_score = (macro_f1, accuracy)
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_epoch, best_validation = epoch, validation

    model.load_state_dict(best_state)
    torch.save({
        "model_name": name,
        "class_names": list(class_names),
        "image_size": image_size,
        "best_epoch": best_epoch,
        **select_threshold(best_validation),
        "state_dict": best_state,
    }, model_dir / "checkpoint.pt")
    with (model_dir / "history.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


def write_predictions(
    evaluation: Evaluation, samples: Sequence[Sample], class_names: Sequence[str], path: Path
) -> None:
    paths = {sample.image_id: sample.relative_path for sample in samples}
    top = evaluation.probabilities.argsort(dim=1, descending=True, stable=True)[:, :3]
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(("image_id", "image_path", "true_label", "predicted_label", "confidence", "top_3_correct"))
        for index, (image_id, target, top_labels) in enumerate(
            zip(evaluation.image_ids.tolist(), evaluation.targets.tolist(), top.tolist(), strict=True)
        ):
            predicted = top_labels[0]
            writer.writerow((
                image_id, paths[image_id], class_names[target], class_names[predicted],
                f"{evaluation.probabilities[index, predicted].item():.8f}", int(target in top_labels),
            ))


def run_experiment(args: Namespace, device: torch.device) -> None:
    start = perf_counter()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=False)
    amp = device.type == "cuda" and not args.no_amp
    config = {**vars(args), "device": str(device), "amp": amp, "torch_version": str(torch.__version__)}
    (output_dir / "config.json").write_text(
        json.dumps(config, indent=2, default=str) + "\n", encoding="utf-8"
    )
    class_names, partitions = prepare_cub(
        args.data_dir, num_classes=args.num_classes, validation_fraction=args.validation_fraction,
        seed=args.seed, output_dir=output_dir, class_ids=args.class_ids,
    )
    print(f"Using {device} with {len(class_names)} species. Split sizes: "
          + ", ".join(f"{key}={len(items)}" for key, items in partitions.items()), flush=True)
    shuffle_generator = torch.Generator()
    loaders = {
        split: DataLoader(
            CUBDataset(args.data_dir, samples, training=split == "train", image_size=args.image_size),
            batch_size=args.batch_size,
            shuffle=split == "train",
            generator=shuffle_generator if split == "train" else None,
            num_workers=args.workers,
            persistent_workers=args.workers > 0 and split != "test",
            pin_memory=device.type == "cuda",
        )
        for split, samples in partitions.items()
    }
    for name, epochs, learning_rate in (
        (SMALL_CNN, args.cnn_epochs, args.baseline_lr),
        (FROZEN_RESNET, args.frozen_epochs, args.baseline_lr),
        (FINETUNED_RESNET, args.finetune_epochs, args.finetune_lr),
    ):
        torch.manual_seed(args.seed)
        shuffle_generator.manual_seed(args.seed)
        if name == FINETUNED_RESNET:
            # Continue from the frozen baseline's best validation checkpoint.
            checkpoint = torch.load(
                output_dir / FROZEN_RESNET / "checkpoint.pt", map_location="cpu", weights_only=True
            )
            model = build_model(name, len(class_names))
            model.load_state_dict(checkpoint["state_dict"])
        else:
            model = build_model(
                name, len(class_names), pretrained=name == FROZEN_RESNET,
                resnet_weights=args.resnet_weights if name == FROZEN_RESNET else None,
            )
        fit(
            model, name, epochs=epochs, learning_rate=learning_rate, train_loader=loaders["train"],
            validation_loader=loaders["validation"], device=device, amp=amp, class_names=class_names,
            image_size=args.image_size, model_dir=output_dir / name,
        )
        del model

    # Use the test set only once the three checkpoint choices are fixed.
    for name in MODEL_NAMES:
        model_dir = output_dir / name
        checkpoint = torch.load(model_dir / "checkpoint.pt", map_location="cpu", weights_only=True)
        model = build_model(name, len(class_names))
        model.load_state_dict(checkpoint["state_dict"])
        results = evaluate(model.to(device), loaders["test"], device)
        write_predictions(results, partitions["test"], class_names, model_dir / "predictions.csv")
        del model
    write_analysis(output_dir, MODEL_NAMES, class_names)
    print(f"Finished in {(perf_counter() - start) / 60:.1f} minutes. See {output_dir / 'analysis.md'}.")
