"""Compare models and summarize species-level errors on the held-out test set."""

import csv
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Prediction:
    truth: str
    guess: str
    top3_correct: bool


@dataclass(frozen=True)
class SpeciesMetrics:
    species: str
    support: int
    correct: int
    predicted: int
    most_confused_with: str
    confusion_count: int

    @property
    def recall(self) -> float:
        return self.correct / self.support if self.support else 0.0

    @property
    def precision(self) -> float:
        return self.correct / self.predicted if self.predicted else 0.0

    @property
    def f1(self) -> float:
        return _f1(self.correct, self.support, self.predicted)


def _f1(correct: int, support: int, predicted: int) -> float:
    total = support + predicted
    return 2 * correct / total if total else 0.0


def classification_metrics(
    truth: Sequence[int], predictions: Sequence[int], num_classes: int
) -> tuple[float, float]:
    """Return top-1 accuracy and macro-F1, counting unsupported classes as zero."""
    if len(truth) == 0 or len(truth) != len(predictions) or num_classes < 1:
        raise ValueError("Expected equally sized, nonempty label sequences and a positive class count")
    support = Counter(truth)
    predicted = Counter(predictions)
    classes = range(num_classes)
    if any(index not in classes for index in support.keys() | predicted.keys()):
        raise ValueError("Class indices must be in [0, num_classes)")
    correct = Counter(expected for expected, guess in zip(truth, predictions) if expected == guess)
    macro_f1 = sum(_f1(correct[i], support[i], predicted[i]) for i in classes) / num_classes
    return sum(correct.values()) / len(truth), macro_f1


def _read_predictions(path: Path, classes: set[str]) -> dict[int, Prediction]:
    predictions = {}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"image_id", "true_label", "predicted_label", "top_3_correct"}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing prediction columns {sorted(missing)}")
        for row in reader:
            location = f"{path}:{reader.line_num}"
            try:
                image_id = int(row["image_id"])
            except (TypeError, ValueError) as error:
                raise ValueError(f"{location}: image_id must be an integer") from error
            if image_id in predictions:
                raise ValueError(f"{location}: repeated image ID {image_id}")
            truth, guess = row["true_label"], row["predicted_label"]
            if truth not in classes or guess not in classes:
                raise ValueError(f"{location}: unknown label in {truth!r}, {guess!r}")
            top3 = (row["top_3_correct"] or "").strip().lower()
            if top3 not in {"true", "false", "1", "0"}:
                raise ValueError(f"{location}: expected a boolean top_3_correct")
            top3_correct = top3 in {"true", "1"}
            if truth == guess and not top3_correct:
                raise ValueError(f"{location}: a correct first choice must count in top three")
            predictions[image_id] = Prediction(truth, guess, top3_correct)
    if not predictions:
        raise ValueError(f"{path}: no held-out predictions")
    return predictions


def _species_metrics(
    classes: Sequence[str], counts: Counter[tuple[str, str]]
) -> list[SpeciesMetrics]:
    support = Counter()
    predicted = Counter()
    errors: dict[str, Counter[str]] = {}
    for (truth, guess), count in counts.items():
        support[truth] += count
        predicted[guess] += count
        if truth != guess:
            errors.setdefault(truth, Counter())[guess] = count
    results = []
    for species in classes:
        mistaken_for = errors.get(species, {})
        top_mistake = min(mistaken_for, key=lambda name: (-mistaken_for[name], name), default="")
        results.append(
            SpeciesMetrics(
                species,
                support[species],
                counts[species, species],
                predicted[species],
                top_mistake,
                mistaken_for.get(top_mistake, 0),
            )
        )
    return results


def _write_csv(path: Path, header: Sequence[str], rows: list[tuple]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def _difficulty_report(
    model: str, scores: list[SpeciesMetrics], confusions: list[tuple[str, str, int]]
) -> list[str]:
    ranked = sorted(
        (entry for entry in scores if entry.support),
        key=lambda entry: (entry.recall, -entry.support, entry.species),
    )
    count = min(3, len(ranked) // 2)
    hardest = ranked[:count]
    easiest = ranked[-count:][::-1] if count else ranked
    lines = [
        f"### {model}",
        "",
        "| Rank | Species | Correct / support | Recall | F1 | Most common wrong label |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]
    for group, entries in (("Easiest", easiest), ("Hardest", hardest)):
        for score in entries:
            mistake = (
                f"{score.most_confused_with} ({score.confusion_count})"
                if score.confusion_count
                else "None"
            )
            lines.append(
                f"| {group} | {score.species} | {score.correct} / {score.support} | "
                f"{score.recall:.1%} | {score.f1:.3f} | {mistake} |"
            )
    lines.append("")
    if confusions:
        lines += ["Most frequent mistakes by count", ""]
        lines.extend(
            f"- **{truth}** predicted as **{guess}** on {total} test image(s)."
            for truth, guess, total in confusions[:3]
        )
    else:
        lines.append("Every test image received the correct first choice.")
    return [*lines, ""]


def write_analysis(run_dir: Path, model_names: Sequence[str], class_names: Sequence[str]) -> None:
    """Write held-out metrics and error analysis from each model's predictions.csv."""
    classes = set(class_names)
    if not class_names or len(classes) != len(class_names):
        raise ValueError("Expected a nonempty sequence of unique species names")
    if not model_names or len(set(model_names)) != len(model_names):
        raise ValueError("Expected a nonempty sequence of unique model names")
    comparison, per_species, errors, difficulty = [], [], [], []
    reference_targets = None
    for model in model_names:
        predictions = _read_predictions(run_dir / model / "predictions.csv", classes)
        targets = {image_id: item.truth for image_id, item in predictions.items()}
        if reference_targets is None:
            reference_targets = targets
        elif targets != reference_targets:
            raise ValueError(f"{model}: models must share the same test images and labels")
        counts = Counter((item.truth, item.guess) for item in predictions.values())
        scores = _species_metrics(class_names, counts)
        total = len(predictions)
        top1 = sum(score.correct for score in scores) / total
        top3 = sum(item.top3_correct for item in predictions.values()) / total
        macro_f1 = sum(score.f1 for score in scores) / len(scores)
        comparison.append((model, total, top1, top3, macro_f1))
        per_species.extend(
            (
                model, score.species, score.support, score.correct, score.predicted,
                f"{score.recall:.6f}" if score.support else "",
                f"{score.precision:.6f}" if score.predicted else "",
                f"{score.f1:.6f}" if score.support else "",
                score.most_confused_with, score.confusion_count,
            )
            for score in scores
        )
        confusions = sorted(
            ((truth, guess, n) for (truth, guess), n in counts.items() if truth != guess),
            key=lambda error: (-error[2], error[0], error[1]),
        )
        errors.extend((model, truth, guess, n) for truth, guess, n in confusions)
        difficulty.extend(_difficulty_report(model, scores, confusions))

    _write_csv(
        run_dir / "comparison.csv",
        ("model", "test_images", "top1_accuracy", "top3_accuracy", "macro_f1"),
        [(name, n, f"{top1:.6f}", f"{top3:.6f}", f"{f1:.6f}") for name, n, top1, top3, f1 in comparison],
    )
    _write_csv(
        run_dir / "per_species.csv",
        ("model", "species", "support", "correct", "predicted", "recall", "precision", "f1",
         "most_confused_with", "confusion_count"),
        per_species,
    )
    _write_csv(run_dir / "confusions.csv", ("model", "true_species", "predicted_species", "count"), errors)

    report = [
        "# Held-out bird classification results",
        "",
        "| Model | Test images | Top-1 accuracy | Top-3 accuracy | Macro-F1 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    report.extend(
        f"| {name} | {n} | {top1:.1%} | {top3:.1%} | {f1:.3f} |"
        for name, n, top1, top3, f1 in comparison
    )
    report += [
        "",
        "Macro-F1 weights every supported model label equally. A label with no true or predicted "
        "test images contributes zero.",
    ]
    accuracy = {name: top1 for name, _, top1, _, _ in comparison}
    if {"small_cnn", "frozen_resnet18", "finetuned_resnet18"} <= accuracy.keys():
        fine, frozen, scratch = (
            accuracy["finetuned_resnet18"], accuracy["frozen_resnet18"], accuracy["small_cnn"]
        )
        report += [
            "",
            f"Fine-tuned minus frozen ResNet-18 top-1 accuracy was {(fine - frozen) * 100:+.1f} "
            "percentage points. Frozen and fine-tuned ResNet-18 differed from the scratch CNN by "
            f"{(frozen - scratch) * 100:+.1f} and {(fine - scratch) * 100:+.1f} percentage points. "
            "The CNN comparison reflects differences in architecture and pretraining.",
            "",
            "The fine-tuned model " + ("met" if fine >= 0.80 else "missed") + " the 80% top-1 accuracy goal "
            "and " + ("beat" if fine > frozen else "did not beat") + " the frozen baseline.",
            "",
            "Caltech warns that CUB overlaps with ImageNet, which may inflate the measured benefit "
            "of pretrained weights. [CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/)",
        ]
    report += [
        "",
        "## Easy and hard species",
        "",
        "Rankings use held-out recall within each model. Small test counts and ties make adjacent ranks "
        "sensitive to individual photos. Review images from the frequent mistake pairs to check whether "
        "bill shape, plumage, image quality, or background varies between correct and incorrect cases.",
        "",
        *difficulty,
    ]
    (run_dir / "analysis.md").write_text("\n".join(report), encoding="utf-8")
