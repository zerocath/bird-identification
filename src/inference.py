import csv
from pathlib import Path

import torch
from PIL import Image

from .data import image_transform, read_rgb
from .model import build_model


class PhotoClassifier:
    def __init__(self, checkpoint_path: Path, device: torch.device):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        self.class_names = checkpoint["class_names"]
        self.threshold = checkpoint["confidence_threshold"]
        self.transform = image_transform(training=False, image_size=checkpoint["image_size"])
        self.model = build_model(checkpoint["model_name"], len(self.class_names))
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.to(device).eval()
        self.device = device

    @torch.inference_mode()
    def rank(self, photo: Path) -> list[tuple[str, float]]:
        try:
            image = read_rgb(photo)
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            raise ValueError(f"Cannot read photo {photo}: {error}") from error
        inputs = self.transform(image).unsqueeze(0).to(self.device)
        probabilities = self.model(inputs)[0].cpu().softmax(dim=0)
        indices = probabilities.argsort(descending=True, stable=True)[:3].tolist()
        return [(self.class_names[index], probabilities[index].item()) for index in indices]

    def predict(self, photo: Path) -> dict:
        matches = self.rank(photo)
        accepted = matches[0][1] >= self.threshold
        return {
            "status": "matched" if accepted else "unsure",
            "confidence_threshold": self.threshold,
            "matches": [{"species": name, "score": score} for name, score in matches] if accepted else [],
        }


def _fraction(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def evaluate_photos(classifier: PhotoClassifier, manifest: Path) -> dict:
    """Measure coverage and false acceptance on independently labeled photos."""
    known = correct = accepted_known = accepted_correct = unknown = accepted_unknown = 0
    with manifest.open(newline="", encoding="utf-8-sig") as source:
        rows = csv.DictReader(source)
        if not {"image_path", "expected_species"} <= set(rows.fieldnames or ()):
            raise ValueError("Photo manifest needs image_path and expected_species columns.")
        for row in rows:
            photo = (row["image_path"] or "").strip()
            expected = (row["expected_species"] or "").strip()
            out_of_scope = expected.casefold() == "unknown"
            if not photo or (not out_of_scope and expected not in classifier.class_names):
                raise ValueError(f"{manifest}:{rows.line_num}: provide a photo and a supported species or 'unknown'.")
            predicted, score = classifier.rank(manifest.parent / photo)[0]
            accepted = score >= classifier.threshold
            if out_of_scope:
                unknown += 1
                accepted_unknown += accepted
            else:
                known += 1
                correct += predicted == expected
                accepted_known += accepted
                accepted_correct += accepted and predicted == expected
    if not known + unknown:
        raise ValueError("Photo manifest contains no examples.")
    return {
        "confidence_threshold": classifier.threshold,
        "known_photos": known,
        "known_top1_accuracy": _fraction(correct, known),
        "known_accepted": accepted_known,
        "known_coverage": _fraction(accepted_known, known),
        "known_accuracy_when_accepted": _fraction(accepted_correct, accepted_known),
        "unknown_photos": unknown,
        "unknown_accepted": accepted_unknown,
        "unknown_false_acceptance_rate": _fraction(accepted_unknown, unknown),
    }
