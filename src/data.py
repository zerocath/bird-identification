"""CUB-200-2011 preparation and image preprocessing."""

import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from PIL import Image, ImageOps
from torch.utils.data import Dataset


@dataclass(frozen=True)
class Sample:
    image_id: int
    relative_path: str
    label: int


@dataclass(frozen=True)
class _Photo:
    sample: Sample
    official_train: bool
    exact_hash: bytes
    difference_hash: int
    thumbnail: bytes


def _metadata(path: Path) -> dict[int, str]:
    rows = {}
    try:
        with path.open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                fields = line.strip().split(maxsplit=1)
                if len(fields) != 2 or not fields[0].isdecimal():
                    raise ValueError(f"Expected an ID and value in {path}:{line_number}")
                key, value = int(fields[0]), fields[1]
                if key < 1 or key in rows:
                    raise ValueError(f"Invalid or duplicate ID {key} in {path}:{line_number}")
                rows[key] = value
    except FileNotFoundError as error:
        raise ValueError(f"Missing CUB metadata: {path}. Use the extracted CUB_200_2011 directory.") from error
    if not rows:
        raise ValueError(f"Empty CUB metadata: {path}")
    return rows


def read_rgb(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def _fingerprints(image: Image.Image) -> tuple[bytes, int, bytes]:
    exact = hashlib.sha256()
    exact.update(f"{image.width}x{image.height}:".encode("ascii"))
    exact.update(image.tobytes())
    grid = image.convert("L").resize((9, 9), Image.Resampling.LANCZOS).tobytes()
    difference_hash = 0
    for y in range(8):
        for x in range(8):
            index = y * 9 + x
            difference_hash = (difference_hash << 1) | (grid[index] > grid[index + 1])
            difference_hash = (difference_hash << 1) | (grid[index] > grid[index + 9])
    thumbnail = image.resize((8, 8), Image.Resampling.LANCZOS).tobytes()
    return exact.digest(), difference_hash, thumbnail


def _same_photo(left: _Photo, right: _Photo) -> bool:
    if left.exact_hash == right.exact_hash:
        return True
    if (left.difference_hash ^ right.difference_hash).bit_count() > 6:
        return False
    pixel_difference = sum(abs(a - b) for a, b in zip(left.thumbnail, right.thumbnail))
    return pixel_difference <= 9 * len(left.thumbnail)


def _deduplicate(photos: list[_Photo]) -> tuple[list[_Photo], list[dict]]:
    """Keep one photo per group, favoring the official test partition."""
    parents = list(range(len(photos)))

    def representative(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for index, photo in enumerate(photos):
        for other_index in range(index):
            if _same_photo(photo, photos[other_index]):
                parents[representative(index)] = representative(other_index)

    groups = defaultdict(list)
    for index, photo in enumerate(photos):
        groups[representative(index)].append(photo)

    retained, discarded = [], []
    for group in groups.values():
        labels = {photo.sample.label for photo in group}
        if len(labels) == 1:
            kept = min(group, key=lambda photo: (photo.official_train, photo.sample.image_id))
            retained.append(kept)
        else:
            kept = None
        if len(group) > 1:
            discarded.append({
                "image_ids": [photo.sample.image_id for photo in group],
                "kept_image_id": kept.sample.image_id if kept is not None else None,
                "reason": "duplicate" if kept is not None else "conflicting_labels",
            })
    return retained, discarded


def _select_class_ids(
    candidates: list[int], num_classes: int, class_ids: Sequence[int] | None,
) -> list[int]:
    if class_ids is not None:
        selected = sorted(set(class_ids))
        if len(selected) != len(class_ids) or len(selected) < 2:
            raise ValueError("Explicit CUB class IDs must list at least two distinct species")
        if missing := sorted(set(selected) - set(candidates)):
            raise ValueError(f"CUB species need at least two official train and one test image: {missing}")
        return selected
    if not 2 <= num_classes <= len(candidates):
        raise ValueError(f"Requested {num_classes} classes. Select 2 to {len(candidates)} eligible CUB classes.")
    # Spread the pilot across class IDs rather than taking the first taxonomy block.
    last = len(candidates) - 1
    return [candidates[index * last // (num_classes - 1)] for index in range(num_classes)]


def prepare_cub(
    root: Path,
    *,
    num_classes: int,
    validation_fraction: float,
    seed: int,
    output_dir: Path,
    class_ids: Sequence[int] | None = None,
) -> tuple[list[str], dict[str, list[Sample]]]:
    """Audit a fixed species subset and write one split manifest for all models."""
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    classes = _metadata(root / "classes.txt")
    paths = _metadata(root / "images.txt")
    labels = {image_id: int(value) for image_id, value in _metadata(root / "image_class_labels.txt").items()}
    official = {image_id: int(value) for image_id, value in _metadata(root / "train_test_split.txt").items()}
    if paths.keys() != labels.keys() or paths.keys() != official.keys():
        raise ValueError("CUB image IDs must match across paths, labels, and official split files")
    if not set(labels.values()) <= classes.keys() or not set(official.values()) <= {0, 1}:
        raise ValueError("CUB metadata contains an unknown class ID or official split value")

    counts = Counter((label, official[image_id]) for image_id, label in labels.items())
    candidates = [key for key in sorted(classes) if counts[key, 1] >= 2 and counts[key, 0] >= 1]
    selected = _select_class_ids(candidates, num_classes, class_ids)
    label_indices = {class_id: index for index, class_id in enumerate(selected)}
    names = [classes[key].partition(".")[2].replace("_", " ") or classes[key] for key in selected]
    if len(set(names)) != len(names):
        raise ValueError("Selected CUB species must have unique names")

    photos, unreadable, label_warnings = [], [], []
    for image_id, relative_path in sorted(paths.items()):
        class_id = labels[image_id]
        if class_id not in label_indices:
            continue
        relative = PurePosixPath(relative_path)
        if relative.is_absolute() or not relative.parts or ".." in relative.parts or "\\" in relative_path:
            raise ValueError(f"Invalid relative path for CUB image {image_id}: {relative_path}")
        folder_id, _, _ = relative.parts[0].partition(".")
        if folder_id.isdecimal() and int(folder_id) != class_id:
            label_warnings.append({"image_id": image_id, "image_path": relative_path, "class_id": class_id})
        sample = Sample(image_id, relative.as_posix(), label_indices[class_id])
        try:
            image = read_rgb(root / "images" / Path(*relative.parts))
            photos.append(_Photo(sample, bool(official[image_id]), *_fingerprints(image)))
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            unreadable.append({"image_id": image_id, "image_path": relative_path, "error": str(error)})

    retained, duplicate_groups = _deduplicate(photos)
    official_train, official_test = defaultdict(list), defaultdict(list)
    for photo in retained:
        partition = official_train if photo.official_train else official_test
        partition[photo.sample.label].append(photo.sample)

    splits = {"train": [], "validation": [], "test": []}
    rng = random.Random(seed)
    insufficient = []
    for label, name in enumerate(names):
        train = sorted(official_train[label], key=lambda sample: sample.image_id)
        test = official_test[label]
        if len(train) < 2 or not test:
            insufficient.append(name)
            continue
        rng.shuffle(train)
        validation_count = min(len(train) - 1, max(1, round(len(train) * validation_fraction)))
        splits["validation"].extend(train[:validation_count])
        splits["train"].extend(train[validation_count:])
        splits["test"].extend(test)
    split_counts = {
        split: Counter(sample.label for sample in samples)
        for split, samples in splits.items()
    }
    audit = {
        "seed": seed,
        "validation_fraction": validation_fraction,
        "selected_class_ids": selected,
        "metadata_image_count": len(paths),
        "duplicate_policy": (
            "Group exact decoded RGB duplicates and near matches with at most 6 of 128 "
            "difference-hash bits and 9 of 255 mean RGB thumbnail values apart. "
            "Keep the lowest-ID official test photo when present, otherwise the lowest-ID "
            "official train photo. Drop groups with conflicting labels."
        ),
        "unreadable_images": unreadable,
        "class_folder_disagreements": label_warnings,
        "duplicate_groups": duplicate_groups,
        "insufficient_species_after_cleaning": insufficient,
        "split_totals": {split: len(samples) for split, samples in splits.items()},
        "species": [
            {
                "class_id": class_id,
                "class_name": name,
                "official_train_before_cleaning": counts[class_id, 1],
                "official_test_before_cleaning": counts[class_id, 0],
                "official_train_after_cleaning": len(official_train[label]),
                "official_test_after_cleaning": len(official_test[label]),
                **{split: counter[label] for split, counter in split_counts.items()},
            }
            for label, (class_id, name) in enumerate(zip(selected, names))
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "dataset_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    if insufficient:
        names_text = ", ".join(insufficient)
        raise ValueError(f"Too few images remain after cleaning: {names_text}. See dataset_audit.json.")

    for samples in splits.values():
        samples.sort(key=lambda sample: sample.image_id)
    with (output_dir / "split_manifest.csv").open("w", newline="", encoding="utf-8") as destination:
        writer = csv.writer(destination)
        writer.writerow(["split", "image_id", "image_path", "label", "class_id", "class_name"])
        for split, samples in splits.items():
            for sample in samples:
                label = sample.label
                writer.writerow([split, sample.image_id, sample.relative_path, label, selected[label], names[label]])
    return names, splits


def image_transform(*, training: bool, image_size: int = 224):
    from torchvision import transforms

    if training:
        geometry = [
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
        ]
    else:
        geometry = [transforms.Resize(round(image_size * 256 / 224)), transforms.CenterCrop(image_size)]
    return transforms.Compose([
        *geometry,
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


class CUBDataset(Dataset):
    def __init__(self, root: Path, samples: Sequence[Sample], *, training: bool, image_size: int = 224):
        self.image_root = root / "images"
        self.samples = tuple(samples)
        self.transform = image_transform(training=training, image_size=image_size)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        image = read_rgb(self.image_root / sample.relative_path)
        return self.transform(image), sample.label, sample.image_id
