"""Configure and run the bird classifier CLI."""

import argparse
import json
import math
import sys
from pathlib import Path

# Direct script execution adds src/ to sys.path. Put its parent on the path
# so this entry point and module execution use the same package imports.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import select_device


def _positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _positive_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a positive finite number")
    return number


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare bird species classifiers and identify birds in photos.")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="train and evaluate all three models on a shared CUB split")
    train.add_argument("--data-dir", type=Path, required=True, help="extracted CUB_200_2011 directory")
    train.add_argument("--output-dir", type=Path, default=Path("runs/birds"), help="new directory for results")
    pilot = train.add_mutually_exclusive_group()
    pilot.add_argument("--num-classes", type=_positive_int, default=20)
    pilot.add_argument("--class-ids", type=_positive_int, nargs="+", help="explicit numeric CUB species IDs")
    train.add_argument("--validation-fraction", type=float, default=0.20, help="fraction of official training photos")
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--image-size", type=_positive_int, default=224)
    train.add_argument("--batch-size", type=_positive_int, default=32)
    train.add_argument("--workers", type=int, default=2, help="data-loader workers, 0 for the main process")
    train.add_argument("--cnn-epochs", type=_positive_int, default=25)
    train.add_argument("--frozen-epochs", type=_positive_int, default=5)
    train.add_argument("--finetune-epochs", type=_positive_int, default=25)
    train.add_argument("--baseline-lr", type=_positive_float, default=1e-3)
    train.add_argument("--finetune-lr", type=_positive_float, default=1e-4)
    train.add_argument("--no-amp", action="store_true", help="disable CUDA mixed precision")
    train.add_argument("--resnet-weights", type=Path, help="local TorchVision ResNet-18 ImageNet weight file")

    predict = commands.add_parser("predict", help="suggest up to three species or say unsure")
    predict.add_argument("--image", type=Path, required=True)
    photos = commands.add_parser("evaluate-photos", help="evaluate separate phone or out-of-scope photos")
    photos.add_argument("--manifest", type=Path, required=True, help="CSV with image_path and expected_species")
    for command in (predict, photos):
        command.add_argument("--checkpoint", type=Path, required=True)
    for command in (train, predict, photos):
        command.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    return parser


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    if args.command == "train":
        if args.workers < 0 or args.image_size < 32 or not 0 <= args.seed < 2**32:
            parser.error("use nonnegative workers, an image size of at least 32, and a seed from 0 to 2^32-1")
        if args.resnet_weights is not None and not args.resnet_weights.is_file():
            parser.error(f"weight file does not exist: {args.resnet_weights}")
    try:
        device = select_device(args.device)
        if args.command == "train":
            from src.training import run_experiment

            run_experiment(args, device)
        else:
            from src.inference import PhotoClassifier, evaluate_photos

            classifier = PhotoClassifier(args.checkpoint, device)
            result = (
                classifier.predict(args.image)
                if args.command == "predict"
                else evaluate_photos(classifier, args.manifest)
            )
            print(json.dumps(result, indent=2))
    except ImportError as error:
        parser.exit(2, f"Dependency unavailable: {error}. Install requirements.txt in your PyTorch environment.\n")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
