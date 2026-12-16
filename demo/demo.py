"""Run the trained bird classifier on the sample photo or a user-supplied image."""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=PROJECT_ROOT / "demo" / "sample-bird.jpg")
    parser.add_argument(
        "--checkpoint", type=Path, default=PROJECT_ROOT / "checkpoints" / "finetuned_resnet18.pt"
    )
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results" / "demo_predictions.json")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps", "auto"), default="cpu")
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        parser.error(f"checkpoint missing at {args.checkpoint}. See the Trained model section of README.md.")
    if args.output.resolve() in {args.image.resolve(), args.checkpoint.resolve()}:
        parser.error("choose a separate output path for the predictions")
    try:
        from src.inference import PhotoClassifier
        from src.utils import select_device

        classifier = PhotoClassifier(args.checkpoint, select_device(args.device))
        result = {"image": args.image.name, **classifier.predict(args.image)}
        payload = json.dumps(result, indent=2)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    except ImportError as error:
        parser.exit(2, f"Dependency unavailable: {error}. Install requirements.txt.\n")
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"Demo failed: {error}\n")
    print(payload)


if __name__ == "__main__":
    main()
