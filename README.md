# Bird Species Identification
## Project Overview
Identify a bird from one photo and return up to three likely species. The final experiment covers all 200 classes in CUB-200-2011. It compares a small CNN trained from scratch, an ImageNet-pretrained ResNet-18 with its backbone frozen, and the same ResNet-18 after fine-tuning.

On 5,789 held-out photos, the fine-tuned model reached **72.8% top-1 accuracy**, 20.6 percentage points above the frozen baseline and 7.2 points below the project’s 80% goal.

## Repository layout

| Path | Contents |
| --- | --- |
| [src/main.py](src/main.py) | Training, prediction, and external photo evaluation commands |
| [src/model.py](src/model.py) | Scratch CNN and ResNet-18 model definitions |
| [src/utils.py](src/utils.py) | Shared device selection |
| [demo/](demo/) | Demo script and a sample Northern Cardinal photo |
| [checkpoints/](checkpoints/) | Location for downloaded model weights |
| [data/](data/) | Location for the extracted training dataset |
| [results/](results/) | Demo predictions and the reference experiment |

## Setup

1. Use Python 3.10 or newer. Create and activate a virtual environment from the repository root.

   ~~~sh
   python -m venv .venv
   source .venv/bin/activate
   ~~~

   On Windows PowerShell, activate it with `.venv\Scripts\Activate.ps1`.

2. Install the dependencies.

   ~~~sh
   python -m pip install -r requirements.txt
   ~~~

   The demo runs on CPU by default. For GPU training, use compatible CUDA-enabled PyTorch and TorchVision builds. [PyTorch installation](https://pytorch.org/get-started/locally/)

3. Place the fine-tuned checkpoint at `checkpoints/finetuned_resnet18.pt`. See [Trained model](#trained-model) for the file and checksum.

## Run the demo

~~~sh
python demo/demo.py
~~~

The script loads the fine-tuned checkpoint, classifies `demo/sample-bird.jpg`, and prints and saves the JSON prediction to [results/demo_predictions.json](results/demo_predictions.json). The demo uses the bundled photo and checkpoint, so the training dataset is optional.

The sample returns `matched` and ranks `Cardinal` first, with a softmax score of about **0.879**. The other two returned labels are `Vermilion Flycatcher` and `Pine Grosbeak`. When the highest score is below the checkpoint’s validation-selected threshold, the result is `unsure` and the matches list is empty.

To classify another photo and choose its output file:

~~~sh
python demo/demo.py --image path/to/photo.jpg --output results/my_photo.json
~~~

## Trained model

The fine-tuned checkpoint stores the PyTorch state dictionary, the 200 species labels, the input size, and the confidence threshold. Use [finetuned_resnet18.pt](checkpoints/finetuned_resnet18.pt) from the project workspace. The original Colab output path for the same file is `My Drive/bird_project/runs/pilot-batch-128/finetuned_resnet18/checkpoint.pt`. A public download link is pending access to the file-sharing account.

The file is 45,197,323 bytes. To check a copy on macOS or Linux:

~~~sh
shasum -a 256 checkpoints/finetuned_resnet18.pt
~~~

Expected SHA-256:

~~~text
0ebcff33d36e603f426db44d8af514fa96ab86a2008a731ab0e87b8615ff2b0e
~~~

## Reproduce the training run

Download and extract CUB-200-2011 so `data/CUB_200_2011` contains `images/` along with `images.txt`, `classes.txt`, `image_class_labels.txt`, and `train_test_split.txt`. [Caltech dataset download](https://data.caltech.edu/records/65de6-vp158)

~~~sh
python src/main.py train \
  --data-dir data/CUB_200_2011 \
  --output-dir results/reproduction \
  --num-classes 200 --batch-size 128 --image-size 224 \
  --validation-fraction 0.20 --seed 42 --workers 2 \
  --cnn-epochs 25 --frozen-epochs 5 --finetune-epochs 25 \
  --baseline-lr 0.001 --finetune-lr 0.0001 --device cuda
~~~

| Setting | Reference run |
| --- | --- |
| Split | 4,790 train, 1,200 validation, and 5,789 test photos after filtering |
| Preprocessing | Random resized crops and horizontal flips for training. Resize and center crop for evaluation. ImageNet normalization throughout. |
| Optimization | AdamW with cross-entropy, batch size 128, and CUDA mixed precision |
| Scratch CNN | 25 epochs from random weights at learning rate 0.001 |
| Frozen ResNet-18 | 5 epochs training the species head at learning rate 0.001. The backbone starts with TorchVision ImageNet weights. |
| Fine-tuned ResNet-18 | 25 additional epochs from the best frozen checkpoint, updating every layer at learning rate 0.0001 |
| Checkpoint selection | Highest validation macro-F1, with validation top-1 accuracy breaking ties |
| Final evaluation | Same official held-out test partition for all three models, after duplicate filtering |

The audit flags unreadable and duplicate photos. The validation split comes from the official training pool, stratified by species. Use a new `--output-dir` for each run. A smaller setup check can use `--num-classes 4 --cnn-epochs 1 --frozen-epochs 1 --finetune-epochs 1` and a separate results directory.

For independent phone photos, use a CSV with `image_path,expected_species` and run `python src/main.py evaluate-photos --manifest phone_photos.csv --checkpoint checkpoints/finetuned_resnet18.pt`. Supported species labels appear in the split manifest. Use `unknown` for out-of-scope birds.

## Reference results

| Model | Top-1 accuracy | Top-3 accuracy | Macro-F1 |
| --- | ---: | ---: | ---: |
| Small CNN from scratch | 7.2% | 16.1% | 0.060 |
| Frozen ResNet-18 | 52.2% | 73.5% | 0.513 |
| Fine-tuned ResNet-18 | 72.8% | 87.9% | 0.728 |

The original run includes its [configuration](results/pilot-batch-128/config.json), [data audit](results/pilot-batch-128/dataset_audit.json), [split manifest](results/pilot-batch-128/split_manifest.csv), and [model and species analysis](results/pilot-batch-128/analysis.md). Each model’s subdirectory includes its epoch history and predictions.

## Acknowledgments

- CUB-200-2011 was created by Catherine Wah, Steve Branson, Peter Welinder, Pietro Perona, and Serge Belongie. [Caltech-UCSD Birds-200-2011 technical report](https://authors.library.caltech.edu/records/cvm3y-5hh21)
- ResNet comes from Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. The project uses TorchVision’s ResNet-18 implementation and ImageNet-1K V1 weights. [ResNet paper](https://arxiv.org/abs/1512.03385) and [TorchVision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)
- The demo Northern Cardinal photo is by Marvinann Patterson / U.S. Fish and Wildlife Service and is in the public domain. [USFWS photo and license](https://www.fws.gov/media/northern-cardinal-male)
- Checkpoint loading follows PyTorch’s state-dictionary workflow. [PyTorch saving and loading guide](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)
