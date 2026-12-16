# Held-out bird classification results

| Model | Test images | Top-1 accuracy | Top-3 accuracy | Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| small_cnn | 5789 | 7.2% | 16.1% | 0.060 |
| frozen_resnet18 | 5789 | 52.2% | 73.5% | 0.513 |
| finetuned_resnet18 | 5789 | 72.8% | 87.9% | 0.728 |

Macro-F1 weights every supported model label equally. A label with no true or predicted test images contributes zero.

Fine-tuned minus frozen ResNet-18 top-1 accuracy was +20.6 percentage points. Frozen and fine-tuned ResNet-18 differed from the scratch CNN by +45.1 and +65.6 percentage points. The CNN comparison reflects differences in architecture and pretraining.

The fine-tuned model missed the 80% top-1 accuracy goal and beat the frozen baseline.

Caltech warns that CUB overlaps with ImageNet, which may inflate the measured benefit of pretrained weights. [CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/)

## Easy and hard species

Rankings use held-out recall within each model. Small test counts and ties make adjacent ranks sensitive to individual photos. Review images from the frequent mistake pairs to check whether bill shape, plumage, image quality, or background varies between correct and incorrect cases.

### small_cnn

| Rank | Species | Correct / support | Recall | F1 | Most common wrong label |
| --- | --- | ---: | ---: | ---: | --- |
| Easiest | Scarlet Tanager | 16 / 30 | 53.3% | 0.368 | Cardinal (3) |
| Easiest | Hooded Merganser | 16 / 30 | 53.3% | 0.308 | American Pipit (2) |
| Easiest | Baird Sparrow | 10 / 20 | 50.0% | 0.217 | Green tailed Towhee (3) |
| Hardest | American Pipit | 0 / 30 | 0.0% | 0.000 | Geococcyx (5) |
| Hardest | Belted Kingfisher | 0 / 30 | 0.0% | 0.000 | Indigo Bunting (5) |
| Hardest | Bewick Wren | 0 / 30 | 0.0% | 0.000 | Carolina Wren (3) |

Most frequent mistakes by count

- **Frigatebird** predicted as **Pomarine Jaeger** on 12 test image(s).
- **Prairie Warbler** predicted as **Canada Warbler** on 9 test image(s).
- **Red cockaded Woodpecker** predicted as **American Three toed Woodpecker** on 9 test image(s).

### frozen_resnet18

| Rank | Species | Correct / support | Recall | F1 | Most common wrong label |
| --- | --- | ---: | ---: | ---: | --- |
| Easiest | Spotted Catbird | 15 / 15 | 100.0% | 0.750 | None |
| Easiest | Pileated Woodpecker | 30 / 30 | 100.0% | 0.857 | None |
| Easiest | Red bellied Woodpecker | 29 / 30 | 96.7% | 0.853 | Grasshopper Sparrow (1) |
| Hardest | Mockingbird | 0 / 30 | 0.0% | 0.000 | Sage Thrasher (6) |
| Hardest | Warbling Vireo | 0 / 30 | 0.0% | 0.000 | Red eyed Vireo (10) |
| Hardest | Western Wood Pewee | 0 / 30 | 0.0% | 0.000 | Acadian Flycatcher (8) |

Most frequent mistakes by count

- **Anna Hummingbird** predicted as **Ruby throated Hummingbird** on 22 test image(s).
- **Scarlet Tanager** predicted as **Summer Tanager** on 20 test image(s).
- **Caspian Tern** predicted as **Artic Tern** on 18 test image(s).

### finetuned_resnet18

| Rank | Species | Correct / support | Recall | F1 | Most common wrong label |
| --- | --- | ---: | ---: | ---: | --- |
| Easiest | Spotted Catbird | 15 / 15 | 100.0% | 0.938 | None |
| Easiest | Parakeet Auklet | 23 / 23 | 100.0% | 0.939 | None |
| Easiest | Clark Nutcracker | 30 / 30 | 100.0% | 0.968 | None |
| Hardest | Common Tern | 3 / 30 | 10.0% | 0.130 | Artic Tern (10) |
| Hardest | California Gull | 6 / 30 | 20.0% | 0.240 | Ring billed Gull (8) |
| Hardest | Boat tailed Grackle | 7 / 30 | 23.3% | 0.286 | Brewer Blackbird (7) |

Most frequent mistakes by count

- **Chipping Sparrow** predicted as **Tree Sparrow** on 14 test image(s).
- **American Crow** predicted as **Common Raven** on 11 test image(s).
- **Pelagic Cormorant** predicted as **Brandt Cormorant** on 11 test image(s).
