# IFOR-MultiClass: Open-Prototype Evaluation for Infrared Few-Shot Open-Set Recognition

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![GitHub](https://img.shields.io/badge/GitHub-h--taki%2FIFOR--MultiClass-blue?logo=github)](https://github.com/h-taki/IFOR-MultiClass)

## Overview

This repository contains the code for our paper submitted to *PeerJ Computer Science*, which extends the Infrared Few-shot Open-set Recognition (IFOR) framework introduced in the parent paper (Kishi et al., *Cogent Engineering*, 2025) to the multi-class classification of **unseen species**.
While the parent paper addressed binary open-set detection (known vs. unknown), this work introduces clustering-based loss functions and an open-prototype evaluation protocol to enable fine-grained classification among multiple previously unseen species.
The method is evaluated on wildlife camera-trap imagery (WCS Camera Traps and Caltech Camera Traps datasets) using Vision Transformer (ViT/DeiT) and ProtoNet backbones under a 5-way 1-shot protocol, with a support-shot sweep from K = 1 to 30.

---

## Relationship to Parent Paper

The IFOR framework was originally proposed in:

> Koki Kishi, Ranmaru Ito, Sulfayanti F. Situju, Hironori Takimoto, and Akihiro Kanagawa,
> "Animal Classification Considering Infrared Few-shot Open-set Recognition,"
> *Cogent Engineering*, vol. 12, no. 1, 2560976, 2025.
> DOI: 10.1080/23311916.2025.2560976
> Code: https://github.com/kk-2m/AnimalClassification-IFOR

That work established the core pipeline for infrared few-shot open-set recognition and identified multi-class classification of unseen species as an important future direction.
**This repository implements that future direction** — it is not a fork but an independent extension introducing new loss functions and evaluation protocols not present in the parent paper.
Users interested in the binary IFOR baseline should refer to the parent paper's repository linked above.

---

## Datasets

The experiments use the following publicly available datasets.
**The datasets themselves are not included in this repository** due to licensing restrictions.
Please download them from the official sources below and place them according to [`data/README.md`](data/README.md).

| Dataset | URL | License |
|---|---|---|
| WCS Camera Traps | https://lila.science/datasets/wcscameratraps | Community Data License Agreement |
| Caltech Camera Traps (CCT) | https://lila.science/datasets/caltech-camera-traps/ | Community Data License Agreement |

---

## Requirements

- Python 3.10
- PyTorch 1.12.1 + CUDA 11.3
- torchvision 0.13.1
- timm 1.0.3
- scikit-learn 1.5.1
- numpy 1.26.4
- scipy 1.13.1
- pandas 2.2.3
- matplotlib 3.9.1 / seaborn 0.13.2
- PyYAML 6.0.1 / Pillow 10.3.0 / tqdm 4.67.1 / ftfy 6.3.1

**Install via Conda (recommended):**

```bash
conda env create -f environment.yml
conda activate ifor
```

**Install via pip:**

```bash
pip install -r requirements.txt
```

Pretrained backbone weights are **not included** due to file size.
Place them under `core/pretrained_models/` — see [`data/README.md`](data/README.md).

---

## Repository Structure

```
IFOR-multiclass-public/
├── main.py                    # Training and evaluation entry point
├── create_sample.py           # Generate per-class sample count lists (.pt)
├── environment.yml            # Conda environment
├── requirements.txt           # pip dependencies
├── configs/openfew/           # Experiment configurations (YAML)
│   ├── default.yaml           # Base config (vit-origin)
│   ├── deit3.yaml             # DeiT-III backbone
│   ├── k-deit3.yaml           # + k-center loss
│   ├── kca-deit3.yaml         # + k-center + clustering + attention
│   └── ...                    # Other ablation configs
├── core/
│   ├── model.py               # OpenNet: main model class
│   ├── workflow.py            # Training / validation / test loops; ROC computation
│   ├── feat.py                # Feature extractor definitions
│   └── models/
│       ├── protonet.py        # ProtoNet with cosine classifier
│       ├── vision_transformer.py  # ViT / DeiT (DINO-based)
│       ├── beit.py            # BEiT backbone
│       ├── clip/              # OpenAI CLIP
│       └── ...
├── dataset/
│   ├── data_loader.py         # DataLoader factory
│   ├── sampler_ifor.py        # IFOR episodic meta-sampler
│   ├── wcs_infrared.py        # WCS infrared dataset class
│   ├── wcs_color.py           # WCS color dataset class
│   └── wcs/dataset/           # Per-class sample count lists (*.pt)
├── utils/
│   ├── nearest_neighbor.py    # k-center algorithm for core-set selection
│   ├── args.py                # Argument parser
│   └── ...
├── result/
│   ├── data_sampler-{1,5,10}shot.csv  # Reproducible episode splits
│   ├── cct_correspondence_table.txt   # WCS-CCT class correspondence
│   └── create_confusion_matrix.py     # Confusion matrix visualization
└── data/
    └── README.md              # Dataset download and setup instructions
```

---

## Usage

### 1. Set up the dataset

Follow the instructions in [`data/README.md`](data/README.md).

### 2. Training

```bash
python main.py \
    --cfg configs/openfew/default.yaml \
    --arch vit-origin \
    --command_dir command_log/run1
```

```bash
# DeiT-III + k-center + clustering loss
python main.py \
    --cfg configs/openfew/kca-deit3.yaml \
    --arch kca-deit3 \
    --command_dir command_log/kca-deit3
```

### 3. Evaluation (test)

```bash
python main.py --test \
    --cfg configs/openfew/default.yaml \
    --arch vit-origin \
    --command_dir command_log/run1
```

### 4. Reproducing published results

The exact episode splits used in the paper are provided in `result/data_sampler-{1,5,10}shot.csv`.
Set `file.test_episode_csv` in the config YAML to the appropriate file to reproduce the reported numbers.

---

## Citation

If you use this code, please cite **both** this work and the parent paper.

**This work (PeerJ Computer Science, under review):**

```bibtex
@article{kishi2025ifor_multiclass,
  author  = {Kishi, Koki and Situju, Sulfayanti F. and Takimoto, Hironori},
  title   = {Open-Prototype Evaluation for Infrared Few-Shot Open-Set
             Recognition: Multi-Class Classification of Unseen Species
             with Clustering-Based Losses},
  journal = {PeerJ Computer Science},
  year    = {2025},
  note    = {Under review}
}
```

**Parent paper (Cogent Engineering, 2025) — please also cite:**

```bibtex
@article{kishi2025ifor,
  author  = {Kishi, Koki and Ito, Ranmaru and Situju, Sulfayanti F. and
             Takimoto, Hironori and Kanagawa, Akihiro},
  title   = {Animal Classification Considering Infrared Few-shot
             Open-set Recognition},
  journal = {Cogent Engineering},
  volume  = {12},
  number  = {1},
  pages   = {2560976},
  doi     = {10.1080/23311916.2025.2560976},
  year    = {2025}
}
```

> The BibTeX entry for this work will be updated with DOI and volume/issue information upon acceptance.

---

## Maintainers

This repository is maintained by **Takimoto Laboratory, Okayama Prefectural University**.
The original code was developed by Koki Kishi and Ranmaru Ito as part of their graduate research.

**Hironori Takimoto** (Corresponding Author)
Okayama Prefectural University — takimoto@c.oka-pu.ac.jp

---

## License

MIT License — see [LICENSE](LICENSE).

- `core/models/clip/`: derived from [OpenAI CLIP](https://github.com/openai/CLIP) (MIT)
- `core/models/vision_transformer.py`: derived from [DINO](https://github.com/facebookresearch/dino) (Apache 2.0)
- `core/models/beit.py`: derived from [BEiT](https://github.com/microsoft/unilm/tree/master/beit) (Apache 2.0)
