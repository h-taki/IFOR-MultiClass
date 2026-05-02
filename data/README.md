# Data Setup

The image datasets used in this project are **not included** in this repository
due to licensing restrictions (Community Data License Agreement).
Please download them from the official sources below and organize as described.

---

## 1. WCS Camera Traps (training set)

- **Source:** https://lila.science/datasets/wcscameratraps
- **Description:** Wildlife camera-trap images from the Wildlife Conservation Society.
  This project uses the infrared (night-vision) and color subsets.
- **Download:** Follow the instructions on the LILA.science page (Azure Blob Storage).

**Expected directory structure after download:**

```
dataset/
└── wcs/
    └── dataset/
        ├── infrared_dataset/
        │   ├── train/
        │   │   ├── <species_class_1>/
        │   │   │   ├── image001.jpg
        │   │   │   └── ...
        │   │   └── <species_class_N>/
        │   └── test/
        └── color_dataset/
            ├── train/
            └── test/
```

---

## 2. Caltech Camera Traps (CCT) (evaluation set)

- **Source:** https://lila.science/datasets/caltech-camera-traps/
- **Description:** Camera-trap images from the Santa Cruz mountains, used as the
  cross-domain evaluation set.

**Expected directory structure after download:**

```
dataset/
└── cct/
    └── dataset/
        ├── infrared_dataset/
        │   └── test/
        │       ├── <species_class_1>/
        │       └── ...
        └── color_dataset/
            └── test/
```

---

## 3. Sample count lists (included in this repository)

The files `dataset/wcs/dataset/*_sample_list.pt` are small PyTorch tensors
recording the **number of images per class** for each split.
They are pre-computed from the WCS dataset and included for reproducibility.
These files contain no image data.

---

## 4. Pretrained backbone weights

Download from the links below and place under `core/pretrained_models/`.

| File | Source |
|---|---|
| `ViT-B_16.npz` | [Google ViT](https://github.com/google-research/vision_transformer) (ImageNet-21k) |
| `deit_tiny_patch16_224_imagenet1k_150ep.pth` | [DeiT](https://github.com/facebookresearch/deit) |
| `FractalDB-1000_res18.pth` | [FractalDB](https://github.com/hirokatsukataoka16/FractalDB-Pretrained-ResNet) |
| `FractalDB-10000_res18.pth` | [FractalDB](https://github.com/hirokatsukataoka16/FractalDB-Pretrained-ResNet) |
| `ft_imagenet1k_resnet18_custom_epoch17.pth` | Contact the corresponding author |

---

## 5. WCS–CCT class correspondence

`result/cct_correspondence_table.txt` lists the mapping between WCS and CCT
species classes used for cross-dataset evaluation. This file is included in the repository.
