# CFP-52 and CAVS-Net

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24551380.svg)](https://doi.org/10.5281/zenodo.24551380)

This repository contains the official PyTorch implementation for
**Fine-Grained Counterfeit Product Recognition through Contextual Alignment and
View-Scale Discrimination**.

CAVS-Net formulates fine-grained counterfeit recognition as evidence
stabilisation across cross-level context, spatial scale, and view-induced
receptive-field variation. Core components include:

- `CCIM`: Cross-Contextual Interaction Module (STAM spatial token attention,
  reciprocal $1\times1$ cross-level gating, and competitive softmax channel
  arbitration).
- `MSPM`: Multi-Scale Parallel-Split Module with `(7, 7, 5, 3)` parallel
  channel-split kernels and coordinate-style bidirectional axial recalibration
  (`BRAM`).
- `VSDM`: View-Scale Discriminant Module combining global and ASPP-style
  `(6, 12, 18)` dilated scale hypotheses modulated by parameter-free SimAM
  spatial energy attention, followed by a sample-dependent weight-adaptive
  prediction head.
- `CAVSLoss`: class-balanced cross-entropy ($\mathcal{L}_{\rm cls}$),
  supervised contrastive learning ($\mathcal{L}_{\rm con}$, supporting both
  default authenticity-label and category-aware pairing), Jensen-Shannon branch
  agreement ($\mathcal{L}_{\rm agr}$), and centred pre-classifier descriptor
  diversity ($\mathcal{L}_{\rm div}$).

## CFP-52 Dataset

CFP-52 contains **34,684 images** from **1,204 physical items** (620 genuine,
584 counterfeit) across **52 declared product categories** grouped into six
super-families, with item-disjoint partitions (22,546 train / 6,069 validation
/ 6,069 test) and acquisition metadata.

### Dataset Download

The dataset archive (`jmdataset.zip`) is shared for non-commercial academic
research under the terms in [`DATASET_TERMS.md`](DATASET_TERMS.md):

- **Archive**: `jmdataset.zip`
- **Baidu Netdisk (百度网盘)**: <https://pan.baidu.com/s/1_qEfyQQbSjFvy6AsuDTDsg?pwd=em4k>
- **Extraction Code (提取码)**: `em4k`

> By downloading or using CFP-52, you agree to the research-only and
> anti-imitation terms in [`DATASET_TERMS.md`](DATASET_TERMS.md) and
> [`DATASET.md`](DATASET.md).

### Dataset Preparation

Place the downloaded `jmdataset.zip` under `data/raw/jmdataset.zip` and extract
it safely with SHA-256 verification:

```bash
python tools/prepare_cfp52.py --zip data/raw/jmdataset.zip --out data/CFP-52
```

The expected split manifests are:

```text
data/CFP-52/splits/train.csv
data/CFP-52/splits/val.csv
data/CFP-52/splits/test.csv
```

Each split CSV must contain at least:

```text
path,label,category,item_id
```

Optional metadata columns (`brand`, `view_type`, `working_distance`,
`illumination`, `background`, `device_group`, `timestamp_bucket`,
`operator_code`) are preserved by the dataloader for shortcut audits and
out-of-distribution splits.

To generate item-disjoint, acquisition-disjoint, brand-disjoint, or 5-fold
category-disjoint splits from `metadata.csv`:

```bash
# Primary item-disjoint split
python tools/make_splits.py --metadata data/CFP-52/metadata.csv --mode item_disjoint

# Acquisition-disjoint and out-of-distribution splits
python tools/make_splits.py --metadata data/CFP-52/metadata.csv --mode device_disjoint
python tools/make_splits.py --metadata data/CFP-52/metadata.csv --mode session_disjoint
python tools/make_splits.py --metadata data/CFP-52/metadata.csv --mode background_disjoint
python tools/make_splits.py --metadata data/CFP-52/metadata.csv --mode brand_disjoint
python tools/make_splits.py --metadata data/CFP-52/metadata.csv --mode category_disjoint --folds 5
```

## Installation

```bash
conda create -n cfp52 python=3.10 -y
conda activate cfp52
pip install -r requirements.txt
```

## Training

```bash
python train.py --config configs/cfp52.yaml
```

The default training configuration uses shorter-side resizing to 512 pixels,
$448\times448$ random crops, small-angle rotation, colour jitter, RandAugment,
random erasing, Mixup, ImageNet-1K pretrained ResNet-50 encoder (preserving
pretrained weights while initialising new modules with truncated normal),
class-balanced cross-entropy, AdamW (`lr=3e-4`, `weight_decay=0.05`), 5 warm-up
epochs, cosine decay to `1e-6` over 120 epochs, mixed precision, and gradient
clipping at 5.0.

To enable category-aware supervised contrastive learning, set
`loss.category_aware_supcon: true` in `configs/cfp52.yaml`.

## Evaluation

Evaluate with 2,000-replicate physical-item-level stratified bootstrap 95%
confidence intervals, NLL, ECE (15 bins), worst-condition accuracy, and
adaptive branch-weight ($\alpha_1, \alpha_2, \alpha_3$) diagnostics:

```bash
python tools/evaluate.py \
  --config configs/cfp52.yaml \
  --checkpoint checkpoints/cfp52/best_cavsnet.pth \
  --bootstrap 2000 \
  --alpha-stats
```

Single-image inference:

```bash
python infer.py \
  --config configs/cfp52.yaml \
  --checkpoint checkpoints/cfp52/best_cavsnet.pth \
  --image data/CFP-52/images/example.jpg
```

## Public FGVC Benchmarks

Configuration files are provided for CUB-200-2011, Stanford Cars, and
FGVC-Aircraft. Convert each official split into the same CSV format used by
CFP-52 (integer class labels `0..K-1`), then run:

```bash
python train.py --config configs/cub.yaml
python train.py --config configs/cars.yaml
python train.py --config configs/aircraft.yaml
```

## Repository Layout

```text
cfp52/
  models/cavs_net.py   CAVS-Net, CCIM, MSPM, VSDM, and weight-adaptive head
  data.py              dataset reader, class weights, and image transforms
  losses.py            class-balanced CE, SupCon (auth/cat-aware), JS agreement, diversity
  metrics.py           accuracy, macro-F1, AUROC, NLL, ECE, item-level bootstrap, alpha stats
configs/               experiment configurations (CFP-52, CUB, Cars, Aircraft)
tools/
  prepare_cfp52.py     safe archive extraction and SHA-256 verification
  make_splits.py       item-, device-, session-, background-, brand-, and category-disjoint splits
  evaluate.py          evaluation with item-level bootstrap CIs and alpha diagnostics
train.py               training entry point
infer.py               single-image inference entry point
```

## Citation

```bibtex
@misc{wang2026cfp52,
  title  = {Fine-Grained Counterfeit Product Recognition through Contextual Alignment and View--Scale Discrimination},
  author = {Wang, Jinghong},
  year   = {2026},
  doi    = {10.5281/zenodo.24551380},
  url    = {https://github.com/Jinghongwang/CFP-52}
}
```

## Licence

Code is released under the MIT Licence (archived on Zenodo:
<https://doi.org/10.5281/zenodo.24551380>). CFP-52 is released strictly for
non-commercial research use under the terms in [`DATASET_TERMS.md`](DATASET_TERMS.md).
