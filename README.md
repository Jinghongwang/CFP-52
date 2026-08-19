# CFP-52 and CAVS-Net

This repository contains the official PyTorch reference implementation for
**Fine-Grained Counterfeit Product Recognition through Contextual Alignment and
View-Scale Discrimination**.

CAVS-Net models counterfeit recognition as evidence stabilisation across three
axes: cross-level context, spatial scale, and acquisition view. The code mirrors
the manuscript modules:

- `CCIM`: Cross-Contextual Interaction Module.
- `MSPM`: Multi-Scale Parallel-Split Module with bidirectional axial recalibration.
- `VSDM`: View-Scale Discriminant Module.
- `CAVSLoss`: class-balanced cross entropy, supervised contrastive learning,
  branch agreement, and branch diversity.

## Dataset

The CFP-52 dataset contains 52 product categories with genuine and counterfeit
instances captured under realistic view, illumination, distance, and background
variation. The release archive is currently shared here:

- Baidu Netdisk: https://pan.baidu.com/s/1a3fEraSThGjNSW_2Hd1AUw
- Extraction code: `d3p5`
- Archive name: `jmdataset.zip`

Download the archive, place it under `data/raw/jmdataset.zip`, and run:

```bash
python tools/prepare_cfp52.py --zip data/raw/jmdataset.zip --out data/CFP-52
```

The expected split files are:

```text
data/CFP-52/splits/train.csv
data/CFP-52/splits/val.csv
data/CFP-52/splits/test.csv
```

Each split CSV must contain at least:

```text
path,label,category,item_id
```

Optional columns such as `view_type`, `illumination`, `background`, and
`device_group` are preserved as metadata by the dataloader.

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

The default configuration follows the manuscript setting: 448-pixel crops,
AdamW, five warm-up epochs, cosine decay, mixed precision, and gradient clipping
at 5.0.

## Evaluation

```bash
python tools/evaluate.py \
  --config configs/cfp52.yaml \
  --checkpoint checkpoints/cfp52/best_cavsnet.pth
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
CFP-52, then run:

```bash
python train.py --config configs/cub.yaml
python train.py --config configs/cars.yaml
python train.py --config configs/aircraft.yaml
```

## Repository Layout

```text
cfp52/
  models/cavs_net.py   CAVS-Net, CCIM, MSPM, and VSDM
  data.py              dataset reader and transforms
  losses.py            manuscript training objective
  metrics.py           accuracy, macro-F1, AUROC, and ECE
configs/               experiment configurations
tools/                 dataset preparation, split, and evaluation scripts
train.py               training entry point
infer.py               single-image inference entry point
```

## Citation

```bibtex
@article{wang2026cfp52,
  title = {Fine-Grained Counterfeit Product Recognition through Contextual Alignment and View-Scale Discrimination},
  author = {Wang, Jinghong},
  year = {2026}
}
```

## Licence

Code is released under the MIT Licence. CFP-52 is released for research use
under the terms in `DATASET_TERMS.md`.
