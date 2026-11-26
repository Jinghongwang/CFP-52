# CFP-52 Dataset

CFP-52 is a fine-grained counterfeit-product image dataset containing **34,684
images** of **1,204 physical items** (620 genuine, 584 counterfeit) across **52
declared product categories** spanning six super-families (Cosmetics &
fragrances, Beverages & spirits, Packaged foods & confectionery, Personal-care
products, Household consumables, and Footwear & small accessories). It is
designed for closed-set visual authenticity recognition and controlled shortcut
and out-of-distribution diagnostics.

## Access

The dataset archive (`jmdataset.zip`) is available for non-commercial academic
research use:

- **Archive**: `jmdataset.zip`
- **Baidu Netdisk (百度网盘)**: <https://pan.baidu.com/s/1_qEfyQQbSjFvy6AsuDTDsg?pwd=em4k>
- **Extraction Code (提取码)**: `em4k`
- **Code & Split Repository**: <https://github.com/Jinghongwang/CFP-52>
- **Zenodo Code Archive**: <https://doi.org/10.5281/zenodo.24551380>

Before using the imagery, users must review and abide by the non-commercial,
anti-imitation, and anti-inspection terms in [`DATASET_TERMS.md`](DATASET_TERMS.md).

## Recommended Structure

```text
data/CFP-52/
  images/
  splits/
    train.csv
    val.csv
    test.csv
  metadata.csv
```

Split manifests are item-disjoint (22,546 train / 6,069 validation / 6,069 test
images): photographs of the same physical item never appear in more than one
partition. Additional acquisition-disjoint (`device_disjoint`,
`session_disjoint`, `background_disjoint`), `brand_disjoint`, and 5-fold
`category_disjoint` splits can be generated with `tools/make_splits.py`.

## Manifest Fields

Required fields:

```text
path,label,category,item_id
```

Recommended metadata fields:

```text
brand,view_type,working_distance,illumination,background,device_group,timestamp_bucket,operator_code
```

Labels use `0` or `genuine` for genuine products and `1` or `counterfeit` for
counterfeit products.

## Governance

The dataset is intended strictly for lawful, non-commercial academic research on
visual authenticity assessment. It must not be used to facilitate imitation,
train generative counterfeiting pipelines, bypass inspection systems, or
re-identify sellers. All personally identifying fields and raw EXIF metadata
were stripped prior to release. Product and trademark imagery remains the
property of the respective rights holders and is included solely for scientific
benchmarking.
