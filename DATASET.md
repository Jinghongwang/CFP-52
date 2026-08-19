# CFP-52 Dataset

CFP-52 is a fine-grained counterfeit-product image dataset with 52 declared
product categories. It was designed for closed-set visual authenticity
recognition, where the model must distinguish genuine and counterfeit instances
that often share brand layout, product shape, and package semantics.

## Access

- Archive: `jmdataset.zip`
- Baidu Netdisk: https://pan.baidu.com/s/1a3fEraSThGjNSW_2Hd1AUw
- Extraction code: `d3p5`

After downloading:

```bash
python tools/prepare_cfp52.py --zip data/raw/jmdataset.zip --out data/CFP-52
```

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

Split manifests should be item-disjoint. Photographs of the same physical item
must not appear in more than one partition.

## Manifest Fields

Required fields:

```text
path,label,category,item_id
```

Recommended metadata fields:

```text
view_type,working_distance,illumination,background,device_group,operator_code
```

Labels use `0` or `genuine` for genuine products and `1` or `counterfeit` for
counterfeit products.

## Governance

The dataset is intended for academic research on visual authenticity assessment.
It must not be used to facilitate imitation, bypass inspection systems, or
generate deceptive product imagery. Product and trademark imagery remains the
property of the respective rights holders and is included only for research and
benchmarking.
