# SoftHull: Exemplar-Free Class-Incremental Learning with Transported Cone Memories

Code for the class-incremental classification experiments. SoftHull stores each class as a whitened cone, a few non-negative rays, and
moves the stored cones between feature spaces with linear maps. No training image and no feature of a single image of an earlier task
is kept.

## 1. Requirements

Python 3.12, CUDA 12.1 and one GPU with 12 GB.

```
pip install -r requirements.txt
```

The backbone `vit_base_patch16_224.augreg_in21k` is downloaded by timm on first use.

## 2. Data

```
bash scripts/download_data.sh                          # CIFAR-100, ImageNet-A, ImageNet-R, CUB-200
bash scripts/download_data.sh vtab omnibenchmark       # optional
```

ImageNet-A, ImageNet-R, CUB-200, VTAB and OmniBenchmark use the train/test folders released with APER, which are also the splits of
PILOT. The expected layout is

```
data/
├── cifar-100-python/
└── aper/
    ├── imagenet-a/{train,test}/<class>/
    ├── imagenet-r/{train,test}/<class>/
    ├── cub/{train,test}/<class>/
    ├── vtab/{train,test}/<class>/
    └── omnibenchmark/{train,test}/<class>/
```

For data stored elsewhere, change `data_path` in the config. The class order follows PyCIL: `np.random.seed(seed)`, then
`np.random.permutation(n_classes)`. VTAB keeps its released order, one source dataset per task.

## 3. Running

One dataset, one class order:

```
python main.py --device 0 --config configs/imageneta.json --seed 1993
```

Without `--seed`, all five seeds of the config run one after the other.

| experiment | command |
|---|---|
| all main results, five class orders | `bash scripts/run_all.sh 0` |
| some configs only | `bash scripts/run_all.sh 0 imageneta_t20 imageneta_t50` |
| all classes in one task | `python main.py --config configs/imageneta_joint.json` |
| table of finished runs | `python scripts/summarize.py` |

A config without suffix has 10 tasks (VTAB: 5), `_t20` has 20 and `_t50` has 50. Configs of the `_joint` and OmniBenchmark runs are
included without reference results.

Every run writes `logs/<dataset>/<init_cls>_<increment>/softhull/<prefix>/<seed>.json` with the settings and the accuracy of two
readouts after every task:

| readout | meaning |
|---|---|
| `softhull` | full method, the main result |
| `softhull_no_rescoring` | without the look-alike step |

### Quick check

```
python main.py --config configs/imageneta.json --seed 1993 --total-sessions 3 --epochs 2 --fsr-epochs 1 --retrain-epochs 1 --prefix short
```

This takes about ten minutes and should give, after tasks 1 to 3, 82.86 / 79.72 / 77.31 for `softhull` and 83.43 / 81.67 / 78.36 for
`softhull_no_rescoring`. Other GPUs or library versions can change the last digits.

## 4. Method and code

| part | file |
|---|---|
| Main network: rank-64 LoRA on all attention layers. Each task trains the free entries, keeps the 10% that matter most for the cone readout, and freezes them | `methods/softhull.py`, `methods/base.py` |
| Continual routers: three small rank-8 LoRA networks that learn every task and are averaged with weight 1/t | `methods/softhull.py` |
| Transport: ridge maps between feature spaces, fitted on the images of the new task only, carry rays and scatters of old classes | `methods/softhull.py`, `utils/cones.py` |
| Cones: whitening, rays and non-negative least-squares distance | `utils/cones.py` |
| Readout: router cone distance plus distance in the newest main network, then look-alike rescoring with three routers trained on the first task | `methods/softhull.py` |

Settings shared by all datasets:

| | |
|---|---|
| main network | LoRA rank 64, alpha 16; 20 epochs and 5 epochs on the kept entries; batch 16, AdamW, learning rate 3e-4, weight decay 1e-4 |
| routers | LoRA rank 8, alpha 4, cosine head with scale 16; 10 epochs per task |
| cones | 12 rays (one ray in the main network), shrinkage 0.5, NNLS lambda 0.01 |
| look-alike step | top-5 candidates, cosine threshold 0.6, weight 1 |

## 5. Expected results

Full method, A_last in percent, mean ± standard deviation over the class orders. A_avg and the readout without rescoring are in
[`results/expected.md`](results/expected.md), per-seed and per-task values in `results/reference.json`.

| tasks | ImageNet-A | ImageNet-R | CUB-200 | CIFAR-100 |
|---|---|---|---|---|
| 10 | 66.11 ± 0.71 | 83.07 ± 0.32 | 91.03 ± 0.19 | 92.90 ± 0.13 |
| 20 | 64.73 ± 0.64 | 81.78 ± 0.25 | 90.67 ± 0.41 | 92.66 ± 0.14 |
| 50 | 62.92 ± 0.98 | 80.19 ± 0.34 | 90.52 ± 0.40 | 92.00 ± 0.30 |

Five class orders each, except CIFAR-100 with 10 tasks (four).

## 6. Acknowledgements

This code uses [timm](https://github.com/huggingface/pytorch-image-models) and follows the protocols and data splits of
[LAMDA-PILOT](https://github.com/LAMDA-CL/LAMDA-PILOT) and [APER](https://github.com/zhoudw-zdw/RevisitingCIL).
