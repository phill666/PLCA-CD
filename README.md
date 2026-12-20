# PLCA-CD

Official PyTorch implementation of **PLCA-CD: Progressive Local-Global Context Aggregation for Efficient Remote Sensing Change Detection**.

PLCA-CD uses a shared PVTv2-B0 encoder to represent two aligned RGB images. At each of four scales it projects the absolute feature difference to 64 channels. Three top-down fusion blocks mix local depthwise refinement with globally modulated features. Two progressive upsampling steps restore the input resolution. During training, two auxiliary heads supervise intermediate predictions.

## Installation

Use a clean Python 3.10 environment. The reference setup uses PyTorch 2.0.0, torchvision 0.15.1 and CUDA 11.8. Install a matching PyTorch build for your platform before installing the remaining dependencies.

```bash
python -m pip install torch==2.0.0 torchvision==0.15.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

## Data

Pass the root of **one dataset** to `--data`. Provide aligned image pairs and binary masks with matching filename stems. Each split uses its existing files and ordering. The loader supports these layouts:

```text
WHU-CD-256/                 LEVIR-CD/               CDD/Real/subset/
  A/                          train/                  train/
  B/                            A/ B/ label/            A/ B/ OUT/
  label/                      val/                    val/
  list/                         A/ B/ label/            A/ B/ OUT/
    train.txt                 test/                   test/
    val.txt                     A/ B/ label/            A/ B/ OUT/
    test.txt
```

Split lists contain one image filename per line. The first whitespace-delimited field is used. Split folders may also use `GT` or `labels` for masks. For CDD, either the dataset root or the subset directory works. Masks use 0/1 or 0/255 values. Width and height must be multiples of 256. Larger scenes are tiled in row-major order without overlap. Pre-tiled splits are accepted directly.

| Dataset | Train tiles | Validation tiles | Test tiles |
|---|---:|---:|---:|
| WHU-CD-256 | 5947 | 743 | 744 |
| LEVIR-CD | 7120 | 1024 | 2048 |
| CDD | 10000 | 2998 | 3000 |

## Train and evaluate

```bash
python train.py --data data/LEVIR-CD --output outputs/levir
python eval.py --data data/LEVIR-CD --checkpoint outputs/levir/best.pt
```

Training loads the [PVTv2-B0 ImageNet-1K backbone](https://huggingface.co/timm/pvt_v2_b0.in1k) through timm. For offline use, add `--pretrained-path /path/to/model.safetensors` with the official backbone file. Use `--no-pretrained` for random initialization. Evaluation reads the model options and weights from the saved best checkpoint.

The reference protocol uses 256 × 256 inputs, batch size 16, seed 42, FP32 and disabled TF32. Both images share flips, random scaling in [1, 1.2], cropping and Gaussian blur. Each RGB channel uses mean and standard deviation 0.5. AdamW uses weight decay 0.01, five epochs of linear warmup to 0.0003, then cosine decay to 0.000001 by epoch 100. The loss is main cross-entropy plus 0.2 times each auxiliary cross-entropy.

Validation runs every five epochs through epoch 50, then every epoch. The highest validation change-class F1 selects `best.pt` with ties going to the earliest epoch. The final test uses that checkpoint. Read `test_metrics.json` for pixel-level precision, recall, F1, IoU, overall accuracy and Cohen's kappa. Metrics use the pooled confusion matrix over the entire split.

Use a fresh output directory for each run. To resume from your own `last.pt`, repeat the training command with `--resume` and the original options. The checkpoint includes optimizer, scheduler, random states and sampler generators. Only load checkpoints you trust.

## Ablations

Append a flag to the training command and choose a separate output directory.

| Option | Change from PLCA-CD |
|---|---|
| Default | PLCA fusion, progressive upsampling and deep supervision |
| `--baseline-m0` | Standard additive FPN, single 4× head and main loss only |
| `--no-local` | Feed zeros into the local input of the spatial gate |
| `--no-coarse` | Set the global channel weights to one |
| `--no-spatial-gate` | Fix both mixing weights at 0.5 |
| `--no-progup` | Use the single 4× head with PLCA fusion |
| `--no-ds` | Omit both training-only auxiliary heads |

## Efficiency

```bash
python profile_efficiency.py --no-pretrained
```

This profiles M0 and PLCA-CD in the same CUDA process. To measure a single ablation, add its flag. The profiler times forward passes with CUDA events in inference mode, using two 1 × 3 × 256 × 256 FP32 tensors, 100 warmup passes and 1000 timed passes. It counts unique parameters in executed modules. THOP counts are supplemented with both attention matrix products in each PVT spatial-reduction attention block. GFLOPs use two operations per MAC. Auxiliary heads add 260 training parameters and are skipped in evaluation.

| Model | Executed parameters (M) | MACs (G) | GFLOPs |
|---|---:|---:|---:|
| M0 | 3.5726 | 2.9947 | 5.9894 |
| PLCA-CD | 3.5677 | 2.6495 | 5.2991 |

## License

The code in this repository is released under the [MIT License](LICENSE). The encoder is provided by [timm](https://github.com/huggingface/pytorch-image-models). Datasets and pretrained weights are distributed separately under their respective terms.
