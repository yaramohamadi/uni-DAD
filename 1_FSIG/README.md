# Uni-DAD — Few-shot Image Generation (FSIG) with Guided-DDPM

Unconditional few-shot adaptation + distillation of the Guided-DDPM FFHQ-256 model to 10-shot target domains (Babies, Sunglasses, MetFaces, AFHQ-Cat). Back to the [main README](../README.md).

All commands below are run from the **repository root**.

- [Structure](#structure)
- [Environment](#environment)
- [Weights](#weights)
- [Data](#data)
- [Config and W&B logging](#config-and-wb-logging)
- [1) Train and streaming test in parallel (recommended)](#1-train-and-streaming-test-in-parallel-recommended)
- [2) Train only](#2-train-only)
- [3) Test only](#3-test-only)
- [4) Optional: EMA, LR decay and periodic evaluation](#4-optional-ema-lr-decay-and-periodic-evaluation)

## Structure

```
1_FSIG/
├── checkpoints/                   # Pretrained .pt models (e.g., ffhq.pt)
├── checkpoint_path/               # Training outputs (logs, ckpts, wandb, etc.)
├── datasets/
│   ├── fid_npz/                   # Held-out FID stats (.npz files)
│   └── targets/                   # Few-shot raw folders and LMDB datasets
├── dnnlib/                        # Utility dependency
├── main/
│   ├── data/                      # LMDB and dataset utilities
│   └── dhariwal/
│       ├── train_dhariwal.py      # Main training script (Uni-DAD / DMD2-style training)
│       ├── test_dhariwal.py       # Evaluation / sampling script
│       ├── dhariwal_unified_model.py
│       ├── dhariwal_guidance.py
│       ├── dhariwal_network.py
│       └── evaluation_util.py     # FID, Intra-LPIPS, PRDC, few-shot dataset helpers
├── torch_utils/                   # Training utilities
├── util_scripts/                  # LMDB creation, FID stats, resize, env setup, eval_released.sh
└── experiments/
    ├── defaults.sh                # Default configuration
    ├── train.sh                   # Training entry point (also called by train_test_stream.sh)
    ├── train_test_stream.sh       # Training with a parallel streaming evaluator (recommended)
    ├── test.sh                    # Testing and evaluation entry point
    └── release/                   # Scripts used to train the released weights
```

## Environment

Tested with Python 3.10.13, PyTorch 2.0.1, TorchVision 0.15.2 and CUDA 11.8 (`cu118`). Other dependencies are listed in `1_FSIG/requirements.txt`.

```bash
bash 1_FSIG/util_scripts/setup_env.sh
conda activate unidad
```

If you do not use `conda`, adapt the commands inside `setup_env.sh` to your environment manager.

## Weights

Uni-DAD generators for few-shot image generation (10-shot, NFE = 3), on [Hugging Face](https://huggingface.co/elbahramino/uni-DAD-FSIG). *Target teacher* = trained with the target teacher $\epsilon_{trg}$ (✓) or the variant without it (✗):

| Target domain (10-shot) | Target teacher | FID ↓ (5K samples) | Intra-LPIPS ↑ | Download |
|---|---|---|---|---|
| Babies | ✓ | **46.03** | **0.436** | [Weights](https://huggingface.co/elbahramino/uni-DAD-FSIG/tree/main/FSIG/babies) |
| Babies | ✗ | **47.02** | **0.459** | [Weights](https://huggingface.co/elbahramino/uni-DAD-FSIG/tree/main/FSIG/babies-no-target-teacher) |
| Sunglasses | ✗ | **25.81** | **0.486** | [Weights](https://huggingface.co/elbahramino/uni-DAD-FSIG/tree/main/FSIG/sunglasses-no-target-teacher) |
| MetFaces | ✓ | **58.93** | **0.372** | [Weights](https://huggingface.co/elbahramino/uni-DAD-FSIG/tree/main/FSIG/metfaces) |
| MetFaces | ✗ | **67.12** | **0.394** | [Weights](https://huggingface.co/elbahramino/uni-DAD-FSIG/tree/main/FSIG/metfaces-no-target-teacher) |

Cats and the SDP subjects (cat2, teapot) are coming soon.

To evaluate a released model, see [3) Test only](#3-test-only).

**Source model for training**: download the [Guided-DDPM weights trained on FFHQ 256×256](https://github.com/yandex-research/ddpm-segmentation) and save them as `1_FSIG/checkpoints/ffhq.pt`. Point `--model_id` or `CHECKPOINT_INIT` to this file.

## Data

All four 10-shot target sets and their FID statistics are included, so no download is needed:

| Domain | 10-shot target set | FID statistics | Source of the 10 shots | Source of the FID set |
|---|---|---|---|---|
| Babies | `targets/10_babies/` (+ `_lmdb`) | `fid_npz/babies.npz` (2,492 images) | [CDC](https://github.com/utkarshojha/few-shot-gan-adaptation) | CDC Babies test set |
| Sunglasses | `targets/10_sunglasses/` (+ `_lmdb`) | `fid_npz/sunglasses.npz` (2,857 images) | [CDC](https://github.com/utkarshojha/few-shot-gan-adaptation) (FFHQ IDs) | FFHQ images labelled *Sunglasses* in [ffhq-features-dataset](https://github.com/DCGM/ffhq-features-dataset), list in `fid_lists/sunglasses_ffhq_ids.txt` |
| MetFaces | `targets/10_metfaces/` (+ `_lmdb`) | `fid_npz/metfaces.npz` (1,336 images) | [MetFaces](https://github.com/NVlabs/metfaces-dataset) | full MetFaces |
| Cats | `targets/10_cat/` (+ `_lmdb`) | `fid_npz/cat.npz` (5,000 images) | [AFHQ v1](https://github.com/clovaai/stargan-v2) `train/cat` | AFHQ v1 `train/cat`, list in `fid_lists/cat_afhq_v1_train_files.txt` |

Paths are relative to `1_FSIG/datasets/`. The 10-shot images are the ones shown in the paper (Appendix, Fig. 7). Images are resized to 256×256 with bilinear filtering (`util_scripts/resize_dataset.py`), and FID statistics are computed with `compute_statistics_of_path` in `main/dhariwal/evaluation_util.py` (Inception features, at most 5,000 images, in sorted file-name order).

Note: the original CDC download links for the full Sunglasses set are no longer online. `sunglasses.npz` is rebuilt from FFHQ with the public attribute labels above (all 10 shots are in it), so it may differ slightly from the 2.7K-image set used by earlier work.

To use your own target set:

1. Resize the images to 256×256 with `1_FSIG/util_scripts/resize_dataset.py`.
2. Arrange them like the examples (e.g., `1_FSIG/datasets/targets/10_babies/0/`) and add a `dataset.json` listing the images.
3. Convert them to LMDB: `python 1_FSIG/util_scripts/create_fewshot_lmdb.py --data_path 1_FSIG/datasets/targets/10_<name> --lmdb_path 1_FSIG/datasets/targets/10_<name>_lmdb`.
4. For FID, resize the full target set the same way and save `compute_statistics_of_path(<folder>)` as `1_FSIG/datasets/fid_npz/<name>.npz` (see `util_scripts/generate_fid_npz.py`).

Use the folder name as `DATASET_NAME` (e.g. `DATASET_NAME=cat` or `DATASET_NAME=sunglasses`).

## Config and W&B logging

Default configurations are in `1_FSIG/experiments/defaults.sh`; every value can be overridden from the environment.

Training and evaluation log to Weights & Biases. Log in with `wandb login` and set:

```bash
export WANDB_ENTITY="ENTER_YOUR_WANDB_ENTITY"
export WANDB_PROJECT="ENTER_YOUR_WANDB_PROJECT"
export WANDB_API_KEY="ENTER_YOUR_WANDB_API_KEY"
```

Runs are mirrored under `1_FSIG/checkpoint_path/<EXPERIMENT_NAME>/wandb/`. Set `WANDB_MODE=offline` to log locally only.

## 1) Train and streaming test in parallel (recommended)

```bash
bash 1_FSIG/experiments/train_test_stream.sh
```

This logs training and test metrics to W&B throughout training. Use separate GPUs for the train and test streams, e.g. `TRAIN_GPUS=0` and `TEST_GPUS=1`. Multi-GPU training is supported (e.g., `TRAIN_GPUS=0,1`); then set `NPROC_PER_NODE` and `NNODES` accordingly. The examples below can also be run with `train_test_stream.sh`.

On a single GPU, use the [periodic-evaluation loop](#4-optional-ema-lr-decay-and-periodic-evaluation) instead.

## 2) Train only

```bash
bash 1_FSIG/experiments/train.sh
```

Example: train on 10-shot Babies **without** a target teacher, saving checkpoints and W&B logs to `1_FSIG/checkpoint_path/babies_train`:

```bash
# run name and output paths
WANDB_NAME=babies_train \
EXPERIMENT_NAME=babies_train \
OUTPUT_PATH=1_FSIG/checkpoint_path/babies_train \
CHECKPOINT_INIT=1_FSIG/checkpoints/ffhq.pt \
DATASET_NAME=babies \
DATASET_SIZE=10 \
TRAIN_GPUS=0 \
NPROC_PER_NODE=1 \
NNODES=1 \
SEED=10 \
BATCH_SIZE=1 \
GRAD_ACCUM_STEPS=1 \
TRAIN_ITERS=40000 \
NUM_DENOISING_STEP=3 \
DMD_SOURCE_WEIGHT=1.0 \
USE_SOURCE_TEACHER=1.0 \
DMD_TARGET_WEIGHT=0.0 \
USE_TARGET_TEACHER=0.0 \
TRAIN_TARGET_TEACHER=0.0 \
GAN_ADV_LOSS=bce \
GAN_MULTIHEAD=--gan_multihead \
bash 1_FSIG/experiments/train.sh
```

To simulate a larger batch, increase `GRAD_ACCUM_STEPS` (e.g., `4`). Logging, checkpointing and W&B frequency are set with `LOG_ITERS`, `WANDB_ITERS` and `MAX_CHECKPOINT`.

Example: resume on 10-shot MetFaces **with** a trained target teacher and dual-DMD weighting `a = 0.75`:

```bash
WANDB_NAME=metfaces_train \
EXPERIMENT_NAME=metfaces_train \
OUTPUT_PATH=1_FSIG/checkpoint_path/metfaces_train \
CHECKPOINT_PATH=1_FSIG/checkpoint_path/metfaces_train \
DATASET_NAME=metfaces \
DATASET_SIZE=10 \
DMD_SOURCE_WEIGHT=0.25 \
USE_SOURCE_TEACHER=1.0 \
DMD_TARGET_WEIGHT=0.75 \
USE_TARGET_TEACHER=1.0 \
TRAIN_TARGET_TEACHER=1.0 \
bash 1_FSIG/experiments/train.sh
```

The paper uses `a = 0.25` for close domains (Babies, Sunglasses) and `a = 0.75` for distant ones (MetFaces, Cats), with λ<sub>G</sub> = 0.01 (`GEN_CLS_LOSS_WEIGHT`) and λ<sub>D</sub> = 0.03 (`CLS_LOSS_WEIGHT`). Note that `defaults.sh` uses 0.015 / 0.05; set the paper values explicitly to match the paper.

To use a pre-trained, frozen target teacher, set `USE_TARGET_TEACHER=1.0`, `TRAIN_TARGET_TEACHER=0` and `TARGET_TEACHER_CHECKPOINT_PATH=...`.

## 3) Test only

```bash
bash 1_FSIG/experiments/test.sh
```

`test.sh` evaluates every `checkpoint_model_*` folder in `OUTPUT_PATH` (FID, Intra-LPIPS) and keeps the best one by FID in `OUTPUT_PATH/checkpoint_best/` (metadata in `best_ckpt.json`). The FID / Intra-LPIPS code is in `1_FSIG/main/dhariwal/evaluation_util.py`.

Example: evaluate the best checkpoint of a Babies run once, with 5K samples:

```bash
WANDB_NAME=babies_best_once \
EXPERIMENT_NAME=babies_train \
DATASET_NAME=babies \
DATASET_SIZE=10 \
CATEGORY=babies \
OUTPUT_PATH=1_FSIG/checkpoint_path/babies_train \
FID_NPZ_ROOT=1_FSIG/datasets/fid_npz \
FEWSHOT_DATASET=1_FSIG/datasets/targets/10_babies/0 \
TEST_GPUS=0 \
TOTAL_EVAL_SAMPLES=5000 \
NUM_DENOISING_STEP=3 \
EVAL_BEST_ONCE=--eval_best_once \
bash 1_FSIG/experiments/test.sh
```

Example: evaluate a **released** model from Hugging Face:

```bash
huggingface-cli download elbahramino/uni-DAD-FSIG FSIG/babies/pytorch_model.bin --local-dir hf_weights
bash 1_FSIG/util_scripts/eval_released.sh babies hf_weights/FSIG/babies/pytorch_model.bin
```

## 4) Optional: EMA, LR decay and periodic evaluation

These options are **off by default**, so the commands above reproduce the paper setup. They are environment variables read by `train_dhariwal.py` / `test_dhariwal.py`.

| Variable | Effect |
|---|---|
| `UNIDAD_EMA_DECAY=0.998` | Keep an fp32 EMA of the generator, updated after every generator step (the generator updates every `DFAKE_GEN_UPDATE_RATIO` iterations). |
| `UNIDAD_LR_DECAY_START=0.5`, `UNIDAD_LR_MIN_RATIO=0.1` | Constant learning rate, then a cosine decay from `0.5 × TRAIN_ITERS` down to `0.1 ×` the base learning rate (generator, fake teacher and target teacher). |
| `UNIDAD_SNAPSHOT_DIR`, `UNIDAD_SNAPSHOT_EVERY=500`, `UNIDAD_RAW_SNAPSHOT_EVERY=2000` | Save generator-only snapshots (EMA every 500 iterations, raw every 2000) in `$UNIDAD_SNAPSHOT_DIR/{ema,raw}/checkpoint_model_*`. |
| `UNIDAD_STOP_EVERY=500` | Stop training cleanly every 500 iterations after a full checkpoint, so the evaluator can use the whole GPU. |
| `UNIDAD_FULL_RESUME=1` | Resume from `CHECKPOINT_PATH` with models, optimizers, schedulers, RNG, step and EMA restored (the default resume reloads weights only and restarts at step 0). |
| `UNIDAD_GRAD_CHECKPOINT=1` | Gradient checkpointing in the ADM UNet (training with the target teacher fits in 48 GB; gradients are unchanged). |
| `UNIDAD_FAST_LPIPS=1` | Batched Intra-LPIPS (same protocol and value, faster). |
| `UNIDAD_EVAL_RESUME=1`, `UNIDAD_EVAL_EXIT_WHEN_IDLE=1` | The evaluator skips snapshots already in `stats.json` and exits when nothing is left. |

`1_FSIG/experiments/release/fsig_release_v2.sh` puts these together for a single GPU: it trains, stops every 500 iterations, scores the new snapshots (FID and Intra-LPIPS on 5K samples, NFE 3), resumes, and repeats until training ends. It also resumes automatically after a crash or reboot.

```bash
# 10-shot Babies, a = 0.25 (use metfaces for a = 0.75)
bash 1_FSIG/experiments/release/fsig_release_v2.sh babies
# results: 1_FSIG/checkpoint_path/v2_babies_a0.25/{ema,raw}/stats.json and eval.log
```

`fsig_release.sh` is the paper-settings version (no EMA): it trains first, then scores all snapshots.

On 10-shot Babies (one seed, one RTX 6000 Ada, batch size 2), the EMA snapshots were much more stable than the raw generator: between 3K and 8K iterations the EMA FID stayed within about 9 points, while a run without these options (and with batch size 1) moved by about 38 points over the same iterations. This is a single-seed observation, not a controlled ablation.
