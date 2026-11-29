# Uni-DAD — Subject-driven Personalization (SDP) with SDv1.5

Text-conditioned few-shot personalization of a distilled SDv1.5 student on DreamBooth subjects (one-step sampling). Back to the [main README](../README.md).

Commands below are run from the `2_SDP/` folder unless noted.

- [Structure](#structure)
- [Environment](#environment)
- [Weights](#weights)
- [Data](#data)
- [Config](#config)
- [1) Train and streaming test in parallel (recommended)](#1-train-and-streaming-test-in-parallel-recommended)
- [2) Train only](#2-train-only)
- [3) Test only](#3-test-only)
- [4) Optional: EMA and LR decay](#4-optional-ema-and-lr-decay)

## Structure

```
2_SDP/
├── checkpoints/                   # SDP checkpoints
├── data/                          # Dataset roots (instance images, prompts_and_classes.txt)
├── main/
│   ├── models/                    # Multi-head GAN, guidance, U-Net, unified model
│   ├── pipeline/
│   │   ├── train_sd.py            # Main training launcher
│   │   └── paused_generation.py   # Pause-time generation helper
│   └── prepare_data/
│       └── README.md              # Dataset creation instructions
├── evaluation/
│   ├── run_eval.sh                # Evaluation launcher
│   ├── build_manifest.py          # Evaluation manifest builder
│   ├── evaluation.py              # Evaluation entry point
│   └── run_metrics.py             # CLIP-I, CLIP-T and DINO metrics
├── scripts/
│   ├── train.sh                   # Training entry point
│   ├── train_test_stream.sh       # Training with pause-time generation and evaluation (recommended)
│   └── test.sh                    # Generation from a trained checkpoint
└── setup.sh                       # Creates the uni_dad_sdp environment
```

## Environment

Tested with Python 3.8.20, PyTorch 2.0.1, TorchVision 0.15.2 and CUDA 11.7. All dependencies are listed in `sdp_environment.yml`.

```bash
bash setup.sh
conda activate "$ENV_NAME"
# or
source venv/bin/activate
```

## Weights

Trained SDP weights (cat2, teapot) are coming soon.

To train your own model, download the [DMD2 SDv1.5 weights trained on LAION](https://huggingface.co/tianweiy/DMD2/tree/main/model/sdv1.5/laion6.25_sd_baseline_8node_guidance1.75_lr5e-7_seed10_dfake10_diffusion1000_gan1e-3_resume_fid8.35_checkpoint_model_041000). The student is initialized from them through `--ckpt_only_path`.

## Data

The 5/6-shot DreamBooth subjects are built into `data/instances.lmdb` following [`main/prepare_data/README.md`](main/prepare_data/README.md). To use your own subject:

1. Resize the images to 512×512 with `../1_FSIG/util_scripts/resize_dataset.py`.
2. Arrange them like the example `data/instance_images/cat2/`.
3. Convert them to LMDB following `main/prepare_data/README.md`.

`INSTANCE_ID` (`--gen_include_labels`) is a **class** label, so subjects of the same class (for example `cat` and `cat2`) share it. To train on one subject only, build an LMDB that contains only that subject.

## Config

The training scripts read their configuration from the environment, with defaults at the top of `scripts/train.sh` / `scripts/train_test_stream.sh`:

- paths: `RUN_ROOT`, `CHECKPOINT_PATH`, `LMDB_PATH`, `PROMPT_PATH`, `GEN_OUT_ROOT`
- logging: `WANDB_ENTITY`, `WANDB_PROJECT`, `WANDB_NAME`
- GPUs: `CUDA_VISIBLE_DEVICES`
- hyperparameters: `GEN_LR`, `GUID_LR`, `BATCH_SIZE`, `TRAIN_ITERS`, `SEED`, `G_S`, `INSTANCE_ID`, `GAN_G`, `GAN_D`
- memory: `GRAD_CKPT=--gradient_checkpointing` helps fit ~48 GB GPUs

Paper settings (Appx 8.4): learning rate 5e-6, λ<sub>D</sub> = 0.01, λ<sub>G</sub> = 0.001, update ratio 10, `a = 0.75`, 5K iterations.

## 1) Train and streaming test in parallel (recommended)

```bash
RUN_ROOT=/path/to/sdp_training INSTANCE_ID=<class id> bash scripts/train_test_stream.sh
```

This launches `main/pipeline/train_sd.py` with a pause schedule (`--gen_pause_steps`), so samples and evaluation outputs are produced at several training iterations. Checkpoints are written under `$CHECKPOINT_PATH/subject_ft_sd15`, generated outputs under `$GEN_OUT_ROOT`.

## 2) Train only

```bash
RUN_ROOT=/path/to/sdp_training INSTANCE_ID=<class id> bash scripts/train.sh
```

Same pipeline and configuration as the streaming version, without `--gen_pause_steps`. A typical setup points both the real-image and training LMDB paths to your `instances.lmdb`, uses `prompts_and_classes.txt` as the prompt source, and initializes from the downloaded SDv1.5 checkpoint.

## 3) Test only

`scripts/test.sh` generates images from a trained checkpoint. It needs a checkpoint and a prompt:

```bash
TARGET_CKPT_PATH=/path/to/subject_ft_sd15 PROMPT="a prt backpack on a wooden table" SEEDS=0,1,2,3 DEVICE=cuda bash scripts/test.sh
```

Or reuse the pause-time prompt file:

```bash
TARGET_CKPT_PATH=/path/to/subject_ft_sd15 PROMPTS_FILE=/path/to/prompts_and_classes.txt INSTANCE_ID=0 PROMPT_ID=0 DEVICE=cuda bash scripts/test.sh
```

`TARGET_CKPT_PATH` can be a Diffusers UNet folder, a training checkpoint folder with `pytorch_model.bin`, or a `model.pt` / `model_ema.pt` / `generator_ema.bin` file. Outputs go to `test_outputs/` (or `OUTDIR`). CLIP-I, CLIP-T and DINO metrics are computed with `evaluation/run_eval.sh`.

## 4) Optional: EMA and LR decay

The same stabilisers as in FSIG, **off by default**, read by `main/pipeline/train_sd.py`:

| Variable | Effect |
|---|---|
| `UNIDAD_EMA_DECAY=0.998` | fp32 EMA of the student UNet, updated after every generator step. `save()` also writes `generator_ema.bin`. |
| `UNIDAD_EMA_DEVICE=cuda` or `cpu` | Where the EMA copy lives (`cpu` saves about 3.4 GB of GPU memory). |
| `UNIDAD_EMA_EVAL=1` | Pause-time generation and metrics use the EMA weights. Set `0` to use the raw weights. |
| `UNIDAD_LR_DECAY_START=0.5`, `UNIDAD_LR_MIN_RATIO=0.1` | Constant, then cosine learning-rate decay (generator, fake teacher, target teacher). |

```bash
RUN_ROOT=/path/to/sdp_training GRAD_CKPT=--gradient_checkpointing \
UNIDAD_EMA_DECAY=0.998 UNIDAD_LR_DECAY_START=0.5 UNIDAD_LR_MIN_RATIO=0.1 \
bash scripts/train_test_stream.sh
# generate with the EMA weights:
TARGET_CKPT_PATH=/path/to/subject_ft_sd15/generator_ema.bin PROMPT="a prt cat in the jungle" bash scripts/test.sh
```

The SDP EMA and LR decay are new: they are unit-tested, but have not yet been run end to end on a GPU.
