# <img src="3_Docs/Uni-DAD_pringles4.jpg" width="30" height="27" style="vertical-align:-4px;"> `Uni-DAD`: Unified Distillation and Adaptation of Diffusion Models for Few-step Few-shot Image Generation

> **Uni-DAD: Unified Distillation and Adaptation of Diffusion Models for Few-step Few-shot Image Generation**,
> Yara Bahram\*, Mélodie Desbos\*, Mohammadhadi Shateri, Eric Granger (\*Equal contribution),
> *CVPR 2026 ([arXiv 2511.18281](https://arxiv.org/abs/2511.18281))*  


Diffusion models are usually adapted for new domains and distilled for faster sampling in two separate stages. We ask: why not do both at once? `Uni-DAD` jointly adapts and distills in a single training pipeline, enabling fast generation on new domains without the design complexity and quality-diversity trade-offs of Distill→Adapt or Adapt→Distill.


🪧 [Poster](3_Docs/Uni-DAD_Poster_CVPR2026.pdf)
▶️ [Video](https://www.youtube.com/watch?v=WamLpyRq2LA)
📑 [Slides](3_Docs/Uni-DAD_Slides_CVPR2026.pdf)

### 📌 CVPR 2026

## Abstract

Diffusion models (DMs) produce high-quality images, yet their sampling remains costly when adapted to new domains. Distilled DMs are faster but typically remain confined within their teacher’s domain. Thus, fast and high-quality generation for novel domains relies on two-stage pipelines: Adapt-then-Distill or Distill-then-Adapt. However, both add design complexity and often degrade quality or diversity.
We introduce `Uni-DAD`, a single-stage pipeline that unifies DM distillation and adaptation. It couples two training signals: (i) a dual-domain distribution-matching distillation (DMD) objective that guides the student toward the distributions of the source teacher and a target teacher, and (ii) a multi-head generative adversarial network (GAN) loss that encourages target realism across multiple feature scales. The source domain distillation preserves diverse source knowledge, while the multi-head GAN stabilizes training and reduces overfitting, especially in few-shot regimes. The inclusion of a target teacher facilitates adaptation to more structurally distant domains.
We evaluate `Uni-DAD` on two comprehensive benchmarks for few-shot image generation (FSIG) and subject-driven personalization (SDP) using different diffusion backbones. It delivers better or comparable quality to state-of-the-art (SoTA) adaptation methods even with ≤4 sampling steps, and often surpasses two-stage pipelines in both quality and diversity.


<div align="center">
  <img src="3_Docs/Uni-DAD_teaser.png" alt="Uni-DAD teaser" height="500px">
</div>

## News

- 📅 **2026-03-17** — Updated the **arXiv** version with new SDP results. Check it out on [arXiv 2511.18281](https://arxiv.org/abs/2511.18281)!
- 🚀 **2026-03-17** — Created this **GitHub** repository and uploaded the first version of the FSIG code.
- ⚠️ **2026-03-17** — The current codebase is an initial release and has not yet been fully tested.
- 🚀 **2026-03-23** — Uploaded the first version of the SDP code.
- 🛠️ **2026-11-27** — Optional EMA, learning-rate decay, periodic evaluation and full resume for FSIG and SDP (all off by default). Fixed the SDP launch scripts (they exited with `unbound variable`), pinned `numpy<2` / `opencv-python<4.11` for PyTorch 2.0.1, and W&B now respects `WANDB_MODE`.
- 🤗 **2026-11-28** — Released FSIG weights for 10-shot [Babies](https://huggingface.co/elbahramino/uni-DAD-FSIG/tree/main/FSIG/babies) and [MetFaces](https://huggingface.co/elbahramino/uni-DAD-FSIG/tree/main/FSIG/metfaces) on [Hugging Face](https://huggingface.co/elbahramino/uni-DAD-FSIG).
- 🗂️ **2026-11-28** — Reorganized the documentation: one README per application ([FSIG](1_FSIG/README.md), [SDP](2_SDP/README.md)).
- 🔜 **Coming soon** — SDP weights (cat2, teapot).

## Table of Contents

- [Abstract](#abstract)
- [News](#news)
- [Released Weights](#released-weights)
- [Getting Started](#getting-started)
- [Repository Structure](#repository-structure)
- [Contact](#contact)
- [Citation](#citation)
- [Acknowledgments](#acknowledgments)

## Released Weights

Uni-DAD generators for few-shot image generation (10-shot, NFE = 3, with target teacher), on [Hugging Face](https://huggingface.co/elbahramino/uni-DAD-FSIG):

| Target domain (10-shot) | FID ↓ | Intra-LPIPS ↑ | Paper FID / Intra-LPIPS | Download | Notes |
|---|---|---|---|---|---|
| Babies | **46.03** | **0.436** | 45.09 / 0.46 | [pytorch_model.bin](https://huggingface.co/elbahramino/uni-DAD-FSIG/resolve/main/FSIG/babies/checkpoint_model_007000/pytorch_model.bin) (2.2 GB) · [folder](https://huggingface.co/elbahramino/uni-DAD-FSIG/tree/main/FSIG/babies) | generator EMA, iteration 7K |
| MetFaces | **58.93** | **0.372** | 58.13 / 0.36 | [pytorch_model.bin](https://huggingface.co/elbahramino/uni-DAD-FSIG/resolve/main/FSIG/metfaces/checkpoint_model_000000/pytorch_model.bin) (2.2 GB) · [folder](https://huggingface.co/elbahramino/uni-DAD-FSIG/tree/main/FSIG/metfaces) | average of the iteration 16K and 19K generators |

These were re-trained with this code on a single 48 GB GPU and evaluated with the paper protocol (5K samples, single evaluation). See the [model card](https://huggingface.co/elbahramino/uni-DAD-FSIG) for how each one was made. Sunglasses, Cats and the SDP subjects (cat2, teapot) are coming soon.

## Getting Started

The two applications have separate environments and instructions:

| Application | Backbone | Instructions |
|---|---|---|
| **Few-shot Image Generation (FSIG)** | Guided-DDPM, FFHQ 256×256 | [`1_FSIG/README.md`](1_FSIG/README.md) |
| **Subject-driven Personalization (SDP)** | SDv1.5 (DMD2-distilled) | [`2_SDP/README.md`](2_SDP/README.md) |

Each README covers the environment, weights, data, training (with a parallel streaming evaluator), testing, and the optional EMA / learning-rate decay.

## Repository Structure

```
.
├── 1_FSIG/          # Few-shot image generation (Guided-DDPM)  -> 1_FSIG/README.md
├── 2_SDP/           # Subject-driven personalization (SDv1.5)  -> 2_SDP/README.md
├── 3_Docs/          # Poster, slides, teaser and README assets
├── third_party/
│   └── dhariwal/    # Vendored guided-diffusion dependency for FSIG
└── README.md
```

## Contact

If you have any questions, please contact Yara Bahram at [yara.mohammadi-bahram@livia.etsmtl.ca](mailto:yara.mohammadi-bahram@livia.etsmtl.ca) and Mélodie Desbos at [melodie.desbos@livia.etsmtl.ca](mailto:melodie.desbos@livia.etsmtl.ca).

## Citation 

If you find `Uni-DAD` useful or relevant to your research, please kindly cite:

```bib
@InProceedings{Bahram_2026_CVPR,
    author    = {Bahram, Yara and Desbos, M{\'e}lodie and Shateri, Mohammadhadi and Granger, Eric},
    title     = {Uni-DAD: Unified Distillation and Adaptation of Diffusion Models for Few-step Few-shot Image Generation},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2026}
}
```

## Acknowledgments 

This work was done in collaboration while Yara Bahram and Mélodie Desbos were full-time students at LIVIA - ILLS - ETS. This research was supported by the Natural Sciences and Engineering Research Council of Canada, and the Digital Research Alliance of Canada.

Our code is largely built on [DMD2](https://github.com/tianweiy/DMD2), we thank them for their valuable contribution and great code. We additionally reuse the implementation of [Guided-DDPM](https://github.com/openai/guided-diffusion) in [dhariwal](third_party/dhariwal) folder. In Few-shot Image Generation using Guided-DDPM, we use the code by [CRDI](https://github.com/YuCao16/CRDI/tree/main) for Intra-LPIPS and [TTUR](https://github.com/bioinf-jku/TTUR) for FID calculation. In Subject-Driven Application, we use the dataset by [Dreambooth](https://huggingface.co/papers/2208.12242) and also initiate pipelines with Stable Diffusion SDv1.5 from [Diffusers](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5).
