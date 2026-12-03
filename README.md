# Beyond Uniform Distillation: Frequency-Aware, Uncertainty-Equalized, and Meta-Learned Latent Consistency Distillation

Official PyTorch / Kaggle Notebook implementation for:

> **Beyond Uniform Distillation: Comparing Error-Proportional, Uncertainty-Equalized, and Meta-Learned Timestep Weighting with Spectral Robustness for Few-Step Latent Consistency Models**  
> Rao Umair Ahmed — Department of Computer Science, Air University, Islamabad, Pakistan  
> Contact: `raoumair554@gmail.com`

---

## Overview

We conduct a controlled single-GPU (NVIDIA Tesla T4, 14.56 GB) study of parameter-efficient Latent Consistency Distillation (**LCM-LoRA**, 27.13M trainable parameters, 3.06% of the Stable Diffusion 1.5 U-Net) across **four timestep-weighting paradigms** paired with a zero-parameter **orthonormal 2D Haar wavelet spectral loss** and a **slope-matched Cauchy consistency loss** ($c=0.05$):

1. **Uniform ($w_b = 1.0$)** — Standard LCM-LoRA baseline.
2. **Error-Proportional ($w_b \propto \bar{e}_b^{+0.5}$)** — Upweights high-error timesteps.
3. **Uncertainty-Equalized ($w_b \propto \bar{e}_b^{-0.5}$)** — Downweights high-variance high-noise timesteps to equalize gradient scale.
4. **FO-MAML Bi-Level Gradient Alignment ($\psi \in \mathbb{R}^{10}$)** — Learns timestep bin weights directly via train-to-validation LoRA gradient cosine alignment $\langle \hat{g}_{\text{train}, b}, \hat{g}_{\text{val}} \rangle$.

### Key Discovery
Naive error-proportional weighting concentrates maximum weight ($1.71\times$) on high-noise bin $B_8$ ($t \approx 850$), degrading 4-step FID ($146.16$ vs.\ $141.84$). Starting from uniform weights, **FO-MAML independently discovers that $B_8$ exhibits the strongest negative validation-gradient conflict ($\cos = -0.02966$)** while low-noise bins $B_0$–$B_2$ exhibit the strongest positive alignment ($+0.01528$ to $+0.03673$)—converging to the same low-noise emphasis as **Uncertainty-Equalized Spectral LCD**, which achieves the best overall 4-step FID (**141.73**), best 8-step FID (**142.00**), and highest 4-step CLIP Score (**30.10**) at **13.4× speedup** over 50-step Stable Diffusion 1.5.

---

## Controlled Benchmark Results ($N=250$ Disjoint MS COCO `val2017`)

Evaluated at $512 \times 512$ on a single Tesla T4 (batch size 4, identical seeds and prompts across all 15 configurations):

| Model Configuration | Steps | CFG | FID ↓ | CLIP ↑ | LPIPS Div ↑ | Sharpness ↑ | Latency (s/img) ↓ | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Teacher DDIM (SD 1.5) | 50 | 7.5 | 140.90 | 30.96 | 0.6648 | 0.01647 | 8.345 | 1.0× |
| Teacher DDIM (SD 1.5) | 8 | 7.5 | 145.39 | 31.04 | 0.6506 | 0.01766 | 1.530 | 5.5× |
| Teacher DDIM (SD 1.5) | 4 | 7.5 | 189.77 | 29.10 | 0.6405 | 0.01726 | 0.879 | 9.5× |
| Baseline Uniform LCD (Huber) | 8 | 1.0 | 142.14 | 29.58 | 0.6584 | 0.01374 | 1.047 | 8.0× |
| Ablation A: Adaptive-Only ($+\tau$, Huber) | 8 | 1.0 | 145.63 | 29.50 | 0.6490 | 0.01171 | 1.072 | 7.8× |
| Ablation B: Spectral-Uniform (Haar/Cauchy) | 8 | 1.0 | 142.77 | 29.57 | 0.6468 | 0.01309 | 1.066 | 7.8× |
| Error-Proportional Spectral ($+\tau$, Haar/Cauchy) | 8 | 1.0 | 145.96 | 29.35 | **0.6645** | **0.01556** | 1.044 | 8.0× |
| **Uncertainty-Equalized Spectral ($-\tau$, Haar/Cauchy)** | 8 | 1.0 | **142.00** | 29.59 | 0.6530 | 0.01290 | 1.023 | 8.2× |
| **FO-MAML Meta-Learned Spectral ($\psi$, Haar/Cauchy)** | 8 | 1.0 | 142.64 | **29.90** | 0.6470 | 0.01467 | **1.020** | **8.2×** |
| Baseline Uniform LCD (Huber) | 4 | 1.0 | 141.84 | 29.90 | 0.6376 | 0.01782 | 0.641 | 13.0× |
| Ablation A: Adaptive-Only ($+\tau$, Huber) | 4 | 1.0 | 143.60 | 29.92 | 0.6337 | 0.01559 | 0.651 | 12.8× |
| Ablation B: Spectral-Uniform (Haar/Cauchy) | 4 | 1.0 | 141.84 | 29.85 | 0.6396 | 0.01706 | 0.651 | 12.8× |
| Error-Proportional Spectral ($+\tau$, Haar/Cauchy) | 4 | 1.0 | 146.16 | 29.83 | **0.6469** | **0.01994** | 0.640 | 13.0× |
| **Uncertainty-Equalized Spectral ($-\tau$, Haar/Cauchy)** | 4 | 1.0 | **141.73** | **30.10** | 0.6422 | 0.01708 | **0.624** | **13.4×** |
| **FO-MAML Meta-Learned Spectral ($\psi$, Haar/Cauchy)** | 4 | 1.0 | 143.09 | 30.03 | 0.6325 | 0.01885 | **0.624** | **13.4×** |

---

## Repository Structure

```text
.
├── notebook.ipynb                   # Complete 25-cell Kaggle research notebook (Stages A–I)
├── paper/
│   └── adaptive_lcd_paper.pdf       # Compiled IEEE-style manuscript
├── logs/
│   ├── environment_config.json      # Exact hardware, seeds, and package snapshot
│   ├── eval_results.json            # Raw 15-configuration measured metrics
│   └── final_15row_table.tex        # LaTeX results table
└── figures/
    ├── fig1_training_and_val_curves.png
    ├── fig4_qualitative_comparison.png
    ├── fig5_master_15row_comparison.png
    └── fig6_four_paradigm_weights_and_maml.png
