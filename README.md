# High-Noise Gradient Conflict in Few-Step Latent Consistency Distillation

Official PyTorch / Kaggle Notebook implementation for:

> **High-Noise Gradient Conflict in Few-Step Latent Consistency Distillation: A Controlled Study of Timestep Weighting and Spectral Robustness**  
> **Rao Umair Ahmed\*, Muhammad Fahad, and Maaz Zulfiqar**  
> Department of Computer Science, Air University, Islamabad, Pakistan  
> \*Corresponding author: `raoumair554@gmail.com`

---

## Overview

We conduct a strictly controlled single-GPU (NVIDIA Tesla T4, 14.56 GB) study of parameter-efficient Latent Consistency Distillation (**LCM-LoRA**, 27.13M trainable parameters, 3.06% of the Stable Diffusion 1.5 U-Net) across **five timestep-weighting paradigms** paired with a zero-parameter **orthonormal 2D Haar wavelet spectral loss** and a **slope-matched Cauchy consistency loss** ($c=0.05$):

1. **Uniform ($w_b = 1.0$)** — Standard LCM-LoRA baseline.
2. **Error-Proportional ($w_b \propto \bar{e}_b^{+0.5}$)** — Upweights high-error timesteps.
3. **Inverse-Error Timestep Weighting (IETW, $w_b \propto \bar{e}_b^{-0.5}$)** — Downweights high-error timesteps using EMA error as an empirical proxy.
4. **Validation-Gradient-Aligned Adaptive Timestep Weighting (VGA-ATW, $\psi \in \mathbb{R}^{10}$)** — Updates timestep weights via per-bin train-to-validation LoRA gradient cosine alignment $\langle \hat{g}_{\text{train}, b}, \hat{g}_{\text{val}} \rangle$.
5. **Min-SNR ($\gamma=5$, ICCV 2023)** — Static $x_0$-prediction SNR schedule strongly suppressing high-noise bins ($B_8 = 0.017, B_9 = 0.006$).

### Key Discovery
Direct validation-gradient probing (**VGA-ATW**) reveals that high-noise bin $B_8$ ($t \approx 850$) carries the largest raw error ($0.0763$) yet exerts the strongest **negative gradient conflict ($\cos = -0.02966$)** against validation generalization, whereas low-noise bins $B_0$–$B_2$ ($t \approx 50\text{--}250$) drive the strongest positive transfer ($+0.01528$ to $+0.03673$). Suppressing high-noise timesteps monotonically improves 4-step FID and CLIP on $N=1{,}000$ disjoint MS COCO `val2017` prompts and cuts 3-seed FID variance by **3.2–3.7×** at **14.7× speedup** over 50-step Stable Diffusion 1.5.

---

## 1. Primary 4-Step Benchmark ($N = 1{,}000$ Disjoint MS COCO `val2017`, `seed=42`)

Evaluated at $512 \times 512$ on a single Tesla T4 (`batch_size=4`, synchronized end-to-end timing including CLIP encoding, denoising, and VAE decoding):

| 4-Step Model ($N=1{,}000$ Disjoint COCO) | CFG | FID ↓ | CLIP (95% CI) ↑ | Wilcoxon $p$ vs. Base | Sharpness ↑ | Latency (s/img) ↓ | Speedup vs. T-50 / T-4 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Teacher DDIM (4 steps) | 7.5 | 98.08 | 29.23 ± 0.20 | $3.60 \times 10^{-18}$ | 0.01733 | 0.755 | 11.1× / 1.00× |
| Baseline Uniform LCD (Huber) | 1.0 | 68.29 | 30.29 ± 0.19 | ref | 0.02028 | 0.566 | 14.7× / 1.33× |
| Spectral-Uniform (Haar/Cauchy) | 1.0 | 70.11 | 30.32 ± 0.19 | $6.50 \times 10^{-1}$ | 0.01848 | 0.566 | 14.7× / 1.33× |
| Error-Proportional Spectral ($+\tau$) | 1.0 | 72.63 | 30.43 ± 0.18 | $2.29 \times 10^{-2}$ | **0.02225** | **0.565** | 14.8× / 1.34× |
| Inverse-Error Spectral (IETW, $-\tau$) | 1.0 | 68.36 | 30.48 ± 0.19 | $1.63 \times 10^{-3}$ | 0.01891 | 0.566 | 14.7× / 1.33× |
| Val-Grad-Aligned (VGA-ATW, $\psi$) | 1.0 | 68.16 | 30.60 ± 0.18 | $2.83 \times 10^{-7}$ | 0.02065 | 0.566 | 14.7× / 1.33× |
| **Min-SNR ($\gamma=5$, Huber)** | 1.0 | **66.54** | **30.73 ± 0.18** | **$7.96 \times 10^{-10}$** | 0.02075 | 0.566 | 14.7× / 1.33× |
| **Min-SNR ($\gamma=5$) + Haar/Cauchy** | 1.0 | 67.22 | **30.73 ± 0.19** | $3.32 \times 10^{-9}$ | 0.02179 | 0.566 | 14.7× / 1.33× |

---

## 2. Multi-Seed Replication (3 Independent Seeds `{42, 102, 202}`, $N = 1{,}000$)

| Method (4-Step, 3 Independent Seeds) | Seeds | FID (Mean ± SD) ↓ | CLIP (Mean ± SD) ↑ | Sharpness (Mean ± SD) ↑ | FID SD Reduction |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline Uniform LCD (Huber) | 3 | 68.87 ± 0.89 | 30.32 ± 0.02 | 0.01825 ± 0.00183 | 1.0× (ref) |
| **Min-SNR ($\gamma=5$, Huber)** | 3 | **66.79 ± 0.24** | 30.75 ± 0.09 | 0.02105 ± 0.00042 | **3.7×** |
| **Min-SNR ($\gamma=5$) + Haar/Cauchy** | 3 | 67.02 ± 0.28 | **30.76 ± 0.03** | **0.02126 ± 0.00077** | 3.2× |

---

## Repository Structure

```text
.
├── notebook.ipynb                         # Complete 30-cell Kaggle research notebook
├── paper/
│   └── Final_Publication_Manuscript.pdf   # Compiled 7-page IEEE-style manuscript
├── logs/
│   ├── environment_config.json            # Exact hardware, seeds, and package snapshot
│   ├── eval_results.json                  # Auxiliary N=250 8-step & 4-step LPIPS/FID logs
│   ├── eval_1000_results.json             # Primary N=1,000 benchmark metrics
│   └── multiseed_1000_results.json        # 3-seed {42, 102, 202} replication metrics
└── figures/
    ├── fig1_training_and_val_curves.png
    ├── fig4_qualitative_comparison.png
    ├── fig5_master_15row_comparison.png
    └── fig6_four_paradigm_weights_and_maml.png
```
## Reproducing on Kaggle
Upload notebook.ipynb to Kaggle Notebooks with a Tesla T4 GPU and Internet ON.

Attach MS COCO 2017 (awsaf49/coco-2017-dataset) and enable Persistence → Files only.

Run Cells 1–30 sequentially (tested on PyTorch 2.11.0+cu130, Diffusers 0.42.0, Transformers 5.20.2, PEFT 0.21.2, and pip install --no-deps lpips).

## Citation
@misc{ahmed2026highnoise,
  title  = {High-Noise Gradient Conflict in Few-Step Latent Consistency Distillation: A Controlled Study of Timestep Weighting and Spectral Robustness},
  author = {Rao Umair Ahmed and Muhammad Fahad and Maaz Zulfiqar},
  year   = {2026},
  note   = {Department of Computer Science, Air University, Islamabad}
}
