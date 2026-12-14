# Physics-Informed 2D CNN & Global Co-Refinement for Real-Time XRR (`R(q, t)`)

[![CI](https://github.com/DavidMarecek2/XRR-model-based-CNN/actions/workflows/ci.yml/badge.svg)](https://github.com/DavidMarecek2/XRR-model-based-CNN/actions/workflows/ci.yml)
[![Publication DOI](https://img.shields.io/badge/J.%20Appl.%20Cryst.-10.1107%2FS1600576722008056-blue)](https://doi.org/10.1107/S1600576722008056)
[![Open Access PMC](https://img.shields.io/badge/PMC-PMC9533750-blue)](https://pmc.ncbi.nlm.nih.gov/articles/PMC9533750/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)

Physics-informed kinetic growth modeling, 2D convolutional neural network (CNN) surrogate inference, and global differential-evolution co-refinement (`refnx`) for time-dependent *in-situ* X-ray reflectivity **$R(q, t)$**, accompanying the open-access publication:

> **Faster and lower-dose X-ray reflectivity measurements enabled by physics-informed modeling and artificial intelligence co-refinement**
> D. Mareček *(D. Schumi-Mareček)*, J. Oberreiter, A. Nelson, and S. Kowarik
> *Journal of Applied Crystallography* **55**(5), 1305–1313 (2022)
> [Paper (DOI: 10.1107/S1600576722008056)](https://doi.org/10.1107/S1600576722008056) · [Open Access Full Text (PMC9533750)](https://pmc.ncbi.nlm.nih.gov/articles/PMC9533750/)

---

## Key Highlights

- **Physics-Informed Dimensionality Compression (`>240 → 10` Parameters):** Instead of fitting thickness, roughness, and SLD independently at every time step, real-space thin-film evolution is constrained to solutions of a coupled **35-monolayer Trofimov kinetic ODE growth model** parameterized by **10 global physical parameters** $(G_1, G_2, G_3, G_4, a, b, c, d, f/g, \text{SLD})$.
- **Milliseconds vs. Minutes/Hours (`~55 ms` 2D CNN Inference):** A 4-block VGG-inspired 2D CNN ingests the complete space-time reflectivity map $R(q, t) \in \mathbb{R}^{80 \times 109 \times 1}$ at once, delivering real-time online parameter extraction in **~55 ms** compared with **~30 min** for global differential-evolution co-refinement (`refnx`) and **hours** for manual per-curve fitting (`Parratt32`).
- **7–11× Sparse Sampling Reduction:** Accurately reconstructs film thickness, SLD, and layer-by-layer roughness oscillations from as few as **200 total $(q, t)$ data points** across 80 scans (~2–3 points per curve, vs. 1,700–2,200 points required by independent curve fits).
- **200–3,000× Photon-Dose & Integration-Time Reduction:** Retrained under Poisson photon shot-noise statistics, the CNN recovers accurate film growth scenarios down to **$C \approx 30\text{–}300$ counts** at the total-reflection edge (up to **50,000×** lower flux for SLD), enabling beam-damage-free synchrotron studies and real-time laboratory XRR.
- **Modular Python Architecture + Full Paper Compatibility:** Organized into a clean, typed `xrr_cnn` package ([`src/xrr_cnn/`](./src/xrr_cnn)) with automated `pytest` tests and CI, while preserving every original script, model checkpoint, dataset, and Step 0–8 notebook referenced by the publication.

---

## Methodology & Publication Results

### 1. Physics-Informed 2D CNN & Kinetic Growth Loop (Figure 1)

![Figure 1 — CNN architecture and physics-informed layer-by-layer growth loop](./assets/fig1_cnn_growth_workflow.jpg)

*Figure 1 (Mareček et al., J. Appl. Cryst. 2022, CC BY 4.0):* From a 2D space-time reflectivity map $R(q, t)$, a VGG-inspired 2D CNN predicts 10 parameters of a coupled rate-equation layer-by-layer growth model (monolayer coverages $\theta_n(t)$, thickness $d(t)$, and oscillating surface roughness $\sigma(t)$). Forward optical transfer-matrix simulation closes the loop both for synthetic training-set generation ($25,000$ clean maps, $120,000$ sparse-dropout maps, $500,000$ Poisson shot-noise maps) and physical reconstruction.

---

### 2. Real-Time ESRF Synchrotron Validation — DIP Growth on $\mathrm{Si/SiO_2}$ at 403 K (Figures 2 & 3)

| Space-Time $R(q, t)$ Reconstruction (Figure 2) | Real-Space Growth Scenarios: Full, Sparse & Noisy (Figure 3) |
|---|---|
| ![Figure 2 — Experimental vs CNN, Parratt32, and refnx R(q,t)](./assets/fig2_rqt_comparison.jpg) | ![Figure 3 — Thickness, SLD, and Roughness across regimes](./assets/fig3_growth_scenarios.jpg) |

- **Figure 2:** Real-time organic molecular beam deposition of **diindenoperylene (DIP)** at $403\text{ K}$ measured at **ESRF beamline ID10B** ($\lambda = 0.903\text{ Å}$). Both $R_{\text{CNN}}(q, t)$ ($\chi^2 = 5.0$, **b**) and `refnx` global co-refinement ($\chi^2 = 9.2$, **d**) capture Kiessig fringe positions and high-$q$ roughness damping while filtering out spurious experimental glitches overfit by manual curve-by-curve fits (**a, c**, red circle).
- **Figure 3:** Extracted thickness $d(t)$, SLD, and layer-by-layer roughness $\sigma(t)$ for (**a–c**) the full dataset, (**d–f**) **200 randomly sampled points**, and (**g–i**) extreme shot noise (**$C = 300$ counts** for CNN, **$C = 1,000$** for co-refinement).

---

### 3. Quantitative Speedup & Low-Dose Limits (Figure 4 & Table 1)

![Figure 4 — MAE degradation under sparse sampling and photon shot noise](./assets/fig4_sparse_noise_mae.jpg)

| Method | Inference / Fit Time | Sparse Sampling Min. Points ($d$ / SLD / $\sigma$) | Low-Dose Min. Edge Counts $C$ ($d$ / SLD / $\sigma$) |
|---|---|---|---|
| **Benchmark: Independent Curve Fit** | Hours (manual) / batch | `1,700` / `1,700` / `2,200` (1×) | $10^5$ / $10^5$ / $5 \times 10^5$ (1×) |
| **Growth-Model Co-Refinement (`refnx`)** | ~30 min | `200` (**8×**) / `200` (**8×**) / `200` (**11×**) | `300` (**300×**) / `500` (**200×**) / `1,000` (**500×**) |
| **Physics-Informed 2D CNN** | **~55 ms** | `240` (**7×**) / `200` (**8×**) / `200` (**11×**) | **`30` (3,000×)** / `500` (**200×**) / **`10`* / `1,000` (200×+)** |

*\*From Table 1 & Fig. 4 of Mareček et al. (2022).*

---

## Repository Architecture

All original notebooks, scripts, datasets, and pre-trained models from the publication remain in their exact paths. Logic shared between notebooks lives once in the typed `xrr_cnn` package in [`src/xrr_cnn/`](./src/xrr_cnn); the notebooks only orchestrate and visualize, and the original top-level scripts are thin wrappers around the package.

```text
XRR-model-based-CNN/
├── src/xrr_cnn/                    # Typed Python package (mypy-checked, ships py.typed)
│   ├── constants.py                # Grids, parameter names & bounds, Si/SiO2 substrate optics
│   ├── paths.py                    # Locations of datasets and published CNN checkpoints
│   ├── growth_model.py             # GrowthParameters, Trofimov rate equations, d(t) and σ(t)
│   ├── reflectivity.py             # Vectorized Abelès transfer-matrix R(q) and R(q, t) simulation
│   ├── preprocessing.py            # Log/label scaling, sparse dropout, Poisson shot noise, DIP loader
│   ├── augmentation.py             # Sparse & noisy training batches shared by Steps 2-5
│   ├── models.py                   # VGG-style 2D CNN, staged training, batched physics-decoded inference
│   ├── corefinement.py             # refnx global objective coupled to the growth model + DE optimizer
│   ├── metrics.py                  # Log-χ² and MAE against the manual Parratt32 fits
│   ├── plotting.py                 # R(q, t) panels, growth scenarios & ensembles, training curves
│   └── config.py                   # INI config & min-max label scaling of the original scripts
├── tests/                          # Unit tests (Fresnel limit, augmentation, scaling) & integration tests
│   ├── test_growth_and_reflectivity.py
│   └── test_cnn_and_corefinement.py
├── conv_models/                    # Published pre-trained 2D CNN checkpoints
│   ├── 20211021_exp_adagrad/       # Baseline CNN trained on clean synthetic R(q, t)
│   ├── 20211109_drop_adam2.h5      # CNN fine-tuned for sparse (q, t) sampling (0–99.9% dropout)
│   └── 20220123_Noise_adagrad10/   # CNN fine-tuned across Poisson photon shot-noise regimes
├── ExperimentalData/               # Real-time ESRF ID10B DIP (403 K) R(q, t) & Parratt32 fits
├── Training data/                  # 50-example demonstration R(q, t) & 10-parameter label subset
├── Training data generation/       # Step 0 notebook (+ copies of the legacy script wrappers)
├── Growth model co-refinement/     # Co-ref_model.ipynb (refnx global differential evolution)
├── reflectivity.py                 # Legacy wrapper → xrr_cnn.reflectivity
├── data_handling.py                # Legacy wrapper → xrr_cnn.reflectivity / xrr_cnn.config
├── config_loader.py                # Legacy wrapper → xrr_cnn.config
├── Generator.py                    # 3D R(q, d) thickness-sweep script
├── assets/                         # Original CC BY 4.0 publication figures (Figures 1–4)
├── pyproject.toml                  # Package metadata, extras, pytest, Ruff & mypy configuration
├── requirements.txt                # Verified Python 3.10 TensorFlow + refnx dependencies
├── environment.yml                 # Conda environment specification
├── CITATION.cff                    # Machine-readable citation metadata
└── LICENSE                         # MIT (code) + CC BY 4.0 notice (datasets & publication figures)
```

---

## Step-by-Step Notebook Guide (Paper & ESI Workflow)

All 10 notebooks are pre-executed with inline figures. Each one is a short narrative on top of the `xrr_cnn` package (no logic is duplicated between notebooks):

| Step | Notebook | Role & Publication Mapping |
|---|---|---|
| **Step 0** | [`Training data generation/Data generation for the CNN.ipynb`](<./Training data generation/Data generation for the CNN.ipynb>) | *(Optional)* Samples 10-parameter Trofimov growth trajectories and forward-simulates synthetic $R(q, t)$ surfaces (**Fig. 1**). |
| **Step 1** | [`Training of the CNN.ipynb`](<./Training of the CNN.ipynb>) | Normalizes `Training data/`, builds the VGG-inspired 2D CNN (`(80, 109, 1) → 10`, **Fig. 1**) and runs the training loop on the 50-map demo subset (workflow demonstration only). |
| **Step 2** | [`Implementation of sparse sampling.ipynb`](<./Implementation of sparse sampling.ipynb>) | Applies random $(q, t)$ dropout to the demo maps and saves the sparse training batch (`training_data_Drop.npy`). |
| **Step 3** | [`Training of the CNN on sparsely sampled data.ipynb`](<./Training of the CNN on sparsely sampled data.ipynb>) | Fine-tunes the baseline CNN on sparse $R(q, t)$ maps via two-stage `Adam → Adagrad` optimization. |
| **Step 4** | [`Implementation of noise.ipynb`](<./Implementation of noise.ipynb>) | Simulates Poisson photon counting $I \sim \mathrm{Poisson}(C \cdot R)/C$ and saves the noisy training batch (`training_data_Noise.npy`). |
| **Step 5** | [`Training of the CNN on noisy data.ipynb`](<./Training of the CNN on noisy data.ipynb>) | Fine-tunes the baseline CNN on shot-noise-corrupted $R(q, t)$ maps via `Adam → Adagrad`. |
| **Step 6** | [`CNN prediction.ipynb`](<./CNN prediction.ipynb>) | Evaluates `20211021_exp_adagrad` on experimental ESRF DIP (403 K) data and compares $d(t), \sigma(t), R_{\text{CNN}}(q,t)$ against manual fits (**Figs. 2a–b, 3a–c**). |
| **Step 7** | [`CNN prediction from sparsely sampled data.ipynb`](<./CNN prediction from sparsely sampled data.ipynb>) | Reconstructs DIP growth from 80% omitted and 200-point (97.7% omitted) experimental subsets (**Figs. 3d–f, 4a–c**). |
| **Step 8** | [`CNN prediction from noisy data.ipynb`](<./CNN prediction from noisy data.ipynb>) | Reconstructs DIP growth under Poisson shot noise down to $C = 300$ counts at the critical edge (**Figs. 3g–i, 4d–f**). |
| **Co-Refinement** | [`Growth model co-refinement/Co-ref_model.ipynb`](<./Growth model co-refinement/Co-ref_model.ipynb>) | Global 80-scan differential-evolution co-refinement in `refnx` coupled to the Trofimov ODE solver (**Figs. 2d, 3, 4**). |

---

## Installation

### Option A: Full Environment (`pip` + Python 3.10 — Recommended)

```bash
python3.10 -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
# .\.venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt
pip install --no-deps -e .
```

### Option B: Conda

```bash
conda env create -f environment.yml
conda activate xrr-model-based-cnn
pip install --no-deps -e .
```

### Option C: Lightweight Physics & Co-Refinement Package (Python 3.10–3.12+, No TensorFlow)

```bash
pip install -e ".[corefinement,dev]"
```

---

## Python Package Quick Start (`xrr_cnn`)

```python
from xrr_cnn import (
    BASELINE_CNN_PATH,
    apply_sparse_dropout,
    evaluate_against_manual_fit,
    load_experimental_dip_dataset,
    load_pretrained_cnn,
    predict_growth_ensemble,
    predict_growth_from_rqt,
)

# 1. Experimental ESRF ID10B DIP (403 K) R(q, t) map with the manual Parratt32 reference fits
dataset = load_experimental_dip_dataset()

# 2. Predict the 10 growth parameters and decode d(t), sigma(t) and R_CNN(q, t)
cnn = load_pretrained_cnn(BASELINE_CNN_PATH)
prediction = predict_growth_from_rqt(cnn, dataset.reflectivity_norm)
metrics = evaluate_against_manual_fit(prediction, dataset)
print(f"SLD: {prediction.parameters.sld_1e6_inv_a2:.2f} x 1e-6 A^-2")
print(f"Thickness MAE vs. manual fit: {metrics.thickness_mae_angstrom:.1f} A")

# 3. Uncertainty from 15 random masks keeping only 200 of the 8,720 (q, t) points (one batched call)
masks = [apply_sparse_dropout(dataset.reflectivity_norm, 1 - 200 / 8720, seed=k) for k in range(15)]
ensemble = predict_growth_ensemble(cnn, masks)
```

### Quality Checks

```bash
ruff format --check .   # formatting (package, scripts, notebooks)
ruff check .            # linting
mypy                    # static typing of src/xrr_cnn
pytest -v               # unit & integration tests
```

---

## Citation

If you use this code, pre-trained models, or datasets, please cite:

```bibtex
@article{Marecek2022,
  author  = {Mare{\v{c}}ek, David and Oberreiter, Julian and Nelson, Andrew and Kowarik, Stefan},
  title   = {Faster and lower-dose {X}-ray reflectivity measurements enabled by physics-informed modeling and artificial intelligence co-refinement},
  journal = {Journal of Applied Crystallography},
  year    = {2022},
  volume  = {55},
  number  = {5},
  pages   = {1305--1313},
  doi     = {10.1107/S1600576722008056}
}
```

---

## License

- **Source code:** [MIT License](./LICENSE)
- **Experimental datasets, pre-trained weights & publication figures:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) ([*J. Appl. Cryst.* **55**, 1305–1313 (2022)](https://doi.org/10.1107/S1600576722008056))

