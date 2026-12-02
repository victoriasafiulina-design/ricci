 Ollivier–Ricci Curvature and Flow in Single- and Two-Channel ECG Visibility Graphs Prior to Atrial Fibrillation

[![License: MIT](https://shields.io)](LICENSE)
[![Python 3.9+](https://shields.io)](https://python.org)
[![Data: PhysioNet ODC-By 1.0](https://shields.io)](https://doi.org)

Official repository containing the source code for the paper:  
M.A. Gonotkov, V.F. Safiulina.** *Ollivier–Ricci Curvature and Flow in Single- and Two-Channel ECG Visibility Graphs Prior to Atrial Fibrillation* (2026).



## 📋 Overview

This repository implements the complete computational pipeline required to reproduce all calculations, statistical tables, and high-resolution figures presented in the study. The script performs the following steps:
1. Data Acquisition:** Automatic downloading and extraction of ECG recordings from the PhysioNet repository.
2. Signal Preprocessing:** Zero-phase 3rd-order Butterworth bandpass filtering (`0.5–40 Hz`), downsampling, and z-score normalization.
3. Visibility Graph Construction:** Building Natural Visibility Graphs (NVG) for:
   - Single-channel (`1-ch`) and aggregated two-channel (`2-ch`) 5-second ECG segments (`64 Hz`, visibility horizon $\Delta t \le 1\text{ s}$ / `64` samples);
   - Interbeat (`RR`) interval time series over a 5-minute pre-onset window;
   - 5-second ventricular-cancelled atrial residuals (`32 Hz`) obtained by subtracting the median QRS-T beat template.
4. Discrete Differential Geometry:** Computing edge-based Ollivier–Ricci curvature (via entropically regularized optimal transport / Sinkhorn algorithm) and simulating normalized discrete Ricci flow (`5` iterations, $\varepsilon = 0.1$).
5. Classical HRV Analysis:** Calculating standard time- and frequency-domain heart rate variability indices (`SDNN`, `RMSSD`, `LF/HF`) over 5-minute segments.
6. Noise Robustness Benchmark:** Evaluating metric stability under Additive White Gaussian Noise (`AWGN`, $\text{SNR} = 10\text{ dB}$).
7. Statistical Analysis & Visualization:** Running paired Wilcoxon signed-rank tests and exporting publication-ready figures (`600 DPI`).

---

## 📊 Dataset (PhysioNet)

The analysis uses 25 paired two-lead ECG recordings (`p01`–`p50`, `128 Hz` sampling rate, `30 min` duration) from the **PAF Prediction Challenge Database (`afpdb`, v1.0.0):
Normal Group (`N`):** Odd-numbered records (`p01, p03, ..., p49`) representing stable sinus rhythm distant from any arrhythmic event.
Pre-AF Group (`P`):** Even-numbered records (`p02, p04, ..., p50`) recorded immediately prior to paroxysmal atrial fibrillation onset.

> *Note: Raw ECG data files are **not** included in this repository. They are publicly distributed via PhysioNet under the **Open Data Commons Attribution License v1.0 (ODC-By 1.0)** (DOI: [10.13026/C20W28](https://doi.org)).

 Data Loading Options:
Automatic Download:** If no local archive is detected, the script automatically downloads records `p01`–`p50` into `./afpdb_data` via the `wfdb` package.
Local Archive:** If you already have `paf-prediction-challenge-database-1.0.0.zip`, place it in the project root directory and the script will extract it automatically.

---

 ⚙️ Installation & Usage

 1. Clone the repository
```bash
git clone https://github.com<your_username>/<repository_name>.git
cd <repository_name>
```

### 2. Install dependencies
Python 3.9+ is recommended. Install the required libraries (the script also checks for `wfdb` at runtime and installs it if missing):
```bash
pip install numpy scipy networkx matplotlib wfdb
```

### 3. Run the pipeline
(Replace `main.py` with your actual script filename)
```bash
python main.py
```

---

## 📁 Outputs

Upon completion, the script produces:
1. Console Summary: Prints Table 1 (Visibility Graph invariants and HRV metrics) and Table 2 (`AWGN` robustness at `SNR = 10 dB`) reported as $\text{Median } [Q_1; Q_3]$.
2. Figures (`./figures/`, 600 DPI PNG):**
   `figures/fig1.png` — Normalized 5-second two-lead ECG traces (`p01` vs. `p02`) and distributions of negatively curved edges $P(\kappa < 0)$ in `1-ch` and `2-ch` visibility graphs.
    `figures/fig2.png` — Clean vs. noisy (`SNR = 10 dB`) atrial residual signal (`p02`) and relative median shifts for $\langle\kappa\rangle_P$ and `RMSSD`.
   `figures/table1.png` — Rendered image of Table 1.
   `figures/table2.png` — Rendered image of Table 2.

---

## 📝 Citation

If you use this code in your research, please cite our paper and the underlying PhysioNet dataset:

**Article:**
> Gonotkov, M. A., & Safiulina, V. F. (2026). Ollivier–Ricci Curvature and Flow in Single- and Two-Channel ECG Visibility Graphs Prior to Atrial Fibrillation.

Dataset:> Goldberger, A., Amaral, L., Glass, L., Hausdorff, J., Ivanov, P. C., Mark, R., ... & Stanley, H. E. (2000). PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals. *Circulation* [Online], 101(23), pp. e215–e220. DOI: [10.13026/C20W28](https://doi.org).

---

## 🏛 Funding & Contact

Affiliation:** Institute of Physiology of Komi Science Centre of the Ural Branch of the Russian Academy of Sciences (IPhys FRC Komi SC UB RAS), Syktyvkar, Russia.
Funding:** This work was supported by the State Assignment *"Mechanism of Formation of Electrical Heterogeneity at Different Levels of Heart Organization" (`FUUU-2022-0068`, 2022–2026, No. `122040100036-3`).
Corresponding Author:** Victoria F. Safiulina — [Victoria.Safiulina@gmail.com](mailto:Victoria.Safiulina@gmail.com)
