# SAAA: A Closed-Form Subspace-Aware Attack Against Metric-Based Robust Aggregation

Official PyTorch implementation of the paper **"SAAA: A Closed-Form Subspace-Aware Attack Against Metric-Based Robust Aggregation"** (under review at *IEEE Transactions on Dependable and Secure Computing (TDSC)*).

This repository provides the modular federated learning benchmark used in the paper to evaluate **SAAA** and baseline poisoning attacks against metric-based, spectral, clustering, frequency-domain, and multi-metric robust aggregation rules.

## 1. Installation

### Prerequisites
- Python **3.9+**
- PyTorch with CUDA support (recommended for 100-client CIFAR-10 / FMNIST / MNIST runs; CPU fallback is supported automatically)

### Setup
```bash
git clone https://github.com/ShineTheSky/SAAA.git
cd SAAA

# (Optional) Create an isolated virtual environment
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
.venv\Scripts\Activate.ps1

# Install PyTorch matching your CUDA toolkit first if needed:
# https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

> **Dataset auto-download:** `torchvision` automatically downloads MNIST, Fashion-MNIST, and CIFAR-10 into `./data/` on the first run.

---

## 2. Quick Start

All experiment settings are centralized in `saaa/config.py`. With the default configuration (CIFAR-10, `n = 100`, `m/n = 0.2`, `T = 50`, `SAAA(IC)` across the 8 main-paper defenses), launch training via:

```bash
python -m saaa.experiment
```

Results (per-round test accuracy and attack success rate, ASR) are appended in CSV format to `fl_robustness_results.txt`.

---

## 3. Repository Structure

```text
SAAA/
├── requirements.txt             # Python dependencies
├── README.md                    # Documentation & reproduction guide
└── saaa/
    ├── _runtime.py              # Deterministic random seed setup (SEED = 42)
    ├── config.py                # Centralized experiment & attack configuration
    ├── data.py                  # IID / Dirichlet Non-IID splits & attacker reference set D_c
    ├── models.py                # SimpleCNN architectures for MNIST, FMNIST, and CIFAR-10
    ├── updates.py               # Update flattening, unflattening, and pairwise distances
    ├── training.py              # FL training loop, defense dispatch, and per-round evaluation
    ├── experiment.py            # Entry point sweeping datasets, Non-IID levels, attacks, and defenses
    ├── attacks/
    │   ├── __init__.py          # Unified gradient-attack dispatcher
    │   ├── labelflip.py         # Label-flipping (LF) data poisoning
    │   ├── lie.py               # Little Is Enough (LIE) attack
    │   ├── sine.py              # Sine baseline attack
    │   └── saaa.py              # SAAA(IC) and SAAA(FC) closed-form subspace-aware attacks
    └── defenses/
        ├── fedavg.py            # FedAvg (FA)
        ├── multikrum.py         # MultiKrum (MK)
        ├── fltrust.py           # FLTrust (FT)
        ├── dnc.py               # Divide-and-Conquer (DnC)
        ├── romoa.py             # Romoa (RM)
        ├── shieldfl.py          # ShieldFL (SFL)
        ├── trimmed_mean.py      # Coordinate-wise Trimmed-Mean (TM)
        ├── fltc.py              # FLTC
        ├── flame.py             # FLAME (Appendix B)
        ├── freqfed.py           # FreqFed (Appendix B)
        └── mesas.py             # MESAS (Appendix B)
```

---

## 4. Supported Datasets, Attacks, and Defenses

### Datasets (`DataSet_Names`)
| Config Key | Dataset | Model (`saaa/models.py`) |
|---|---|---|
| `'mnist'` | MNIST | `SimpleCNN_Mnist` |
| `'fmnist'` | Fashion-MNIST | `SimpleCNN_FMnist` |
| `'cifar10'` | CIFAR-10 | `SimpleCNN_Cifar` |

### Attacks (`ATTACK_METHODS`)
| Config Key | Paper Name | Module | Description |
|---|---|---|---|
| `'none'` | Benign | — | No attack baseline |
| `'labelflip'` | LF | `saaa/attacks/labelflip.py` | Label-flipping data poisoning |
| `'lie'` | LIE | `saaa/attacks/lie.py` | Little Is Enough (Baruch et al.) |
| `'sine'` | Sine | `saaa/attacks/sine.py` | Cosine-constrained optimization attack |
| `'SAAA'` | **SAAA(IC)** | `saaa/attacks/saaa.py` | **Ours (Incomplete Knowledge)** — uses attacker reference set $\mathcal{D}_c$ |
| `'SAAA_FC'` | **SAAA(FC)** | `saaa/attacks/saaa.py` | **Ours (Full Knowledge)** — aligns to the all-client mean update $\bar{g}_b$ |

### Defenses (`defense_methods`) — All 11 Paper Defenses
| Config Key | Paper Abbr. | Paper Section | Module |
|---|---|---|---|
| `'fedavg'` | FA | Main (Tables II–III) | `saaa/defenses/fedavg.py` |
| `'multikrum'` | MK | Main (Tables II–III) | `saaa/defenses/multikrum.py` |
| `'fltrust'` | FT | Main (Tables II–III) | `saaa/defenses/fltrust.py` |
| `'DnC'` | DNC | Main (Tables II–III) | `saaa/defenses/dnc.py` |
| `'Romoa'` | RM | Main (Tables II–III) | `saaa/defenses/romoa.py` |
| `'shieldfl'` | SFL | Main (Tables II–III) | `saaa/defenses/shieldfl.py` |
| `'trimmed-mean'` | TM | Main (Tables II–III) | `saaa/defenses/trimmed_mean.py` |
| `'fltc'` | FLTC | Main (Tables II–III) | `saaa/defenses/fltc.py` |
| `'flame'` | FLAME | Appendix B | `saaa/defenses/flame.py` |
| `'freqfed'` | FreqFed | Appendix B | `saaa/defenses/freqfed.py` |
| `'mesas'` | MESAS | Appendix B | `saaa/defenses/mesas.py` |

> Defense names in `defense_methods` are matched case-insensitively (`'sheildfl'` is also accepted as an alias for `'shieldfl'`).

---

## 5. Default Parameters & Paper Mapping

`saaa/config.py` ships with the main experimental settings from Section VI-A of the paper:

| Paper Symbol | Meaning | `saaa/config.py` Key | Default Value |
|---|---|---|---|
| $n$ | Total clients | `N_CLIENTS` | `100` |
| $m / n$ | Malicious client fraction | `P_FRACs` | `[0.2]` (paper also tests `0.1`, `0.4`) |
| $T$ | Communication rounds | `N_ROUNDS` | `50` |
| $\eta$ | Base learning rate (local Adam uses `lr * 0.1 = 0.001`) | `LEARNING_RATE` | `0.01` |
| $\lambda$ | Client data heterogeneity (Dirichlet concentration; `1.0` = IID) | `NON_IID_ALPHAs` | `[1.0, 0.9, 0.5, 0.1]` |
| $\alpha$ | Sigmoid steepness for layer-importance angle mapping | `ATTACK_PARAMS['saaa_sigmoid_scale']` | `10` |
| $\beta$ | Sigmoid shift for layer-importance angle mapping | `ATTACK_PARAMS['saaa_sigmoid_shift']` | `0` |
| $\delta$ | Uniform angular jitter range $[-\delta, +\delta]$ | `ATTACK_PARAMS['saaa_jitter_delta']` | `'pi/20'` |
| $\gamma$ | Overlap ratio between attacker set $\mathcal{D}_c$ and server root $\mathcal{D}_s$ | `SAAA_OVERLAP_RATIOS` | `[0.6]` |
| $\lvert \mathcal{D}_c \rvert$ | Attacker reference dataset size (for `SAAA(IC)`) | `SAAA_QUANTITIES` | `[100]` |
| $\lambda_{\text{ref}}$ | Distribution concentration of $\mathcal{D}_c$ (`1.0` = IID) | `SAAA_ALPHAS` | `[1.0]` |

---

## 6. Reproducing Paper Experiments

Edit `saaa/config.py` according to the target experiment and run `python -m saaa.experiment`:

1. **Main Comparative Evaluation (Tables II–III):**
   - Set `DataSet_Names = ['mnist', 'fmnist', 'cifar10']`
   - Set `NON_IID_ALPHAs = [1.0, 0.9, 0.5, 0.1]` and `P_FRACs = [0.2]` (or `[0.1, 0.2, 0.4]` for poisoning-ratio sweeps)
   - Set `ATTACK_METHODS = ['none', 'labelflip', 'lie', 'sine', 'SAAA', 'SAAA_FC']`
   - Keep the 8 default defenses active in `defense_methods`.

2. **SAAA Hyperparameter Ablations (Tables IV–VI: $\alpha, \beta, \delta$):**
   - Keep `ATTACK_METHODS = ['SAAA']` (or `['SAAA_FC']`) and vary `ATTACK_PARAMS['saaa_sigmoid_scale']`, `ATTACK_PARAMS['saaa_sigmoid_shift']`, or `ATTACK_PARAMS['saaa_jitter_delta']`.

3. **SAAA(IC) Reference-Dataset Sensitivity (Appendix A):**
   - Keep `ATTACK_METHODS = ['SAAA']` and expand the sweep lists in `saaa/config.py`:
     ```python
     SAAA_OVERLAP_RATIOS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
     SAAA_QUANTITIES     = [100, 200]
     SAAA_ALPHAS         = [1.0, 0.9, 0.5, 0.1]
     ```

4. **Adaptive & Multi-Metric Defenses (Appendix B: FLAME, FreqFed, MESAS):**
   - Uncomment `'flame'`, `'freqfed'`, `'mesas'` in `defense_methods` and set `P_FRACs = [0.1, 0.2, 0.4]`, `ATTACK_METHODS = ['none', 'SAAA', 'SAAA_FC']`.

---

## 7. Implementation Notes

- **Median $L_2$-Norm Scaling:** Consistent with our evaluation protocol, `fedavg`, `multikrum`, `fltrust`, `DnC`, `Romoa`, `shieldfl`, `trimmed-mean`, and `fltc` operate on median-$L_2$-norm-normalized client updates; `flame`, `freqfed`, and `mesas` consume raw unnormalized updates directly because they internally inspect update norms/variances or perform their own adaptive clipping.
- **ASR Accounting:** Defenses that filter or weight clients report per-round and cumulative ASR:
  - `multikrum`, `DnC`, `Romoa`, `flame`, `freqfed`, `mesas`: fraction of malicious clients accepted into aggregation.
  - `fltrust`: average malicious aggregation weight share per round (in $[0, 1]$).
  - `shieldfl`: malicious weight share scaled by client count (normalized back to $[0, 1]$ in ASR).
  - `fedavg`, `trimmed-mean`, `fltc`: coordinate-wise or uniform aggregators without binary client exclusion (report accuracy only).
- **MESAS Significance Threshold:** `resolve_mesas_alpha()` automatically selects $\alpha_{\text{ST}} = 0.0001$ under IID (`non_iid_alpha == 1.0`) and $\alpha_{\text{ST}} = 0.03$ under Non-IID (`non_iid_alpha < 1.0`), matching the official MESAS protocol (Krauss & Dmitrienko, ACM CCS 2023).
- **Memory-Efficient Trimmed-Mean:** `aggregate_coordinate_wise_trimmed_mean()` sorts updates in coordinate chunks (`chunk_size=262144`) to avoid CPU out-of-memory errors on high-dimensional models (e.g., `100 × 3.2M` parameters in `SimpleCNN_Cifar`) while producing mathematically identical results.
- **Reproducibility:** `saaa/_runtime.py` initializes `random`, `numpy`, and `torch` with `SEED = 42` and deterministic cuDNN flags, and `saaa/experiment.py` resets the PyTorch/NumPy seeds before every defense run.

---

## 8. Output Format

Each experiment appends a self-describing block to `fl_robustness_results.txt`:

```text
# Federated Learning Experiment Results
# Dataset: cifar10
# Attack Method: SAAA
# N_CLIENTS: 100
# P_FRAC (Poison Fraction): 0.2
# N_ROUNDS: 50
# LEARNING_RATE: 0.01
# NON_IID_ALPHA: 1.0
# SAAA_OVERLAP_RATIO: 0.6  SAAA_QUANTITY: 100  SAAA_ALPHA: 1.0
# SAAA params: sigmoid_scale=10, sigmoid_shift=0, jitter_delta=pi/20
# -------------------------------------------
FLTRUST,0.1000,0.1234,...,0.1500,total_attackers_counts: 50,ASR: 0.92
FLTRUST_ASR,0.9000,0.9100,...,0.9400
```

---

## 9. Citation

If you find this repository helpful in your research, please cite our paper:

```bibtex
@article{saaa2026tdsc,
  title   = {SAAA: A Closed-Form Subspace-Aware Attack Against Metric-Based Robust Aggregation},
  journal = {IEEE Transactions on Dependable and Secure Computing (TDSC)},
  year    = {2026},
  note    = {Under review}
}
```
