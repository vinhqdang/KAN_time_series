# SPADE: Spline Additive-Noise DAG Estimation

This repository has two parts:

| Part | Where | Status |
|---|---|---|
| **SPADE** | `src/cdkan/`, `scripts/`, `examples/`, `data/`, `experimental_results/`, `manuscript/` | Published (*Array*, 2026). Described in this README. |
| **Rel-sortability of time-unrolled causal graphs** | [`research/theory2/`](research/theory2/) | Working directory, still changing. See [its README](research/theory2/README.md) and [REPRODUCE.md](research/theory2/REPRODUCE.md). |

If you came here to use or benchmark SPADE, you only need the first part.

SPADE is the code for the paper

> Q.-V. Dang, D. Le, M. N. Dinh. **SPADE: Spline additive-noise DAG estimation for interpretable nonlinear causal discovery in managerial decision support.** *Array* 32 (2026) 101335. https://doi.org/10.1016/j.array.2026.101335

SPADE learns a causal graph whose edges are B-spline functions. Each variable is predicted only through the edge functions of its candidate parents. A group lasso removes edges, and an acyclicity penalty is applied to same-period edges.

## Which class to use

| Class (`src/cdkan/causal_kan.py`) | Use it for | Paper experiment |
|---|---|---|
| **`CausalKANInstant`** (alias **`SPADE`**) | Instantaneous (i.i.d.) non-linear DAGs | Headline benchmark, bike-sharing and Beijing data |
| **`CausalKAN`** | Lagged time-series graphs, forecasting | Lagged benchmark, financial panel, forecasting |
| `CausalKANContemp` | Lagged and same-period edges together | Contemporaneous experiment |

**To benchmark against SPADE on non-linear DAG recovery, use `CausalKANInstant`.** `CDKANForecaster` in `src/cdkan/model.py` is the dense-backbone ablation. It is not SPADE, and it performs near chance on structure recovery.

## Quick start

```bash
pip install torch numpy scipy pandas scikit-learn matplotlib
python examples/quickstart.py
```

`examples/quickstart.py` has a self-contained `fit_spade(X)` function with the paper's training settings. It takes an `[n_samples, d]` array and returns edge scores indexed `[cause, effect]`:

```python
from examples.quickstart import fit_spade

S, model = fit_spade(X, seed=0)   # S[j, i] = strength of the edge j -> i
```

`model.importance(x)` returns the transposed convention, `[effect, cause]`.

## Settings used in the paper

| Setting | Value |
|---|---|
| Optimizer | Adam, learning rate 5e-3, gradient clipping at 5.0 |
| Epochs | 400 (instantaneous), 150 (lagged), 300 (forecasting) |
| Splines | cubic, grid size 8 on [-3, 3] |
| Group-lasso weight | 0.01 (0.002 for the lagged benchmark at d = 50) |
| Augmented Lagrangian | rho = 1, alpha = 0; every 50 epochs alpha += rho·h, then rho doubles (cap 1e10) |
| Preprocessing | each variable is z-scored |

The group-lasso weight was chosen on validation seeds 100–119. The reported seeds are 0–4 (d = 6, 10) and 0–2 (d = 20).

## Headline result

Non-linear instantaneous DAG recovery, AUROC (mean ± std over seeds) and overall F1, as in the paper:

| Method | d=6 | d=10 | d=20 | F1 |
|---|:-:|:-:|:-:|:-:|
| **SPADE** | 0.947 ± 0.032 | 0.926 ± 0.036 | 0.915 ± 0.071 | 0.857 |
| NoGAM | 0.917 ± 0.077 | **0.955 ± 0.058** | 0.906 (one seed) | 0.859 |
| SCORE | 0.804 ± 0.153 | 0.887 ± 0.069 | 0.821 ± 0.023 | 0.682 |
| NOTEARS-linear | 0.697 ± 0.105 | 0.791 ± 0.051 | 0.882 ± 0.025 | 0.568 |
| GOLEM | 0.705 ± 0.144 | 0.729 ± 0.065 | 0.746 ± 0.049 | 0.449 |
| NOTEARS-MLP | 0.605 ± 0.122 | 0.608 ± 0.080 | 0.639 ± 0.039 | 0.350 |
| DAGMA-nonlinear | 0.603 ± 0.230 | 0.581 ± 0.215 | 0.581 ± 0.106 | 0.482 |
| GraN-DAG | 0.518 ± 0.073 | 0.510 ± 0.029 | 0.520 ± 0.011 | 0.239 |
| DAGMA-linear | 0.396 ± 0.226 | 0.603 ± 0.120 | 0.506 ± 0.019 | 0.364 |

Reproduce the SPADE row in about a minute on a CPU:

```bash
python scripts/instantaneous_dag_benchmark.py --methods SPADE
```

This command overwrites the SPADE rows in `experimental_results/instdag_raw.csv` and rebuilds the table and figure. The datasets are fixed by the seeds, but SPADE's fit changes slightly with the PyTorch version. A re-run with PyTorch 2.16 on CPU gave 0.946 / 0.931 / 0.937, with the same F1. When you compare methods, run them all in one environment.

On lagged graphs SPADE is near ceiling for linear data and competitive for non-linear data, but PCMCI and VAR-LiNGAM are better there. In forecasting, TSMixer and PatchTST with matched normalization have lower error. See the paper for the full tables.

## Reproducing the other experiments

Run everything from the repository root. Install the baselines with `pip install -r requirements.txt`; that file also explains how to install SCORE and NoGAM.

| Experiment | Script |
|---|---|
| Instantaneous DAG benchmark (all methods) | `scripts/instantaneous_dag_benchmark.py` |
| Group-lasso selection | `scripts/tune_instdag_lambda.py`, `scripts/tune_d50_lambda.py` |
| Lagged benchmark | `scripts/honest_causal_benchmark.py` |
| Same-period edges | `scripts/contemp_experiment.py` |
| Ablations (dense backbone, MLP edges) and run time | `scripts/ablation_scale.py` |
| Forecasting | `scripts/honest_forecast_benchmark.py`, `scripts/tune_forecast_epochs.py` |
| Daily bike sharing | `scripts/realworld_bike_sharing.py`, `scripts/realworld_bike_shapes.py` |
| Hourly bike sharing, Beijing PM2.5 | `scripts/realworld_large.py {bike_hourly,beijing}`, `scripts/realworld_large_shapes.py` |
| Financial panel | `scripts/extract_real_cdkan.py`, `scripts/extract_real_causal.py --returns` |
| Validation tests and interventions | `scripts/validation_tests.py`, `scripts/intervention_experiment.py`, `scripts/policy_shock.py`, `scripts/fred_policy_shock.py` |
| Tables and figures | `scripts/build_results.py`, `scripts/build_realworld_tables.py` |

The raw outputs behind the paper's tables are in `experimental_results/`. The hyperparameter-sensitivity table comes from `experimental_results/sensitivity_v2.csv`; the script that produced this file is not included.

## Layout

```
src/cdkan/             SPADE models, losses, trainer for the ablation model
src/synthetic.py       synthetic data generators
src/benchmarks/        baseline implementations
external/              third-party baselines (Neural-GC, NTS-NOTEARS) with their licenses
scripts/               experiment scripts
examples/              quick start
data/                  datasets used in the paper
experimental_results/  raw results
manuscript/            LaTeX source of the paper, generated tables and figures
research/, extension/  working directories (see below)
tests/                 unit tests (pytest tests)
```

## Working directories and other content

None of this is needed for SPADE.

**`research/theory2/`** studies how much of the time order remains visible in a time-unrolled causal graph when the time labels are removed (rel-sortability).

| Folder | Content |
|---|---|
| `THEORY.md`, `finite/`, `finite2/`, `x1proof/` | Statements and proofs |
| `lean/` | Lean 4 formalization |
| `b1/`, `b1nl/`, `b1x/`, `b1y/`, `b3/` | Simulation studies, each with its plan, code and results |
| `empirical/`, `empirical2/`, `icml_exp/`, `realdata/` | Real-data studies |
| `mlj_paper/` | Current manuscript source and its figure scripts |

**Other folders**

- `EXTENSION_RESULTS.md` and `extension/`: follow-up experiments on SPADE after the paper (sparsity, scaling to d = 200, the Sachs data). Scripts: `spade_variants.py`, `spade_ab_eval.py`, `scale_*.py`, `sachs_benchmark.py`, `interpretability_fidelity.py`, `fast_forecaster.py`, `forecast_*_eval.py`, `tune_forecast_v2.py`, `realworld_spade_ab.py`.
- `research/` (remaining folders): exploratory studies, work in progress.
- `Extended ICOIN.ipynb`, `model/`, `docker-compose.yml`, `src/adakan/`, `src/data.py`, `src/kafka_client.py`, `src/models.py`, `src/train.py`: an older streaming-forecasting prototype.

## Citation

```bibtex
@article{dang2026spade,
  author  = {Dang, Quang-Vinh and Le, Dat and Dinh, Minh Ngoc},
  title   = {{SPADE}: Spline additive-noise {DAG} estimation for interpretable nonlinear causal discovery in managerial decision support},
  journal = {Array},
  volume  = {32},
  pages   = {101335},
  year    = {2026},
  doi     = {10.1016/j.array.2026.101335}
}
```

## License

GPL-3.0, see [LICENSE](LICENSE). Code in `external/` keeps its own licenses.

Contact: Quang-Vinh Dang, vinh.dq4@buv.edu.vn
