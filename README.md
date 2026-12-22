# Reusing Stochastic Models: Path Experts, Their Interaction, and Competing Instantons

Code and data that reproduce every figure and table of the paper

> M. Chertkov, *Reusing Stochastic Models: Path Experts, Their Interaction, and Competing Instantons* (2026). arXiv link to be added.

Many stochastic systems come with several models of the same random dynamics, each built for a different purpose. The paper compares every such *path expert* with one shared reference process, which turns composition into multiplication of likelihood ratios. The product is a nominal SDE with an explicit path weight, and its exact sampler factorizes into what the experts already know and a remainder that encodes only their interaction. Rare events of the composition are located and priced by competing instantons, dressed with Gaussian (Riccati) tubes, and sampled by sequential Monte Carlo twisted by those tubes, with exact weights throughout. Three demonstrations form a ladder in what reuse leaves to compute: a ligand leaving a receptor (one explicit weight), a tracer behind a cylinder seen by two cameras (a penalty that reroutes rare captures), and transformer trips in a nine-bus power grid after an AI-training burst (an interaction that makes the trip far rarer than under either expert alone).

The paper's LaTeX source and PDF will be added here when it is posted on arXiv.

## Layout

```
experiments/
  src/         python modules and run scripts (JAX, float64, CPU)
  data/        cached results of every run (about 20 MB): .json, .pkl, .npz
  notebooks/   executed notebooks with explanations, 00_overview ... 07_onestep
  figs_png/    PNG previews of the paper figures
paper/figs/    the figure PDFs as they appear in the paper (scripts write here)
```

Scripts are run from `experiments/src`; paths are relative to the repository (`experiments/src/common.py`). Each notebook has a `RECOMPUTE` switch: with the default `False` it loads the cached results in `experiments/data` and redraws the figures, which takes seconds; with `True` it reruns the computation.

## Example numbering in the code

The paper presents the examples in ladder order. The code keeps the names of an earlier draft:

| Paper | Example | Code prefix and notebook |
|---|---|---|
| E0 | Gaussian pair (closed forms) | `e0_gauss.py`, `05_E0_gauss.ipynb` |
| E1 | ligand and receptor | `e3_mol.py`, `v3_e3_refine.py`, data `e3.json`, `v3_e3_*`, `06_E3_mol.ipynb` |
| E2 | tracer behind a cylinder, two cameras | `flow2.py`, `flow_model.py`, `e2_flow_v2.py`, `e2v2_plot.py`, `v3_e2_checks.py`, data `e2v2_*`, `v3_e2_*`, `02_E2_cylinder.ipynb` |
| E3 | nine-bus grid after an AI-training burst | `grid9.py`, `e1_grid9.py`, `grid_ce_tubes.py`, `e1g9_plot.py`, `v3_e1_checks.py`, `v3_e1_scan.py`, data `e1g9_*`, `v3_e1_*`, `03_E1_grid9.ipynb` |

`dressing.py` is the shared engine: instantons of the composed discrete action, the discrete Riccati recursion for Gaussian tubes, guided proposals with exact importance weights, adaptive (cross-entropy) refinement, and guided and twisted Feynman–Kac SMC (notebook `01_dressing_engine.ipynb`).

## Figures and tables

| Paper | Script (from `experiments/src`) | Data |
|---|---|---|
| Fig. 1, concept | TikZ in the paper source (added with the arXiv posting); coordinates of panel (c) from `fig1_concept_coords.py` | none |
| Fig. 2, one step of a product | `fig_onestep.py` | none |
| Fig. 3, E0 | `e0_gauss.py` | `e0.json` |
| Fig. 4, E1 ligand and receptor | `e3_mol.py` | `e3.json` |
| Fig. 5, E2 geometry and rerouting | `e2_flow_v2.py s b blo tag` (runs), then `e2v2_plot.py` | `e2v2_*.pkl` |
| Fig. 6, E2 versus noise, inset | `e2v2_plot.py`; guided SMC from `v3_e2_checks.py gsmc` | `e2v2_s*.pkl`, `v3_e2_gsmc.json` |
| Fig. 7, E3 grid | `e1_grid9.py`, `grid_ce_tubes.py`, `v3_e1_checks.py`, `v3_e1_scan.py ce2 1.0`, `v3_e1_scan.py tubes2 1.0`, `v3_e1_scan.py smc 1.0`, then `e1g9_plot.py` | `e1g9_s1.0.pkl`, `v3_e1_checks.json`, `v3_e1_ce2_s1.0.json`, `v3_e1_tubes2_s1.0.json`, `v3_e1_smc_s1.0.json` |
| Fig. 8, replications | `replicate.py`, then `v3_replications_fig.py` | `replications_*.pkl`, `replications_summary.json` |
| Table 3, E3 at three noise levels | `v3_e1_scan.py <part> <s>` for s = 1.0, 0.7, 0.5 with parts `core` (`prep1` at s = 1), `laplace`, `tlap`, `smc` | `v3_e1_scan_s*.pkl`, `v3_e1_laplace_s*.json`, `v3_e1_tlap_s*.json`, `v3_e1_smc_s*.json` |
| Table 5, five-seed replications | `replicate.py`; E3 tube guide from `v3_e1_scan.py tubes2 1.0` | `replications_*.pkl`, `v3_e1_tubes2_s1.0.json` |
| Checks quoted in the text | `v3_e1_scan.py hess|route|minima|lis|family|soft`, `v3_e2_checks.py norm|window|single|smc|gsmc_shift`, `v3_e3_refine.py time|space` | `v3_*.json` |

The header of each script lists its parts, run times and output files. A typical part takes 2–50 minutes on two CPU cores; redrawing all figures from the cached data takes about a minute.

## Requirements

Python 3.13 with the versions in `requirements.txt` (the results were produced with exactly these): JAX 0.12.1 on CPU in double precision, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2, and Jupyter for the notebooks.

```
pip install -r requirements.txt
cd experiments/src && python e0_gauss.py
```

## Licence

Code (everything under `experiments/src` and `experiments/notebooks`) is released under the MIT licence, `LICENSE`. Text, figures and data (this README, `experiments/data`, `experiments/figs_png`, `paper/`) are released under the Creative Commons Attribution 4.0 International licence, `LICENSE-CC-BY-4.0.md`.

## Citation

See `CITATION.cff`. Until the arXiv identifier is available, please cite the repository.
