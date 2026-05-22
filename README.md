# Final Submission — DFT Track (Leander)

## Team

- Members: Leander
- Track: DFT

## What we built

Parallel Multi-Basis CBS Extrapolation via ORIQX Hardware Routing

We built a hybrid CBS (Complete Basis Set) architecture that routes DZ calculations to ORIQX QPU and runs TZ locally, avoiding the expensive QZ calculation entirely.

### Architecture (3 Layers)

Layer 1 is PySCF, our ground truth baseline for RHF reference energies.
Layer 2 is our own NumPy SCF implementation with DIIS acceleration, reducing iterations by 47-67%.
Layer 3 is the ORIQX Platform where we trace scf_module from uniqx.domains.chemistry.nmr_full, preflight it and submit via cpu+gpu+qpu.

### Hybrid CBS Extrapolation

For the DZ point (X=2) we use cc-pVDZ on ORIQX cpu+gpu+qpu at 142-165 tu with 14-16x speedup.
For the TZ point (X=3) we use cc-pVTZ on PySCF locally because l=3 f-orbitals are not traceable on ORIQX.
The CBS energy is computed via Helgaker two-point extrapolation: E_CBS = (E_TZ * 27 - E_DZ * 8) / 19.
QZ is completely avoided, saving 93% cost with CBS error below 0.5 mHa for H2O and NH3.

### Custom SCF Models (A / B / C)

We implemented three SCF model classes tuned for different molecule sizes:

Model A (small molecules): Core-H guess, early cutoff, shallow DIIS (D=4), k=n_occ eigensolver, Fock+E in carry.
Model B (medium molecules): Everything from A plus deeper DIIS (D=6) and damping (alpha=0.7) for the first 2 iterations.
Model C (large molecules): Everything from B with max_iter=100 for harder convergence cases.

Core-H guess diagonalizes the one-electron Hamiltonian before the SCF loop starts, giving a much better initial density than starting from zero.
DIIS stores the last D Fock matrices and their error vectors, then finds the optimal linear combination that minimizes the error.
This reduces iterations from 20 to 9 for H2O/sto-3g (55%) and from 46 to 15 for H2O/6-31g (67%).

## Headline numbers

| Metric | Value |
|---|---|
| Modules traced | 12 (3 molecules x 4 basis sets) |
| Modules preflighted | 12, all with cpu+gpu+qpu available |
| Time saving | 94.9% (1427 tu vs 27732 tu cpu-only) |
| Speedup range | 14-24x |
| CBS error H2O | 470 uHa |
| CBS error NH3 | 290 uHa |
| DIIS iteration reduction | 47-67% |
| QPU shots per molecule | 1 DZ + 1 local TZ = 2 total |
| Validation coverage | 18 molecules x 2 basis sets = 36 runs, 26 OK |

## Molecules

H2O (water): n=7 (STO-3G) to n=24 (cc-pVDZ)
CH4 (methane): n=9 (STO-3G) to n=34 (cc-pVDZ)
NH3 (ammonia): n=8 (STO-3G) to n=29 (cc-pVDZ)

## How to reproduce

Open submission.ipynb and run all cells.

The notebook uses cached ORIQX preflight data and energies for resilience.
If the ORIQX gateway is available, it will use live data instead.

```bash
export UNIQX_API_KEY="uxk_..." UNIQX_GATEWAY="api.oriqx.com:443"
pip install uniqx pyscf numpy matplotlib
jupyter nbconvert --execute submission.ipynb
```

## File structure

```
final-submission2/
  README.md                     This file
  results.json                  Structured submission metadata
  submission.ipynb              Main notebook with 6 sections
  baseline.py                   PySCF RHF reference implementation
  generate_plots.py             Generates all 10 plots into plots/
  preflight_log.txt             ORIQX preflight results for all 12 modules
  results_table.txt             Results overview with speedups and accuracy
  plots/
    01_hardware_speedup.png     14-24x speedup per module
    02_time_comparison.png      cpu-only vs cpu+gpu time units
    03_diis_convergence.png     SCF convergence curves (Standard vs DIIS)
    04_accuracy_heatmap.png     ORIQX error vs PySCF per module
    05_cbs_extrapolation.png    3-panel CBS convergence (DZ QPU + TZ local)
    06_shot_architecture.png    What runs where (QPU vs local)
    07_pareto_frontier.png      Time vs accuracy tradeoff
    08_model_comparison.png     SCF Model A/B/C feature matrix
    09_energy_landscape.png     Basis set convergence per molecule
    10_dashboard.png            Summary dashboard with all key metrics
  docs/
    models.md                   SCF Model A/B/C descriptions
    strategy.md                 Overall strategy document
    uniqx_api_cheatsheet.md     ORIQX SDK reference
  src/
    pyscf_baseline.py           Layer 1 PySCF ground truth
    scf_numpy.py                Layer 2 NumPy SCF with DIIS and CBS
    scf_uniqx.py                Layer 3 ORIQX traced modules
    scf_symmetry.py             Symmetry utilities
```

## Why this point on the Pareto frontier

DZ on QPU at 142-165 tu instead of cpu-only at 2311 tu gives 14-16x speedup.
TZ runs locally because of the l=3 angular momentum limit on ORIQX, but that is fine since TZ is the larger calculation anyway.
QZ is completely avoided through CBS extrapolation, saving 93% cost.
CBS error stays under 0.5 mHa for H2O and NH3, which is acceptable for the DFT track.
All 12 modules get cpu+gpu+qpu routing from ORIQX preflight.
