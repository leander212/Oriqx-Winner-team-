# Final Submission — Winners 2026

## Team

- Members: Leander
- Track: DFT

## What we built

**Parallel Multi-Basis CBS Extrapolation via ORIQX Hardware Routing**

A hybrid CBS (Complete Basis Set) architecture that routes DZ calculations
to ORIQX QPU and runs TZ locally, avoiding the expensive QZ calculation entirely.

### Architecture (3 Layers)

- **Layer 1: PySCF** — Ground truth baseline (RHF reference energies)
- **Layer 2: NumPy SCF** — Algorithm proof with DIIS acceleration (47-67% fewer iterations)
- **Layer 3: ORIQX Platform** — Traced `scf_module` from `uniqx.domains.chemistry.nmr_full`, preflighted and submitted via `cpu+gpu+qpu`

### Hybrid CBS Extrapolation

- **DZ (X=2)**: cc-pVDZ on ORIQX `cpu+gpu+qpu` (142-165 tu, 14-16x speedup)
- **TZ (X=3)**: cc-pVTZ on PySCF local (l=3 f-orbitals not traceable on ORIQX)
- **CBS**: Helgaker two-point E_CBS = (E_TZ * 27 - E_DZ * 8) / 19
- **QZ avoided**: 93% cost saving, CBS error < 0.5 mHa (H2O, NH3)

## Headline numbers

| Metric | Value |
|---|---|
| Modules traced | 12 (3 mol x 4 basis) |
| Modules preflighted | 12 (ALL, incl. cc-pVDZ) |
| cpu+gpu+qpu available | ALL 12 modules |
| Time saving | 94.9% (1427 tu vs 27732 tu cpu-only) |
| Speedup range | 14-24x |
| CBS error (H2O) | 470 uHa |
| CBS error (NH3) | 290 uHa |
| DIIS iteration reduction | 47-67% |
| QPU shots per molecule | 1 (DZ) + 1 local (TZ) = 2 total |

## Molecules

- H2O (water): n=7 (STO-3G) to n=24 (cc-pVDZ)
- CH4 (methane): n=9 (STO-3G) to n=34 (cc-pVDZ)
- NH3 (ammonia): n=8 (STO-3G) to n=29 (cc-pVDZ)

## How to reproduce

**Open `submission.ipynb` and run all cells.**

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
├── README.md                    <- this file
├── results.json                 <- structured submission metadata + all energies
├── submission.ipynb             <- main notebook (6 sections)
├── preflight_log.txt            <- ORIQX preflight results (all 12 modules)
├── cbs_hybrid_plot.png          <- CBS convergence plot (3 panels)
├── cbs_architecture_plot.png    <- Shot architecture bar chart
├── pitch/
│   └── index.html               <- presentation website (5 slides, Chart.js)
├── docs/
│   ├── models.md                <- SCF model descriptions
│   ├── strategy.md              <- overall strategy document
│   └── uniqx_api_cheatsheet.md  <- ORIQX SDK reference
└── src/
    ├── __init__.py
    ├── pyscf_baseline.py        <- PySCF ground truth (Layer 1)
    ├── scf_numpy.py             <- NumPy SCF with DIIS + CBS (Layer 2)
    ├── scf_uniqx.py             <- ORIQX traced modules (Layer 3)
    └── scf_symmetry.py          <- symmetry utilities
```

## Why this point on the Pareto frontier

1. DZ on QPU (142-165 tu) instead of cpu-only (2311 tu) = 14-16x speedup
2. TZ locally because l=3 limit on ORIQX — no loss since TZ is larger anyway
3. QZ completely avoided — 93% cost saving
4. CBS error under 0.5 mHa (H2O, NH3) — acceptable for DFT track
5. All 12 modules get cpu+gpu+qpu routing from ORIQX preflight
