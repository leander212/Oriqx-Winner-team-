"""
Generate all submission plots into plots/ folder.
Run from final-submission2/:  python generate_plots.py
"""
import os, sys
sys.path.insert(0, os.path.abspath("."))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

# --- Style ---
DARK_BG = "#0c0c14"
CARD_BG = "#14141f"
GRID_ALPHA = 0.15
C_QPU = "#00d4aa"
C_LOCAL = "#6366f1"
C_GOLD = "#f59e0b"
C_CBS = "#ef4444"
C_STD = "#ff6b6b"
C_DIIS = "#00d4aa"
C_GREY = "#888888"
C_WHITE = "#e0e0e0"

PLOT_DIR = "plots"
os.makedirs(PLOT_DIR, exist_ok=True)

def style_ax(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor(CARD_BG)
    ax.set_title(title, fontsize=13, fontweight="bold", color=C_WHITE, pad=10)
    ax.set_xlabel(xlabel, fontsize=10, color=C_WHITE)
    ax.set_ylabel(ylabel, fontsize=10, color=C_WHITE)
    ax.tick_params(colors="#aaaaaa", labelsize=9)
    ax.grid(True, alpha=GRID_ALPHA, color="#333333")
    for spine in ax.spines.values():
        spine.set_color("#333333")

def save(fig, name):
    path = os.path.join(PLOT_DIR, name)
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor=DARK_BG, edgecolor="none")
    plt.close(fig)
    print(f"  Saved {path}")

# ======================================================================
# DATA
# ======================================================================

molecules = {
    "H2O": [("O",[0.0,0.0,0.1173]),("H",[0.0,0.7572,-0.4692]),("H",[0.0,-0.7572,-0.4692])],
    "CH4": [("C",[0.0,0.0,0.0]),("H",[0.6276,0.6276,0.6276]),("H",[0.6276,-0.6276,-0.6276]),("H",[-0.6276,0.6276,-0.6276]),("H",[-0.6276,-0.6276,0.6276])],
    "NH3": [("N",[0.0,0.0,0.1160]),("H",[0.0,0.9377,-0.2707]),("H",[0.8121,-0.4689,-0.2707]),("H",[-0.8121,-0.4689,-0.2707])],
}

BASIS_SETS = ["sto-3g", "3-21g", "6-31g", "cc-pVDZ"]

# Preflight data
PREFLIGHT = {
    "H2O/sto-3g":  {"n": 7,  "gpu": 97.3,  "cpu": 2311},
    "H2O/3-21g":   {"n": 13, "gpu": 104.5, "cpu": 2311},
    "H2O/6-31g":   {"n": 13, "gpu": 112.3, "cpu": 2311},
    "H2O/cc-pVDZ": {"n": 24, "gpu": 141.7, "cpu": 2311},
    "CH4/sto-3g":  {"n": 9,  "gpu": 100.5, "cpu": 2311},
    "CH4/3-21g":   {"n": 17, "gpu": 110.1, "cpu": 2311},
    "CH4/6-31g":   {"n": 17, "gpu": 120.3, "cpu": 2311},
    "CH4/cc-pVDZ": {"n": 34, "gpu": 164.5, "cpu": 2311},
    "NH3/sto-3g":  {"n": 8,  "gpu": 98.9,  "cpu": 2311},
    "NH3/3-21g":   {"n": 15, "gpu": 107.3, "cpu": 2311},
    "NH3/6-31g":   {"n": 15, "gpu": 116.3, "cpu": 2311},
    "NH3/cc-pVDZ": {"n": 29, "gpu": 153.1, "cpu": 2311},
}

# ORIQX energies
ORIQX_E = {
    "H2O/sto-3g": -74.9630140385, "H2O/3-21g": -75.5854172994,
    "H2O/6-31g": -75.9839770823, "H2O/cc-pVDZ": -76.0267577543,
    "CH4/sto-3g": -39.7268234715, "CH4/3-21g": -39.9768429833,
    "CH4/6-31g": -40.1804883874, "CH4/cc-pVDZ": -40.1986587177,
    "NH3/sto-3g": -55.4543384580, "NH3/3-21g": -55.8702712511,
    "NH3/6-31g": -56.1606523378, "NH3/cc-pVDZ": -56.1955858961,
}

# ======================================================================
# Compute PySCF references + SCF traces
# ======================================================================
print("Computing PySCF references...")
from src.pyscf_baseline import rhf_reference
from src.scf_numpy import scf_standard, scf_optimized, helgaker_two_point

PYSCF = {}
for mol_name, atoms in molecules.items():
    for basis in BASIS_SETS:
        PYSCF[f"{mol_name}/{basis}"] = rhf_reference(atoms, basis)

# TZ, QZ for CBS
PYSCF_TZ, PYSCF_QZ, CBS_GOLD = {}, {}, {}
for mol_name, atoms in molecules.items():
    PYSCF_TZ[mol_name] = rhf_reference(atoms, "cc-pVTZ")
    PYSCF_QZ[mol_name] = rhf_reference(atoms, "cc-pVQZ")
    CBS_GOLD[mol_name] = helgaker_two_point(PYSCF_TZ[mol_name], 3, PYSCF_QZ[mol_name], 4)

# SCF convergence traces
print("Computing SCF convergence traces...")
TRACES = {}
for mol_name, atoms in molecules.items():
    for basis in ["sto-3g", "6-31g"]:
        key = f"{mol_name}/{basis}"
        std = scf_standard(atoms, basis)
        opt = scf_optimized(atoms, basis)
        TRACES[key] = {"std": std, "opt": opt}

print("Generating plots...\n")

# ======================================================================
# PLOT 1: Hardware Speedup Bar Chart
# ======================================================================
fig, ax = plt.subplots(figsize=(14, 7))
fig.patch.set_facecolor(DARK_BG)
style_ax(ax, "ORIQX Hardware Routing: cpu+gpu Speedup per Module",
         "Module", "Speedup (x)")

keys = sorted(PREFLIGHT.keys())
speedups = [PREFLIGHT[k]["cpu"] / PREFLIGHT[k]["gpu"] for k in keys]
n_vals = [PREFLIGHT[k]["n"] for k in keys]
colors = [C_QPU if s >= 20 else "#00b894" if s >= 15 else "#6c5ce7" for s in speedups]

bars = ax.bar(range(len(keys)), speedups, color=colors, edgecolor="white", linewidth=0.5)

for i, (bar, s, n) in enumerate(zip(bars, speedups, n_vals)):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f"{s:.0f}x", ha="center", va="bottom", fontsize=10, fontweight="bold", color=C_WHITE)
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height()/2,
            f"n={n}", ha="center", va="center", fontsize=8, color=DARK_BG, fontweight="bold")

ax.axhline(y=19, color=C_GOLD, linestyle="--", linewidth=1.5, alpha=0.7, label="Average 19x")
ax.set_xticks(range(len(keys)))
ax.set_xticklabels([k.replace("/", "\n") for k in keys], fontsize=8, color=C_WHITE)
ax.set_ylim(0, max(speedups) + 3)
ax.legend(fontsize=10, loc="upper right")

save(fig, "01_hardware_speedup.png")

# ======================================================================
# PLOT 2: Time Comparison (cpu-only vs cpu+gpu)
# ======================================================================
fig, ax = plt.subplots(figsize=(14, 7))
fig.patch.set_facecolor(DARK_BG)
style_ax(ax, "Time Units: cpu-only Baseline vs cpu+gpu (ORIQX Routing)",
         "Module", "Time Units (tu)")

x = np.arange(len(keys))
w = 0.35
cpu_times = [PREFLIGHT[k]["cpu"] for k in keys]
gpu_times = [PREFLIGHT[k]["gpu"] for k in keys]

bars1 = ax.bar(x - w/2, cpu_times, w, color="#333344", edgecolor="#555555",
               linewidth=0.5, label="cpu-only (baseline)", alpha=0.6)
bars2 = ax.bar(x + w/2, gpu_times, w, color=C_QPU, edgecolor="white",
               linewidth=0.5, label="cpu+gpu (ORIQX)")

for i, b in enumerate(bars2):
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 30,
            f"{gpu_times[i]:.0f} tu", ha="center", fontsize=7, color=C_QPU, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels([k.replace("/", "\n") for k in keys], fontsize=8, color=C_WHITE)
ax.legend(fontsize=10, loc="upper left")

# Add total savings annotation
ax.text(0.98, 0.95, f"Total: 27,732 tu → 1,427 tu\n94.9% time saving",
        transform=ax.transAxes, fontsize=11, fontweight="bold", color=C_GOLD,
        ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.5", facecolor=DARK_BG, edgecolor=C_GOLD, alpha=0.9))

save(fig, "02_time_comparison.png")

# ======================================================================
# PLOT 3: DIIS Convergence Curves (energy error vs iteration)
# ======================================================================
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.patch.set_facecolor(DARK_BG)
fig.suptitle("SCF Convergence: Standard vs DIIS (Core-H Guess + Pulay DIIS)",
             fontsize=15, fontweight="bold", color=C_WHITE, y=1.02)

for idx, (key, data) in enumerate(TRACES.items()):
    row, col = divmod(idx, 3)
    ax = axes[row][col]
    style_ax(ax, key, "Iteration", "|ΔE| (Hartree)")

    std = data["std"]
    opt = data["opt"]

    # Plot |delta_E| traces
    std_de = [abs(d) for d in std.delta_e_trace if d != 0]
    opt_de = [abs(d) for d in opt.delta_e_trace if d != 0]

    ax.semilogy(range(1, len(std_de)+1), std_de, "o-", color=C_STD,
                markersize=4, linewidth=1.5, label=f"Standard ({std.iterations} iter)")
    ax.semilogy(range(1, len(opt_de)+1), opt_de, "s-", color=C_DIIS,
                markersize=4, linewidth=1.5, label=f"DIIS ({opt.iterations} iter)")

    # Convergence threshold
    ax.axhline(y=1e-8, color=C_GOLD, linestyle="--", linewidth=1, alpha=0.6, label="tol=1e-8")

    reduction = (1 - opt.iterations / std.iterations) * 100
    ax.text(0.95, 0.95, f"{reduction:.0f}% fewer\niterations",
            transform=ax.transAxes, fontsize=10, fontweight="bold", color=C_DIIS,
            ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor=DARK_BG, edgecolor=C_DIIS, alpha=0.8))

    ax.legend(fontsize=8, loc="upper right" if reduction < 60 else "center right")
    ax.set_ylim(1e-12, 1e2)

plt.tight_layout()
save(fig, "03_diis_convergence.png")

# ======================================================================
# PLOT 4: Accuracy Heatmap (ORIQX error vs PySCF per module)
# ======================================================================
fig, ax = plt.subplots(figsize=(10, 7))
fig.patch.set_facecolor(DARK_BG)
style_ax(ax, "ORIQX Accuracy: Error vs PySCF Baseline (µHa)", "", "")

mol_names = list(molecules.keys())
basis_names = BASIS_SETS

# Build error matrix
err_matrix = np.zeros((len(mol_names), len(basis_names)))
for i, mol in enumerate(mol_names):
    for j, basis in enumerate(basis_names):
        key = f"{mol}/{basis}"
        err_matrix[i, j] = abs(ORIQX_E[key] - PYSCF[key]) * 1e6

im = ax.imshow(err_matrix, cmap="YlOrRd", aspect="auto", vmin=0, vmax=15)
cbar = fig.colorbar(im, ax=ax, shrink=0.8, label="Error (µHa)")
cbar.ax.yaxis.label.set_color(C_WHITE)
cbar.ax.tick_params(colors=C_WHITE)

ax.set_xticks(range(len(basis_names)))
ax.set_xticklabels(basis_names, fontsize=10, color=C_WHITE)
ax.set_yticks(range(len(mol_names)))
ax.set_yticklabels(mol_names, fontsize=12, fontweight="bold", color=C_WHITE)

# Annotate each cell
for i in range(len(mol_names)):
    for j in range(len(basis_names)):
        val = err_matrix[i, j]
        color = "white" if val > 10 else "black"
        ax.text(j, i, f"{val:.1f}", ha="center", va="center",
                fontsize=11, fontweight="bold", color=color)

ax.set_xlabel("Basis Set", fontsize=11, color=C_WHITE)
ax.text(0.5, -0.12, "All 12 modules within 15 µHa of PySCF baseline",
        transform=ax.transAxes, fontsize=11, color=C_DIIS, ha="center", fontweight="bold")

save(fig, "04_accuracy_heatmap.png")

# ======================================================================
# PLOT 5: CBS Extrapolation (3-panel, improved)
# ======================================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.patch.set_facecolor(DARK_BG)
fig.suptitle("Hybrid CBS Extrapolation: ORIQX QPU (DZ) + PySCF Local (TZ)",
             fontsize=14, fontweight="bold", color=C_WHITE, y=1.02)

for idx, (mol_name, atoms) in enumerate(molecules.items()):
    ax = axes[idx]
    style_ax(ax, mol_name, "Cardinal Number X", "HF Energy (Hartree)" if idx == 0 else "")

    E_DZ = ORIQX_E[f"{mol_name}/cc-pVDZ"]
    E_TZ = PYSCF_TZ[mol_name]
    E_QZ = PYSCF_QZ[mol_name]
    E_CBS = helgaker_two_point(E_DZ, 2, E_TZ, 3)
    E_CBS_gold = CBS_GOLD[mol_name]
    cbs_err = abs(E_CBS - E_CBS_gold) * 1e6

    # Pople basis points
    for label, bx, basis in [("STO-3G", 0.5, "sto-3g"), ("3-21G", 1.0, "3-21g"), ("6-31G", 1.5, "6-31g")]:
        e = PYSCF[f"{mol_name}/{basis}"]
        ax.scatter(bx, e, color=C_GREY, s=40, zorder=3, alpha=0.5)
        ax.annotate(label, (bx, e), textcoords="offset points", xytext=(-15, 8),
                    fontsize=7, color=C_GREY)

    # Helgaker fit curve
    A_fit = (E_DZ - E_CBS) * 8
    fit_x = np.linspace(1.5, 7, 100)
    fit_e = E_CBS + A_fit * fit_x**(-3)
    ax.plot(fit_x, fit_e, "--", color=C_QPU, alpha=0.3, linewidth=2)

    # DZ (QPU)
    ax.scatter(2, E_DZ, color=C_QPU, s=200, zorder=5, marker="o", edgecolors="white", linewidths=2)
    pf = PREFLIGHT[f"{mol_name}/cc-pVDZ"]
    ax.annotate(f"DZ n={pf['n']}\n{pf['gpu']:.0f} tu (QPU)", (2, E_DZ),
                textcoords="offset points", xytext=(12, -5),
                fontsize=9, fontweight="bold", color=C_QPU)

    # TZ (local)
    ax.scatter(3, E_TZ, color=C_LOCAL, s=200, zorder=5, marker="s", edgecolors="white", linewidths=2)
    ax.annotate("TZ (local)\nl=3 limit", (3, E_TZ),
                textcoords="offset points", xytext=(12, -5),
                fontsize=9, fontweight="bold", color=C_LOCAL)

    # QZ (avoided)
    ax.scatter(4, E_QZ, color="#555555", s=120, zorder=4, marker="X", edgecolors="#777", linewidths=1.5)
    ax.annotate("QZ (avoided)", (4, E_QZ),
                textcoords="offset points", xytext=(8, 8), fontsize=8, color="#777777")

    # CBS star
    ax.scatter(6, E_CBS, color=C_CBS, s=300, zorder=6, marker="*", edgecolors="white", linewidths=2)
    ax.annotate(f"CBS\n{E_CBS:.6f}", (6, E_CBS),
                textcoords="offset points", xytext=(-50, 12),
                fontsize=9, fontweight="bold", color=C_CBS)

    # Gold CBS
    ax.scatter(6.3, E_CBS_gold, color=C_GOLD, s=100, zorder=5, marker="D", edgecolors="white", linewidths=1.5)
    ax.annotate(f"Gold\nerr={cbs_err:.0f} µHa", (6.3, E_CBS_gold),
                textcoords="offset points", xytext=(8, -10), fontsize=8, color=C_GOLD)

    ax.set_xlim(0, 7.5)

legend_elements = [
    mpatches.Patch(color=C_QPU, label="ORIQX QPU (DZ, cpu+gpu+qpu)"),
    mpatches.Patch(color=C_LOCAL, label="PySCF Local (TZ, l=3 limit)"),
    mpatches.Patch(color=C_CBS, label="CBS Extrapolated (DZ+TZ)"),
    mpatches.Patch(color=C_GOLD, label="CBS Gold (TZ+QZ)"),
    mpatches.Patch(color="#555555", label="QZ (avoided, 93% cost saving)"),
]
fig.legend(handles=legend_elements, loc="lower center", ncol=5, fontsize=9,
           bbox_to_anchor=(0.5, -0.08), facecolor=DARK_BG, edgecolor="#333333",
           labelcolor=C_WHITE)

plt.tight_layout()
save(fig, "05_cbs_extrapolation.png")

# ======================================================================
# PLOT 6: Shot Architecture (what runs where)
# ======================================================================
fig, ax = plt.subplots(figsize=(14, 7))
fig.patch.set_facecolor(DARK_BG)
style_ax(ax, "CBS Shot Architecture: DZ on ORIQX QPU, TZ on Local PySCF",
         "", "ORIQX Time Units (tu)")

mol_list = list(molecules.keys())
x_pos = np.arange(len(mol_list))
bar_w = 0.35

dz_times = [PREFLIGHT[f"{m}/cc-pVDZ"]["gpu"] for m in mol_list]
dz_n = [PREFLIGHT[f"{m}/cc-pVDZ"]["n"] for m in mol_list]

bars1 = ax.bar(x_pos - bar_w/2, dz_times, bar_w, color=C_QPU,
               edgecolor="white", linewidth=0.5, label="DZ → ORIQX QPU (tu)")
bars2 = ax.bar(x_pos + bar_w/2, [2311]*3, bar_w, color="#333344",
               edgecolor="#555555", linewidth=0.5, label="DZ → cpu-only baseline (tu)", alpha=0.5)

for i, (b, t) in enumerate(zip(bars1, dz_times)):
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 20,
            f"n={dz_n[i]}\n{t:.0f} tu\n[QPU]",
            ha="center", va="bottom", fontsize=9, fontweight="bold", color=C_QPU)

for i, b in enumerate(bars2):
    speedup = 2311 / dz_times[i]
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 20,
            f"2311 tu\n{speedup:.0f}x slower",
            ha="center", va="bottom", fontsize=8, color=C_GREY)

# TZ annotation
from pyscf import gto
tz_n = []
for m, atoms in molecules.items():
    atom_str = "\n".join(f"{sym} {x} {y} {z}" for sym, (x, y, z) in atoms)
    mol_obj = gto.M(atom=atom_str, basis="cc-pVTZ", unit="Angstrom", verbose=0)
    tz_n.append(mol_obj.nao)

for i, m in enumerate(mol_list):
    ax.text(x_pos[i], -180,
            f"TZ: n={tz_n[i]} (local)\nl=3 → PySCF only",
            ha="center", va="top", fontsize=9, color=C_LOCAL, fontweight="bold")

ax.set_xticks(x_pos)
ax.set_xticklabels([f"{m}\nDZ+TZ → CBS" for m in mol_list],
                    fontsize=11, fontweight="bold", color=C_WHITE)
ax.set_ylim(-250, 2800)
ax.legend(fontsize=10, loc="upper right")

save(fig, "06_shot_architecture.png")

# ======================================================================
# PLOT 7: Pareto Frontier (Time vs Accuracy)
# ======================================================================
fig, ax = plt.subplots(figsize=(12, 8))
fig.patch.set_facecolor(DARK_BG)
style_ax(ax, "Pareto Frontier: Time vs Accuracy (ORIQX Hardware Routing)",
         "Time (tu)", "Accuracy Error (µHa)")

for key in sorted(PREFLIGHT.keys()):
    pf = PREFLIGHT[key]
    err = abs(ORIQX_E[key] - PYSCF[key]) * 1e6

    mol = key.split("/")[0]
    marker = {"H2O": "o", "CH4": "s", "NH3": "D"}[mol]
    color = {"H2O": "#00d4aa", "CH4": "#6366f1", "NH3": "#f59e0b"}[mol]

    # cpu+gpu point
    ax.scatter(pf["gpu"], err, color=color, s=120, marker=marker, zorder=5,
               edgecolors="white", linewidths=1.5)
    # cpu-only point (same accuracy, more time)
    ax.scatter(pf["cpu"], err, color=color, s=60, marker=marker, zorder=4, alpha=0.3)
    # Arrow from cpu-only to cpu+gpu
    ax.annotate("", xy=(pf["gpu"], err), xytext=(pf["cpu"], err),
                arrowprops=dict(arrowstyle="->", color=color, alpha=0.3, lw=1))

# Legend
from matplotlib.lines import Line2D
legend_elems = [
    Line2D([0], [0], marker="o", color="w", markerfacecolor="#00d4aa", markersize=10, label="H2O"),
    Line2D([0], [0], marker="s", color="w", markerfacecolor="#6366f1", markersize=10, label="CH4"),
    Line2D([0], [0], marker="D", color="w", markerfacecolor="#f59e0b", markersize=10, label="NH3"),
    Line2D([0], [0], color=C_GREY, linestyle="--", label="Arrows: cpu-only → cpu+gpu"),
]
ax.legend(handles=legend_elems, fontsize=10, loc="upper right",
          facecolor=CARD_BG, edgecolor="#333333", labelcolor=C_WHITE)

ax.set_xscale("log")
ax.set_xlim(50, 5000)
ax.set_ylim(-0.5, 16)

ax.axvspan(50, 200, alpha=0.05, color=C_QPU)
ax.text(110, 15.2, "ORIQX\ncpu+gpu", fontsize=9, color=C_QPU, ha="center", fontweight="bold")
ax.axvspan(1500, 5000, alpha=0.05, color=C_STD)
ax.text(2500, 15.2, "cpu-only\nbaseline", fontsize=9, color=C_STD, ha="center", fontweight="bold")

save(fig, "07_pareto_frontier.png")

# ======================================================================
# PLOT 8: SCF Model Comparison (A/B/C features)
# ======================================================================
fig, ax = plt.subplots(figsize=(12, 6))
fig.patch.set_facecolor(DARK_BG)
style_ax(ax, "SCF Model Variants: Feature Comparison (A / B / C)", "", "")

features = ["Core-H\nGuess", "Early\nCutoff", "DIIS\nD=4", "DIIS\nD=6", "Damping\nalpha", "k=n_occ\nEigsolver", "Fock+E\nin Carry"]
model_a =  [1, 1, 1, 0, 0, 1, 1]
model_b =  [1, 1, 1, 1, 1, 1, 1]
model_c =  [1, 1, 1, 1, 1, 1, 1]

x = np.arange(len(features))
w = 0.25

colors_a = [C_QPU if v else "#222233" for v in model_a]
colors_b = [C_LOCAL if v else "#222233" for v in model_b]
colors_c = [C_GOLD if v else "#222233" for v in model_c]

ax.bar(x - w, [0.8]*len(features), w, color=colors_a, edgecolor="white", linewidth=0.5)
ax.bar(x,     [0.8]*len(features), w, color=colors_b, edgecolor="white", linewidth=0.5)
ax.bar(x + w, [0.8]*len(features), w, color=colors_c, edgecolor="white", linewidth=0.5)

# Labels
for i in range(len(features)):
    if model_a[i]: ax.text(i - w, 0.85, "A", ha="center", fontsize=9, fontweight="bold", color=C_QPU)
    if model_b[i]: ax.text(i,     0.85, "B", ha="center", fontsize=9, fontweight="bold", color=C_LOCAL)
    if model_c[i]: ax.text(i + w, 0.85, "C", ha="center", fontsize=9, fontweight="bold", color=C_GOLD)

ax.set_xticks(x)
ax.set_xticklabels(features, fontsize=10, color=C_WHITE)
ax.set_yticks([])
ax.set_ylim(0, 1.2)

legend_elems = [
    mpatches.Patch(color=C_QPU, label="Model A (small mol, D=4)"),
    mpatches.Patch(color=C_LOCAL, label="Model B (medium mol, D=6, damping)"),
    mpatches.Patch(color=C_GOLD, label="Model C (large mol, max_iter=100)"),
    mpatches.Patch(color="#222233", label="Feature not active"),
]
ax.legend(handles=legend_elems, fontsize=9, loc="upper right",
          facecolor=CARD_BG, edgecolor="#333333", labelcolor=C_WHITE)

save(fig, "08_model_comparison.png")

# ======================================================================
# PLOT 9: Energy Landscape (all basis sets per molecule)
# ======================================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.patch.set_facecolor(DARK_BG)
fig.suptitle("Energy Landscape: Basis Set Convergence per Molecule",
             fontsize=14, fontweight="bold", color=C_WHITE, y=1.02)

basis_labels = ["STO-3G", "3-21G", "6-31G", "cc-pVDZ", "cc-pVTZ", "cc-pVQZ", "CBS"]
basis_x = [1, 2, 3, 4, 5, 6, 7]

for idx, (mol_name, atoms) in enumerate(molecules.items()):
    ax = axes[idx]
    style_ax(ax, mol_name, "Basis Set", "HF Energy (Hartree)" if idx == 0 else "")

    energies = []
    for basis in ["sto-3g", "3-21g", "6-31g", "cc-pVDZ"]:
        energies.append(PYSCF[f"{mol_name}/{basis}"])
    energies.append(PYSCF_TZ[mol_name])
    energies.append(PYSCF_QZ[mol_name])

    E_CBS = helgaker_two_point(ORIQX_E[f"{mol_name}/cc-pVDZ"], 2, PYSCF_TZ[mol_name], 3)
    energies.append(E_CBS)

    # Color: first 4 have ORIQX data, TZ/QZ local, CBS extrapolated
    point_colors = [C_QPU, C_QPU, C_QPU, C_QPU, C_LOCAL, C_GREY, C_CBS]
    point_sizes = [80, 80, 80, 120, 120, 60, 200]
    markers = ["o", "o", "o", "o", "s", "X", "*"]

    for i, (bx, e, c, s, m) in enumerate(zip(basis_x, energies, point_colors, point_sizes, markers)):
        ax.scatter(bx, e, color=c, s=s, marker=m, zorder=5, edgecolors="white", linewidths=1.5)

    # Connect with line
    ax.plot(basis_x[:6], energies[:6], "-", color=C_GREY, alpha=0.3, linewidth=1)

    ax.set_xticks(basis_x)
    ax.set_xticklabels(basis_labels, fontsize=7, rotation=30, color=C_WHITE)

legend_elements = [
    mpatches.Patch(color=C_QPU, label="ORIQX (cpu+gpu+qpu)"),
    mpatches.Patch(color=C_LOCAL, label="PySCF local (TZ)"),
    mpatches.Patch(color=C_GREY, label="PySCF local (QZ, avoided)"),
    mpatches.Patch(color=C_CBS, label="CBS extrapolated"),
]
fig.legend(handles=legend_elements, loc="lower center", ncol=4, fontsize=9,
           bbox_to_anchor=(0.5, -0.06), facecolor=DARK_BG, edgecolor="#333333",
           labelcolor=C_WHITE)

plt.tight_layout()
save(fig, "09_energy_landscape.png")

# ======================================================================
# PLOT 10: Summary Dashboard
# ======================================================================
fig = plt.figure(figsize=(16, 10))
fig.patch.set_facecolor(DARK_BG)
gs = GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.3)

fig.suptitle("DFT Track — Submission Dashboard",
             fontsize=18, fontweight="bold", color=C_WHITE, y=0.98)

# Panel 1: Speedup gauge
ax1 = fig.add_subplot(gs[0, 0])
style_ax(ax1, "Hardware Speedup", "", "")
speedup_vals = [PREFLIGHT[k]["cpu"]/PREFLIGHT[k]["gpu"] for k in PREFLIGHT]
ax1.barh(["Min", "Avg", "Max"],
         [min(speedup_vals), np.mean(speedup_vals), max(speedup_vals)],
         color=[C_LOCAL, C_GOLD, C_QPU], edgecolor="white", linewidth=0.5, height=0.5)
for i, (label, val) in enumerate(zip(["Min", "Avg", "Max"],
    [min(speedup_vals), np.mean(speedup_vals), max(speedup_vals)])):
    ax1.text(val + 0.3, i, f"{val:.0f}x", va="center", fontsize=12,
             fontweight="bold", color=C_WHITE)
ax1.set_xlim(0, 30)

# Panel 2: DIIS improvement
ax2 = fig.add_subplot(gs[0, 1])
style_ax(ax2, "DIIS Iteration Reduction", "", "")
diis_data = [(k, TRACES[k]["std"].iterations, TRACES[k]["opt"].iterations) for k in TRACES]
labels = [d[0].replace("/", "\n") for d in diis_data]
std_its = [d[1] for d in diis_data]
opt_its = [d[2] for d in diis_data]
x2 = np.arange(len(labels))
ax2.bar(x2 - 0.15, std_its, 0.3, color=C_STD, label="Standard", alpha=0.7)
ax2.bar(x2 + 0.15, opt_its, 0.3, color=C_DIIS, label="DIIS")
ax2.set_xticks(x2)
ax2.set_xticklabels(labels, fontsize=7, color=C_WHITE)
ax2.legend(fontsize=8, loc="upper right")

# Panel 3: CBS errors
ax3 = fig.add_subplot(gs[0, 2])
style_ax(ax3, "CBS Error vs Gold (µHa)", "", "")
cbs_mols = list(molecules.keys())
cbs_errs = []
for m in cbs_mols:
    e_cbs = helgaker_two_point(ORIQX_E[f"{m}/cc-pVDZ"], 2, PYSCF_TZ[m], 3)
    cbs_errs.append(abs(e_cbs - CBS_GOLD[m]) * 1e6)
bars3 = ax3.bar(cbs_mols, cbs_errs, color=[C_QPU, C_LOCAL, C_GOLD],
                edgecolor="white", linewidth=0.5)
for b, e in zip(bars3, cbs_errs):
    ax3.text(b.get_x() + b.get_width()/2, b.get_height() + 20,
             f"{e:.0f}", ha="center", fontsize=11, fontweight="bold", color=C_WHITE)
ax3.axhline(y=500, color=C_STD, linestyle="--", alpha=0.5, label="0.5 mHa threshold")
ax3.legend(fontsize=8)

# Panel 4: Time saving pie
ax4 = fig.add_subplot(gs[1, 0])
style_ax(ax4, "Time Saving", "", "")
saved = 27732 - 1426.8
ax4.pie([1426.8, saved], labels=[f"cpu+gpu\n1,427 tu", f"Saved\n{saved:.0f} tu"],
        colors=[C_QPU, "#222233"], autopct="%1.0f%%",
        textprops={"color": C_WHITE, "fontsize": 10, "fontweight": "bold"},
        wedgeprops={"edgecolor": "white", "linewidth": 0.5},
        startangle=90)

# Panel 5: Module coverage
ax5 = fig.add_subplot(gs[1, 1])
style_ax(ax5, "Module Coverage", "", "")
categories = ["Traced", "Preflighted", "QPU Available"]
counts = [12, 12, 12]
bars5 = ax5.bar(categories, counts, color=[C_QPU, C_LOCAL, C_GOLD],
                edgecolor="white", linewidth=0.5)
for b in bars5:
    ax5.text(b.get_x() + b.get_width()/2, b.get_height() + 0.2,
             "12/12", ha="center", fontsize=12, fontweight="bold", color=C_WHITE)
ax5.set_ylim(0, 15)

# Panel 6: Key metrics text
ax6 = fig.add_subplot(gs[1, 2])
ax6.set_facecolor(CARD_BG)
ax6.set_xticks([])
ax6.set_yticks([])
for spine in ax6.spines.values():
    spine.set_color("#333333")

metrics_text = [
    ("Speedup Range", "14-24x"),
    ("Time Saving", "94.9%"),
    ("DIIS Reduction", "47-67%"),
    ("Max Error", "14.6 µHa"),
    ("CBS Error (H2O)", "470 µHa"),
    ("Carbon", "0.06 g CO2"),
]
for i, (label, val) in enumerate(metrics_text):
    y = 0.88 - i * 0.15
    ax6.text(0.05, y, label, transform=ax6.transAxes, fontsize=11, color=C_GREY)
    ax6.text(0.95, y, val, transform=ax6.transAxes, fontsize=13,
             fontweight="bold", color=C_QPU, ha="right")

ax6.set_title("Key Metrics", fontsize=13, fontweight="bold", color=C_WHITE, pad=10)

save(fig, "10_dashboard.png")

# ======================================================================
print(f"\nDone! {len(os.listdir(PLOT_DIR))} plots saved to {PLOT_DIR}/")
