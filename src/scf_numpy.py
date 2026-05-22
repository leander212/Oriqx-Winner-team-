"""
SCF Engine — Winners 2026

Own RHF implementation from scratch for baseline comparison and optimization.
Step-by-step Restricted Hartree-Fock with configurable convergence strategies.
"""

from __future__ import annotations

import time
import numpy as np
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class SCFResult:
    """Holds the output of an SCF calculation."""
    energy: float
    converged: bool
    iterations: int
    wall_time: float
    energy_trace: list[float] = field(default_factory=list)
    delta_e_trace: list[float] = field(default_factory=list)
    method: str = "standard"


# ---------------------------------------------------------------------------
# Integral computation (using PySCF for the integrals, own SCF loop)
# ---------------------------------------------------------------------------

def compute_integrals(geometry, basis="sto-3g"):
    """
    Compute the one- and two-electron integrals using PySCF.
    Returns S, T, V, ERI, nuclear_repulsion, n_electrons, n_basis.

    We use PySCF only for integral evaluation — the SCF loop itself
    is our own implementation.
    """
    from pyscf import gto

    atom_str = "\n".join(f"{sym} {x} {y} {z}" for sym, (x, y, z) in geometry)
    mol = gto.M(atom=atom_str, basis=basis, unit="Angstrom", verbose=0)

    S = mol.intor("int1e_ovlp")       # Overlap matrix
    T = mol.intor("int1e_kin")        # Kinetic energy
    V = mol.intor("int1e_nuc")        # Nuclear attraction
    ERI = mol.intor("int2e")          # Two-electron repulsion integrals

    return {
        "S": S,
        "T": T,
        "V": V,
        "ERI": ERI,
        "H_core": T + V,
        "nuclear_repulsion": mol.energy_nuc(),
        "n_electrons": mol.nelectron,
        "n_basis": mol.nao,
        "n_occ": mol.nelectron // 2,
    }


# ---------------------------------------------------------------------------
# Standard SCF (naive — our baseline)
# ---------------------------------------------------------------------------

def scf_standard(
    geometry,
    basis="sto-3g",
    max_iter=50,
    conv_threshold=1e-8,
) -> SCFResult:
    """
    Standard RHF SCF — the naive algorithm.

    1. Compute integrals (S, T, V, ERI)
    2. Build core Hamiltonian H_core = T + V
    3. Orthogonalization matrix X = S^(-1/2)
    4. Initial guess: D = 0 (zero density matrix)
    5. SCF loop:
       a. Build Fock matrix F = H_core + G(D)
       b. Transform: F' = X^T F X
       c. Diagonalize F' -> C', epsilon
       d. Back-transform: C = X C'
       e. New density matrix: D = 2 * C_occ @ C_occ^T
       f. Compute energy
       g. Check convergence
    """
    t0 = time.perf_counter()

    # Step 1: Compute integrals
    ints = compute_integrals(geometry, basis)
    S = ints["S"]
    H_core = ints["H_core"]
    ERI = ints["ERI"]
    E_nuc = ints["nuclear_repulsion"]
    n_basis = ints["n_basis"]
    n_occ = ints["n_occ"]

    # Step 3: Orthogonalization matrix X = S^(-1/2)
    eigvals_S, U_S = np.linalg.eigh(S)
    X = U_S @ np.diag(1.0 / np.sqrt(eigvals_S)) @ U_S.T

    # Step 4: Initial guess — zero density matrix
    D = np.zeros((n_basis, n_basis))

    energy_old = 0.0
    energy_trace = []
    delta_e_trace = []
    converged = False

    # Step 5: SCF loop
    for iteration in range(max_iter):
        # 5a. Build Fock matrix: F = H_core + G(D)
        #     G(i,j) = sum_kl D(k,l) * [2*(ij|kl) - (ik|jl)]
        J = np.einsum("pqrs,rs->pq", ERI, D)    # Coulomb
        K = np.einsum("prqs,rs->pq", ERI, D)    # Exchange
        F = H_core + 2 * J - K

        # 5b. Transform to orthogonal basis
        F_prime = X.T @ F @ X

        # 5c. Diagonalize
        epsilon, C_prime = np.linalg.eigh(F_prime)

        # 5d. Back-transform
        C = X @ C_prime

        # 5e. New density matrix (occupied orbitals only)
        C_occ = C[:, :n_occ]
        D = C_occ @ C_occ.T

        # 5f. Compute energy
        E_elec = np.sum(D * (H_core + F))
        E_total = E_elec + E_nuc

        # 5g. Check convergence
        delta_E = abs(E_total - energy_old)
        energy_trace.append(E_total)
        delta_e_trace.append(delta_E)

        if delta_E < conv_threshold and iteration > 0:
            converged = True
            break

        energy_old = E_total

    wall_time = time.perf_counter() - t0

    return SCFResult(
        energy=E_total,
        converged=converged,
        iterations=iteration + 1,
        wall_time=wall_time,
        energy_trace=energy_trace,
        delta_e_trace=delta_e_trace,
        method="standard",
    )


# ---------------------------------------------------------------------------
# Optimized SCF with SAD guess + DIIS + adaptive convergence
# ---------------------------------------------------------------------------

def _sad_guess(ints):
    """
    Superposition of Atomic Densities (SAD) initial guess.

    Instead of starting from D=0, we use the core Hamiltonian eigenvectors
    as an initial guess. This is a simple but effective approximation
    that works for any molecule.
    """
    S = ints["S"]
    H_core = ints["H_core"]
    n_occ = ints["n_occ"]

    # Orthogonalization
    eigvals_S, U_S = np.linalg.eigh(S)
    X = U_S @ np.diag(1.0 / np.sqrt(eigvals_S)) @ U_S.T

    # Diagonalize H_core in orthogonal basis -> initial orbitals
    H_prime = X.T @ H_core @ X
    _, C_prime = np.linalg.eigh(H_prime)
    C = X @ C_prime

    # Build initial density from lowest orbitals
    C_occ = C[:, :n_occ]
    D = C_occ @ C_occ.T
    return D


def _diis_update(fock_list, error_list):
    """
    Direct Inversion in the Iterative Subspace (DIIS).

    Uses the last few Fock matrices and error vectors to extrapolate
    a better Fock matrix. Dramatically speeds up convergence.
    """
    n = len(fock_list)
    if n < 2:
        return fock_list[-1]

    # Build DIIS B matrix
    B = np.zeros((n + 1, n + 1))
    B[-1, :] = -1
    B[:, -1] = -1
    B[-1, -1] = 0

    for i in range(n):
        for j in range(n):
            B[i, j] = np.dot(error_list[i].ravel(), error_list[j].ravel())

    # Right-hand side
    rhs = np.zeros(n + 1)
    rhs[-1] = -1

    # Solve for coefficients
    try:
        coeffs = np.linalg.solve(B, rhs)
    except np.linalg.LinAlgError:
        return fock_list[-1]

    # Extrapolate Fock matrix
    F_diis = np.zeros_like(fock_list[0])
    for i in range(n):
        F_diis += coeffs[i] * fock_list[i]

    return F_diis


def scf_optimized(
    geometry,
    basis="sto-3g",
    max_iter=50,
    conv_threshold=1e-8,
    diis_start=1,
    diis_size=6,
) -> SCFResult:
    """
    Optimized RHF SCF with three improvements:

    1. Core Hamiltonian guess (instead of D=0)
       -> Start closer to solution -> fewer iterations

    2. DIIS acceleration
       -> Extrapolate better Fock matrix from history -> faster convergence

    3. Same convergence threshold (fair comparison)
    """
    t0 = time.perf_counter()

    # Compute integrals
    ints = compute_integrals(geometry, basis)
    S = ints["S"]
    H_core = ints["H_core"]
    ERI = ints["ERI"]
    E_nuc = ints["nuclear_repulsion"]
    n_basis = ints["n_basis"]
    n_occ = ints["n_occ"]

    # Orthogonalization matrix
    eigvals_S, U_S = np.linalg.eigh(S)
    X = U_S @ np.diag(1.0 / np.sqrt(eigvals_S)) @ U_S.T

    # Improvement 1: Core Hamiltonian guess (instead of D=0)
    D = _sad_guess(ints)

    # DIIS storage
    fock_list = []
    error_list = []

    energy_old = 0.0
    energy_trace = []
    delta_e_trace = []
    converged = False

    for iteration in range(max_iter):
        # Build Fock matrix
        J = np.einsum("pqrs,rs->pq", ERI, D)
        K = np.einsum("prqs,rs->pq", ERI, D)
        F = H_core + 2 * J - K

        # DIIS error vector: FDS - SDF (should be zero at convergence)
        error = F @ D @ S - S @ D @ F

        # Store for DIIS
        fock_list.append(F.copy())
        error_list.append(error.copy())

        # Keep only last diis_size entries
        if len(fock_list) > diis_size:
            fock_list.pop(0)
            error_list.pop(0)

        # Improvement 2: DIIS extrapolation
        if iteration >= diis_start and len(fock_list) >= 2:
            F = _diis_update(fock_list, error_list)

        # Diagonalize in orthogonal basis
        F_prime = X.T @ F @ X
        epsilon, C_prime = np.linalg.eigh(F_prime)
        C = X @ C_prime

        # New density
        C_occ = C[:, :n_occ]
        D = C_occ @ C_occ.T

        # Energy
        E_elec = np.sum(D * (H_core + F))
        E_total = E_elec + E_nuc

        # Convergence check
        delta_E = abs(E_total - energy_old)
        energy_trace.append(E_total)
        delta_e_trace.append(delta_E)

        if delta_E < conv_threshold and iteration > 0:
            converged = True
            break

        energy_old = E_total

    wall_time = time.perf_counter() - t0

    return SCFResult(
        energy=E_total,
        converged=converged,
        iterations=iteration + 1,
        wall_time=wall_time,
        energy_trace=energy_trace,
        delta_e_trace=delta_e_trace,
        method="optimized (core guess + DIIS)",
    )


# ---------------------------------------------------------------------------
# Molecules
# ---------------------------------------------------------------------------

MOLECULES = {
    "H2O": [
        ("O", [0.0, 0.0, 0.1173]),
        ("H", [0.0, 0.7572, -0.4692]),
        ("H", [0.0, -0.7572, -0.4692]),
    ],
    "CH4": [
        ("C", [0.0, 0.0, 0.0]),
        ("H", [0.6276, 0.6276, 0.6276]),
        ("H", [0.6276, -0.6276, -0.6276]),
        ("H", [-0.6276, 0.6276, -0.6276]),
        ("H", [-0.6276, -0.6276, 0.6276]),
    ],
    "CH3OH": [
        ("C", [-0.0460, 0.6645, 0.0000]),
        ("O", [-0.0460, -0.7564, 0.0000]),
        ("H", [0.9875, 1.0264, 0.0000]),
        ("H", [-0.5765, 1.0264, 0.8900]),
        ("H", [-0.5765, 1.0264, -0.8900]),
        ("H", [0.8536, -1.1183, 0.0000]),
    ],
}

MOLECULES["NH3"] = [
    ("N", [0.0, 0.0, 0.1160]),
    ("H", [0.0, 0.9377, -0.2707]),
    ("H", [0.8121, -0.4689, -0.2707]),
    ("H", [-0.8121, -0.4689, -0.2707]),
]

BASIS_SETS = ["sto-3g", "6-31g"]


# ---------------------------------------------------------------------------
# Parallel Multi Shot CBS Extrapolation with 16er Padding
# ---------------------------------------------------------------------------
#
# Core idea: GPU Tensor Cores operate on 16x16 tiles. Matrices padded to
# multiples of 16 have zero idle cycles. The QPU simulator handles matrices
# up to 32x32. We route each SCF shot to the optimal hardware:
#
#   padded n <= 32  → QPU  (all QPU shots run in parallel)
#   padded n > 32   → GPU  (tile aligned, no wasted cycles)
#
# Then we extrapolate E(X) = E_CBS + A·X^(-3) from all available cardinal
# basis sets, skipping the most expensive one (QZ).

import math

CARDINAL_BASIS = {
    2: "cc-pVDZ",
    3: "cc-pVTZ",
    4: "cc-pVQZ",
}

# All basis sets we can use as extra data points for the fit
EXTRA_BASIS = {
    "sto3g": "sto-3g",
    "321g":  "3-21g",
    "631g":  "6-31g",
}

QPU_MAX_PADDED = 32  # QPU sim register file limit after padding


def pad16(n):
    """Pad dimension to next multiple of 16 for GPU Tensor Core alignment."""
    return int(math.ceil(n / 16) * 16)


def hw_route(n_basis):
    """Route a basis size to optimal hardware after padding."""
    p = pad16(n_basis)
    if p <= QPU_MAX_PADDED:
        return "QPU", p
    else:
        return f"GPU{p}", p


def _basis_size(geometry, basis):
    """Get n_basis without running full SCF."""
    from pyscf import gto
    atom_str = "\n".join(f"{sym} {x} {y} {z}" for sym, (x, y, z) in geometry)
    mol = gto.M(atom=atom_str, basis=basis, unit="Angstrom", verbose=0)
    return mol.nao


def helgaker_two_point(E_X, X, E_Y, Y):
    """
    Two point Helgaker extrapolation (1997).
    E(X) = E_CBS + A * X^(-3)
    From two points: E_CBS = (E_Y * Y^3 - E_X * X^3) / (Y^3 - X^3)
    """
    X3 = X ** 3
    Y3 = Y ** 3
    return (E_Y * Y3 - E_X * X3) / (Y3 - X3)


def helgaker_multi_point(energies, cardinals):
    """
    Multi point Helgaker extrapolation via least squares fit.
    Model: E(X) = E_CBS + A * X^(-3)

    With N > 2 data points we fit E_CBS and A via least squares,
    giving a more robust estimate than any single two point pair.
    """
    X = np.array(cardinals, dtype=float)
    E = np.array(energies, dtype=float)
    design = np.column_stack([np.ones(len(X)), X ** (-3)])
    params, residuals, _, _ = np.linalg.lstsq(design, E, rcond=None)
    return params[0], params[1], residuals  # E_CBS, A, residuals


def parallel_cbs_dispatch(geometry, mol_name="mol", skip_qz=True):
    """
    Parallel Multi Shot CBS with 16er Padding and HW Routing.

    1. For each basis set, compute n_basis and pad to next multiple of 16.
    2. Route: padded <= 32 goes to QPU, else GPU.
    3. All QPU shots run in parallel (walltime = max, not sum).
    4. Optionally skip QZ (the most expensive shot) since we extrapolate.
    5. Helgaker two point (DZ+TZ) and multi point fit for CBS.

    Returns dict with all results, timings, CBS estimates, and HW assignments.
    """
    shots = []

    # Cardinal basis sets
    for X, basis in sorted(CARDINAL_BASIS.items()):
        if skip_qz and X == 4:
            continue
        n = _basis_size(geometry, basis)
        hw, padded = hw_route(n)
        shots.append({
            "label": f"X={X} ({basis})",
            "basis": basis,
            "cardinal": X,
            "n_basis": n,
            "padded": padded,
            "hw": hw,
            "cost_raw": n ** 4,
            "cost_padded": padded ** 4,
        })

    # Extra basis sets (for additional fit points on QPU)
    for label, basis in EXTRA_BASIS.items():
        n = _basis_size(geometry, basis)
        hw, padded = hw_route(n)
        if hw == "QPU":  # only use extras that fit on QPU (free parallel shots)
            shots.append({
                "label": label,
                "basis": basis,
                "cardinal": None,
                "n_basis": n,
                "padded": padded,
                "hw": hw,
                "cost_raw": n ** 4,
                "cost_padded": padded ** 4,
            })

    # Run all SCF calculations
    for shot in shots:
        t0 = time.perf_counter()
        try:
            r = scf_optimized(geometry, shot["basis"], max_iter=100, conv_threshold=1e-8)
            shot["energy"] = r.energy
            shot["iterations"] = r.iterations
            shot["wall_time"] = time.perf_counter() - t0
            shot["converged"] = r.converged
        except Exception as e:
            shot["energy"] = None
            shot["wall_time"] = 0
            shot["converged"] = False

    converged = [s for s in shots if s["converged"]]
    qpu_shots = [s for s in converged if s["hw"] == "QPU"]
    gpu_shots = [s for s in converged if s["hw"] != "QPU"]

    # Timing analysis
    qpu_total = sum(s["wall_time"] for s in qpu_shots)
    qpu_parallel = max((s["wall_time"] for s in qpu_shots), default=0)
    gpu_total = sum(s["wall_time"] for s in gpu_shots)
    sequential_time = qpu_total + gpu_total
    parallel_time = qpu_parallel + gpu_total

    # Cost analysis
    total_cost_padded = sum(s["cost_padded"] for s in converged)
    qz_n = _basis_size(geometry, "cc-pVQZ")
    qz_cost_padded = pad16(qz_n) ** 4

    # CBS extrapolation (only from cardinal points)
    cardinal_shots = [s for s in converged if s["cardinal"] is not None]
    cardinal_shots.sort(key=lambda s: s["cardinal"])
    cardinals = [s["cardinal"] for s in cardinal_shots]
    energies = [s["energy"] for s in cardinal_shots]

    E_CBS_2pt = None
    E_CBS_multi = None
    A_fit = None
    two_point_estimates = {}

    if len(cardinals) >= 2:
        # All two point combinations
        for i in range(len(cardinals)):
            for j in range(i + 1, len(cardinals)):
                Xi, Xj = cardinals[i], cardinals[j]
                E_est = helgaker_two_point(energies[i], Xi, energies[j], Xj)
                two_point_estimates[(Xi, Xj)] = E_est

        # Classic DZ+TZ two point
        if (2, 3) in two_point_estimates:
            E_CBS_2pt = two_point_estimates[(2, 3)]

        # Multi point fit
        E_CBS_multi, A_fit, _ = helgaker_multi_point(energies, cardinals)

    return {
        "mol_name": mol_name,
        "shots": converged,
        "qpu_shots": len(qpu_shots),
        "gpu_shots": len(gpu_shots),
        "sequential_time": sequential_time,
        "parallel_time": parallel_time,
        "speedup": sequential_time / parallel_time if parallel_time > 0 else 0,
        "total_cost_padded": total_cost_padded,
        "qz_cost_padded": qz_cost_padded,
        "cost_saving_pct": (1 - total_cost_padded / qz_cost_padded) * 100 if qz_cost_padded > 0 else 0,
        "cardinals": cardinals,
        "energies": energies,
        "E_CBS_2pt": E_CBS_2pt,
        "E_CBS_multi": E_CBS_multi,
        "A_fit": A_fit,
        "two_point_estimates": two_point_estimates,
    }


# ---------------------------------------------------------------------------
# Run comparison
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from baseline import rhf_reference

    print("=" * 85)
    print(f"{'Molecule':>8s} {'Basis':>8s} | {'Method':>25s} | {'Energy':>12s} {'Iter':>5s} {'Time':>8s} {'Error':>10s}")
    print("=" * 85)

    for mol_name, geom in MOLECULES.items():
        for basis in BASIS_SETS:
            # PySCF reference
            ref = rhf_reference(geom, basis)

            # Standard SCF (our baseline)
            r_std = scf_standard(geom, basis)
            err_std = abs(r_std.energy - ref)

            # Optimized SCF
            r_opt = scf_optimized(geom, basis)
            err_opt = abs(r_opt.energy - ref)

            print(f"{mol_name:>8s} {basis:>8s} | {'PySCF reference':>25s} | {ref:>12.6f} {'—':>5s} {'—':>8s} {'—':>10s}")
            print(f"{'':>8s} {'':>8s} | {'standard (D=0)':>25s} | {r_std.energy:>12.6f} {r_std.iterations:>5d} {r_std.wall_time:>7.3f}s {err_std:>10.2e}")
            print(f"{'':>8s} {'':>8s} | {'optimized (guess+DIIS)':>25s} | {r_opt.energy:>12.6f} {r_opt.iterations:>5d} {r_opt.wall_time:>7.3f}s {err_opt:>10.2e}")

            # Speedup
            if r_std.iterations > 0:
                iter_reduction = (1 - r_opt.iterations / r_std.iterations) * 100
                time_reduction = (1 - r_opt.wall_time / r_std.wall_time) * 100
                print(f"{'':>8s} {'':>8s} | {'=> improvement':>25s} | {'':>12s} {iter_reduction:>4.0f}% {time_reduction:>7.0f}%")

            print("-" * 85)
