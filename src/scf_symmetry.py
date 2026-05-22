"""
SCF with Symmetry-Adapted Block Diagonalization
================================================

Core idea: For molecules with spatial symmetry (C2v, Td, etc.),
the Fock matrix is block-diagonal in the symmetry-adapted basis.
Instead of diagonalizing one big NxN matrix, we diagonalize
several smaller blocks independently — which can run in parallel
on different hardware.

Uses PySCF's symmetry-adapted orbital basis (symm_orb) for
correct irrep decomposition, then does the SCF loop ourselves.
"""

from __future__ import annotations

import time
import numpy as np
from dataclasses import dataclass, field


@dataclass
class SCFResult:
    energy: float
    converged: bool
    iterations: int
    wall_time: float
    energy_trace: list[float] = field(default_factory=list)
    delta_e_trace: list[float] = field(default_factory=list)
    method: str = "symmetry-block"
    n_blocks: int = 0
    block_sizes: list[int] = field(default_factory=list)
    group_name: str = "C1"


def get_symmetry_blocks(geometry, basis="sto-3g"):
    """
    Use PySCF to get the symmetry-adapted basis transformation matrices.

    Returns:
        mol: PySCF mol object
        irrep_names: list of irrep names (e.g. ['A1', 'B1', 'B2'])
        symm_orbs: list of (n_basis, n_irrep_basis) matrices
                   that transform AO basis -> symmetry-adapted basis
    """
    from pyscf import gto

    atom_str = "\n".join(f"{sym} {x} {y} {z}" for sym, (x, y, z) in geometry)
    mol = gto.M(atom=atom_str, basis=basis, unit="Angstrom", verbose=0,
                symmetry=True)

    return mol, mol.irrep_name, mol.symm_orb


def compute_integrals_sym(geometry, basis="sto-3g"):
    """
    Compute integrals + symmetry-adapted basis in one shot.
    """
    from pyscf import gto

    atom_str = "\n".join(f"{sym} {x} {y} {z}" for sym, (x, y, z) in geometry)
    mol = gto.M(atom=atom_str, basis=basis, unit="Angstrom", verbose=0,
                symmetry=True)

    S = mol.intor("int1e_ovlp")
    T = mol.intor("int1e_kin")
    V = mol.intor("int1e_nuc")
    ERI = mol.intor("int2e")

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
        "mol": mol,
        "irrep_names": list(mol.irrep_name),
        "symm_orbs": list(mol.symm_orb),
        "group_name": mol.groupname,
    }


def _solve_block_geneig(F_block, S_block):
    """
    Solve generalized eigenvalue problem F c = eps S c
    for a single symmetry block.

    Returns (eigenvalues, eigenvectors_in_block_basis)
    """
    s_eig, s_vec = np.linalg.eigh(S_block)
    mask = s_eig > 1e-10
    s_eig = s_eig[mask]
    s_vec = s_vec[:, mask]

    X = s_vec @ np.diag(1.0 / np.sqrt(s_eig)) @ s_vec.T
    F_orth = X.T @ F_block @ X
    eps, C_orth = np.linalg.eigh(F_orth)
    C_block = X @ C_orth

    return eps, C_block


# ---------------------------------------------------------------------------
# Symmetry-adapted SCF
# ---------------------------------------------------------------------------

def scf_symmetry_blocks(
    geometry,
    basis="sto-3g",
    max_iter=50,
    conv_threshold=1e-8,
) -> SCFResult:
    """
    RHF SCF using PySCF's symmetry-adapted basis for block diagonalization.

    The Fock matrix is projected into each irrep subspace:
        F_Γ = U_Γ^T @ F @ U_Γ
    where U_Γ are PySCF's symm_orb matrices.

    Each block is diagonalized independently (parallelizable on ORIQX).
    Eigenvalues from all blocks are merged and sorted (Aufbau).
    """
    t0 = time.perf_counter()

    ints = compute_integrals_sym(geometry, basis)
    S = ints["S"]
    H_core = ints["H_core"]
    ERI = ints["ERI"]
    E_nuc = ints["nuclear_repulsion"]
    n_basis = ints["n_basis"]
    n_occ = ints["n_occ"]
    irrep_names = ints["irrep_names"]
    symm_orbs = ints["symm_orbs"]
    group_name = ints["group_name"]

    n_blocks = len(irrep_names)
    block_sizes = [U.shape[1] for U in symm_orbs]

    # Verify completeness: sum of block sizes must equal n_basis
    assert sum(block_sizes) == n_basis, \
        f"Block sizes {block_sizes} sum to {sum(block_sizes)}, expected {n_basis}"

    # Pre-project S into blocks (constant across iterations)
    S_blocks = [U.T @ S @ U for U in symm_orbs]

    # Full orthogonalization for initial guess
    eigvals_S, U_S = np.linalg.eigh(S)
    X_full = U_S @ np.diag(1.0 / np.sqrt(eigvals_S)) @ U_S.T

    # Core Hamiltonian initial guess
    H_prime = X_full.T @ H_core @ X_full
    _, C_prime = np.linalg.eigh(H_prime)
    C = X_full @ C_prime
    C_occ = C[:, :n_occ]
    D = C_occ @ C_occ.T

    energy_old = 0.0
    energy_trace = []
    delta_e_trace = []
    converged = False

    for iteration in range(max_iter):
        # Build Fock matrix (full)
        J = np.einsum("pqrs,rs->pq", ERI, D)
        K = np.einsum("prqs,rs->pq", ERI, D)
        F = H_core + 2 * J - K

        # === BLOCK DIAGONALIZATION ===
        # Project F into each irrep block and diagonalize independently
        all_eps = []
        all_vecs = []  # eigenvectors in full AO basis

        for i, (U_gamma, S_blk) in enumerate(zip(symm_orbs, S_blocks)):
            F_blk = U_gamma.T @ F @ U_gamma

            eps_blk, C_blk = _solve_block_geneig(F_blk, S_blk)

            # Transform back to full AO basis
            C_full = U_gamma @ C_blk

            for j in range(len(eps_blk)):
                all_eps.append(eps_blk[j])
                all_vecs.append(C_full[:, j])

        # Sort by eigenvalue (Aufbau) and reconstruct C
        order = np.argsort(all_eps)
        C = np.column_stack([all_vecs[k] for k in order])

        # New density
        C_occ = C[:, :n_occ]
        D = C_occ @ C_occ.T

        # Energy
        E_elec = np.sum(D * (H_core + F))
        E_total = E_elec + E_nuc

        # Convergence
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
        method=f"symmetry-block ({group_name}, {n_blocks} blocks)",
        n_blocks=n_blocks,
        block_sizes=block_sizes,
        group_name=group_name,
    )


# ---------------------------------------------------------------------------
# Combined: symmetry blocks + DIIS
# ---------------------------------------------------------------------------

def _diis_update(fock_list, error_list):
    """DIIS extrapolation (same as scf_numpy._diis_update)."""
    n = len(fock_list)
    if n < 2:
        return fock_list[-1]

    B = np.zeros((n + 1, n + 1))
    B[-1, :] = -1
    B[:, -1] = -1
    B[-1, -1] = 0

    for i in range(n):
        for j in range(n):
            B[i, j] = np.dot(error_list[i].ravel(), error_list[j].ravel())

    rhs = np.zeros(n + 1)
    rhs[-1] = -1

    try:
        coeffs = np.linalg.solve(B, rhs)
    except np.linalg.LinAlgError:
        return fock_list[-1]

    F_diis = np.zeros_like(fock_list[0])
    for i in range(n):
        F_diis += coeffs[i] * fock_list[i]

    return F_diis


def scf_symmetry_diis(
    geometry,
    basis="sto-3g",
    max_iter=50,
    conv_threshold=1e-8,
    diis_start=1,
    diis_size=6,
) -> SCFResult:
    """
    Symmetry block diag + DIIS convergence acceleration.
    """
    t0 = time.perf_counter()

    ints = compute_integrals_sym(geometry, basis)
    S = ints["S"]
    H_core = ints["H_core"]
    ERI = ints["ERI"]
    E_nuc = ints["nuclear_repulsion"]
    n_basis = ints["n_basis"]
    n_occ = ints["n_occ"]
    irrep_names = ints["irrep_names"]
    symm_orbs = ints["symm_orbs"]
    group_name = ints["group_name"]

    n_blocks = len(irrep_names)
    block_sizes = [U.shape[1] for U in symm_orbs]

    S_blocks = [U.T @ S @ U for U in symm_orbs]

    # Full orthogonalization for initial guess
    eigvals_S, U_S = np.linalg.eigh(S)
    X_full = U_S @ np.diag(1.0 / np.sqrt(eigvals_S)) @ U_S.T

    # Core Hamiltonian guess
    H_prime = X_full.T @ H_core @ X_full
    _, C_prime = np.linalg.eigh(H_prime)
    C = X_full @ C_prime
    C_occ = C[:, :n_occ]
    D = C_occ @ C_occ.T

    # DIIS storage
    fock_list = []
    error_list = []

    energy_old = 0.0
    energy_trace = []
    delta_e_trace = []
    converged = False

    for iteration in range(max_iter):
        # Build Fock
        J = np.einsum("pqrs,rs->pq", ERI, D)
        K = np.einsum("prqs,rs->pq", ERI, D)
        F = H_core + 2 * J - K

        # DIIS
        error = F @ D @ S - S @ D @ F
        fock_list.append(F.copy())
        error_list.append(error.copy())
        if len(fock_list) > diis_size:
            fock_list.pop(0)
            error_list.pop(0)

        if iteration >= diis_start and len(fock_list) >= 2:
            F = _diis_update(fock_list, error_list)

        # Block diagonalization
        all_eps = []
        all_vecs = []

        for i, (U_gamma, S_blk) in enumerate(zip(symm_orbs, S_blocks)):
            F_blk = U_gamma.T @ F @ U_gamma
            eps_blk, C_blk = _solve_block_geneig(F_blk, S_blk)
            C_full = U_gamma @ C_blk
            for j in range(len(eps_blk)):
                all_eps.append(eps_blk[j])
                all_vecs.append(C_full[:, j])

        order = np.argsort(all_eps)
        C = np.column_stack([all_vecs[k] for k in order])

        C_occ = C[:, :n_occ]
        D = C_occ @ C_occ.T

        E_elec = np.sum(D * (H_core + F))
        E_total = E_elec + E_nuc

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
        method=f"symmetry+DIIS ({group_name}, {n_blocks} blocks)",
        n_blocks=n_blocks,
        block_sizes=block_sizes,
        group_name=group_name,
    )


# ---------------------------------------------------------------------------
# Comparison runner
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
    "NH3": [
        ("N", [0.0, 0.0, 0.1173]),
        ("H", [0.0, 0.9377, -0.2737]),
        ("H", [0.8121, -0.4689, -0.2737]),
        ("H", [-0.8121, -0.4689, -0.2737]),
    ],
}


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "/Users/leander/Desktop/Hackathon QRiQX/pareto/submissions/winners-2026/src")

    from scf_numpy import scf_standard, scf_optimized
    from pyscf_baseline import rhf_reference

    print()
    print("=" * 115)
    print("QUALITATIVE COMPARISON: Standard vs Optimized vs Symmetry-Block vs Symmetry+DIIS")
    print("=" * 115)

    for mol_name, geom in MOLECULES.items():
        for basis in ["sto-3g", "6-31g"]:
            # PySCF reference
            ref = rhf_reference(geom, basis)

            # 1) Standard
            r1 = scf_standard(geom, basis)
            e1 = abs(r1.energy - ref)

            # 2) Optimized (DIIS only)
            r2 = scf_optimized(geom, basis)
            e2 = abs(r2.energy - ref)

            # 3) Symmetry blocks only
            r3 = scf_symmetry_blocks(geom, basis)
            e3 = abs(r3.energy - ref)

            # 4) Symmetry + DIIS
            r4 = scf_symmetry_diis(geom, basis)
            e4 = abs(r4.energy - ref)

            print(f"\n--- {mol_name} / {basis} (PySCF ref: {ref:.8f} Ha) ---")
            print(f"  {'Method':45s} {'Energy':>14s} {'Error':>12s} {'Iter':>5s} {'Time':>8s} {'Blocks':>12s}")
            print(f"  {'Standard (D=0, no symmetry)':45s} {r1.energy:>14.8f} {e1:>12.2e} {r1.iterations:>5d} {r1.wall_time:>7.3f}s {'[' + str(r1.iterations) + ']':>12s}")
            print(f"  {'Optimized (core guess + DIIS)':45s} {r2.energy:>14.8f} {e2:>12.2e} {r2.iterations:>5d} {r2.wall_time:>7.3f}s {'[1]':>12s}")
            print(f"  {r3.method:45s} {r3.energy:>14.8f} {e3:>12.2e} {r3.iterations:>5d} {r3.wall_time:>7.3f}s {str(r3.block_sizes):>12s}")
            print(f"  {r4.method:45s} {r4.energy:>14.8f} {e4:>12.2e} {r4.iterations:>5d} {r4.wall_time:>7.3f}s {str(r4.block_sizes):>12s}")

    print()
    print("=" * 115)
    print("KEY INSIGHT:")
    print("  Block sizes show how diag splits across hardware.")
    print("  e.g. H2O C2v [4,1,2] = 3 independent eigenproblems on 3 nodes.")
    print("  J/K build stays full (dominant cost), but diag step parallelizes.")
    print("  For large basis sets (cc-pVTZ, cc-pVQZ), diag cost grows → blocks help more.")
    print("=" * 115)
