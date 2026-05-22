"""
Custom SCF as a uniqx-traced module  —  DFT Track.

Layer 3 of the implementation stack (see docs/strategy.md).

Module catalogue
----------------
  build_module     : MAIN ENTRY POINT — automatically selects A/B/C
  build_module_A   : Model A  — Core-H Guess + while_loop + Damping + k=n_occ
  build_module_B   : Model B  — Model A + DIIS acceleration (Pulay 1980)
  build_module_C   : Model C  — Model B with conservative defaults
  compare_modules  : side-by-side IR comparison of all models

Automatic model selection (build_module)
----------------------------------------
  n_basis <= 9   → Model A  (H2O/sto-3g, CH4/sto-3g)
  n_basis <= 20  → Model B  (CH3OH/sto-3g, H2O/6-31g)
  n_basis >  20  → Model C  (large systems)

Optimizations vs. built-in rhf_module (hartree_fock.py)
-------------------------------------------------------
  OPT 1  Core-Hamiltonian Initial Guess  (instead of D=0)
  OPT 2  while_loop + |dE|<tol          (instead of fori_loop with fixed iteration)
  OPT 3  Damping for the first N iterations
  OPT 4  k=n_occ in ux.eigs             (instead of k=n, only occupied orbitals)
  OPT 5  Fock + energy in carry          (no extra coulomb_jk after the loop)
  OPT 6  DIIS acceleration              (Model B/C: Pulay extrapolation)
"""

from __future__ import annotations

try:
    import uniqx as ux
    from uniqx.core import types
    from uniqx.core.tracing import to_module
    from uniqx.domains.chemistry.basis import extract_basis
    from uniqx.domains.chemistry.kernels import (
        overlap,
        kinetic,
        nuclear,
        coulomb_jk,
    )
    _UNIQX_AVAILABLE = True
except ImportError:
    _UNIQX_AVAILABLE = False


# ===================================================================
#  Model A  —  Custom SCF
# ===================================================================
#
#  WHY THESE OPTIMIZATIONS?
#
#  The built-in rhf_module has three structural weaknesses:
#
#  (a) D=0 initial density.  The density matrix starts at zero. This is
#      far from the converged state — the SCF needs ~20 iterations for
#      H2O/sto-3g.  SOLUTION: We diagonalize the core Hamiltonian
#      H_core once BEFORE the loop and build an initial density from it.
#      This gives ~9 iterations.
#
#  (b) fori_loop with fixed iteration count.  Even if the energy has
#      already converged after 9 iterations, the loop continues until
#      max_iter=50.  That is 41 wasted coulomb_jk calls (each O(n^4)).
#      SOLUTION: while_loop with termination condition |dE| < 1e-8.
#
#  (c) Extra coulomb_jk AFTER the loop.  The built-in recomputes the
#      Fock matrix outside the loop for the final energy.  SOLUTION:
#      We carry the Fock matrix and the energy in the carry — zero
#      additional coulomb_jk calls.
#
#  Additionally:
#
#  (d) k=n in ux.eigs.  The built-in solves the FULL eigenproblem
#      (all n eigenvectors).  We only need the n_occ lowest — this is
#      a smaller problem and saves computation time.
#
#  (e) Damping.  For polar molecules (H2O, NH3, HF) the density
#      oscillates strongly in the first iterations.  Linear damping
#      D_new = alpha*D_new + (1-alpha)*D_old smooths this out.
#
# ===================================================================


def build_module_A(
    atoms: list,
    basis_info,
    max_iter: int = 50,
    tol: float = 1e-8,
    alpha: float = 0.7,
    damp_iters: int = 2,
):
    """Model-A SCF module as a traced ir.Module.

    Parameters
    ----------
    atoms : list of (symbol, [x, y, z])
        Molecular geometry in Angstrom.
    basis_info : BasisInfo
        Result of ``extract_basis(atoms, basis_name)``.
    max_iter : int
        Maximum SCF iterations (terminates when converged).
    tol : float
        Convergence threshold for |dE| in Hartree.
    alpha : float
        Fraction of the new density during damping (0 < alpha <= 1).
    damp_iters : int
        Number of damped iterations at the beginning.

    Returns
    -------
    ir.Module
        Traced module for ``uniqx.preflight()`` / ``uniqx.submit()``.
    """
    if not _UNIQX_AVAILABLE:
        raise ImportError("uniqx SDK is required to build the traced module.")

    # ------------------------------------------------------------------
    # Compile-time constants  (baked into the IR)
    # ------------------------------------------------------------------
    n       = basis_info.n_basis          # number of AO basis functions
    n2      = n * n                       # size of a flat n x n matrix
    n_occ   = basis_info.n_electrons // 2 # occupied spatial orbitals
    n_atoms = basis_info.n_atoms
    np_     = basis_info.n_prim           # max primitives per contraction
    lmax    = basis_info.lmax
    e_nuc   = basis_info.nuclear_repulsion
    T       = types.tensor

    # ------------------------------------------------------------------
    # Carry layout
    # ------------------------------------------------------------------
    # The while_loop carries a single flat f64 vector ("carry") through
    # all iterations.  We pack the following into it:
    #
    #   Offset      Field              Size      Purpose
    #   ─────────   ──────────────     ───────   ─────────────────────
    #   0           Density matrix P   n2        current density (flat)
    #   n2          Fock matrix  F     n2        OPT 5: carry Fock along
    #   2*n2        Energy       E     1         current total energy
    #   2*n2+1      Delta-E     dE     1         E(iter) - E(iter-1)
    #   2*n2+2      Counter     ct     1         counts down from max_iter
    #
    carry_size = 2 * n2 + 3

    OFF_P  = 0
    OFF_F  = n2
    OFF_E  = 2 * n2
    OFF_DE = OFF_E + 1
    OFF_CT = OFF_DE + 1

    # ==================================================================
    # Traced function  —  compiled on invocation and returned as IR.
    # Everything inside @to_module is NOT executed immediately but only
    # recorded ("traced").
    # ==================================================================

    @to_module
    def _scf(exps_in, coeffs_in, centers_in, ang_in, atom_coords_in, charges_in):

        # ==============================================================
        # PHASE 1:  Reshape inputs from flat to matrix form
        # ==============================================================
        # extract_basis returns all data as flat lists.  The chemistry
        # kernels expect 2D tensors.
        #
        #   exps    [n, np_]    Gaussian primitive exponents
        #   coeffs  [n, np_]    contraction coefficients
        #   centers [n, 3]      basis function centers (x,y,z)
        #   ang     [n, 3]      angular momentum quantum numbers (lx,ly,lz)
        # ==============================================================
        exps    = ux.reshape(exps_in,    shape=[n, np_], result_type=T("f64", [n, np_]))
        coeffs  = ux.reshape(coeffs_in,  shape=[n, np_], result_type=T("f64", [n, np_]))
        centers = ux.reshape(centers_in, shape=[n, 3],   result_type=T("f64", [n, 3]))
        ang     = ux.reshape(ang_in,     shape=[n, 3],   result_type=T("f64", [n, 3]))
        atom_coords = ux.reshape(
            atom_coords_in, shape=[n_atoms, 3], result_type=T("f64", [n_atoms, 3])
        )

        # ==============================================================
        # PHASE 2:  One-electron integrals  S, T, V, H_core
        # ==============================================================
        # These are computed only ONCE (before the loop).
        #
        #   S = overlap matrix        <i|j>
        #   T = kinetic energy        <i|-1/2 nabla^2|j>
        #   V = nuclear attraction    <i|-Z_A/r_A|j>
        #   H_core = T + V            one-electron Hamiltonian
        #
        # The kernels return FLAT tensors (n*n elements).
        # ==============================================================
        s_flat = overlap(exps, coeffs, centers, ang,
                         n_basis=n, n_prim=np_, lmax=lmax)
        t_flat = kinetic(exps, coeffs, centers, ang,
                         n_basis=n, n_prim=np_, lmax=lmax)
        v_flat = nuclear(exps, coeffs, centers, ang,
                         atom_coords, charges_in,
                         n_basis=n, n_atoms=n_atoms, n_prim=np_, lmax=lmax)

        hcore_flat = t_flat + v_flat
        s_mat     = ux.reshape(s_flat,     shape=[n, n], result_type=T("f64", [n, n]))
        hcore_mat = ux.reshape(hcore_flat, shape=[n, n], result_type=T("f64", [n, n]))

        # ==============================================================
        # PHASE 3:  Orthogonalization matrix  X = S^{-1/2}
        # ==============================================================
        # The SCF procedure works in an orthogonal basis.  For this we
        # need X, which orthonormalizes the AO basis:
        #
        #   S = U diag(lambda) U^T       (eigenvalue decomposition)
        #   X = U diag(1/sqrt(lambda)) U^T
        #
        # Then:  X^T S X = I  (identity matrix)
        #
        # IMPORTANT: Linear dependencies (eigval < 1e-7) are dropped
        # instead of clamped, just like in the built-in.  Otherwise
        # 1/sqrt(~0) = Inf → NaN in the entire computation.
        # ==============================================================
        eigvals, eigvecs = ux.eigs(s_mat, hermitian=True, k=n, which="smallest")

        # Drop linear dependencies
        keep          = ux.compare(eigvals, 1e-7, direction=">")
        eigvals_safe  = ux.max(eigvals, 1e-12)
        inv_sqrt_raw  = ux.div(1.0, ux.sqrt(eigvals_safe))
        zero_vec      = inv_sqrt_raw * 0.0
        inv_sqrt      = ux.select(keep, inv_sqrt_raw, zero_vec)

        # X = eigvecs * diag(inv_sqrt) * eigvecs^T
        scaled    = ux.einsum(eigvecs, inv_sqrt,
                              subscripts="ij,j->ij",
                              result_type=T("f64", [n, n]))
        eigvecs_t = ux.transpose(eigvecs, [1, 0], result_type=T("f64", [n, n]))
        x_mat     = ux.matmul(scaled, eigvecs_t)

        # Precompute X^T — needed in every iteration
        x_t = ux.transpose(x_mat, [1, 0], result_type=T("f64", [n, n]))

        # ==============================================================
        # PHASE 4:  OPT 1  Core-Hamiltonian Initial Guess
        # ==============================================================
        # Instead of D=0, we diagonalize H_core in the orthogonal basis
        # and build an initial density from it.  This is the simplest
        # form of a "good" initial guess.
        #
        #   H'_core = X^T H_core X     (transform)
        #   H'_core c' = epsilon c'    (diagonalize)
        #   C = X c'                   (back-transform)
        #   P = 2 * C_occ C_occ^T     (density from occupied orbitals)
        #
        # OPT 4:  k=n_occ instead of k=n — we only need the n_occ
        # lowest eigenvectors for the occupied density.
        # ==============================================================
        hcore_prime = ux.matmul(ux.matmul(x_t, hcore_mat), x_mat)

        _e0, cp0 = ux.eigs(hcore_prime, hermitian=True, k=n_occ, which="smallest")
        c0       = ux.matmul(x_mat, cp0)                  # [n, n_occ]
        c0_t     = ux.transpose(c0, [1, 0], result_type=T("f64", [n_occ, n]))
        p_init   = ux.matmul(c0, c0_t) * 2.0              # [n, n]

        # Initial Fock matrix from the initial density
        # F = H_core + J - 0.5*K   (J=Coulomb, K=Exchange)
        j0_flat, k0_flat = coulomb_jk(exps, coeffs, centers, ang, p_init,
                                      n_basis=n, n_prim=np_, lmax=lmax)
        j0 = ux.reshape(j0_flat, shape=[n, n], result_type=T("f64", [n, n]))
        k0 = ux.reshape(k0_flat, shape=[n, n], result_type=T("f64", [n, n]))
        f_init = hcore_mat + j0 - k0 * 0.5

        # Initial energy  E = 0.5 * tr(P (H + F)) + E_nuc
        ph0    = ux.matmul(p_init, hcore_mat + f_init)
        e_el0  = ux.trace(ph0, result_type=T("f64", [])) * 0.5
        e_tot0 = e_el0 + e_nuc

        # ==============================================================
        # PHASE 5:  Pack carry
        # ==============================================================
        # The while_loop needs a single tensor as state.  We pack
        # everything into a flat vector:
        #   [P_flat | F_flat | E | dE | counter]
        # ==============================================================
        p_flat_init = ux.reshape(p_init,  shape=[n2], result_type=T("f64", [n2]))
        f_flat_init = ux.reshape(f_init,  shape=[n2], result_type=T("f64", [n2]))
        e_1         = ux.reshape(e_tot0,  shape=[1],  result_type=T("f64", [1]))

        # dE starts at 1e10 so the loop runs at least once
        z1 = ux.slice(p_flat_init,
                       start_indices=[0], limit_indices=[1],
                       result_type=T("f64", [1])) * 0.0
        de_init = z1 + 1e10
        ct_init = z1 + float(max_iter)

        carry_init = ux.concatenate(
            p_flat_init, f_flat_init, e_1, de_init, ct_init,
            axis=0, result_type=T("f64", [carry_size]),
        )

        # ==============================================================
        # PHASE 6:  OPT 2  while_loop with energy convergence
        # ==============================================================

        # -- Condition: continue as long as |dE| > tol AND counter > 0
        def scf_cond(carry):
            de = ux.slice(carry,
                          start_indices=[OFF_DE], limit_indices=[OFF_DE + 1],
                          result_type=T("f64", [1]))
            ct = ux.slice(carry,
                          start_indices=[OFF_CT], limit_indices=[OFF_CT + 1],
                          result_type=T("f64", [1]))
            de_s = ux.reshape(de, shape=[], result_type=T("f64", []))
            ct_s = ux.reshape(ct, shape=[], result_type=T("f64", []))

            # |dE| / tol > 1  means "not yet converged"
            # min(counter, |dE|/tol) > 0.5  is True when BOTH hold:
            #   - counter > 0  (iterations remaining)
            #   - |dE| > tol   (not yet converged)
            scaled = ux.abs(de_s) * (1.0 / tol)
            indicator = ux.min(ct_s, scaled)
            return indicator > 0.5

        # -- Body: one SCF iteration ------------------------------------
        def scf_body(carry):
            # ---- Unpack carry ----
            p_flat = ux.slice(carry,
                              start_indices=[OFF_P], limit_indices=[OFF_P + n2],
                              result_type=T("f64", [n2]))
            f_flat_old = ux.slice(carry,
                                  start_indices=[OFF_F], limit_indices=[OFF_F + n2],
                                  result_type=T("f64", [n2]))
            e_prev = ux.slice(carry,
                              start_indices=[OFF_E], limit_indices=[OFF_E + 1],
                              result_type=T("f64", [1]))
            ct = ux.slice(carry,
                          start_indices=[OFF_CT], limit_indices=[OFF_CT + 1],
                          result_type=T("f64", [1]))

            density = ux.reshape(p_flat, shape=[n, n], result_type=T("f64", [n, n]))

            # ---- Build Fock matrix ----
            # Two-electron integrals: coulomb_jk returns J and K
            #   J(i,j) = sum_kl P(k,l) (ij|kl)   Coulomb
            #   K(i,j) = sum_kl P(k,l) (ik|jl)   Exchange
            #   F = H_core + J - 0.5*K
            j_flat, k_flat = coulomb_jk(exps, coeffs, centers, ang, density,
                                        n_basis=n, n_prim=np_, lmax=lmax)
            j_mat = ux.reshape(j_flat, shape=[n, n], result_type=T("f64", [n, n]))
            k_mat = ux.reshape(k_flat, shape=[n, n], result_type=T("f64", [n, n]))
            fock  = hcore_mat + j_mat - k_mat * 0.5

            # ---- Transform Fock & diagonalize ----
            # F' = X^T F X        (into orthogonal basis)
            # F' c' = eps c'      (solve eigenproblem)
            # C = X c'            (MO coefficients back)
            fp = ux.matmul(ux.matmul(x_t, fock), x_mat)

            # OPT 4: k=n_occ — only occupied orbitals
            _eps, cp = ux.eigs(fp, hermitian=True, k=n_occ, which="smallest")
            c_occ    = ux.matmul(x_mat, cp)               # [n, n_occ]
            c_occ_t  = ux.transpose(c_occ, [1, 0], result_type=T("f64", [n_occ, n]))
            p_new    = ux.matmul(c_occ, c_occ_t) * 2.0    # [n, n]

            # ---- OPT 3: Damping for the first iterations ----
            # counter starts at max_iter and counts down.
            # Iteration i = max_iter - counter.
            # Damp when counter > max_iter - damp_iters  (i.e. i < damp_iters).
            #
            # Damping formula:  P_final = alpha * P_new + (1-alpha) * P_old
            # Example alpha=0.7: 70% new density, 30% old density.
            ct_s = ux.reshape(ct, shape=[], result_type=T("f64", []))
            damp_threshold = float(max_iter - damp_iters) - 0.5
            should_damp = ct_s > damp_threshold

            p_new_flat   = ux.reshape(p_new, shape=[n2], result_type=T("f64", [n2]))
            p_damped     = p_new_flat * alpha + p_flat * (1.0 - alpha)
            p_final_flat = ux.select(should_damp, p_damped, p_new_flat)

            # ---- OPT 5: Energy directly from the current Fock ----
            # E_el = 0.5 * tr(P (H + F))
            # E_tot = E_el + E_nuc
            p_final = ux.reshape(p_final_flat, shape=[n, n], result_type=T("f64", [n, n]))
            ph      = ux.matmul(p_final, hcore_mat + fock)
            e_el    = ux.trace(ph, result_type=T("f64", [])) * 0.5
            e_tot   = e_el + e_nuc

            # ---- Repack carry ----
            f_flat_new = ux.reshape(fock,  shape=[n2], result_type=T("f64", [n2]))
            e_new      = ux.reshape(e_tot, shape=[1],  result_type=T("f64", [1]))
            de_new     = e_new - e_prev
            ct_new     = ct - 1.0

            return ux.concatenate(
                p_final_flat, f_flat_new, e_new, de_new, ct_new,
                axis=0, result_type=T("f64", [carry_size]),
            )

        # ---- Run loop ----
        conv_carry = ux.while_loop(scf_cond, scf_body, carry_init)

        # ---- OPT 5: Extract energy directly (no extra coulomb_jk) ----
        e_final = ux.slice(conv_carry,
                           start_indices=[OFF_E], limit_indices=[OFF_E + 1],
                           result_type=T("f64", [1]))
        e_scalar = ux.reshape(e_final, shape=[], result_type=T("f64", []))

        return e_scalar

    # -- Call the traced function with the basis inputs --
    return _scf(
        basis_info.exps_flat,
        basis_info.coeffs_flat,
        basis_info.centers_flat,
        basis_info.ang_flat,
        basis_info.atom_coords_flat,
        basis_info.charges_flat,
    )


# ===================================================================
#  Model B  —  Custom SCF + DIIS acceleration
# ===================================================================
#
#  Model B extends Model A with DIIS (Direct Inversion of the
#  Iterative Subspace, Pulay 1980).  DIIS stores the last D Fock
#  matrices and their error vectors (FPS - SPF) and extrapolates
#  a better Fock matrix from them.
#
#  WHY DIIS?
#
#  Model A converges in ~9 (H2O) or ~8 (CH4) iterations.  With DIIS
#  this drops to ~5-6 iterations — another ~40% fewer coulomb_jk
#  calls.  Especially for hard-to-converge systems (polar molecules,
#  small HOMO-LUMO gap) DIIS provides the decisive advantage.
#
#  DIIS ALGORITHM:
#
#  1. Build Fock matrix F and error vector e = FPS - SPF
#  2. Store F and e in the history (last D entries)
#  3. Build B-matrix: B_ij = <e_i | e_j>  (D x D)
#  4. Solve B^{-1} @ 1 via eigenvalue decomposition (numerically stable)
#  5. Normalize coefficients: c_i = c_i / sum(c)
#  6. Extrapolate: F_diis = sum_i c_i * F_i
#  7. Use F_diis instead of F for the diagonalization
#
#  For the first D iterations (history not yet full) the raw Fock
#  matrix is used (no DIIS).
#
# ===================================================================


def build_module_B(
    atoms: list,
    basis_info,
    max_iter: int = 50,
    tol: float = 1e-8,
    diis_depth: int = 4,
):
    """Model-B SCF module: Model A + DIIS acceleration.

    Parameters
    ----------
    atoms : list of (symbol, [x, y, z])
        Molecular geometry in Angstrom.
    basis_info : BasisInfo
        Result of ``extract_basis(atoms, basis_name)``.
    max_iter : int
        Maximum SCF iterations.
    tol : float
        Convergence threshold for |dE| in Hartree.
    diis_depth : int
        Number of stored Fock/error pairs (D).

    Returns
    -------
    ir.Module
        Traced module for ``uniqx.preflight()`` / ``uniqx.submit()``.
    """
    if not _UNIQX_AVAILABLE:
        raise ImportError("uniqx SDK is required to build the traced module.")

    # ------------------------------------------------------------------
    # Compile-time constants
    # ------------------------------------------------------------------
    n       = basis_info.n_basis
    n2      = n * n
    n_occ   = basis_info.n_electrons // 2
    n_atoms = basis_info.n_atoms
    np_     = basis_info.n_prim
    lmax    = basis_info.lmax
    e_nuc   = basis_info.nuclear_repulsion
    T       = types.tensor
    D       = diis_depth

    # ------------------------------------------------------------------
    # Carry layout (extended compared to Model A)
    # ------------------------------------------------------------------
    #   Offset              Field               Size      Purpose
    #   ──────              ────                ───────   ─────
    #   0                   Density matrix P    n2        current density
    #   n2                  Fock history FH     D*n2      last D Fock matrices
    #   n2 + D*n2           Error history EH    D*n2      last D error vectors
    #   (1+2D)*n2           Energy E            1         current total energy
    #   (1+2D)*n2 + 1       Delta-E dE          1         energy change
    #   (1+2D)*n2 + 2       Counter ct          1         counts down from max_iter
    #
    carry_size = (1 + 2 * D) * n2 + 3

    OFF_P  = 0
    OFF_FH = n2
    OFF_EH = n2 + D * n2
    OFF_E  = (1 + 2 * D) * n2
    OFF_DE = OFF_E + 1
    OFF_CT = OFF_DE + 1

    # ==================================================================
    # Traced function
    # ==================================================================

    @to_module
    def _scf(exps_in, coeffs_in, centers_in, ang_in, atom_coords_in, charges_in):

        # ==============================================================
        # PHASE 1:  Reshape inputs
        # ==============================================================
        exps    = ux.reshape(exps_in,    shape=[n, np_], result_type=T("f64", [n, np_]))
        coeffs  = ux.reshape(coeffs_in,  shape=[n, np_], result_type=T("f64", [n, np_]))
        centers = ux.reshape(centers_in, shape=[n, 3],   result_type=T("f64", [n, 3]))
        ang     = ux.reshape(ang_in,     shape=[n, 3],   result_type=T("f64", [n, 3]))
        atom_coords = ux.reshape(
            atom_coords_in, shape=[n_atoms, 3], result_type=T("f64", [n_atoms, 3])
        )

        # ==============================================================
        # PHASE 2:  One-electron integrals
        # ==============================================================
        s_flat = overlap(exps, coeffs, centers, ang,
                         n_basis=n, n_prim=np_, lmax=lmax)
        t_flat = kinetic(exps, coeffs, centers, ang,
                         n_basis=n, n_prim=np_, lmax=lmax)
        v_flat = nuclear(exps, coeffs, centers, ang,
                         atom_coords, charges_in,
                         n_basis=n, n_atoms=n_atoms, n_prim=np_, lmax=lmax)

        hcore_flat = t_flat + v_flat
        s_mat     = ux.reshape(s_flat,     shape=[n, n], result_type=T("f64", [n, n]))
        hcore_mat = ux.reshape(hcore_flat, shape=[n, n], result_type=T("f64", [n, n]))

        # ==============================================================
        # PHASE 3:  Orthogonalization matrix  X = S^{-1/2}
        # ==============================================================
        eigvals, eigvecs = ux.eigs(s_mat, hermitian=True, k=n, which="smallest")
        keep          = ux.compare(eigvals, 1e-7, direction=">")
        eigvals_safe  = ux.max(eigvals, 1e-12)
        inv_sqrt_raw  = ux.div(1.0, ux.sqrt(eigvals_safe))
        zero_vec      = inv_sqrt_raw * 0.0
        inv_sqrt      = ux.select(keep, inv_sqrt_raw, zero_vec)

        scaled    = ux.einsum(eigvecs, inv_sqrt,
                              subscripts="ij,j->ij",
                              result_type=T("f64", [n, n]))
        eigvecs_t = ux.transpose(eigvecs, [1, 0], result_type=T("f64", [n, n]))
        x_mat     = ux.matmul(scaled, eigvecs_t)
        x_t       = ux.transpose(x_mat, [1, 0], result_type=T("f64", [n, n]))

        # ==============================================================
        # PHASE 4:  Core-Hamiltonian Initial Guess
        # ==============================================================
        hcore_prime = ux.matmul(ux.matmul(x_t, hcore_mat), x_mat)
        _e0, cp0 = ux.eigs(hcore_prime, hermitian=True, k=n_occ, which="smallest")
        c0       = ux.matmul(x_mat, cp0)
        c0_t     = ux.transpose(c0, [1, 0], result_type=T("f64", [n_occ, n]))
        p_init   = ux.matmul(c0, c0_t) * 2.0

        # Initial Fock matrix
        j0_flat, k0_flat = coulomb_jk(exps, coeffs, centers, ang, p_init,
                                      n_basis=n, n_prim=np_, lmax=lmax)
        j0 = ux.reshape(j0_flat, shape=[n, n], result_type=T("f64", [n, n]))
        k0 = ux.reshape(k0_flat, shape=[n, n], result_type=T("f64", [n, n]))
        f_init = hcore_mat + j0 - k0 * 0.5

        # Initial energy
        ph0    = ux.matmul(p_init, hcore_mat + f_init)
        e_el0  = ux.trace(ph0, result_type=T("f64", [])) * 0.5
        e_tot0 = e_el0 + e_nuc

        # ==============================================================
        # PHASE 5:  Pack carry
        # ==============================================================
        # Layout: [P | FH (D x n2) | EH (D x n2) | E | dE | ct]
        #
        # The Fock and error history start with zeros.
        # They are filled during the loop.
        p_flat_init = ux.reshape(p_init,  shape=[n2], result_type=T("f64", [n2]))
        f_flat_init = ux.reshape(f_init,  shape=[n2], result_type=T("f64", [n2]))
        e_1         = ux.reshape(e_tot0,  shape=[1],  result_type=T("f64", [1]))

        # Helper scalar for zero tensors
        z1 = ux.slice(p_flat_init,
                       start_indices=[0], limit_indices=[1],
                       result_type=T("f64", [1])) * 0.0
        de_init = z1 + 1e10
        ct_init = z1 + float(max_iter)

        # Fock history: D slots, all zeros
        # Error history: D slots, all zeros
        fh_init = p_flat_init * 0.0   # [n2] zeros
        eh_init = p_flat_init * 0.0   # [n2] zeros
        # Duplicate D times
        fh_full = fh_init
        eh_full = eh_init
        for _i in range(D - 1):
            fh_full = ux.concatenate(fh_full, fh_init, axis=0,
                                     result_type=T("f64", [(_i + 2) * n2]))
            eh_full = ux.concatenate(eh_full, eh_init, axis=0,
                                     result_type=T("f64", [(_i + 2) * n2]))

        carry_init = ux.concatenate(
            p_flat_init, fh_full, eh_full, e_1, de_init, ct_init,
            axis=0, result_type=T("f64", [carry_size]),
        )

        # ==============================================================
        # PHASE 6:  while_loop with DIIS
        # ==============================================================

        def scf_cond(carry):
            de = ux.slice(carry,
                          start_indices=[OFF_DE], limit_indices=[OFF_DE + 1],
                          result_type=T("f64", [1]))
            ct = ux.slice(carry,
                          start_indices=[OFF_CT], limit_indices=[OFF_CT + 1],
                          result_type=T("f64", [1]))
            de_s = ux.reshape(de, shape=[], result_type=T("f64", []))
            ct_s = ux.reshape(ct, shape=[], result_type=T("f64", []))
            scaled = ux.abs(de_s) * (1.0 / tol)
            indicator = ux.min(ct_s, scaled)
            return indicator > 0.5

        def scf_body(carry):
            # ---- Unpack carry ----
            p_flat = ux.slice(carry,
                              start_indices=[OFF_P], limit_indices=[OFF_P + n2],
                              result_type=T("f64", [n2]))
            fh = ux.slice(carry,
                          start_indices=[OFF_FH], limit_indices=[OFF_FH + D * n2],
                          result_type=T("f64", [D * n2]))
            eh = ux.slice(carry,
                          start_indices=[OFF_EH], limit_indices=[OFF_EH + D * n2],
                          result_type=T("f64", [D * n2]))
            e_prev = ux.slice(carry,
                              start_indices=[OFF_E], limit_indices=[OFF_E + 1],
                              result_type=T("f64", [1]))
            ct = ux.slice(carry,
                          start_indices=[OFF_CT], limit_indices=[OFF_CT + 1],
                          result_type=T("f64", [1]))

            density = ux.reshape(p_flat, shape=[n, n], result_type=T("f64", [n, n]))

            # ---- Build Fock matrix ----
            j_flat, k_flat = coulomb_jk(exps, coeffs, centers, ang, density,
                                        n_basis=n, n_prim=np_, lmax=lmax)
            j_mat = ux.reshape(j_flat, shape=[n, n], result_type=T("f64", [n, n]))
            k_mat = ux.reshape(k_flat, shape=[n, n], result_type=T("f64", [n, n]))
            fock  = hcore_mat + j_mat - k_mat * 0.5

            # ---- OPT 6: DIIS — compute error vector ----
            # e = FPS - SPF  (commutator, should go to 0 at convergence)
            fps = ux.matmul(ux.matmul(fock, density), s_mat)
            spf = ux.matmul(ux.matmul(s_mat, density), fock)
            ef  = ux.reshape(fps - spf, shape=[n2], result_type=T("f64", [n2]))
            ff  = ux.reshape(fock,      shape=[n2], result_type=T("f64", [n2]))

            # ---- Rotate history: drop oldest entry, insert new one ----
            # Shift: [slot1, slot2, ..., slotD] -> [slot2, ..., slotD, new]
            ofh = ux.slice(fh, start_indices=[n2], limit_indices=[D * n2],
                           result_type=T("f64", [(D - 1) * n2]))
            nfh = ux.concatenate(ofh, ff, axis=0,
                                 result_type=T("f64", [D * n2]))

            oeh = ux.slice(eh, start_indices=[n2], limit_indices=[D * n2],
                           result_type=T("f64", [(D - 1) * n2]))
            neh = ux.concatenate(oeh, ef, axis=0,
                                 result_type=T("f64", [D * n2]))

            # ---- DIIS: Build and solve B-matrix ----
            # B_ij = <e_i | e_j>   (D x D symmetric matrix)
            em = ux.reshape(neh, shape=[D, n2], result_type=T("f64", [D, n2]))
            emt = ux.transpose(em, [1, 0], result_type=T("f64", [n2, D]))
            bmat = ux.matmul(em, emt)   # [D, D]

            # B^{-1} via eigenvalue decomposition (numerically stable)
            bv, bw = ux.eigs(bmat, hermitian=True, k=D, which="smallest")
            clamped_bv = ux.max(bv, 1e-12)
            inv_bv = ux.div(1.0, clamped_bv)

            # B^{-1} = W @ diag(1/lambda) @ W^T
            sv  = ux.einsum(bw, inv_bv, subscripts="ij,j->ij",
                            result_type=T("f64", [D, D]))
            bwt = ux.transpose(bw, [1, 0], result_type=T("f64", [D, D]))
            binv = ux.matmul(sv, bwt)   # [D, D]

            # c = B^{-1} @ 1, normalized to sum(c) = 1
            ones_col = ux.reshape(inv_bv * 0.0 + 1.0,
                                  shape=[D, 1], result_type=T("f64", [D, 1]))
            cr = ux.matmul(binv, ones_col)   # [D, 1]
            cf = ux.reshape(cr, shape=[D], result_type=T("f64", [D]))
            cs = ux.einsum(cf, subscripts="i->", result_type=T("f64", []))
            cn = ux.div(cf, cs + 1e-20)   # normalized coefficients [D]

            # F_diis = sum_i c_i * F_i
            fm = ux.reshape(nfh, shape=[D, n2], result_type=T("f64", [D, n2]))
            fd = ux.einsum(cn, fm, subscripts="i,ij->j",
                           result_type=T("f64", [n2]))
            fdiis = ux.reshape(fd, shape=[n, n], result_type=T("f64", [n, n]))

            # ---- Blending: raw Fock for the first D iterations ----
            # Counter starts at max_iter, DIIS from iteration D onward.
            # use_diis when counter < max_iter - D
            ct_s = ux.reshape(ct, shape=[], result_type=T("f64", []))
            diis_threshold = float(max_iter - D) - 0.5
            use_diis = ct_s < diis_threshold

            fdiis_flat = ux.reshape(fdiis, shape=[n2], result_type=T("f64", [n2]))
            fock_raw_flat = ux.reshape(fock, shape=[n2], result_type=T("f64", [n2]))
            fock_use_flat = ux.select(use_diis, fdiis_flat, fock_raw_flat)
            fock_use = ux.reshape(fock_use_flat, shape=[n, n], result_type=T("f64", [n, n]))

            # ---- Diagonalize with the (possibly DIIS-) Fock matrix ----
            fp = ux.matmul(ux.matmul(x_t, fock_use), x_mat)
            _eps, cp = ux.eigs(fp, hermitian=True, k=n_occ, which="smallest")
            c_occ    = ux.matmul(x_mat, cp)
            c_occ_t  = ux.transpose(c_occ, [1, 0], result_type=T("f64", [n_occ, n]))
            p_new    = ux.matmul(c_occ, c_occ_t) * 2.0
            p_new_flat = ux.reshape(p_new, shape=[n2], result_type=T("f64", [n2]))

            # ---- Energy ----
            p_final = ux.reshape(p_new_flat, shape=[n, n], result_type=T("f64", [n, n]))
            ph      = ux.matmul(p_final, hcore_mat + fock)
            e_el    = ux.trace(ph, result_type=T("f64", [])) * 0.5
            e_tot   = e_el + e_nuc

            # ---- Repack carry ----
            e_new  = ux.reshape(e_tot, shape=[1], result_type=T("f64", [1]))
            de_new = e_new - e_prev
            ct_new = ct - 1.0

            return ux.concatenate(
                p_new_flat, nfh, neh, e_new, de_new, ct_new,
                axis=0, result_type=T("f64", [carry_size]),
            )

        # ---- Run loop ----
        conv_carry = ux.while_loop(scf_cond, scf_body, carry_init)

        # ---- Extract energy ----
        e_final = ux.slice(conv_carry,
                           start_indices=[OFF_E], limit_indices=[OFF_E + 1],
                           result_type=T("f64", [1]))
        e_scalar = ux.reshape(e_final, shape=[], result_type=T("f64", []))

        return e_scalar

    return _scf(
        basis_info.exps_flat,
        basis_info.coeffs_flat,
        basis_info.centers_flat,
        basis_info.ang_flat,
        basis_info.atom_coords_flat,
        basis_info.charges_flat,
    )


# ===================================================================
#  Model C  —  Robust defaults for large molecules
# ===================================================================
#
#  Model C is algorithmically identical to Model B, but with more
#  conservative parameters for larger systems:
#
#  - D=6 instead of D=4  (deeper DIIS history for difficult convergence)
#  - max_iter=100         (more margin for slow convergence)
#
#  Use cases:  CH3OH, larger basis sets (6-31g, cc-pVDZ),
#              transition metals, systems with small HOMO-LUMO gap.
#
# ===================================================================


def build_module_C(
    atoms: list,
    basis_info,
    max_iter: int = 100,
    tol: float = 1e-8,
    diis_depth: int = 6,
):
    """Model-C SCF module: Model B with robust defaults.

    Same algorithm as Model B, but with deeper DIIS history (D=6) and
    more iterations (max_iter=100) for large molecules.

    Parameters
    ----------
    atoms : list of (symbol, [x, y, z])
        Molecular geometry in Angstrom.
    basis_info : BasisInfo
        Result of ``extract_basis(atoms, basis_name)``.
    max_iter : int
        Maximum SCF iterations.
    tol : float
        Convergence threshold for |dE| in Hartree.
    diis_depth : int
        Number of stored Fock/error pairs (D).

    Returns
    -------
    ir.Module
        Traced module for ``uniqx.preflight()`` / ``uniqx.submit()``.
    """
    return build_module_B(
        atoms, basis_info,
        max_iter=max_iter,
        tol=tol,
        diis_depth=diis_depth,
    )


# ===================================================================
#  Automatic model selection  —  one entry point for everything
# ===================================================================
#
#  build_module() automatically selects the best model based on the
#  problem size (n_basis / n_atoms):
#
#    n_basis <= 9   → Model A  (fast, small carry)
#    n_basis <= 20  → Model B  (DIIS, D=4)
#    n_basis >  20  → Model C  (DIIS, D=6, max_iter=100)
#
#  Thresholds are based on typical molecular sizes:
#    H2O/sto-3g   n=7   → A
#    CH4/sto-3g   n=9   → A
#    CH3OH/sto-3g n=14  → B
#    H2O/6-31g    n=13  → B
#    larger       n>20  → C
#
# ===================================================================


def _classify(basis_info):
    """Determines the model class based on problem size.

    Returns
    -------
    str
        "A", "B" or "C"
    """
    n = basis_info.n_basis
    if n <= 9:
        return "A"
    elif n <= 20:
        return "B"
    else:
        return "C"


def build_module(atoms, basis_info, max_iter=None, tol=1e-8, model=None):
    """Main entry point — automatically selects the best model.

    Parameters
    ----------
    atoms : list of (symbol, [x, y, z])
        Molecular geometry in Angstrom.
    basis_info : BasisInfo
        Result of ``extract_basis(atoms, basis_name)``.
    max_iter : int or None
        Maximum iterations.  If None, the model default is used
        (A/B: 50, C: 100).
    tol : float
        Convergence threshold for |dE| in Hartree.
    model : str or None
        Forces a model ("A", "B", "C").  If None, automatically selected
        based on n_basis.

    Returns
    -------
    tuple(ir.Module, str)
        (Traced module, selected model as string)
    """
    if model is None:
        model = _classify(basis_info)
    model = model.upper()

    if model == "A":
        mi = max_iter if max_iter is not None else 50
        mod = build_module_A(atoms, basis_info, max_iter=mi, tol=tol)
    elif model == "B":
        mi = max_iter if max_iter is not None else 50
        mod = build_module_B(atoms, basis_info, max_iter=mi, tol=tol)
    elif model == "C":
        mi = max_iter if max_iter is not None else 100
        mod = build_module_C(atoms, basis_info, max_iter=mi, tol=tol)
    else:
        raise ValueError(f"Unknown model: {model!r}. Allowed: A, B, C")

    return mod, model


# Backwards compatibility
custom_scf_module = build_module


def compare_modules(atoms, basis_info, max_iter=50):
    """Traces all models + built-in, returns op counts and modules."""
    if not _UNIQX_AVAILABLE:
        raise ImportError("uniqx SDK is required.")

    from uniqx.domains.chemistry.hartree_fock import rhf_module

    builtin  = rhf_module(atoms, basis_info, max_iter=max_iter)
    modell_a = build_module_A(atoms, basis_info, max_iter=max_iter)
    modell_b = build_module_B(atoms, basis_info, max_iter=max_iter)

    return {
        "builtin":  builtin,
        "modell_a": modell_a,
        "modell_b": modell_b,
        "builtin_ops":  len(builtin.functions[0].ops),
        "modell_a_ops": len(modell_a.functions[0].ops),
        "modell_b_ops": len(modell_b.functions[0].ops),
    }
