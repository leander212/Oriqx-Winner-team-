"""
Custom SCF as a uniqx-traced module  —  Winners 2026, DFT Track.

Layer 3 of the implementation stack (see docs/strategy.md).

Module catalogue
----------------
  build_module     : HAUPTEINSTIEGSPUNKT — waehlt automatisch A/B/C
  build_module_A   : Klasse A  — Core-H Guess + while_loop + Damping + k=n_occ
  build_module_B   : Klasse B  — Klasse A + DIIS-Beschleunigung (Pulay 1980)
  build_module_C   : Klasse C  — Klasse B mit konservativen Defaults
  compare_modules  : side-by-side IR-Vergleich aller Modelle

Automatische Klassenwahl (build_module)
---------------------------------------
  n_basis <= 9   → Modell A  (H2O/sto-3g, CH4/sto-3g)
  n_basis <= 20  → Modell B  (CH3OH/sto-3g, H2O/6-31g)
  n_basis >  20  → Modell C  (grosse Systeme)

Optimierungen vs. Built-in rhf_module (hartree_fock.py)
-------------------------------------------------------
  OPT 1  Core-Hamiltonian Initial Guess  (statt D=0)
  OPT 2  while_loop + |dE|<tol          (statt fori_loop mit fester Iteration)
  OPT 3  Damping fuer die ersten N Iterationen
  OPT 4  k=n_occ in ux.eigs             (statt k=n, nur besetzte Orbitale)
  OPT 5  Fock + Energie im Carry        (kein extra coulomb_jk nach dem Loop)
  OPT 6  DIIS-Beschleunigung            (Modell B/C: Pulay-Extrapolation)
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
#  Klasse A  —  Custom SCF
# ===================================================================
#
#  WARUM DIESE OPTIMIERUNGEN?
#
#  Das Built-in rhf_module hat drei strukturelle Schwaechen:
#
#  (a) D=0-Startdichte.  Die Dichtematrix startet bei Null. Das ist
#      weit vom konvergierten Zustand entfernt — der SCF braucht
#      ~20 Iterationen fuer H2O/sto-3g.  LOESUNG: Wir diagonalisieren
#      die Core-Hamiltonian H_core einmal VOR dem Loop und bauen daraus
#      eine Startdichte. Das gibt ~9 Iterationen.
#
#  (b) fori_loop mit fester Iterationszahl.  Auch wenn die Energie
#      schon nach 9 Iterationen konvergiert ist, laeuft der Loop
#      weiter bis max_iter=50.  Das sind 41 verschwendete coulomb_jk
#      Aufrufe (jeweils O(n^4)).  LOESUNG: while_loop mit
#      Abbruchbedingung |dE| < 1e-8.
#
#  (c) Extra coulomb_jk NACH dem Loop.  Das Built-in berechnet die
#      Fock-Matrix nochmal ausserhalb des Loops fuer die finale
#      Energie.  LOESUNG: Wir tragen die Fock-Matrix und die Energie
#      im Carry mit — null zusaetzliche coulomb_jk-Aufrufe.
#
#  Zusaetzlich:
#
#  (d) k=n in ux.eigs.  Das Built-in loest das VOLLE Eigenproblem
#      (alle n Eigenvektoren).  Wir brauchen nur die n_occ niedrigsten
#      — das ist ein kleineres Problem und spart Rechenzeit.
#
#  (e) Damping.  Fuer polare Molekuele (H2O, NH3, HF) oszilliert die
#      Dichte in den ersten Iterationen stark.  Lineares Damping
#      D_new = alpha*D_new + (1-alpha)*D_old glaettet das ab.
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
    """Klasse-A SCF-Modul als traced ir.Module.

    Parameters
    ----------
    atoms : list of (symbol, [x, y, z])
        Molekuelgeometrie in Angstrom.
    basis_info : BasisInfo
        Ergebnis von ``extract_basis(atoms, basis_name)``.
    max_iter : int
        Maximale SCF-Iterationen (Abbruch wenn konvergiert).
    tol : float
        Konvergenzschwelle fuer |dE| in Hartree.
    alpha : float
        Anteil der neuen Dichte beim Damping (0 < alpha <= 1).
    damp_iters : int
        Anzahl der gedaempften Iterationen am Anfang.

    Returns
    -------
    ir.Module
        Traced Modul fuer ``uniqx.preflight()`` / ``uniqx.submit()``.
    """
    if not _UNIQX_AVAILABLE:
        raise ImportError("uniqx SDK is required to build the traced module.")

    # ------------------------------------------------------------------
    # Compile-time Konstanten  (werden fest ins IR eingebacken)
    # ------------------------------------------------------------------
    n       = basis_info.n_basis          # Anzahl AO-Basisfunktionen
    n2      = n * n                       # Groesse einer flat n x n Matrix
    n_occ   = basis_info.n_electrons // 2 # besetzte Raumorbitale
    n_atoms = basis_info.n_atoms
    np_     = basis_info.n_prim           # max Primitiven pro Kontraktion
    lmax    = basis_info.lmax
    e_nuc   = basis_info.nuclear_repulsion
    T       = types.tensor

    # ------------------------------------------------------------------
    # Carry-Layout
    # ------------------------------------------------------------------
    # Der while_loop traegt einen einzigen flachen f64-Vektor ("carry")
    # durch alle Iterationen.  Darin packen wir:
    #
    #   Offset      Feld               Groesse   Zweck
    #   ─────────   ──────────────     ───────   ─────────────────────
    #   0           Dichtematrix P     n2        aktuelle Dichte (flat)
    #   n2          Fock-Matrix  F     n2        OPT 5: Fock mitfuehren
    #   2*n2        Energie      E     1         aktuelle Gesamtenergie
    #   2*n2+1      Delta-E     dE     1         E(iter) - E(iter-1)
    #   2*n2+2      Counter     ct     1         zaehlt von max_iter runter
    #
    carry_size = 2 * n2 + 3

    OFF_P  = 0
    OFF_F  = n2
    OFF_E  = 2 * n2
    OFF_DE = OFF_E + 1
    OFF_CT = OFF_DE + 1

    # ==================================================================
    # Traced Funktion  —  wird beim Aufruf kompiliert und als IR zurueck-
    # gegeben.  Alles innerhalb von @to_module wird NICHT sofort
    # ausgefuehrt, sondern nur aufgezeichnet ("traced").
    # ==================================================================

    @to_module
    def _scf(exps_in, coeffs_in, centers_in, ang_in, atom_coords_in, charges_in):

        # ==============================================================
        # PHASE 1:  Inputs von flach nach Matrix reshapen
        # ==============================================================
        # extract_basis liefert alle Daten als flache Listen.  Die
        # Chemie-Kernels erwarten aber 2D-Tensoren.
        #
        #   exps    [n, np_]    Exponenten der Gauss-Primitiven
        #   coeffs  [n, np_]    Kontraktionskoeffizienten
        #   centers [n, 3]      Zentren der Basisfunktionen (x,y,z)
        #   ang     [n, 3]      Drehimpulsquantenzahlen (lx,ly,lz)
        # ==============================================================
        exps    = ux.reshape(exps_in,    shape=[n, np_], result_type=T("f64", [n, np_]))
        coeffs  = ux.reshape(coeffs_in,  shape=[n, np_], result_type=T("f64", [n, np_]))
        centers = ux.reshape(centers_in, shape=[n, 3],   result_type=T("f64", [n, 3]))
        ang     = ux.reshape(ang_in,     shape=[n, 3],   result_type=T("f64", [n, 3]))
        atom_coords = ux.reshape(
            atom_coords_in, shape=[n_atoms, 3], result_type=T("f64", [n_atoms, 3])
        )

        # ==============================================================
        # PHASE 2:  Ein-Elektronen-Integrale  S, T, V, H_core
        # ==============================================================
        # Diese werden nur EINMAL berechnet (vor dem Loop).
        #
        #   S = Overlap-Matrix        <i|j>
        #   T = kinetische Energie    <i|-1/2 nabla^2|j>
        #   V = Kern-Anziehung        <i|-Z_A/r_A|j>
        #   H_core = T + V            Ein-Elektronen-Hamiltonian
        #
        # Die Kernels geben FLACHE Tensoren zurueck (n*n Elemente).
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
        # PHASE 3:  Orthogonalisierungsmatrix  X = S^{-1/2}
        # ==============================================================
        # Das SCF-Verfahren arbeitet in einer orthogonalen Basis.  Dazu
        # brauchen wir X, das die AO-Basis orthonormalisiert:
        #
        #   S = U diag(lambda) U^T       (Eigenwertzerlegung)
        #   X = U diag(1/sqrt(lambda)) U^T
        #
        # Dann gilt:  X^T S X = I  (Einheitsmatrix)
        #
        # WICHTIG: Lineare Abhaengigkeiten (eigval < 1e-7) werden
        # gedropt statt geclampt, genau wie im Built-in.  Sonst gibt
        # es 1/sqrt(~0) = Inf → NaN in der gesamten Rechnung.
        # ==============================================================
        eigvals, eigvecs = ux.eigs(s_mat, hermitian=True, k=n, which="smallest")

        # Droppe lineare Abhaengigkeiten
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

        # X^T vorberechnen — wird in jeder Iteration gebraucht
        x_t = ux.transpose(x_mat, [1, 0], result_type=T("f64", [n, n]))

        # ==============================================================
        # PHASE 4:  OPT 1  Core-Hamiltonian Initial Guess
        # ==============================================================
        # Statt D=0 diagonalisieren wir H_core in der orthogonalen
        # Basis und bauen daraus eine Startdichte.  Das ist die
        # einfachste Form eines "guten" Initial Guess.
        #
        #   H'_core = X^T H_core X     (transformieren)
        #   H'_core c' = epsilon c'    (diagonalisieren)
        #   C = X c'                   (zuruecktransformieren)
        #   P = 2 * C_occ C_occ^T     (Dichte aus besetzten Orbitalen)
        #
        # OPT 4:  k=n_occ statt k=n — wir brauchen nur die n_occ
        # niedrigsten Eigenvektoren fuer die besetzte Dichte.
        # ==============================================================
        hcore_prime = ux.matmul(ux.matmul(x_t, hcore_mat), x_mat)

        _e0, cp0 = ux.eigs(hcore_prime, hermitian=True, k=n_occ, which="smallest")
        c0       = ux.matmul(x_mat, cp0)                  # [n, n_occ]
        c0_t     = ux.transpose(c0, [1, 0], result_type=T("f64", [n_occ, n]))
        p_init   = ux.matmul(c0, c0_t) * 2.0              # [n, n]

        # Initiale Fock-Matrix aus der Startdichte
        # F = H_core + J - 0.5*K   (J=Coulomb, K=Exchange)
        j0_flat, k0_flat = coulomb_jk(exps, coeffs, centers, ang, p_init,
                                      n_basis=n, n_prim=np_, lmax=lmax)
        j0 = ux.reshape(j0_flat, shape=[n, n], result_type=T("f64", [n, n]))
        k0 = ux.reshape(k0_flat, shape=[n, n], result_type=T("f64", [n, n]))
        f_init = hcore_mat + j0 - k0 * 0.5

        # Initiale Energie  E = 0.5 * tr(P (H + F)) + E_nuc
        ph0    = ux.matmul(p_init, hcore_mat + f_init)
        e_el0  = ux.trace(ph0, result_type=T("f64", [])) * 0.5
        e_tot0 = e_el0 + e_nuc

        # ==============================================================
        # PHASE 5:  Carry packen
        # ==============================================================
        # Der while_loop braucht einen einzelnen Tensor als Zustand.
        # Wir packen alles in einen flachen Vektor:
        #   [P_flat | F_flat | E | dE | counter]
        # ==============================================================
        p_flat_init = ux.reshape(p_init,  shape=[n2], result_type=T("f64", [n2]))
        f_flat_init = ux.reshape(f_init,  shape=[n2], result_type=T("f64", [n2]))
        e_1         = ux.reshape(e_tot0,  shape=[1],  result_type=T("f64", [1]))

        # dE startet bei 1e10 damit der Loop mindestens 1x laeuft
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
        # PHASE 6:  OPT 2  while_loop mit Energiekonvergenz
        # ==============================================================

        # -- Bedingung: Weitermachen solange |dE| > tol UND counter > 0
        def scf_cond(carry):
            de = ux.slice(carry,
                          start_indices=[OFF_DE], limit_indices=[OFF_DE + 1],
                          result_type=T("f64", [1]))
            ct = ux.slice(carry,
                          start_indices=[OFF_CT], limit_indices=[OFF_CT + 1],
                          result_type=T("f64", [1]))
            de_s = ux.reshape(de, shape=[], result_type=T("f64", []))
            ct_s = ux.reshape(ct, shape=[], result_type=T("f64", []))

            # |dE| / tol > 1  bedeutet "noch nicht konvergiert"
            # min(counter, |dE|/tol) > 0.5  ist True wenn BEIDES gilt:
            #   - counter > 0  (noch Iterationen uebrig)
            #   - |dE| > tol   (noch nicht konvergiert)
            scaled = ux.abs(de_s) * (1.0 / tol)
            indicator = ux.min(ct_s, scaled)
            return indicator > 0.5

        # -- Body: eine SCF-Iteration ----------------------------------
        def scf_body(carry):
            # ---- Carry auspacken ----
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

            # ---- Fock-Matrix bauen ----
            # Zwei-Elektronen-Integrale: coulomb_jk gibt J und K zurueck
            #   J(i,j) = sum_kl P(k,l) (ij|kl)   Coulomb
            #   K(i,j) = sum_kl P(k,l) (ik|jl)   Exchange
            #   F = H_core + J - 0.5*K
            j_flat, k_flat = coulomb_jk(exps, coeffs, centers, ang, density,
                                        n_basis=n, n_prim=np_, lmax=lmax)
            j_mat = ux.reshape(j_flat, shape=[n, n], result_type=T("f64", [n, n]))
            k_mat = ux.reshape(k_flat, shape=[n, n], result_type=T("f64", [n, n]))
            fock  = hcore_mat + j_mat - k_mat * 0.5

            # ---- Fock transformieren & diagonalisieren ----
            # F' = X^T F X        (in orthogonale Basis)
            # F' c' = eps c'      (Eigenproblem loesen)
            # C = X c'            (MO-Koeffizienten zurueck)
            fp = ux.matmul(ux.matmul(x_t, fock), x_mat)

            # OPT 4: k=n_occ — nur besetzte Orbitale
            _eps, cp = ux.eigs(fp, hermitian=True, k=n_occ, which="smallest")
            c_occ    = ux.matmul(x_mat, cp)               # [n, n_occ]
            c_occ_t  = ux.transpose(c_occ, [1, 0], result_type=T("f64", [n_occ, n]))
            p_new    = ux.matmul(c_occ, c_occ_t) * 2.0    # [n, n]

            # ---- OPT 3: Damping fuer die ersten Iterationen ----
            # counter startet bei max_iter und zaehlt runter.
            # Iteration i = max_iter - counter.
            # Dampen wenn counter > max_iter - damp_iters  (d.h. i < damp_iters).
            #
            # Damping-Formel:  P_final = alpha * P_new + (1-alpha) * P_old
            # Beispiel alpha=0.7: 70% neue Dichte, 30% alte Dichte.
            ct_s = ux.reshape(ct, shape=[], result_type=T("f64", []))
            damp_threshold = float(max_iter - damp_iters) - 0.5
            should_damp = ct_s > damp_threshold

            p_new_flat   = ux.reshape(p_new, shape=[n2], result_type=T("f64", [n2]))
            p_damped     = p_new_flat * alpha + p_flat * (1.0 - alpha)
            p_final_flat = ux.select(should_damp, p_damped, p_new_flat)

            # ---- OPT 5: Energie direkt aus dem aktuellen Fock ----
            # E_el = 0.5 * tr(P (H + F))
            # E_tot = E_el + E_nuc
            p_final = ux.reshape(p_final_flat, shape=[n, n], result_type=T("f64", [n, n]))
            ph      = ux.matmul(p_final, hcore_mat + fock)
            e_el    = ux.trace(ph, result_type=T("f64", [])) * 0.5
            e_tot   = e_el + e_nuc

            # ---- Carry neu packen ----
            f_flat_new = ux.reshape(fock,  shape=[n2], result_type=T("f64", [n2]))
            e_new      = ux.reshape(e_tot, shape=[1],  result_type=T("f64", [1]))
            de_new     = e_new - e_prev
            ct_new     = ct - 1.0

            return ux.concatenate(
                p_final_flat, f_flat_new, e_new, de_new, ct_new,
                axis=0, result_type=T("f64", [carry_size]),
            )

        # ---- Loop ausfuehren ----
        conv_carry = ux.while_loop(scf_cond, scf_body, carry_init)

        # ---- OPT 5: Energie direkt extrahieren (kein extra coulomb_jk) ----
        e_final = ux.slice(conv_carry,
                           start_indices=[OFF_E], limit_indices=[OFF_E + 1],
                           result_type=T("f64", [1]))
        e_scalar = ux.reshape(e_final, shape=[], result_type=T("f64", []))

        return e_scalar

    # -- Traced Funktion mit den Basis-Inputs aufrufen --
    return _scf(
        basis_info.exps_flat,
        basis_info.coeffs_flat,
        basis_info.centers_flat,
        basis_info.ang_flat,
        basis_info.atom_coords_flat,
        basis_info.charges_flat,
    )


# ===================================================================
#  Klasse B  —  Custom SCF + DIIS-Beschleunigung
# ===================================================================
#
#  Modell B erweitert Modell A um DIIS (Direct Inversion of the
#  Iterative Subspace, Pulay 1980).  DIIS speichert die letzten D
#  Fock-Matrizen und deren Fehlervektoren (FPS - SPF) und
#  extrapoliert daraus eine bessere Fock-Matrix.
#
#  WARUM DIIS?
#
#  Modell A konvergiert in ~9 (H2O) bzw. ~8 (CH4) Iterationen.
#  Mit DIIS sinkt das auf ~5-6 Iterationen — nochmal ~40% weniger
#  coulomb_jk-Aufrufe.  Besonders bei schwer konvergierenden
#  Systemen (polare Molekuele, kleine HOMO-LUMO Luecke) bringt
#  DIIS den entscheidenden Vorteil.
#
#  DIIS-ALGORITHMUS:
#
#  1. Baue Fock-Matrix F und Fehlervektor e = FPS - SPF
#  2. Speichere F und e in der History (letzte D Eintraege)
#  3. Baue B-Matrix: B_ij = <e_i | e_j>  (D x D)
#  4. Loese B^{-1} @ 1 via Eigenzerlegung (numerisch stabil)
#  5. Normiere Koeffizienten: c_i = c_i / sum(c)
#  6. Extrapoliere: F_diis = sum_i c_i * F_i
#  7. Verwende F_diis statt F fuer die Diagonalisierung
#
#  Fuer die ersten D Iterationen (History noch nicht voll) wird
#  die rohe Fock-Matrix verwendet (kein DIIS).
#
# ===================================================================


def build_module_B(
    atoms: list,
    basis_info,
    max_iter: int = 50,
    tol: float = 1e-8,
    diis_depth: int = 4,
):
    """Klasse-B SCF-Modul: Modell A + DIIS-Beschleunigung.

    Parameters
    ----------
    atoms : list of (symbol, [x, y, z])
        Molekuelgeometrie in Angstrom.
    basis_info : BasisInfo
        Ergebnis von ``extract_basis(atoms, basis_name)``.
    max_iter : int
        Maximale SCF-Iterationen.
    tol : float
        Konvergenzschwelle fuer |dE| in Hartree.
    diis_depth : int
        Anzahl gespeicherter Fock/Error-Paare (D).

    Returns
    -------
    ir.Module
        Traced Modul fuer ``uniqx.preflight()`` / ``uniqx.submit()``.
    """
    if not _UNIQX_AVAILABLE:
        raise ImportError("uniqx SDK is required to build the traced module.")

    # ------------------------------------------------------------------
    # Compile-time Konstanten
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
    # Carry-Layout (erweitert gegenueber Modell A)
    # ------------------------------------------------------------------
    #   Offset              Feld                Groesse   Zweck
    #   ──────              ────                ───────   ─────
    #   0                   Dichtematrix P      n2        aktuelle Dichte
    #   n2                  Fock-History FH     D*n2      letzte D Fock-Matrizen
    #   n2 + D*n2           Error-History EH    D*n2      letzte D Fehlervektoren
    #   (1+2D)*n2           Energie E           1         aktuelle Gesamtenergie
    #   (1+2D)*n2 + 1       Delta-E dE          1         Energieaenderung
    #   (1+2D)*n2 + 2       Counter ct          1         zaehlt von max_iter runter
    #
    carry_size = (1 + 2 * D) * n2 + 3

    OFF_P  = 0
    OFF_FH = n2
    OFF_EH = n2 + D * n2
    OFF_E  = (1 + 2 * D) * n2
    OFF_DE = OFF_E + 1
    OFF_CT = OFF_DE + 1

    # ==================================================================
    # Traced Funktion
    # ==================================================================

    @to_module
    def _scf(exps_in, coeffs_in, centers_in, ang_in, atom_coords_in, charges_in):

        # ==============================================================
        # PHASE 1:  Inputs reshapen
        # ==============================================================
        exps    = ux.reshape(exps_in,    shape=[n, np_], result_type=T("f64", [n, np_]))
        coeffs  = ux.reshape(coeffs_in,  shape=[n, np_], result_type=T("f64", [n, np_]))
        centers = ux.reshape(centers_in, shape=[n, 3],   result_type=T("f64", [n, 3]))
        ang     = ux.reshape(ang_in,     shape=[n, 3],   result_type=T("f64", [n, 3]))
        atom_coords = ux.reshape(
            atom_coords_in, shape=[n_atoms, 3], result_type=T("f64", [n_atoms, 3])
        )

        # ==============================================================
        # PHASE 2:  Ein-Elektronen-Integrale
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
        # PHASE 3:  Orthogonalisierungsmatrix  X = S^{-1/2}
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

        # Initiale Fock-Matrix
        j0_flat, k0_flat = coulomb_jk(exps, coeffs, centers, ang, p_init,
                                      n_basis=n, n_prim=np_, lmax=lmax)
        j0 = ux.reshape(j0_flat, shape=[n, n], result_type=T("f64", [n, n]))
        k0 = ux.reshape(k0_flat, shape=[n, n], result_type=T("f64", [n, n]))
        f_init = hcore_mat + j0 - k0 * 0.5

        # Initiale Energie
        ph0    = ux.matmul(p_init, hcore_mat + f_init)
        e_el0  = ux.trace(ph0, result_type=T("f64", [])) * 0.5
        e_tot0 = e_el0 + e_nuc

        # ==============================================================
        # PHASE 5:  Carry packen
        # ==============================================================
        # Layout: [P | FH (D x n2) | EH (D x n2) | E | dE | ct]
        #
        # Die Fock- und Error-History starten mit Nullen.
        # Erst im Loop werden sie gefuellt.
        p_flat_init = ux.reshape(p_init,  shape=[n2], result_type=T("f64", [n2]))
        f_flat_init = ux.reshape(f_init,  shape=[n2], result_type=T("f64", [n2]))
        e_1         = ux.reshape(e_tot0,  shape=[1],  result_type=T("f64", [1]))

        # Hilfsskalar fuer Null-Tensoren
        z1 = ux.slice(p_flat_init,
                       start_indices=[0], limit_indices=[1],
                       result_type=T("f64", [1])) * 0.0
        de_init = z1 + 1e10
        ct_init = z1 + float(max_iter)

        # Fock-History: D Slots, alle auf Null
        # Error-History: D Slots, alle auf Null
        fh_init = p_flat_init * 0.0   # [n2] Nullen
        eh_init = p_flat_init * 0.0   # [n2] Nullen
        # Dupliziere D-mal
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
        # PHASE 6:  while_loop mit DIIS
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
            # ---- Carry auspacken ----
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

            # ---- Fock-Matrix bauen ----
            j_flat, k_flat = coulomb_jk(exps, coeffs, centers, ang, density,
                                        n_basis=n, n_prim=np_, lmax=lmax)
            j_mat = ux.reshape(j_flat, shape=[n, n], result_type=T("f64", [n, n]))
            k_mat = ux.reshape(k_flat, shape=[n, n], result_type=T("f64", [n, n]))
            fock  = hcore_mat + j_mat - k_mat * 0.5

            # ---- OPT 6: DIIS — Fehlervektor berechnen ----
            # e = FPS - SPF  (Kommutator, soll bei Konvergenz -> 0)
            fps = ux.matmul(ux.matmul(fock, density), s_mat)
            spf = ux.matmul(ux.matmul(s_mat, density), fock)
            ef  = ux.reshape(fps - spf, shape=[n2], result_type=T("f64", [n2]))
            ff  = ux.reshape(fock,      shape=[n2], result_type=T("f64", [n2]))

            # ---- History rotieren: aeltesten Eintrag raus, neuen rein ----
            # Shift: [slot1, slot2, ..., slotD] -> [slot2, ..., slotD, new]
            ofh = ux.slice(fh, start_indices=[n2], limit_indices=[D * n2],
                           result_type=T("f64", [(D - 1) * n2]))
            nfh = ux.concatenate(ofh, ff, axis=0,
                                 result_type=T("f64", [D * n2]))

            oeh = ux.slice(eh, start_indices=[n2], limit_indices=[D * n2],
                           result_type=T("f64", [(D - 1) * n2]))
            neh = ux.concatenate(oeh, ef, axis=0,
                                 result_type=T("f64", [D * n2]))

            # ---- DIIS: B-Matrix bauen und loesen ----
            # B_ij = <e_i | e_j>   (D x D symmetrische Matrix)
            em = ux.reshape(neh, shape=[D, n2], result_type=T("f64", [D, n2]))
            emt = ux.transpose(em, [1, 0], result_type=T("f64", [n2, D]))
            bmat = ux.matmul(em, emt)   # [D, D]

            # B^{-1} via Eigenzerlegung (numerisch stabil)
            bv, bw = ux.eigs(bmat, hermitian=True, k=D, which="smallest")
            clamped_bv = ux.max(bv, 1e-12)
            inv_bv = ux.div(1.0, clamped_bv)

            # B^{-1} = W @ diag(1/lambda) @ W^T
            sv  = ux.einsum(bw, inv_bv, subscripts="ij,j->ij",
                            result_type=T("f64", [D, D]))
            bwt = ux.transpose(bw, [1, 0], result_type=T("f64", [D, D]))
            binv = ux.matmul(sv, bwt)   # [D, D]

            # c = B^{-1} @ 1, normiert auf sum(c) = 1
            ones_col = ux.reshape(inv_bv * 0.0 + 1.0,
                                  shape=[D, 1], result_type=T("f64", [D, 1]))
            cr = ux.matmul(binv, ones_col)   # [D, 1]
            cf = ux.reshape(cr, shape=[D], result_type=T("f64", [D]))
            cs = ux.einsum(cf, subscripts="i->", result_type=T("f64", []))
            cn = ux.div(cf, cs + 1e-20)   # normierte Koeffizienten [D]

            # F_diis = sum_i c_i * F_i
            fm = ux.reshape(nfh, shape=[D, n2], result_type=T("f64", [D, n2]))
            fd = ux.einsum(cn, fm, subscripts="i,ij->j",
                           result_type=T("f64", [n2]))
            fdiis = ux.reshape(fd, shape=[n, n], result_type=T("f64", [n, n]))

            # ---- Blending: Rohe Fock fuer erste D Iterationen ----
            # Counter startet bei max_iter, DIIS ab Iteration D.
            # use_diis wenn counter < max_iter - D
            ct_s = ux.reshape(ct, shape=[], result_type=T("f64", []))
            diis_threshold = float(max_iter - D) - 0.5
            use_diis = ct_s < diis_threshold

            fdiis_flat = ux.reshape(fdiis, shape=[n2], result_type=T("f64", [n2]))
            fock_raw_flat = ux.reshape(fock, shape=[n2], result_type=T("f64", [n2]))
            fock_use_flat = ux.select(use_diis, fdiis_flat, fock_raw_flat)
            fock_use = ux.reshape(fock_use_flat, shape=[n, n], result_type=T("f64", [n, n]))

            # ---- Diagonalisieren mit der (ggf. DIIS-) Fock-Matrix ----
            fp = ux.matmul(ux.matmul(x_t, fock_use), x_mat)
            _eps, cp = ux.eigs(fp, hermitian=True, k=n_occ, which="smallest")
            c_occ    = ux.matmul(x_mat, cp)
            c_occ_t  = ux.transpose(c_occ, [1, 0], result_type=T("f64", [n_occ, n]))
            p_new    = ux.matmul(c_occ, c_occ_t) * 2.0
            p_new_flat = ux.reshape(p_new, shape=[n2], result_type=T("f64", [n2]))

            # ---- Energie ----
            p_final = ux.reshape(p_new_flat, shape=[n, n], result_type=T("f64", [n, n]))
            ph      = ux.matmul(p_final, hcore_mat + fock)
            e_el    = ux.trace(ph, result_type=T("f64", [])) * 0.5
            e_tot   = e_el + e_nuc

            # ---- Carry neu packen ----
            e_new  = ux.reshape(e_tot, shape=[1], result_type=T("f64", [1]))
            de_new = e_new - e_prev
            ct_new = ct - 1.0

            return ux.concatenate(
                p_new_flat, nfh, neh, e_new, de_new, ct_new,
                axis=0, result_type=T("f64", [carry_size]),
            )

        # ---- Loop ausfuehren ----
        conv_carry = ux.while_loop(scf_cond, scf_body, carry_init)

        # ---- Energie extrahieren ----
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
#  Klasse C  —  Robuste Defaults fuer grosse Molekuele
# ===================================================================
#
#  Modell C ist algorithmisch identisch mit Modell B, aber mit
#  konservativeren Parametern fuer groessere Systeme:
#
#  - D=6 statt D=4  (tiefere DIIS-History fuer schwere Konvergenz)
#  - max_iter=100    (mehr Spielraum fuer langsame Konvergenz)
#
#  Einsatz:  CH3OH, groessere Basissaetze (6-31g, cc-pVDZ),
#            Uebergangsmetalle, Systeme mit kleiner HOMO-LUMO Luecke.
#
# ===================================================================


def build_module_C(
    atoms: list,
    basis_info,
    max_iter: int = 100,
    tol: float = 1e-8,
    diis_depth: int = 6,
):
    """Klasse-C SCF-Modul: Modell B mit robusten Defaults.

    Gleicher Algorithmus wie Modell B, aber mit tieferer DIIS-History
    (D=6) und mehr Iterationen (max_iter=100) fuer grosse Molekuele.

    Parameters
    ----------
    atoms : list of (symbol, [x, y, z])
        Molekuelgeometrie in Angstrom.
    basis_info : BasisInfo
        Ergebnis von ``extract_basis(atoms, basis_name)``.
    max_iter : int
        Maximale SCF-Iterationen.
    tol : float
        Konvergenzschwelle fuer |dE| in Hartree.
    diis_depth : int
        Anzahl gespeicherter Fock/Error-Paare (D).

    Returns
    -------
    ir.Module
        Traced Modul fuer ``uniqx.preflight()`` / ``uniqx.submit()``.
    """
    return build_module_B(
        atoms, basis_info,
        max_iter=max_iter,
        tol=tol,
        diis_depth=diis_depth,
    )


# ===================================================================
#  Automatische Modellwahl  —  Ein Einstiegspunkt fuer alles
# ===================================================================
#
#  build_module() waehlt automatisch die beste Klasse basierend auf
#  der Problemgroesse (n_basis / n_atoms):
#
#    n_basis <= 9   → Modell A  (schnell, kleiner Carry)
#    n_basis <= 20  → Modell B  (DIIS, D=4)
#    n_basis >  20  → Modell C  (DIIS, D=6, max_iter=100)
#
#  Schwellenwerte basieren auf typischen Molekuelgroessen:
#    H2O/sto-3g   n=7   → A
#    CH4/sto-3g   n=9   → A
#    CH3OH/sto-3g n=14  → B
#    H2O/6-31g    n=13  → B
#    groessere    n>20  → C
#
# ===================================================================


def _classify(basis_info):
    """Bestimmt die Modellklasse basierend auf Problemgroesse.

    Returns
    -------
    str
        "A", "B" oder "C"
    """
    n = basis_info.n_basis
    if n <= 9:
        return "A"
    elif n <= 20:
        return "B"
    else:
        return "C"


def build_module(atoms, basis_info, max_iter=None, tol=1e-8, model=None):
    """Haupteinstiegspunkt — waehlt automatisch die beste Klasse.

    Parameters
    ----------
    atoms : list of (symbol, [x, y, z])
        Molekuelgeometrie in Angstrom.
    basis_info : BasisInfo
        Ergebnis von ``extract_basis(atoms, basis_name)``.
    max_iter : int or None
        Maximale Iterationen.  Wenn None, wird der Klassen-Default verwendet
        (A/B: 50, C: 100).
    tol : float
        Konvergenzschwelle fuer |dE| in Hartree.
    model : str or None
        Erzwingt eine Klasse ("A", "B", "C").  Wenn None, wird automatisch
        basierend auf n_basis gewaehlt.

    Returns
    -------
    tuple(ir.Module, str)
        (Traced Modul, gewaehlte Klasse als String)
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
        raise ValueError(f"Unbekanntes Modell: {model!r}. Erlaubt: A, B, C")

    return mod, model


# Abwaertskompatibilitaet
custom_scf_module = build_module


def compare_modules(atoms, basis_info, max_iter=50):
    """Tracet alle Modelle + Built-in, gibt Op-Counts und Module zurueck."""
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
