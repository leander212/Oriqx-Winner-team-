

# Copyright (c) 2026 Team Track DFT. MIT licensed.
"""PySCF reference for DFT track accuracy comparison."""

from __future__ import annotations


# ---------------------------------------------------------------------------
# Molecules
# ---------------------------------------------------------------------------

H2O = [
    ("O", [0.0, 0.0, 0.1173]),
    ("H", [0.0, 0.7572, -0.4692]),
    ("H", [0.0, -0.7572, -0.4692]),
]

H2 = [
    ("H", [0.0, 0.0, 0.0]),
    ("H", [0.0, 0.0, 0.74]),
]

CH4 = [
    ("C", [0.0, 0.0, 0.0]),
    ("H", [0.6276, 0.6276, 0.6276]),
    ("H", [0.6276, -0.6276, -0.6276]),
    ("H", [-0.6276, 0.6276, -0.6276]),
    ("H", [-0.6276, -0.6276, 0.6276]),
]

CH3OH = [
    ("C", [-0.0460, 0.6645, 0.0000]),
    ("O", [-0.0460, -0.7564, 0.0000]),
    ("H", [0.9875, 1.0264, 0.0000]),
    ("H", [-0.5765, 1.0264, 0.8900]),
    ("H", [-0.5765, 1.0264, -0.8900]),
    ("H", [0.8536, -1.1183, 0.0000]),
]

MOLECULES = {
    "H2": H2,
    "H2O": H2O,
    "CH4": CH4,
    "CH3OH": CH3OH,
}

BASIS_SETS = ["sto-3g", "6-31g", "cc-pvdz"]


# ---------------------------------------------------------------------------
# Reference calculations
# ---------------------------------------------------------------------------

def rhf_reference(geometry: list[tuple[str, list[float]]], basis: str = "sto-3g") -> float:
    """Run a PySCF RHF calculation and return the total energy in Hartree."""
    from pyscf import gto, scf

    atom_str = "\n".join(f"{sym} {x} {y} {z}" for sym, (x, y, z) in geometry)
    mol = gto.M(atom=atom_str, basis=basis, unit="Angstrom", verbose=0)
    mf = scf.RHF(mol)
    return float(mf.kernel())


def nmr_shieldings_reference(
    geometry: list[tuple[str, list[float]]], basis: str = "sto-3g"
) -> list[float]:
    """PySCF NMR isotropic shielding tensors (ppm) for each atom."""
    from pyscf import gto, scf
    from pyscf.prop import nmr

    atom_str = "\n".join(f"{sym} {x} {y} {z}" for sym, (x, y, z) in geometry)
    mol = gto.M(atom=atom_str, basis=basis, unit="Angstrom", verbose=0)
    mf = scf.RHF(mol).run()
    sigma = nmr.RHF(mf).kernel()
    return [float(s.trace() / 3.0) for s in sigma]


# ---------------------------------------------------------------------------
# Run all baselines
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    for mol_name, geom in MOLECULES.items():
        for basis in BASIS_SETS:
            try:
                energy = rhf_reference(geom, basis)
                print(f"{mol_name:>6s} / {basis:<8s} : {energy:.6f} Ha")
            except Exception as e:
                print(f"{mol_name:>6s} / {basis:<8s} : FAILED ({e})")
