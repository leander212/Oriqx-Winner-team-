# uniqx SDK — API Cheatsheet for Custom SCF

Reference compiled from the installed `uniqx` 0.2.6 package.
Use this when building our own traced SCF module.

---

## 1. Tracing Entry Points

```python
from uniqx.core.tracing import to_module, trace
import uniqx as ux

@to_module                  # auto-converts Python control flow to IR
def my_scf(input_a, input_b):
    ...
    return energy

module = my_scf(actual_a, actual_b)   # → ir.Module
```

`@to_module` is what `scf_module()` itself uses internally.

---

## 2. Type System (`uniqx.core.types`)

```python
from uniqx.core import types

T = types.tensor            # alias
types.tensor("f64", [n, n])   # 2D float tensor
types.scalar("f64")
types.scalar("i64")
types.scalar("bool")
```

Dtype strings: `f64`, `f32`, `i64`, `i32`, `bool`.

---

## 3. Primitive Operations

### Arithmetic
```python
ux.add(a, b)     ux.sub(a, b)     ux.mul(a, b)     ux.div(a, b)
ux.pow(a, b)     ux.neg(a)        ux.abs(a)        ux.sign(a)
ux.max(a, b)     ux.min(a, b)     ux.compare(a, b, direction="GT")
ux.select(pred, true_val, false_val)
```

### Transcendental
```python
ux.sin(x)  ux.cos(x)  ux.exp(x)  ux.log(x)
ux.sqrt(x) ux.rsqrt(x) ux.tanh(x) ux.erf(x)
```

### Linear Algebra
```python
ux.matmul(A, B)              # matrix multiply
ux.dot(A, B)                 # inner product / batched dot
ux.einsum(*ops, subscripts="ij,jk->ik", result_type=T(...))
ux.cholesky(A)               # A = L · L^T
ux.triangular_solve(A, B)    # solve A·X = B
```

### Eigensolvers (KEY for SCF)
```python
eigvals, eigvecs = ux.eigs(
    A,
    k=n,                         # number of eigenpairs
    which="smallest",            # or "largest"
    hermitian=True,              # → faster eigh path
    precision=1e-6,
)
# eigvals : tensor[k]
# eigvecs : tensor[dim, k]
```

### Shape Manipulation
```python
ux.reshape(x, shape=[n, n], result_type=T("f64", [n, n]))
ux.transpose(x, permutation=[1, 0], result_type=T(...))
ux.slice(x, start_indices=[0], limit_indices=[n2], result_type=T(...))
ux.concatenate(a, b, axis=0, result_type=T(...))
ux.diag(x)        ux.eye(n)        ux.trace(x)
```

### Control Flow
```python
# while_loop
result = ux.while_loop(cond_fn, body_fn, init_val)

# fori_loop (counted, traced)
result = ux.fori_loop(lower, upper, body_fn, init_val)

# cond (if/else)
result = ux.cond(pred, true_fn, false_fn, *operands, result_types=[...])
```

---

## 4. Chemistry Kernels (`uniqx.domains.chemistry.kernels`)

Precompiled SIMD kernels — call them inside `@to_module`:

```python
from uniqx.domains.chemistry.kernels import (
    overlap,            # S matrix
    kinetic,            # T matrix
    nuclear,            # V_ne matrix
    nuclear_per_atom,
    coulomb_jk,         # J and K from density
    angular_momentum,
    fermi_contact,
)

s_flat = overlap(exps, coeffs, centers, ang,
                 n_basis=n, n_prim=np_, lmax=lmax)
# → tensor<f64>[n*n] (FLAT)

j_flat, k_flat = coulomb_jk(exps, coeffs, centers, ang, density,
                            n_basis=n, n_prim=np_, lmax=lmax)
```

**Important:** kernels return FLAT tensors. Reshape with `ux.reshape(..., shape=[n,n])`.

---

## 5. Basis Info Inputs

From `extract_basis(atoms, "sto-3g")`:

| Field | Type | Shape |
|---|---|---|
| `n_basis` | int | scalar |
| `n_electrons` | int | scalar |
| `n_atoms` | int | scalar |
| `n_prim` | int | max primitives per contraction |
| `lmax` | int | max angular momentum |
| `nuclear_repulsion` | float | Hartree |
| `exps_flat` | list[float] | `n_basis * n_prim` |
| `coeffs_flat` | list[float] | `n_basis * n_prim` |
| `centers_flat` | list[float] | `n_basis * 3` |
| `ang_flat` | list[float] | `n_basis * 3` |
| `atom_coords_flat` | list[float] | `n_atoms * 3` |
| `charges_flat` | list[float] | `n_atoms` |

These are the 6 inputs `scf_module` expects.

---

## 6. Canonical Pattern (how `scf_module` is built)

```python
import uniqx as ux
from uniqx.core import types
from uniqx.core.tracing import to_module
from uniqx.domains.chemistry.kernels import overlap, kinetic, nuclear, coulomb_jk

def our_scf_module(atoms, basis_info, max_iter=50):
    n      = basis_info.n_basis
    n_prim = basis_info.n_prim
    lmax   = basis_info.lmax
    n_occ  = basis_info.n_electrons // 2
    T = types.tensor

    @to_module
    def _scf(exps_in, coeffs_in, centers_in, ang_in, atom_coords_in, charges_in):
        # 1. Reshape inputs
        exps    = ux.reshape(exps_in,    [n, n_prim], result_type=T("f64", [n, n_prim]))
        coeffs  = ux.reshape(coeffs_in,  [n, n_prim], result_type=T("f64", [n, n_prim]))
        centers = ux.reshape(centers_in, [n, 3],      result_type=T("f64", [n, 3]))
        ang     = ux.reshape(ang_in,     [n, 3],      result_type=T("f64", [n, 3]))

        # 2. One-electron integrals
        s_flat = overlap(exps, coeffs, centers, ang,
                         n_basis=n, n_prim=n_prim, lmax=lmax)
        S = ux.reshape(s_flat, [n, n], result_type=T("f64", [n, n]))

        t_flat = kinetic(exps, coeffs, centers, ang, ...)
        v_flat = nuclear(exps, coeffs, centers, ang, atom_coords_in, charges_in, ...)
        Hcore = ux.add(ux.reshape(t_flat, ...), ux.reshape(v_flat, ...))

        # 3. Orthogonalizer X = S^(-1/2)
        s_eigval, s_eigvec = ux.eigs(S, k=n, hermitian=True, which="smallest")
        inv_sqrt = ux.div(1.0, ux.sqrt(s_eigval))
        X = ...  # eigvec · diag(inv_sqrt) · eigvec^T

        # 4. SCF loop
        def scf_body(i, carry):
            # carry = packed (D, last_energy)
            D = ux.slice(carry, ...)
            J_flat, K_flat = coulomb_jk(exps, coeffs, centers, ang, D, ...)
            J = ux.reshape(J_flat, [n, n], ...)
            K = ux.reshape(K_flat, [n, n], ...)
            F = ux.add(Hcore, ux.sub(ux.mul(2.0, J), K))

            # Transform F' = X^T · F · X, diagonalize, back-transform
            Fp = ux.matmul(ux.matmul(ux.transpose(X, ...), F), X)
            e, Cp = ux.eigs(Fp, k=n_occ, hermitian=True, which="smallest")
            C = ux.matmul(X, Cp)
            D_new = ux.matmul(C, ux.transpose(C, ...))   # occupied only

            # Energy
            E = ux.add(
                ux.einsum(D_new, Hcore, subscripts="ij,ij->", ...),
                ux.einsum(D_new, F,     subscripts="ij,ij->", ...),
            )
            return pack(D_new, E)

        final_carry = ux.fori_loop(0, max_iter, scf_body, init_carry)
        return extract_energy(final_carry)

    return _scf(
        basis_info.exps_flat,
        basis_info.coeffs_flat,
        basis_info.centers_flat,
        basis_info.ang_flat,
        basis_info.atom_coords_flat,
        basis_info.charges_flat,
    )
```

---

## 7. Pareto Pipeline

```python
mod = our_scf_module(atoms, info, max_iter=50)
opts = ux.preflight(mod, client=client)         # → PreflightResult
print(opts.summary())                           # Pareto table

choice = opts.recommended                       # or opts.category_winner("performance")
job_id = ux.submit(mod, client=client,
                   preflight_job_id=opts.job_id,
                   option_idx=choice["_idx"],
                   runtime_inputs=[list(info.exps_flat), ...])

result = ux.get(job_id, client=client, timeout=300)
# result["values"] / result["payload"] / result["actual_*"]
```

---

## 8. What Makes Our Algorithm BETTER

Things we can add that the built-in `scf_module` likely doesn't:

| Technique | Effect |
|---|---|
| **SAD guess** (Superposition of Atomic Densities) | Better start → fewer iterations |
| **DIIS** (Pulay extrapolation) | Convergence acceleration |
| **Adaptive convergence** | Loose at first, strict at end |
| **Schwartz screening** | Skip negligible ERIs |
| **Incremental Fock build** | Reuse parts across iterations |
| **Damping / level shifting** | Stabilize hard convergence |
| **Density fitting (RI)** | O(N⁴) → O(N³) for ERIs |

Combined goal: **fewer iterations + lower per-iteration cost** → better Pareto position.
