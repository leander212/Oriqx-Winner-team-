# SCF-Modelle — Katalog

Dieses Dokument beschreibt unsere Custom-SCF-Module und wann welches
Modell eingesetzt wird.  Jedes Modell ist eine Funktion in
`src/scf_uniqx.py`, die ein traced `ir.Module` zurueckgibt.

---

## Modell A  (`build_module_A`)

**Einsatzzweck:** Kleine bis mittlere Molekuele (2–20 Atome), alle
Basissaetze (sto-3g, 6-31g).  Allgemeines Arbeitspferd fuer den
DFT-Track.

**Wann verwenden:**
- Standardfall fuer jede Molekuel/Basis-Kombination
- H2O, CH4, CH3OH mit sto-3g oder 6-31g
- Wenn keine speziellen Konvergenzprobleme erwartet werden

**Algorithmus:**

Das Modell implementiert einen Restricted Hartree-Fock (RHF) SCF mit
5 Optimierungen gegenueber dem Built-in `rhf_module`:

| # | Optimierung | Was es macht | Warum |
|---|------------|-------------|-------|
| 1 | **Core-H Initial Guess** | Diagonalisiert den Ein-Elektronen-Hamiltonian H_core vor dem SCF-Loop und baut daraus eine Startdichte | Built-in startet bei D=0 (Nulldichte) — weit vom Ergebnis entfernt. Core-H Guess halbiert die Iterationszahl |
| 2 | **while_loop + Energiekonvergenz** | Bricht ab wenn |dE| < 1e-8 Hartree | Built-in macht 50 feste Iterationen (fori_loop), auch wenn nach 9 schon konvergiert |
| 3 | **Damping** | P_new = 0.7*P_new + 0.3*P_old fuer die ersten 2 Iterationen | Stabilisiert die Dichte-Oszillation bei polaren Molekuelen (H2O, NH3, HF) |
| 4 | **k=n_occ Eigensolver** | Loest nur fuer die n_occ niedrigsten Eigenvektoren | Built-in loest das volle Eigenproblem (k=n). Wir brauchen nur die besetzten Orbitale |
| 5 | **Fock + Energie im Carry** | Traegt Fock-Matrix und Gesamtenergie im while_loop-Carry mit | Built-in berechnet ein extra coulomb_jk (O(n^4)) nach dem Loop fuer die finale Energie |

**Carry-Layout:**

Der while_loop traegt einen flachen f64-Vektor durch alle Iterationen:

```
[0      .. n^2)       Dichtematrix P    (flat n x n)
[n^2    .. 2*n^2)     Fock-Matrix F     (flat n x n)
[2*n^2  .. 2*n^2+1)   Energie E         (Skalar als [1])
[2*n^2+1 .. 2*n^2+2)  Delta-E dE        (Skalar als [1])
[2*n^2+2 .. 2*n^2+3)  Counter ct        (zaehlt runter)
```

**Phasen im IR:**

1. **Reshape** — Flache Inputs zu Matrizen
2. **Ein-Elektronen-Integrale** — S, T, V, H_core (einmal)
3. **Orthogonalisierung** — X = S^{-1/2} (einmal)
4. **Core-H Guess** — Startdichte aus H_core (einmal)
5. **Carry packen** — P, F, E, dE, Counter in einen Vektor
6. **while_loop** — SCF-Iterationen mit Frueh-Abbruch

**Erwartete Performance (H2O/sto-3g):**

| Metrik | Built-in rhf_module | Modell A |
|--------|-------------------|----------|
| Iterationen | 50 (fest) | ~9 (konvergenz-gesteuert) |
| coulomb_jk Aufrufe | 51 (50 Loop + 1 danach) | ~10 (9 Loop + 1 Guess) |
| Eigensolver k | 7 (alle) | 5 (nur besetzte) |
| Loop-Typ | fori_loop | while_loop |

**Parameter:**

| Parameter | Default | Beschreibung |
|-----------|---------|-------------|
| `max_iter` | 50 | Maximale Iterationen (Sicherheitsnetz) |
| `tol` | 1e-8 | Konvergenzschwelle |dE| in Hartree |
| `alpha` | 0.7 | Damping-Faktor (1.0 = kein Damping) |
| `damp_iters` | 2 | Wie viele Iterationen gedaempft werden |

**Aufruf:**

```python
from src.scf_uniqx import build_module_A

mod = build_module_A(atoms, basis_info, max_iter=50, tol=1e-8)
# mod ist ein ir.Module → preflight() → submit()
```

---

## Modell B  (`build_module_B`)

**Einsatzzweck:** Schwer konvergierende Systeme, polare Molekuele,
Systeme mit kleiner HOMO-LUMO Luecke.  Wenn Modell A mehr als
~10 Iterationen braucht, ist Modell B die bessere Wahl.

**Wann verwenden:**
- H2O, NH3, HF mit groesseren Basissaetzen (6-31g)
- Systeme bei denen Modell A langsam konvergiert
- Wenn maximale Iterationsersparnis gewuenscht ist

**Algorithmus:**

Modell B = Modell A + DIIS-Beschleunigung (Pulay 1980).  Alle
5 Optimierungen aus Modell A bleiben erhalten, plus:

| # | Optimierung | Was es macht | Warum |
|---|------------|-------------|-------|
| 6 | **DIIS** | Speichert die letzten D Fock-Matrizen und Fehlervektoren, extrapoliert daraus eine bessere Fock-Matrix | Reduziert Iterationen um weitere ~40% gegenueber Modell A |

**DIIS-Schritte pro Iteration:**

1. Baue Fock-Matrix F und Fehlervektor e = FPS - SPF
2. Rotiere F und e in die History (aeltesten Eintrag raus, neuen rein)
3. Baue B-Matrix: B_ij = <e_i | e_j> (D x D)
4. Loese B^{-1} via Eigenzerlegung: B^{-1} = W diag(1/lambda) W^T
5. Normiere Koeffizienten: c = B^{-1} @ 1 / sum(B^{-1} @ 1)
6. Extrapoliere: F_diis = sum_i c_i * F_i
7. Verwende F_diis statt F (nur nach D Aufwaerm-Iterationen)

**Carry-Layout (erweitert gegenueber Modell A):**

```
[0                .. n^2)              Dichtematrix P       (flat n x n)
[n^2              .. n^2 + D*n^2)      Fock-History FH      (D x flat n x n)
[n^2 + D*n^2      .. n^2 + 2D*n^2)    Error-History EH     (D x flat n x n)
[(1+2D)*n^2       .. (1+2D)*n^2 + 1)  Energie E            (Skalar als [1])
[(1+2D)*n^2 + 1   .. (1+2D)*n^2 + 2)  Delta-E dE           (Skalar als [1])
[(1+2D)*n^2 + 2   .. (1+2D)*n^2 + 3)  Counter ct           (zaehlt runter)
```

Carry-Groesse:  `(1 + 2*D) * n^2 + 3`

Fuer H2O/sto-3g (n=7, D=4):  `9 * 49 + 3 = 444`  (vs. 101 bei Modell A)

**Erwartete Performance (H2O/sto-3g):**

| Metrik | Modell A | Modell B |
|--------|----------|----------|
| Iterationen | ~9 | ~5-6 |
| coulomb_jk Aufrufe | ~10 | ~6-7 |
| Body Ops (IR) | 46 | 80 |
| Carry-Groesse | 101 | 444 |

**Parameter:**

| Parameter | Default | Beschreibung |
|-----------|---------|-------------|
| `max_iter` | 50 | Maximale Iterationen |
| `tol` | 1e-8 | Konvergenzschwelle |dE| in Hartree |
| `diis_depth` | 4 | Anzahl gespeicherter Fock/Error-Paare (D) |

**Aufruf:**

```python
from src.scf_uniqx import build_module_B

mod = build_module_B(atoms, basis_info, max_iter=50, diis_depth=4)
```

---

## Modell C  (`build_module_C`)

**Einsatzzweck:** Grosse Molekuele (>6 Atome), grosse Basissaetze
(6-31g, cc-pVDZ), Systeme die besonders robust konvergieren muessen.

**Wann verwenden:**
- CH3OH und groessere Molekuele
- 6-31g und cc-pVDZ Basissaetze
- Wenn maximale Robustheit wichtiger ist als minimale Carry-Groesse

**Algorithmus:**

Modell C ist algorithmisch identisch mit Modell B, aber mit
konservativeren Default-Parametern:

| Parameter | Modell B | Modell C | Grund |
|-----------|----------|----------|-------|
| `max_iter` | 50 | 100 | Mehr Spielraum fuer langsame Konvergenz |
| `diis_depth` | 4 | 6 | Tiefere History fuer bessere Extrapolation |
| `tol` | 1e-8 | 1e-8 | Gleiche Genauigkeit |

**Carry-Groesse:**

Fuer CH3OH/sto-3g (n=14, D=6):  `(1 + 12) * 196 + 3 = 2551`

**Aufruf:**

```python
from src.scf_uniqx import build_module_C

mod = build_module_C(atoms, basis_info, max_iter=100, diis_depth=6)
```

---

## Modell-Vergleich (Zusammenfassung)

| Eigenschaft | Modell A | Modell B | Modell C |
|-------------|----------|----------|----------|
| Core-H Guess | ja | ja | ja |
| while_loop | ja | ja | ja |
| Damping | ja (alpha=0.7, 2 iter) | nein (DIIS uebernimmt) | nein |
| k=n_occ Eigs | ja | ja | ja |
| Fock im Carry | ja | ja (als History) | ja (als History) |
| DIIS | nein | ja (D=4) | ja (D=6) |
| max_iter | 50 | 50 | 100 |
| Body Ops (IR) | 46 | 80 | 80 |
| Bester fuer | Kleine Systeme, schnell | Mittlere Systeme | Grosse Systeme, robust |
