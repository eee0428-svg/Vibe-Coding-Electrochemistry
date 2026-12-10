# SKILL-01: 1D Planar Cyclic Voltammetry (Macroelectrode)

## Purpose
Simulates 1D planar cyclic voltammetry under semi-infinite linear diffusion with Butler–Volmer electrode kinetics. Validates reversible peak currents against the Randles–Ševčík equation (<1.0% error), peak separation against Nicholson theory (<1.5% / <2.0 mV), and scan rate linearity ($R^2 > 0.999$).

---

## (i) Prerequisites

1. **Upstream Skill Dependency:** SKILL-00 (validation protocol)
2. **Core Python Libraries:** `numpy`, `scipy.sparse`, `scipy.sparse.linalg`, `skfem`, `matplotlib`, `pandas`.
3. **GEMINI.md Physical Constants & Standard Defaults:**
   - Macroelectrode Radius ($r_e$): $0.5\,\text{mm}$ ($5.0 \times 10^{-4}\,\text{m}$, Area $A = \pi r_e^2 = 7.854 \times 10^{-7}\,\text{m}^2$)
   - Diffusion Coefficients ($D_O, D_R$): $1.0 \times 10^{-9}\,\text{m}^2/\text{s}$
   - Bulk Concentration ($c_{\text{bulk}}$): $1.0\,\text{mM}$ ($1.0\,\text{mol/m}^3$)
   - Default Scan Rate ($v$): $0.1\,\text{V/s}$ ($100\,\text{mV/s}$, Range: $[0.01, 1.0]\,\text{V/s}$)
   - Formal Potential ($E^0$): $0.0\,\text{V}$ (Window: $[+0.4\,\text{V}, -0.4\,\text{V}]$)
   - Heterogeneous Kinetic Sweep ($k^0$): $[10^{-1}, 10^{-2}, 10^{-3}, 10^{-4}, 10^{-5}]\,\text{m/s}$
   - Transfer Coefficient ($\alpha$): $0.5$ (Symmetric)
   - Electrons Transferred ($n$): $1$ ($O + e^- \rightleftharpoons R$)

---

## (ii) Governing Equations

### 1D Reaction-Diffusion PDEs
$$\frac{\partial C_O}{\partial t} = D_O \frac{\partial^2 C_O}{\partial x^2}, \quad \frac{\partial C_R}{\partial t} = D_R \frac{\partial^2 C_R}{\partial x^2}$$

### Boundary Conditions
1. **Electrode Surface ($x = 0$):** Butler–Volmer flux coupling:
   $$D_O \left.\frac{\partial C_O}{\partial x}\right|_{x=0} = -D_R \left.\frac{\partial C_R}{\partial x}\right|_{x=0} = k_{\text{ox}}(t) C_R(0, t) - k_{\text{red}}(t) C_O(0, t)$$
   where:
   $$k_{\text{red}}(t) = k^0 \exp\left(-\frac{\alpha n F (E(t) - E^0)}{R T}\right), \quad k_{\text{ox}}(t) = k^0 \exp\left(\frac{(1-\alpha) n F (E(t) - E^0)}{R T}\right)$$
2. **Semi-Infinite Bulk Boundary ($x = L$):** $C_O(L, t) = c_{\text{bulk}}, \quad C_R(L, t) = 0$
   - Required domain length: $L \ge 6.0 \sqrt{D \cdot t_{\text{total}}}$ where $t_{\text{total}} = 2|E_{\text{vertex}} - E_{\text{start}}| / v$.
3. **Initial State ($t = 0$):** $C_O(x, 0) = c_{\text{bulk}}, \quad C_R(x, 0) = 0$.

---

## (iii) Critical Warnings

- **Domain Truncation Reflection:** Setting domain length $L < 6\sqrt{Dt_{\text{total}}}$ causes artificial boundary reflection and distorted peak profiles.
- **Potential Step Quantization Artifacts:** Discrete step sizes ($\Delta E$) can introduce discrete peak shift errors $> 1\,\text{mV}$. Applying **3-point parabolic peak interpolation** is mandatory.
- **Strict SI Unit System:** Concentrations must be evaluated in $\text{mol/m}^3$ (not $\text{mol/L}$) and lengths in meters ($\text{m}$) to prevent $10^3$ or $10^6$ unit mismatches.

---

## (iv) Step-by-Step Procedure

```python
import numpy as np
from scipy.sparse import bmat, csr_matrix
from scipy.sparse.linalg import spsolve
from skfem import MeshLine, ElementLineP1, Basis, BilinearForm
from skfem.helpers import dot, grad

# Step 1: Discretize Domain with High Refinement at Electrode (x=0)
t_total = 2.0 * abs(0.4 - (-0.4)) / v
L = 6.0 * np.sqrt(D * t_total)
nx = 1200
nodes = L * (np.exp(2.5 * np.linspace(0, 1, nx + 1)) - 1.0) / (np.exp(2.5) - 1.0)
mesh = MeshLine(nodes)
basis = Basis(mesh, ElementLineP1())

# Step 2: Assemble Mass and Stiffness Matrices
M = BilinearForm(lambda u, v, w: u * v).assemble(basis)
K = BilinearForm(lambda u, v, w: D * dot(grad(u), grad(v))).assemble(basis)

# Step 3: Setup Potential Waveform & Fully Implicit Backward Euler Time Stepping
dE = 0.0005  # 0.5 mV steps
dt = dE / v
E_arr = np.concatenate([
    np.linspace(0.4, -0.4, int(0.8 / dE) + 1),
    np.linspace(-0.4, 0.4, int(0.8 / dE) + 1)
])

cA = np.ones(basis.N) * c_bulk
cB = np.zeros(basis.N)
fixed = np.array([basis.N - 1, 2 * basis.N - 1])
interior = np.setdiff1d(np.arange(2 * basis.N), fixed)

potentials, currents = [], []
for E in E_arr:
    f_val = F / (R * T)
    kox = k0 * np.exp((1.0 - alpha) * f_val * (E - E0))
    kred = k0 * np.exp(-alpha * f_val * (E - E0))
    
    # Step 4: Construct Coupled 2x2 Block System
    LHS_base = M / dt + K
    S11 = LHS_base.copy(); S11[0, 0] += kred
    S12 = csr_matrix((basis.N, basis.N)); S12[0, 0] = -kox
    S21 = csr_matrix((basis.N, basis.N)); S21[0, 0] = -kred
    S22 = LHS_base.copy(); S22[0, 0] += kox
    
    System = bmat([[S11, S12], [S21, S22]], format='csr')
    RHS = np.concatenate([(M / dt) @ cA, (M / dt) @ cB])
    
    sol = np.zeros(2 * basis.N); sol[fixed] = [c_bulk, 0.0]
    RHS_sub = RHS[interior] - System[interior, :][:, fixed] @ sol[fixed]
    sol[interior] = spsolve(System[interior, :][:, interior], RHS_sub)
    
    cA, cB = sol[:basis.N], sol[basis.N:]
    # IUPAC: reduction negative, oxidation positive
    I = (kox * cB[0] - kred * cA[0]) * F * np.pi * (r_e**2)
    potentials.append(E)
    currents.append(I)
```

---

## (v) Quantitative Validation Gate

Every Benchmark 1 simulation must satisfy three quantitative validation gates:

### Gate 1: Randles–Ševčík Peak Current ($< 1.0\%$ Error)
$$I_{p,\text{theory}} = 0.4463 \cdot n F A c_{\text{bulk}} \sqrt{\frac{n F v D}{R T}}$$
$$\text{Error}_{I_p} = \frac{|I_{p,\text{sim}} - I_{p,\text{theory}}|}{I_{p,\text{theory}}} \times 100\% < \mathbf{1.0\%}$$

### Gate 2: Nicholson Reversible Peak-to-Peak Separation ($\Delta E_p = 57.0\,\text{mV}$, $< 1.5\%$ / $< 2.0\,\text{mV}$)
- Extract $E_{pc}$ and $E_{pa}$ using 3-point parabolic interpolation:
  $$E_{\text{peak}} = E_2 - 0.5 \Delta E \frac{I_3 - I_1}{I_1 - 2I_2 + I_3}$$
- Gate: $|\Delta E_{p,\text{sim}} - 56.98\,\text{mV}| < \mathbf{2.0\,\text{mV}}$ and $\text{Error} < \mathbf{1.5\%}$.

### Gate 3: Scan Rate Linearity ($R^2 > 0.999$)
- Peak current $I_p$ plotted against $\sqrt{v}$ across $0.01 - 1.0\,\text{V/s}$ must yield $R^2 > \mathbf{0.999}$.

---

## (vi) Common Failure Modes & Rapid Debugging Matrix

| Failure Mode / Symptom | Probable Root Cause | Resolution |
| :--- | :--- | :--- |
| **Peak current error $> 5.0\%$** | Coarse mesh near electrode surface $x=0$ | Apply exponential geometric grading: element size at surface must be $\le 0.001 L$. |
| **Voltammetric tail curls upward at end of scan** | Domain boundary $L$ too short, causing finite boundary reflection | Set $L \ge 6\sqrt{Dt_{\text{total}}}$. |
| **$\Delta E_p$ error $> 3\,\text{mV}$ in reversible limit** | Coarse potential step size or discrete argmin peak selection | Decrease step size to $dE \le 0.5\,\text{mV}$ and apply parabolic peak interpolation. |
| **Oscillatory or exploding concentration solutions** | Explicit / Crank–Nicolson boundary flux coupling instability | Formulate fully implicit coupled $2\times 2$ block system. |
| **Plots have titles or gridlines** | Non-compliance with GEMINI.md | Remove `plt.title()` and set `axes.grid: False`. |
