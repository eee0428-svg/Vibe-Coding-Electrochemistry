# SKILL-03: 1D Coupled EC Mechanism ($O + e^- \rightleftharpoons R \xrightarrow{k_c} P$)

## Purpose
Simulates coupled electrochemical-homogeneous chemical reactions ($O + e^- \rightleftharpoons R \xrightarrow{k_c} P$) using a monolithic, fully implicit $3\times 3$ block reaction-diffusion solver. Validates pure kinetic zone peak potential shifts against Savéant–Vianello theory (<2.0% / <3.0 mV), baseline uncoupled reversibility against Randles–Ševčík (<1.0%), and complete anodic wave extinction at high chemical rates ($\lambda \ge 250$).

---

## (i) Prerequisites

1. **Upstream Skill Dependency:** SKILL-01 passed (1D CV validated at k⁰ = 0, quasi-reversible baseline), SKILL-00 (validation protocol).

2. **Core Python Libraries:** `numpy`, `scipy.sparse`, `scipy.sparse.linalg`, `skfem`, `matplotlib`, `pandas`.
3. **GEMINI.md Physical Constants & Standard Defaults:**
   - Macroelectrode Radius ($r_e$): $0.5\,\text{mm}$ ($5.0 \times 10^{-4}\,\text{m}$)
   - Diffusion Coefficients ($D_O, D_R, D_P$): $1.0 \times 10^{-9}\,\text{m}^2/\text{s}$
   - Bulk Reactant Concentration ($c_{\text{bulk}}$): $1.0\,\text{mM}$ ($1.0\,\text{mol/m}^3$)
   - Scan Rate ($v$): $0.1\,\text{V/s}$ ($100\,\text{mV/s}$)
   - Formal Potential ($E^0$): $0.0\,\text{V}$ (Window: $[+0.4\,\text{V}, -0.4\,\text{V}]$)
   - Standard Rate Constant ($k^0$): $0.1\,\text{m/s}$, $\alpha = 0.5$
   - Chemical Rate Constant Sweep ($k_c$): $[0.0, 0.1, 1.0, 10.0, 100.0, 1000.0]\,\text{s}^{-1}$

---

## (ii) Governing Equations

### Coupled 3-Species Reaction-Diffusion System
$$\frac{\partial C_O}{\partial t} = D_O \frac{\partial^2 C_O}{\partial x^2}$$
$$\frac{\partial C_R}{\partial t} = D_R \frac{\partial^2 C_R}{\partial x^2} - k_c C_R$$
$$\frac{\partial C_P}{\partial t} = D_P \frac{\partial^2 C_P}{\partial x^2} + k_c C_R$$

### Dimensionless Kinetic Zone Parameter ($\lambda$)
$$\lambda = \frac{k_c R T}{n F v}$$
- $\lambda \ll 1$: Pure diffusion regime ($k_c \approx 0$, reversible baseline).
- $\lambda \approx 1$: Intermediate kinetic transition zone.
- $\lambda \gg 1$: Pure kinetic regime (Savéant–Vianello peak potential shift).

### Boundary Conditions
1. **Electrode Surface ($x = 0$):** Butler–Volmer flux coupling:
   $$D_O \left.\frac{\partial C_O}{\partial x}\right|_{x=0} = -D_R \left.\frac{\partial C_R}{\partial x}\right|_{x=0} = k_{\text{ox}} C_R(0, t) - k_{\text{red}} C_O(0, t), \quad \left.\frac{\partial C_P}{\partial x}\right|_{x=0} = 0$$
2. **Bulk Boundary ($x = L$):** $C_O(L, t) = c_{\text{bulk}}, \quad C_R(L, t) = 0, \quad C_P(L, t) = 0$.

---

## (iii) Critical Warnings

- **Mandatory Fully Implicit Block Integration:** Decoupled or explicit time-stepping for the chemical step ($-k_c C_R$) blows up when $k_c \Delta t > 1$. The reaction terms $-k_c M$ and $+k_c M$ must be assembled directly into a monolithic $3\times 3$ block matrix.
- **Adaptive Time-Step Constraint:** At high reaction rates ($k_c \ge 100\,\text{s}^{-1}$), time steps must satisfy $\Delta t \le 0.05 / k_c$ to resolve the thin kinetic reaction layer $\mu = \sqrt{D/k_c}$.
- **IUPAC Anodic Peak Detection:** In IUPAC format, cathodic currents are negative and anodic currents are positive. When the return wave is extinguished at high $k_c$, `np.abs(I_reverse)` will measure the cathodic tail instead of anodic peak current. Anodic current must be evaluated as $\max(\max(I_{\text{reverse}}, 0))$.

---

## (iv) Step-by-Step Procedure

```python
import numpy as np
from scipy.sparse import bmat, csr_matrix
from scipy.sparse.linalg import spsolve
from skfem import MeshLine, ElementLineP1, Basis, BilinearForm
from skfem.helpers import dot, grad

# Step 1: Discretize 1D Domain with Graded Surface Nodes
t_total = 2.0 * abs(0.4 - (-0.4)) / v
L = 6.0 * np.sqrt(D * t_total)
nx = 1000
nodes = L * (np.exp(3.0 * np.linspace(0, 1, nx + 1)) - 1.0) / (np.exp(3.0) - 1.0)
mesh = MeshLine(nodes)
basis = Basis(mesh, ElementLineP1())

# Step 2: Assemble Mass and Stiffness Operators
M = BilinearForm(lambda u, v, w: u * v).assemble(basis)
K = BilinearForm(lambda u, v, w: D * dot(grad(u), grad(v))).assemble(basis)

# Step 3: Adaptive Time-Step Sizing
dE = 0.0005
dt = dE / v
if kc > 10.0 and (kc * dt > 0.05):
    dt = 0.05 / kc

E_arr = np.concatenate([
    np.linspace(0.4, -0.4, int(0.8 / (v * dt)) + 1),
    np.linspace(-0.4, 0.4, int(0.8 / (v * dt)) + 1)
])

# Step 4: Fully Implicit 3x3 Block Reaction-Diffusion Solver
cA = np.ones(basis.N) * c_bulk
cB = np.zeros(basis.N)
cC = np.zeros(basis.N)

fixed = np.array([basis.N - 1, 2 * basis.N - 1, 3 * basis.N - 1])
interior = np.setdiff1d(np.arange(3 * basis.N), fixed)

potentials, currents = [], []
for E in E_arr:
    f_val = F / (R * T)
    kox = k0 * np.exp((1.0 - alpha) * f_val * (E - E0))
    kred = k0 * np.exp(-alpha * f_val * (E - E0))
    
    LHS_diff = M / dt + K
    S11 = LHS_diff.copy(); S11[0, 0] += kred
    S12 = csr_matrix((basis.N, basis.N)); S12[0, 0] = -kox
    S21 = csr_matrix((basis.N, basis.N)); S21[0, 0] = -kred
    S22 = LHS_diff + kc * M; S22[0, 0] += kox
    S32 = -kc * M
    S33 = LHS_diff
    
    System = bmat([[S11, S12, None],
                   [S21, S22, None],
                   [None, S32, S33]], format='csr')
                   
    RHS = np.concatenate([(M / dt) @ cA, (M / dt) @ cB, (M / dt) @ cC])
    sol = np.zeros(3 * basis.N); sol[fixed] = [c_bulk, 0.0, 0.0]
    RHS_sub = RHS[interior] - System[interior, :][:, fixed] @ sol[fixed]
    sol[interior] = spsolve(System[interior, :][:, interior], RHS_sub)
    
    cA, cB, cC = sol[:basis.N], sol[basis.N:2*basis.N], sol[2*basis.N:]
    I = (kox * cB[0] - kred * cA[0]) * F * np.pi * (r_e**2)
    potentials.append(E)
    currents.append(I)
```

---

## (v) Quantitative Validation Gate

Every Benchmark 3 simulation must satisfy three quantitative validation gates:

### Gate 1: Baseline Reversibility ($k_c = 0\,\text{s}^{-1}$, $< 1.0\%$ Error)
Peak current matches Randles–Ševčík theory within **1.0%**.

### Gate 2: Savéant–Vianello Peak Potential Shift ($\lambda > 1.0$, $< 2.0\%$ / $< 3.0\,\text{mV}$)
In the pure kinetic zone ($\lambda > 1.0$), cathodic peak potential shifts positive according to:
$$E_{p,\text{theory}} = E^0 - \frac{R T}{n F} \left[ 0.780 - 0.5 \ln\left( \frac{k_c R T}{n F v} \right) \right]$$
- Extracted using 3-point parabolic peak interpolation:
  $$|E_{p,\text{sim}} - E_{p,\text{theory}}| < \mathbf{3.0\,\text{mV}}$$

### Gate 3: Anodic Wave Suppression ($\lambda \ge 250$)
At high chemical rates ($k_c \ge 1000\,\text{s}^{-1}$), intermediate species $R$ is rapidly consumed, causing total loss of the reverse oxidation wave:
$$\frac{I_{pa}}{I_{pc}} < \mathbf{0.05}$$

---

## (vi) Common Failure Modes & Rapid Debugging Matrix

| Failure Mode / Symptom | Probable Root Cause | Resolution |
| :--- | :--- | :--- |
| **Solver fails or returns NaN at $k_c = 1000\,\text{s}^{-1}$** | Operator splitting or explicit treatment of reaction term | Assemble $-k_c M$ and $+k_c M$ directly into monolithic $3\times 3$ block matrix. |
| **Simulated peak shift does not match Savéant–Vianello** | Evaluating $\lambda$ in the intermediate transition zone ($\lambda < 1.0$) | Ensure $\lambda = \frac{k_c R T}{n F v} > 1.0$ (e.g. $k_c \ge 10\,\text{s}^{-1}$ at $v=0.1\,\text{V/s}$). |
| **False failure on anodic peak extinction check** | Taking `np.abs(I_reverse)` on IUPAC negative cathodic tail | Evaluate positive anodic peak current as $\max(\max(I_{\text{reverse}}, 0))$. |
| **Unresolved kinetic reaction layer** | Mesh element size at $x=0$ exceeds kinetic length $\mu = \sqrt{D/k_c}$ | Refine boundary element spacing to $h_{\text{min}} \le 0.1 \sqrt{D/k_c}$. |
