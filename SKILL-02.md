# SKILL-02: 2D Axisymmetric Microdisk Ultramicroelectrode (UME)

## Purpose
Simulates 2D axisymmetric steady-state and transient diffusion at an inlaid microdisk ultramicroelectrode (UME). Validates limiting currents against the Saito equation (<1.5% error), 2D spatial concentration profiles against Newman's analytical solution (<1.5%), wave shape against Mirkin–Bard theory (<1.5%), and transient peak-to-plateau transitions across radius variations ($1, 5, 10, 25\,\mu\text{m}$) against Aoki's function (<3.0%).

---

## (i) Prerequisites

1. **Upstream Skill Dependency:** SKILL-01 passed (1D CV validated), SKILL-00 (validation protocol).
2. **Core Python Libraries:** `numpy`, `scipy.spatial.Delaunay`, `scipy.interpolate.griddata`, `skfem`, `matplotlib`, `pandas`.
3. **GEMINI.md Physical Constants & Standard Defaults:**
   - Baseline Microdisk Radius ($r_e$): $10\,\mu\text{m}$ ($1.0 \times 10^{-5}\,\text{m}$)
   - Radius Variation Series ($r_e$): $[1, 5, 10, 25]\,\mu\text{m}$ at constant $100\,\text{mV/s}$
   - Diffusion Coefficients ($D_O, D_R$): $1.0 \times 10^{-9}\,\text{m}^2/\text{s}$
   - Bulk Concentration ($c_{\text{bulk}}$): $1.0\,\text{mM}$ ($1.0\,\text{mol/m}^3$)
   - Steady-State Scan Rate ($v_{\text{ss}}$): $0.01\,\text{V/s}$ ($10\,\text{mV/s}$)
   - Fast Transient Scan Rate ($v_{\text{trans}}$): $10.0\,\text{V/s}$
   - Formal Potential ($E^0$): $0.0\,\text{V}$ (Window: $[+0.4\,\text{V}, -0.4\,\text{V}]$)
   - Heterogeneous Rate Constant ($k^0$): $0.1\,\text{m/s}$, $\alpha = 0.5$

---

## (ii) Governing Equations

### 2D Cylindrical Axisymmetric Diffusion Equation
$$\frac{\partial C}{\partial t} = D \left[ \frac{1}{r}\frac{\partial}{\partial r}\left(r \frac{\partial C}{\partial r}\right) + \frac{\partial^2 C}{\partial z^2} \right]$$

### Axisymmetric Weak Form Formulation
In cylindrical coordinates, the differential volume element is $dV = 2\pi r \, dr \, dz$:
$$\int\int 2\pi r \cdot D \nabla \phi_i \cdot \nabla \phi_j \, dr \, dz = \int\int 2\pi r \cdot \phi_i \phi_j \frac{\partial C}{\partial t} \, dr \, dz + \text{Boundary Flux}$$

### Boundary Conditions
1. **Electrode Disk ($z = 0, 0 \le r \le r_e$):** Butler–Volmer surface flux:
   $$D \left.\frac{\partial C_O}{\partial z}\right|_{z=0} = k_{\text{ox}}(t) C_R(r, 0, t) - k_{\text{red}}(t) C_O(r, 0, t)$$
2. **Coplanar Insulating Sheath ($z = 0, r > r_e$):** $\left.\frac{\partial C}{\partial z}\right|_{z=0} = 0$ (No flux).
3. **Axis of Symmetry ($r = 0$):** $\left.\frac{\partial C}{\partial r}\right|_{r=0} = 0$ (Natural Neumann BC).
4. **Outer Semi-Infinite Boundary ($r = r_{\text{max}}$ or $z = z_{\text{max}}$):** $C_O = c_{\text{bulk}}, \quad C_R = 0$ ($r_{\text{max}}, z_{\text{max}} \ge 500 r_e$).

---

## (iii) Critical Warnings

- **The $2\pi r$ Axisymmetric Volume Factor:** Omitting the $2\pi r$ radial weighting in bilinear forms or flux integrations leads to a severe **$+27.3\%$ overestimation of microdisk current** ($4/\pi \approx 1.273$).
- **Electrode Edge Singularity ($r = r_e, z = 0$):** High current density concentrates at the disk edge. Mesh element size at the edge must be $\le 0.01 r_e$.
- **Concentration Map Visualization Standards:** 2D spatial maps at $0.01\,\text{V/s}$ and $10.0\,\text{V/s}$ must be generated cleanly **without streamline/quiver arrows**, using Viridis contour shading, clear colorbars, and labeled disk/insulator boundaries.

---

## (iv) Step-by-Step Procedure

```python
import numpy as np
from scipy.spatial import Delaunay
from scipy.interpolate import griddata
from scipy.sparse import bmat
from scipy.sparse.linalg import spsolve
from skfem import MeshTri, ElementTriP1, Basis, BilinearForm, FacetBasis
from skfem.helpers import dot, grad
import matplotlib.pyplot as plt

# Step 1: Generate Graded Delaunay Mesh (Dense Core + Stretched Outer Domain)
def build_ume_mesh(re_val, r_max):
    r_inner = np.linspace(0, re_val * 0.9, 35)
    r_edge_in = re_val - np.geomspace(re_val * 0.1, re_val * 1e-3, 35)
    r_edge_out = re_val + np.geomspace(re_val * 1e-3, 4 * re_val, 45)
    rhos_core = np.sort(np.unique(np.concatenate([r_inner, r_edge_in, r_edge_out])))
    
    pts_r, pts_z = [0.0], [0.0]
    for rho in rhos_core[1:]:
        for th in np.linspace(0, np.pi / 2, 150):
            pts_r.append(rho * np.cos(th)); pts_z.append(rho * np.sin(th))
            
    for rho in re_val * 5 + np.geomspace(re_val * 0.1, r_max - 5 * re_val, 35):
        for th in np.linspace(0, np.pi / 2, 35):
            pts_r.append(rho * np.cos(th)); pts_z.append(rho * np.sin(th))
            
    pts = np.vstack([pts_r, pts_z]).T
    pts[:, 0] += re_val * 1e-3
    tri = Delaunay(pts)
    mesh = MeshTri(pts.T, tri.simplices.T)
    mesh = mesh.with_boundaries({
        'electrode': lambda x: (x[1] < re_val * 1e-9) & (x[0] <= re_val + re_val * 1e-9),
        'bulk': lambda x: np.sqrt(x[0]**2 + x[1]**2) >= r_max * 0.95
    })
    return mesh

# Step 2: Assemble Axisymmetric Weak Form with 2*pi*r Weighting
mesh = build_ume_mesh(re_val=1.0e-5, r_max=5.0e-3)
basis = Basis(mesh, ElementTriP1())

@BilinearForm
def mass_axi(u, v, w): return 2.0 * np.pi * w.x[0] * u * v
@BilinearForm
def stiffness_axi(u, v, w): return 2.0 * np.pi * w.x[0] * D * dot(grad(u), grad(v))

M = mass_axi.assemble(basis)
K = stiffness_axi.assemble(basis)
fbasis = FacetBasis(mesh, ElementTriP1(), facets=mesh.boundaries['electrode'])
B_mat = BilinearForm(lambda u, v, w: 2.0 * np.pi * w.x[0] * u * v).assemble(fbasis)

# Step 3: Run Stationary Solve for Steady-State & Concentration Profile at 0.01 V/s
bulk_dofs = basis.get_dofs('bulk').all()
fixed = np.concatenate([bulk_dofs, bulk_dofs + basis.N])
interior = np.setdiff1d(np.arange(2 * basis.N), fixed)

kox = k0 * np.exp((1.0 - alpha) * f_val * (-0.4 - E0))
kred = k0 * np.exp(-alpha * f_val * (-0.4 - E0))
S11 = K + kred * B_mat; S12 = -kox * B_mat
S21 = -kred * B_mat; S22 = K + kox * B_mat
System = bmat([[S11, S12], [S21, S22]], format='csr')
System.setdiag(System.diagonal() + 1.0e-5 * 1e-22)

x_sol = np.zeros(2 * basis.N); x_sol[bulk_dofs] = c_bulk
RHS_sub = -System[interior, :][:, fixed] @ x_sol[fixed]
x_sol[interior] = spsolve(System[interior, :][:, interior], RHS_sub)
cA_ss = x_sol[:basis.N]

# Step 4: Generate Clean 2D Concentration Maps (No Arrows)
r_unif = np.linspace(0, 25.0e-6, 150)
z_unif = np.linspace(0, 25.0e-6, 150)
R_unif, Z_unif = np.meshgrid(r_unif, z_unif)
C_unif = griddata(mesh.p.T, cA_ss, (R_unif, Z_unif), method='linear', fill_value=1.0)

fig, ax = plt.subplots(figsize=(6.5, 5))
cnt = ax.contourf(r_unif * 1e6, z_unif * 1e6, C_unif, levels=30, cmap='viridis', vmin=0.0, vmax=1.0)
cbar = plt.colorbar(cnt, ax=ax); cbar.set_label('Concentration (mM)')
ax.plot([0, 10.0], [0, 0], color='red', lw=4.0, label='Electrode Disk')
ax.plot([10.0, 25.0], [0, 0], color='gray', lw=4.0, label='Insulator')
ax.set_xlabel('r (μm)'); ax.set_ylabel('z (μm)')
ax.legend(loc='upper right', frameon=True)
fig.savefig("Fig2c_UME_Concentration_Map_0.01Vs.png")
```

---

## (v) Quantitative Validation Gate

Every Benchmark 2 simulation must satisfy four quantitative validation gates:

### Gate 1: Saito Steady-State Current ($< 1.5\%$ Error)
$$I_{ss,\text{theory}} = 4 n F D c_{\text{bulk}} r_e$$
$$\text{Error}_{I_{ss}} = \frac{|I_{ss,\text{sim}} - I_{ss,\text{theory}}|}{I_{ss,\text{theory}}} \times 100\% < \mathbf{1.5\%}$$

### Gate 2: Newman Exact Concentration Profile ($< 1.5\%$ Error)
Across $0.1 r_e \le \sqrt{r^2+z^2} \le 10 r_e$, simulated concentration field matches Newman's oblate spheroidal formula within **1.5%**:
$$C_{\text{theory}}(r, z) = c_{\text{bulk}} \left[ 1 - \frac{2}{\pi} \arcsin\left( \frac{2 r_e}{\sqrt{(r - r_e)^2 + z^2} + \sqrt{(r + r_e)^2 + z^2}} \right) \right]$$

### Gate 3: Mirkin–Bard Voltammetric Wave Shape ($< 1.5\%$ Error)
Matches the analytical quasi-reversible steady-state formula across the full potential scan.

### Gate 4: Aoki Transient Peak Current & Ratio $g(p)$ ($< 3.0\%$ Error)
At fast scan rates ($v \ge 0.1\,\text{V/s}$), peak-to-plateau ratio matches Aoki's $g(p)$ function within **3.0%**.

---

## (vi) Common Failure Modes & Rapid Debugging Matrix

| Failure Mode / Symptom | Probable Root Cause | Resolution |
| :--- | :--- | :--- |
| **Limiting current is exactly $\sim 1.27\times$ too high** | Missing $2\pi r$ coordinate weighting factor in weak form | Ensure all element stiffness and mass matrices include `2.0 * np.pi * w.x[0]`. |
| **Current does not reach steady-state plateau at slow scan** | Domain boundary $r_{\text{max}}$ too close to disk | Set outer boundary $r_{\text{max}} \ge 500 r_e$. |
| **Concentration profile near disk edge deviates from Newman** | Mesh too coarse near edge singularity ($r=r_e, z=0$) | Increase geometric mesh clustering at $r = r_e$ with minimum element size $\le 0.01 r_e$. |
| **Streamplot / quiver arrows cluttering concentration maps** | Arrows added against user specifications | Remove `streamplot` and `quiver` calls; plot clean contourf maps with colorbar. |
