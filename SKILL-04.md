# SKILL-04: 2D Hydrodynamic Rotating Disk Electrode (RDE) Multiphysics

## Purpose
Simulates steady-state 2D axisymmetric convection-diffusion coupled with the Cochran hydrodynamic similarity velocity field for a rotating disk electrode (RDE). Validates hydrodynamic limiting currents across 4 rotation speeds ($400, 900, 1600, 2500\,\text{RPM}$) against the Compton PINN (2023) Schmidt-corrected Levich model (<3.0% error, $R^2 > 0.999$) and axial concentration profiles within the boundary layer against the exact Cochran analytical integral (<3.0%).

---

## (i) Prerequisites

1. **Upstream Skill Dependency:** SKILL-01 passed (1D CV, Butler-Volmer BC), SKILL-02 passed (2D axisymmetric geometry and assembly), SKILL-00 (validation protocol)
2. **Core Python Libraries:** `numpy`, `scipy.interpolate.griddata`, `scipy.integrate.quad`, `skfem`, `matplotlib`, `pandas`.
3. **GEMINI.md Physical Constants & Standard Defaults:**
   - Disk Electrode Radius ($r_e$): $0.5\,\text{mm}$ ($5.0 \times 10^{-4}\,\text{m}$, Area $A = \pi r_e^2 = 7.854 \times 10^{-7}\,\text{m}^2$)
   - Diffusion Coefficient ($D$): $1.0 \times 10^{-9}\,\text{m}^2/\text{s}$
   - Bulk Concentration ($c_{\text{bulk}}$): $1.0\,\text{mM}$ ($1.0\,\text{mol/m}^3$)
   - Kinematic Viscosity of Water ($\nu$): $1.0 \times 10^{-6}\,\text{m}^2/\text{s}$
   - Schmidt Number ($\text{Sc} = \nu / D$): $1000$ (Aqueous baseline)
   - Rotation Rate Series ($\text{RPM}$): $[400, 900, 1600, 2500]\,\text{rpm}$
   - Angular Velocity ($\omega$): $\omega = 2\pi \cdot \text{RPM} / 60\,\text{rad/s}$
   - Scan Potential Window: $[+0.4\,\text{V}, -0.4\,\text{V}]$, $E^0 = 0.0\,\text{V}$

---

## (ii) Governing Equations

### Hydrodynamic Velocity Field (Cochran Expansion)
Near the rotating disk surface ($z \ll \sqrt{\nu/\omega}$):
$$v_z(z) = \sqrt{\nu \omega} \left( -a \zeta^2 + \frac{1}{3}\zeta^3 + \frac{b}{12}\zeta^4 \right), \quad v_r(r, z) = r \omega \left( a \zeta - \frac{1}{2}\zeta^2 - \frac{b}{6}\zeta^3 \right)$$
where $\zeta = z \sqrt{\omega / \nu}$, $a = 0.51023$, and $b = -0.6159$.

### Steady-State Convection-Diffusion Equation
$$D \left[ \frac{1}{r}\frac{\partial}{\partial r}\left(r \frac{\partial C}{\partial r}\right) + \frac{\partial^2 C}{\partial z^2} \right] - v_r \frac{\partial C}{\partial r} - v_z \frac{\partial C}{\partial z} = 0$$

### Axisymmetric Weak Form with $2\pi r$ Weighting
$$\int\int 2\pi r \left( D \nabla \phi_i \cdot \nabla C + \phi_i (\mathbf{v} \cdot \nabla C) \right) dr \, dz = 0$$

### Diffusion Boundary Layer Thickness ($\delta$)
$$\delta = 1.61 D^{1/3} \nu^{1/6} \omega^{-1/2}$$

---

## (iii) Critical Warnings

- **Schmidt Number Boundary Layer Compression:** For aqueous electrolytes ($\text{Sc} = 1000$), higher-order hydrodynamic curvature reduces the limiting slope by $\sim 3.1\%$ relative to classical uncompensated Levich theory. The simulation slope must be validated against the **Compton PINN model (2023)**:
  $$B_C = \frac{B_L}{1.0 + 0.298 \text{Sc}^{-1/3} + 0.1451 \text{Sc}^{-2/3}}$$
- **Overlaying Hydrodynamic CVs:** Always plot and report the overlaying cyclic voltammograms across all 4 rotation speeds ($400, 900, 1600, 2500\,\text{RPM}$) to visualize the rotation-dependent sigmoidal plateau currents.
- **Dynamic Boundary Layer Scaling:** Axial domain height must be scaled dynamically for each rotation rate as $z_{\text{max}} = 5.0 \cdot \delta(\omega)$.

---

## (iv) Step-by-Step Procedure

```python
import numpy as np
from scipy.sparse.linalg import spsolve
from scipy.interpolate import griddata
from skfem import MeshTri, ElementTriP1, Basis, BilinearForm, FacetBasis, Functional
from skfem.helpers import dot, grad
import matplotlib.pyplot as plt

# Step 1: Implement Cochran Hydrodynamic Similarity Velocity Field
def get_cochran_velocity(r, z, omega, nu=1.0e-6):
    zeta = z * np.sqrt(omega / nu)
    a, b = 0.51023, -0.6159
    H = -a * zeta**2 + (1.0 / 3.0) * zeta**3 + (b / 12.0) * zeta**4
    F_v = a * zeta - 0.5 * zeta**2 - (b / 6.0) * zeta**3
    ur = r * omega * F_v
    uz = np.sqrt(nu * omega) * H
    return ur, uz

# Step 2: Simulate Hydrodynamic CVs Across 4 Rotation Speeds (400, 900, 1600, 2500 RPM)
def simulate_rde_cv(rpm, r_e=0.5e-3, D_val=1.0e-9, c_val=1.0, nu_val=1.0e-6):
    omega = 2.0 * np.pi * (rpm / 60.0)
    delta = 1.61 * (D_val**(1.0 / 3.0)) * (nu_val**(1.0 / 6.0)) * (omega**(-0.5))
    z_max = 5.0 * delta
    r_max = 3.0 * r_e
    
    r_coords = np.linspace(0, r_max, 45)
    z_coords = np.linspace(0, z_max, 55)
    mesh = MeshTri.init_tensor(r_coords, z_coords)
    mesh = mesh.with_boundaries({
        'electrode': lambda x: (x[1] < 1e-15) & (x[0] <= r_e + 1e-15),
        'bulk': lambda x: (x[1] >= z_max - 1e-12) | (x[0] >= r_max - 1e-12)
    })
    basis = Basis(mesh, ElementTriP1())
    
    @BilinearForm
    def diff_convec(u, v, w):
        r, z = w.x[0], w.x[1]
        ur, uz = get_cochran_velocity(r, z, omega, nu=nu_val)
        return w.x[0] * (D_val * dot(grad(u), grad(v)) + (ur * grad(u)[0] + uz * grad(u)[1]) * v)
        
    K = diff_convec.assemble(basis)
    
    dE = 0.008
    E_arr = np.concatenate([
        np.linspace(0.4, -0.4, int(0.8 / dE) + 1),
        np.linspace(-0.4, 0.4, int(0.8 / dE) + 1)
    ])
    cA = np.ones(basis.N) * c_val
    I_out = []
    
    fixed_bulk = basis.get_dofs('bulk').all()
    fixed_elec = basis.get_dofs('electrode').all()
    fixed = np.unique(np.concatenate([fixed_elec, fixed_bulk]))
    interior = np.setdiff1d(np.arange(basis.N), fixed)
    
    for E in E_arr:
        c_s = c_val / (1.0 + np.exp(-F * E / (R * T)))
        cA[fixed_elec] = c_s
        cA[fixed_bulk] = c_val
        cA[interior] = spsolve(K[interior, :][:, interior], -K[interior, :][:, fixed] @ cA[fixed])
        
        @Functional
        def flux_int(w): return -2.0 * np.pi * w.x[0] * F * D_val * grad(w.u)[1]
        fb = FacetBasis(mesh, ElementTriP1(), facets=mesh.boundaries['electrode'])
        I_out.append(flux_int.assemble(fb, u=fb.interpolate(cA)))
        
    return E_arr, np.array(I_out)

# Step 3: Plot Overlaying Hydrodynamic CVs
rpms = [400, 900, 1600, 2500]
colors = ['black', 'red', 'blue', 'green']
fig, ax = plt.subplots(figsize=(6.5, 5))
for idx, rpm in enumerate(rpms):
    E, I = simulate_rde_cv(rpm)
    ax.plot(E, I * 1e6, color=colors[idx], lw=1.8, label=f'{rpm} RPM')
ax.set_xlabel('Potential (V)')
ax.set_ylabel('Current (μA)')
ax.legend(frameon=False)
fig.savefig("Fig4a_RDE_CV_Overlay.png")

# Step 4: Levich & Compton Slope Validation
# Linear fit of I_lim vs omega^(1/2) and validation against Compton PINN model.
```

---

## (v) Quantitative Validation Gate

Every Benchmark 4 simulation must satisfy two quantitative validation gates:

### Gate 1: Compton PINN Schmidt-Corrected Slope Gate ($< 3.0\%$ Error, $R^2 > 0.999$)
- Classical Levich Slope: $B_L = 0.620 \cdot n F A D^{2/3} \nu^{-1/6} c_{\text{bulk}}$
- Compton PINN Correction (2023):
  $$B_C = \frac{B_L}{1.0 + 0.298 \text{Sc}^{-1/3} + 0.1451 \text{Sc}^{-2/3}}$$
- Gate: $\frac{|B_{\text{sim}} - B_C|}{B_C} \times 100\% < \mathbf{3.0\%}$ and Linearity $R^2 > \mathbf{0.999}$.

### Gate 2: Analytical Axial Concentration Profile Gate ($< 3.0\%$ Error)
Within the boundary layer ($z \le 3\delta$), simulated axial concentration $C(0, z)$ matches Cochran's exact quadrature integral within **3.0%**:
$$C_{\text{theory}}(z) = \frac{c_{\text{bulk}} \int_0^z \exp(-B t^3) dt}{B^{-1/3} \Gamma(4/3)}, \quad B = \frac{0.51023}{3 D} \sqrt{\frac{\omega^3}{\nu}}$$

---

## (vi) Common Failure Modes & Rapid Debugging Matrix

| Failure Mode / Symptom | Probable Root Cause | Resolution |
| :--- | :--- | :--- |
| **Slope error $\approx 3.1\%$ relative to Levich** | Comparing against uncompensated Levich formula instead of Schmidt-corrected model | Use the Compton PINN Schmidt correction formula: $B_C = B_L / (1 + 0.298\text{Sc}^{-1/3} + 0.1451\text{Sc}^{-2/3})$. |
| **Missing overlaying CV comparison across rotation speeds** | Omission of multi-RPM voltammogram comparison | Simulate and overlay CVs for 400, 900, 1600, 2500 RPM in `Fig4a_RDE_CV_Overlay`. |
| **Limiting current depends non-linearly on $\omega^{1/2}$** | Domain axial height $z_{\text{max}}$ is fixed instead of scaling dynamically with $\delta(\omega)$ | Scale $z_{\text{max}} = 5.0 \cdot \delta(\omega)$ dynamically for each RPM. |
| **Spurious convective oscillations near boundary** | Element Peclet number $\text{Pe} = |v_z| h_z / D > 2$ | Refine axial element spacing near electrode surface to $h_z \le 0.1\delta$. |
| **Missing $2\pi r$ coordinate weighting in flux integral** | Integrating linear flux $\int D \frac{\partial C}{\partial z} dr$ instead of disk flux $\int 2\pi r D \frac{\partial C}{\partial z} dr$ | Apply FacetBasis functional with `2.0 * np.pi * w.x[0]`. |