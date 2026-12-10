# SKILL-00: EC-FEM Validation Protocol

## Purpose
Every FEM simulation MUST pass a quantitative validation gate before results are trusted or used.
This protocol applies to all EC-FEM skills (01–04).

---

## (i) Prerequisites
1. **Core Software Environment:** Python 3.10+ with `scikit-fem`, `scipy`, `numpy`, `pandas`, and `matplotlib`.
2. **Project Standards Document:** Full adherence to [GEMINI.md](file:///D:/letdo_python_project/GEMINI.md).
3. **GEMINI.md Physical Constants & Standard Defaults:**
   - Faraday Constant ($F$): $96485.0\,\text{C/mol}$
   - Gas Constant ($R$): $8.314\,\text{J/(mol}\cdot\text{K)}$
   - Temperature ($T$): $298.15\,\text{K}$ ($25^\circ\text{C}$)
   - Standard Macroelectrode Radius ($r_e$): $0.5\,\text{mm}$ ($5.0 \times 10^{-4}\,\text{m}$)
   - Standard Microelectrode Radius ($r_e$): $10\,\mu\text{m}$ ($1.0 \times 10^{-5}\,\text{m}$)
   - Standard Diffusion Coefficient ($D$): $1.0 \times 10^{-9}\,\text{m}^2/\text{s}$
   - Standard Bulk Concentration ($c_{\text{bulk}}$): $1.0\,\text{mM}$ ($1.0\,\text{mol/m}^3$)
   - Kinematic Viscosity of Water ($\nu$): $1.0 \times 10^{-6}\,\text{m}^2/\text{s}$
   - Default Scan Rate ($v$): $0.1\,\text{V/s}$ ($100\,\text{mV/s}$)
   - Default Formal Potential ($E^0$): $0.0\,\text{V}$ (Window: $[-0.4\,\text{V}, +0.4\,\text{V}]$)
   - Default Heterogeneous Kinetics ($k^0$): $0.1\,\text{m/s}$, $\alpha = 0.5$

---

## (ii) Governing Equations & Benchmark Theoretical References

Every simulation skill models specific transport phenomena validated against exact analytical solutions:

| Benchmark | System | Governing Physics | Analytical Benchmark Formula |
| :--- | :--- | :--- | :--- |
| **Benchmark 1** | 1D Macro CV | Fickian Linear Diffusion + Butler–Volmer | Randles–Ševčík: $I_p = 0.4463 n F A c_{\text{bulk}} \sqrt{\frac{n F v D}{R T}}$ |
| **Benchmark 1** | 1D Reversibility | Nicholson Kinetic Reversibility | Peak Separation: $\Delta E_p = 2.218 \frac{R T}{n F} \approx 57.0\,\text{mV}$ (at $298.15\,\text{K}$) |
| **Benchmark 2** | 2D UME (Steady State) | Axisymmetric Radial Diffusion | Saito Limit: $I_{ss} = 4 n F D c_{\text{bulk}} r_e$ |
| **Benchmark 2** | 2D UME (Profile) | Oblate Spheroidal Laplace Solution | Newman Profile: $C(r, z) = c_{\text{bulk}}\left[1 - \frac{2}{\pi}\arcsin\left(\frac{2r_e}{\sqrt{(r-r_e)^2+z^2}+\sqrt{(r+r_e)^2+z^2}}\right)\right]$ |
| **Benchmark 2** | 2D UME (Transient) | Microdisk Transient Regimes | Aoki Function: $I_p = I_{ss} \cdot g(p)$ where $p = \sqrt{\frac{n F v r_e^2}{R T D}}$ |
| **Benchmark 3** | Coupled EC ($O + e^- \rightleftharpoons R \xrightarrow{k_c} P$) | Reaction-Diffusion PDEs | Savéant–Vianello: $E_p = E^0 - \frac{R T}{n F}\left[0.780 - 0.5\ln\left(\frac{k_c R T}{n F v}\right)\right]$ |
| **Benchmark 4** | 2D RDE Hydrodynamics | von Kármán / Cochran Convection-Diffusion | Compton PINN (2023): $B_C = \frac{0.620 n F A D^{2/3}\nu^{-1/6}c_{\text{bulk}}}{1.0 + 0.298\text{Sc}^{-1/3} + 0.1451\text{Sc}^{-2/3}}$ |

---

## (iii) Critical Warnings & The Three Laws of EC-FEM

### The Three Laws of EC-FEM Validation
1. **Law 1 — Mandatory Analytical Benchmark:** No simulation result may be published or trusted without matching an established analytical benchmark within the pre-determined error gate.
2. **Law 2 — Bottom-Up Complexity Progression:** Never introduce multidimensional coupling or coupled chemical reactions before validating uncoupled 1D reversible baselines.
3. **Law 3 — Explicit Error Reporting:** Every simulation run must programmatically compute and report relative error percentages and assertion passes.

### Global Domain-Specific Implementation Warnings
- **Axisymmetric Coordinates ($2\pi r$):** Omitting $2\pi r$ in cylindrical weak forms overestimates microelectrode currents by $4/\pi \approx 1.273\times$.
- **Temporal Solver Stability:** Butler–Volmer surface fluxes and coupled chemical reaction terms are mathematically stiff; explicit time integration is unstable. Fully implicit backward Euler is mandatory.
- **Discretization Artifacts:** Potential step discretization ($\Delta E$) introduces peak detection error. 3-point parabolic peak interpolation is mandatory.

---

## (iv) Step-by-Step Procedure

```python
import numpy as np

def validate_simulation_gate(simulated_value, theoretical_value, tolerance_pct, metric_name="Metric"):
    """
    Standard automated quality gate assertion.
    """
    error_pct = abs(simulated_value - theoretical_value) / abs(theoretical_value) * 100.0
    passed = error_pct <= tolerance_pct
    status = "[PASS]" if passed else "[FAILED]"
    message = f"{status} {metric_name}: Error = {error_pct:.2f}% (Tolerance: < {tolerance_pct:.2f}%)"
    print(message)
    assert passed, f"Validation Gate Failed: {error_pct:.2f}% > {tolerance_pct:.2f}%"
    return error_pct, passed
```

---

## (v) Quantitative Validation Gates & Global Error Tolerances

| Benchmark | Target Metric | Theoretical Reference | Pre-Determined Error Tolerance |
| :--- | :--- | :--- | :--- |
| **Benchmark 1** | Peak Current ($I_p$) | Randles–Ševčík Equation | **$< 1.0\%$** |
| **Benchmark 1** | Peak Separation ($\Delta E_p$) | Nicholson Reversibility Theory | **$< 1.5\%$ / $< 2.0\,\text{mV}$** |
| **Benchmark 1** | Scan Rate Linearity | $I_p$ vs $\sqrt{v}$ Fit | **$R^2 > 0.999$** |
| **Benchmark 2** | Steady-State Current ($I_{ss}$) | Saito Limit Formula | **$< 1.5\%$** |
| **Benchmark 2** | Spatial Concentration Profile | Newman Oblate Spheroidal Solution | **$< 1.5\%$** |
| **Benchmark 2** | Voltammetric Wave Shape | Mirkin–Bard Analytical Equation | **$< 1.5\%$** |
| **Benchmark 2** | Transient Peak Current ($I_p$) | Aoki Scaling Ratio $g(p)$ | **$< 3.0\%$** |
| **Benchmark 3** | Baseline Reversibility ($k_c = 0$) | Randles–Ševčík Peak Current | **$< 1.0\%$** |
| **Benchmark 3** | Peak Potential Shift ($E_p$) | Savéant–Vianello Kinetic Zone Shift | **$< 2.0\%$ / $< 2.0\,\text{mV}$** |
| **Benchmark 4** | Hydrodynamic Slope ($B$) | Compton PINN Schmidt-Corrected Slope | **$< 3.0\%$ ($R^2 > 0.999$)** |
| **Benchmark 4** | Axial Concentration Profile | Analytical Cochran Boundary Layer Integral | **$< 3.0\%$ ($z \le 3\delta$)** |

---

## (vi) Common Failure Modes & Rapid Debugging Matrix

| Symptom | Root Cause | Corrective Action |
| :--- | :--- | :--- |
| **UME current $\sim 1.27\times$ too high** | Missing $2\pi r$ coordinate weighting in axisymmetric weak form | Multiply radial stiffness and mass matrices by $2\pi r$ during FEM assembly. |
| **Peak current off by $\sqrt{nF/RT}$ factor** | Inconsistent units in Randles–Ševčík check | Use strict SI units ($c$ in $\text{mol/m}^3$, $D$ in $\text{m}^2/\text{s}$, $v$ in $\text{V/s}$, $r_e$ in $\text{m}$). |
| **Numerical oscillations in transient sweeps** | Explicit time integration instability | Switch to fully implicit backward Euler ($L$-stable) time-stepping. |
| **Peak separation $\Delta E_p$ error $> 2\,\text{mV}$** | Discrete potential step grid discretization artifacts | Apply 3-point parabolic peak interpolation on peak vertex nodes. |
| **EC return wave does not vanish at high $k_c$** | Time-step stiffness ratio $k_c \Delta t > 0.1$ | Adaptively enforce $\Delta t \le 0.05 / k_c$ or solve fully coupled $3\times 3$ block matrix. |
| **RDE Levich slope deviates from classical theory** | Ignoring Schmidt number boundary layer compression | Compare against Compton PINN Schmidt correction: $B_C = B_L / (1 + 0.298\text{Sc}^{-1/3} + 0.1451\text{Sc}^{-2/3})$. |
