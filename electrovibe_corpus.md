# ElectroVibe Corpus
## An Open-Source Electrochemistry Knowledge Base for AI-Driven FEM Simulation

**Purpose**: This document is designed to be loaded into a large language model (LLM) context window—via tools such as Google NotebookLM, Gemini CLI system prompts, or Claude Desktop MCP configuration—to ground AI agents in the physical principles, governing equations, and boundary conditions required to write accurate electrochemical finite element simulation code.

**Sources**: All content is derived from open-access publications, Wikipedia (CC BY-SA 4.0), NIST databases, and original derivations. No copyrighted textbook content is reproduced.

---

## Part 1: Core Electrochemical Concepts

### 1.1 Cyclic Voltammetry (CV)

Cyclic voltammetry is the most widely used electroanalytical technique. The electrode potential is swept linearly between two limits at a constant scan rate v (V/s), first in one direction and then reversed. The resulting current–potential curve (voltammogram) reveals thermodynamic and kinetic information about electrode reactions.

**Reference**: Wikipedia, "Cyclic voltammetry" (CC BY-SA 4.0); Elgrishi et al., *J. Chem. Educ.* 95, 197 (2018), open-access tutorial.

The electrode reaction considered throughout this corpus is the one-electron quasi-reversible process:

    O + e⁻ ⇌ R       (at the electrode surface)

where O is the oxidized form and R is the reduced form of a redox couple.

**Key observable**: The peak current ip for a fully reversible (Nernstian) process obeys the Randles–Ševčík equation:

    ip = 0.4463 × n × F × A × C* × sqrt(n × F × v × D / (R × T))

where:
- n = number of electrons transferred
- F = 96485 C/mol (Faraday constant)
- A = electrode area (m²)
- C* = bulk concentration (mol/m³)
- v = scan rate (V/s)
- D = diffusion coefficient (m²/s)
- R = 8.314 J/(mol·K) (gas constant)
- T = temperature (K)

**Reversibility criterion**: A reaction is reversible when the dimensionless kinetic parameter ψ >> 1, where ψ = k⁰ / sqrt(π × D × F × v / (R × T)), and k⁰ is the standard rate constant (m/s). When ψ < 0.1 the reaction is quasi-reversible; the peak separation ΔEp > 59/n mV.

**Butler–Volmer kinetics**: The current density at the electrode obeys:

    j = n × F × k⁰ × [C_O(0,t) × exp(-α × F × η / (R × T)) - C_R(0,t) × exp((1-α) × F × η / (R × T))]

where η = E - E°' is the overpotential, α = 0.5 is the transfer coefficient (symmetry factor), and C_O(0,t), C_R(0,t) are surface concentrations.

---

### 1.2 Mass Transport: Fick's Laws

In the absence of migration and convection, mass transport is governed by Fick's second law (diffusion equation):

    ∂C/∂t = D × ∇²C

In one dimension (semi-infinite linear diffusion from a macroelectrode):

    ∂C/∂t = D × ∂²C/∂x²

**Boundary conditions for CV at a planar macroelectrode**:
- Initial condition: C_O(x, 0) = C*, C_R(x, 0) = 0
- Bulk condition: C_O(∞, t) = C*, C_R(∞, t) = 0
- Electrode flux balance: D × ∂C_O/∂x|_{x=0} = -D × ∂C_R/∂x|_{x=0} = j/(n×F)
- Butler–Volmer condition at x=0 (see above)

---

### 1.3 Ultramicroelectrodes (UME)

An ultramicroelectrode (UME) has at least one dimension smaller than the diffusion layer thickness, typically radius a < 25 μm for a microdisk. At a UME, radial (hemispherical) diffusion dominates at slow scan rates, producing a steady-state sigmoidal voltammogram rather than a peak-shaped one.

**Saito steady-state limiting current** (from Saito, Rev. Polarogr. 1968, open derivation):

    i_ss = 4 × n × F × D × C* × a

where a is the disk radius. This is independent of scan rate—the defining characteristic of UME steady-state behavior.

**Transition between sigmoidal and peak-shaped CV**: At high scan rates, even a UME shows peak-shaped behavior because the diffusion layer grows faster than the electrode radius. The dimensionless parameter controlling this transition is:

    σ = (n × F × v × a²) / (R × T × D)

When σ >> 1: peak-shaped (linear diffusion dominates)
When σ << 1: sigmoidal (radial diffusion dominates)

**2D axisymmetric geometry**: A microdisk UME is best modeled in cylindrical coordinates (r, z), exploiting azimuthal symmetry:

    ∂C/∂t = D × [(1/r) × ∂/∂r(r × ∂C/∂r) + ∂²C/∂z²]

The weak (variational) form in axisymmetric FEM includes a factor of 2πr from the volume element:

    ∫∫ 2πr × D × ∇φ · ∇C dr dz = ∫∫ 2πr × φ × ∂C/∂t dr dz + boundary terms

**Boundary conditions for UME**:
- Electrode (z=0, r≤a): Butler–Volmer flux or Dirichlet C_O = 0 (limiting current)
- Insulator (z=0, r>a): ∂C/∂z = 0 (no flux)
- Symmetry axis (r=0): ∂C/∂r = 0
- Far field (r²+z² → ∞): C = C*

**Reference**: ACS Electrochemistry open-access article: "A Guide to Simulation of Electroanalytical Experiments at Microelectrodes using COMSOL Multiphysics" (2025, DOI: 10.1021/acselectrochem.5c00237). This paper demonstrates COMSOL-based UME simulation; the same governing equations are used here with scikit-fem.

---

## Part 2: EC Mechanism — Coupled Electrode and Chemical Reaction

### 2.1 Definition

The EC mechanism consists of a reversible electrochemical step (E) followed by an irreversible homogeneous chemical reaction (C) in solution:

    Step E:  O + e⁻ ⇌ R    (electrode, Butler–Volmer kinetics)
    Step C:  R → P          (homogeneous, first-order rate constant k_c, s⁻¹)

The product P is electrochemically inactive. When k_c is large, R is consumed quickly in solution, driving more O to the electrode (catalytic enhancement) and distorting the reverse CV wave.

### 2.2 Governing Equations (1D, three species)

Three coupled PDEs must be solved simultaneously:

    ∂C_O/∂t = D × ∂²C_O/∂x²
    ∂C_R/∂t = D × ∂²C_R/∂x² - k_c × C_R
    ∂C_P/∂t = D × ∂²C_P/∂x² + k_c × C_R

**Boundary conditions** (x=0 electrode, x=L bulk):
- C_O(x,0) = C*, C_R(x,0) = C_P(x,0) = 0
- x=L: C_O = C*, C_R = C_P = 0
- x=0: Butler–Volmer for O and R; no flux for P: ∂C_P/∂x = 0

**FEM block system**: The three PDEs are assembled into a 3×3 block-sparse matrix system at each timestep, solved simultaneously (fully implicit) to ensure numerical stability.

### 2.3 Diagnostic Features

- At k_c = 0: normal quasi-reversible CV
- As k_c increases: anodic peak diminishes (R consumed before returning to electrode), cathodic peak unchanged or enhanced
- Kinetic zone diagram (Savéant & Vianello, 1965, public domain equations): the CV shape is characterized by dimensionless parameter λ = k_c × R × T / (n × F × v)

**Reference**: Wikipedia "EC mechanism in electrochemistry" (CC BY-SA 4.0); Savéant, *Elements of Molecular and Biomolecular Electrochemistry* (Wiley, 2006)—equations are classical and in the public domain.

---

## Part 3: Rotating Disk Electrode (RDE) — Multiphysics

### 3.1 Physical Description

A rotating disk electrode consists of a conducting disk (radius r_e) embedded in an insulating sheath, rotating at angular velocity ω (rad/s) about its axis. Rotation creates a well-defined convective flow toward the disk, providing controlled mass transport. This is the premier technique for measuring diffusion coefficients and electron-transfer kinetics.

**Reference**: Wikipedia "Rotating disk electrode" (CC BY-SA 4.0); Pine Research Instrumentation educational materials (publicly available).

### 3.2 Von Kármán Swirling Flow

The fluid dynamics of an infinite rotating disk in a semi-infinite fluid are described exactly by the von Kármán similarity solution (1921, public domain). Introducing the dimensionless axial coordinate ζ = z × sqrt(ω/ν), the velocity components are:

    v_r(r, z) = r × ω × F(ζ)
    v_θ(r, z) = r × ω × G(ζ)
    v_z(z) = sqrt(ν × ω) × H(ζ)

where F, G, H satisfy the von Kármán ODEs:

    F'' = F² - G² + F'H
    G'' = 2FG + G'H
    H' = -2F

with boundary conditions:
    F(0)=0, G(0)=1, H(0)=0, F(∞)→0, G(∞)→0

The Cochran (1934) series solution gives near the disk (small ζ):
    H(ζ) ≈ -0.51023 × ζ²
    v_z ≈ -0.51023 × sqrt(ν × ω³) × z² / ν

This exact solution is used in this work via scipy.integrate.solve_bvp.

### 3.3 Convection-Diffusion at the RDE

The steady-state mass transport equation including convection is:

    D × ∇²C - v · ∇C = 0   (steady state)

In 2D axisymmetric form:
    D × [(1/r)∂/∂r(r×∂C/∂r) + ∂²C/∂z²] - v_r×∂C/∂r - v_z×∂C/∂z = 0

The weak (FEM) form in axisymmetric coordinates:
    ∫∫ 2πr × D × ∇φ · ∇C dr dz + ∫∫ 2πr × (v_r×∂C/∂r + v_z×∂C/∂z) × φ dr dz = 0

This coupling of fluid mechanics (Navier–Stokes, here via the analytical von Kármán solution) with mass transport constitutes the "multiphysics" that requires separate software modules in commercial packages such as COMSOL.

### 3.4 Levich Equation

Under mass-transport-limited conditions (C_O = 0 at electrode surface), the limiting current at a RDE obeys the Levich equation (Levich, 1962, classical result in public domain):

    i_L = 0.620 × n × F × A × D^(2/3) × ω^(1/2) × ν^(-1/6) × C*

where ν is the kinematic viscosity (m²/s). The Levich equation predicts i_L ∝ ω^(1/2); a plot of i_L versus ω^(1/2) (Levich plot) should be linear with zero intercept.

**Levich diffusion layer thickness**:
    δ = 1.61 × D^(1/3) × ν^(1/6) × ω^(-1/2)

**Koutecký–Levich equation** (mixed kinetic-diffusion control):
    1/i = 1/i_k + 1/i_L = 1/(n×F×A×k_f×C*) + 1/i_L

**Schmidt number and validity**:
    Sc = ν / D

For aqueous solutions, Sc ≈ 1000. At Sc >> 1, the Levich approximation is excellent. Chen, Kätelhön, and Compton (Anal. Chem. 2023, open access PMC) showed using physics-informed neural networks that the Levich equation has an inherent error of approximately −3% at Sc=1000 due to higher-order Schmidt corrections—this provides an independent validation benchmark for FEM simulations.

---

## Part 4: Finite Element Method — Electrochemistry

### 4.1 Weak Formulation

The FEM replaces strong-form PDEs with integral (weak) equations. For the diffusion equation ∂C/∂t = D∇²C, multiplying by a test function φ and integrating by parts gives:

    ∫ φ × ∂C/∂t dΩ + D × ∫ ∇φ · ∇C dΩ = boundary terms

This is discretized using piecewise polynomial basis functions (P1 linear elements in scikit-fem). The result is a sparse linear system at each timestep:

    (M/Δt + D×K) × c_{n+1} = (M/Δt) × c_n + f

where M is the mass matrix, K is the stiffness matrix, and f contains boundary fluxes.

**Reference**: scikit-fem documentation (open source, MIT license); Gustafsson & McBain, "scikit-fem: A Python package for finite element assembly," JOSS 2020, DOI 10.21105/joss.02369 (open access).

### 4.2 Electrode Boundary Conditions in FEM

The Butler–Volmer reaction at the electrode is implemented as a Robin boundary condition. In the block system for species O and R, the electrode contributions add to the boundary mass matrix B:

    System = [[M/dt + D*K + k_red*B,  -k_ox*B    ],
              [-k_red*B,               M/dt + D*K + k_ox*B]]

where:
    k_ox  = k⁰ × exp(+α × F × (E - E°') / (R × T))
    k_red = k⁰ × exp(-α × F × (E - E°') / (R × T))

The current is computed as:
    I = n × F × (k_red × C_O(0) - k_ox × C_R(0)) × B × 1_vector

### 4.3 Mesh Design for Electrochemical Problems

- **Macroelectrode 1D**: Geometrically graded nodes near electrode (x=0) to resolve concentration gradient. Typical: 200 nodes, grading factor 3.
- **UME 2D**: Structured mesh on r–z quadrant, graded in both r and z toward electrode edge (r=a, z=0) where flux is singular. Typical: 40×40 nodes with quadratic grading.
- **RDE 2D**: Mesh in r–z domain, z_max = 5–6 × Levich diffusion layer thickness δ, r_max = 2–3 × r_e. Graded z-coordinates to resolve the thin diffusion layer (δ ~ 10–50 μm).

---

## Part 5: Model Context Protocol (MCP) and LLM Agent Workflow

### 5.1 Model Context Protocol Overview

The Model Context Protocol (MCP), released by Anthropic in November 2024 and rapidly adopted as an industry standard, defines a Host–Client–Server architecture that enables commercial LLM applications to interact with external tools through a unified interface. In this work, MCP allows the LLM (Gemini CLI / Claude Desktop) to:

1. Read and write Python files in the project directory (filesystem MCP server)
2. Execute Python scripts and capture output (code execution MCP server)
3. Access this corpus document as context (document MCP server)

### 5.2 ElectroVibe Corpus Usage

This corpus is intended to be provided to the LLM agent as a system context document. In Gemini CLI:

    gemini --system_prompt electrovibe_corpus.md "Simulate CV at a UME with radius 10 µm, D=1e-9 m²/s, C*=1 mM, scan rate 0.1 V/s. Validate against Saito equation."

In Claude Desktop: add this file as an attached document in the conversation.

In Google NotebookLM: upload this file as a Source, then query: "What are the boundary conditions for an EC mechanism simulation?"

### 5.3 Typical Interaction Pattern

A complete simulation session follows this pattern:
1. User provides problem description in natural language
2. LLM agent reads corpus for governing equations and boundary conditions
3. LLM generates complete Python code using scikit-fem
4. MCP executes the code and returns output/figures
5. LLM compares result to analytical solution stated in corpus
6. LLM iterates code if validation fails (error > 2%)
7. User receives validated figure and numerical results

---

## Part 6: Key Physical Parameters (Reference Values)

| Parameter | Symbol | Typical Value | Units | Notes |
|-----------|--------|---------------|-------|-------|
| Faraday constant | F | 96485 | C/mol | NIST 2018 CODATA |
| Gas constant | R | 8.314 | J/(mol·K) | NIST 2018 CODATA |
| Room temperature | T | 298.15 | K | 25°C |
| Water kinematic viscosity | ν | 1.00×10⁻⁶ | m²/s | at 25°C |
| Water density | ρ | 997 | kg/m³ | at 25°C |
| Ferrocene D (MeCN) | D | 2.4×10⁻⁹ | m²/s | literature average |
| Ferrocene D (water) | D | 7×10⁻¹⁰ | m²/s | literature average |
| O₂ D (water) | D | 2.0×10⁻⁹ | m²/s | at 25°C |
| Typical k⁰ (fast) | k⁰ | 1.0 | m/s | reversible limit |
| Typical k⁰ (quasi) | k⁰ | 10⁻⁴–10⁻² | m/s | quasi-reversible |
| RDE typical radius | r_e | 1.5×10⁻³ | m | Pine MSR RDE |
| UME typical radius | a | 5–25×10⁻⁶ | m | commercial UME |
| Schmidt number (water) | Sc | 1000 | — | ν/D for D=1×10⁻⁹ |

---

## Part 7: Validation Benchmarks Summary

| System | Analytical Benchmark | Scaling Law | Expected Error (FEM) |
|--------|----------------------|-------------|----------------------|
| 1D reversible CV | Randles–Ševčík ip | ip ∝ √v | < 1% |
| 1D quasi-reversible CV | Nicholson ΔEp vs ψ | Table lookup | < 2% |
| UME steady state | Saito i_ss = 4nFDCa | i_ss ∝ a | < 1% |
| RDE limiting current | Levich equation | i_L ∝ √ω | < 3% (Sc correction) |
| RDE profile | Levich 1D exact profile | erf-like | < 2% |

---

*ElectroVibe Corpus v1.0 — Open source (CC BY 4.0) — for use with AI-driven electrochemical FEM simulation*
*Cite as: [Author et al., ACS Electrochemistry, 2026, "Vibe Coding Electrochemistry..."]*
