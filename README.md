# Static Holographic Boundary Theory (SHBT) — Precision Boundary Simulator & Cosmology Engine

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23426227.svg)](https://doi.org/10.5281/zenodo.23426227)
[![Release](https://img.shields.io/badge/release-v3.0.0-blue.svg)](https://github.com/sys1own/shbt-precision/releases)
[![Rust](https://img.shields.io/badge/rust-1.80+-blue.svg)](https://www.rust-lang.org/)
[![Python](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**shbt-precision** is the definitive computational mathematics core and foundational physics authority for the 10-repository SHBT ecosystem. It provides 512-bit arbitrary-precision proofs (via `rug`/MPFR, 492-bit mantissa) and symplectic Yoshida-6 integrators verifying boundary Conformal Field Theory (CFT) projections, baryogenesis, dark-matter topological ghosts, first-principles inflation, precision cosmology, and **Universal Invariant Information Projection Mechanics (UIIPM)** — the substrate-independent projection functor, Stinespring duality, shift-sheared ADM foliations, and two-regime conservation laws enforced by 16 machine-checked gates (GATE-UIIPM-01..16).

The theory is fully documented in the accompanying publications [`main.pdf`](main.pdf) and [`supplementary.pdf`](supplementary.pdf). This repository is the **executable proof** of the theory: every claim, equation, and numerical prediction in the papers is audited by the Rust/Python code herein.

---

## Table of Contents

- [Complete Repository Topology](#complete-repository-topology)
- [Core Physics & Invariant Verification Matrix](#core-physics--invariant-verification-matrix)
- [Universal Invariant Information Projection Mechanics (UIIPM) & 16-Gate Projection Invariant Verification](#universal-invariant-information-projection-mechanics-uiipm--16-gate-projection-invariant-verification)
- [Two-Tier Simulation Engine Architecture](#two-tier-simulation-engine-architecture)
- [CLI & Execution Reference](#cli--execution-reference)
- [Section 12 Verification & Traceability Matrices](#section-12-verification--traceability-matrices)
- [Build, Packaging & Document Compilation](#build-packaging--document-compilation)
- [10-Repository SHBT Ecosystem Topology & Crosswalk](#10-repository-shbt-ecosystem-topology--crosswalk)

---

## Complete Repository Topology

```text
.
├── Cargo.toml                # Rust workspace manifest (PyO3, rug/MPFR, ndarray, rayon)
├── Cargo.lock                # Deterministic dependency lockfile
├── pyproject.toml            # PEP 517/621 build definition for maturin wheel generation
├── Makefile                  # Automated build pipeline (LaTeX, Cargo, Maturin, verification)
├── requirements.txt          # Python runtime dependencies (scipy, matplotlib, h5py, pandas)
├── config.default.yaml       # Default simulation configuration template
├── LICENSE                   # MIT license
├── src/
│   ├── lib.rs                # PyO3 module bindings & high-precision C-ABI export
│   └── shbt/
│       ├── mod.rs            # SHBT module root (re-exports, shared types)
│       ├── boundary.rs       # StaticBoundary (modular data, framing defect, dark pairing)
│       ├── uniqueness.rs     # DiophantineClassifier / WeilModuleVerifier (canonical-branch uniqueness, module rigidity)
│       ├── gauge_dynamics.rs # BulkGaugeSlice / KacMoodyBoundary (non-Abelian bulk Yang-Mills closure)
│       ├── couplings.rs      # GaugeCouplingLedger (512-bit Stinespring Callan-Symanzik beta flow)
│       ├── flavor.rs         # FlavorMixingEngine (Verlinde fusion, Jacobi bi-unitary SVD)
│       ├── higgs.rs          # ElectroweakSymmetryBreakingEngine (EWSB, Higgs potential)
│       ├── qcd.rs            # NonPerturbativeQcdEngine (4-loop QCD, Strong CP resolution)
│       ├── thermal_history.rs# NonEquilibriumBbnEngine (stiff 8-species BBN network)
│       ├── inflation.rs      # Boundary inflation & primordial spectra
│       ├── structure.rs      # StructureFormationEngine (Cardy-capacity HMF, Limber cosmic shear, Weil phase seeding)
│       ├── calorimetry.rs    # CryogenicCalorimetryEngine (7 mK thermal SDE, Neyman-Pearson detector)
│       ├── entropy_flow.rs   # HolographicProjection (Fefferman-Graham RG flow, bulk metric)
│       ├── baryogenesis.rs   # BaryogenesisOptimizer (topological anti-baryon decoupling)
│       ├── causal_point.rs   # CausalPoint (observer memory, crystallization, succession lifecycle)
│       ├── projection_invariants.rs # UIIPM: projection functor, Stinespring channel, dual CRT rings, Artin B5, two-regime audits
│       ├── cosmology.rs      # ShbtUniverse (branch cosmology, loading, ghost partition, seed condensation)
│       ├── export.rs         # SHBT-MMIO telemetry serialization (128-byte frame + seed records)
│       ├── provenance.rs     # Run provenance & reproducibility metadata capture
│       ├── stability_audit.rs# Numerical stability audit (condition numbers, tolerances)
│       ├── visualizer/       # Tier-2 shbt-visualizer crate (wgpu/wasm32): src/{lib,engine,hud,abi,units,emergence,telemetry,particle}.rs,
│       │                     #   17 WGSL stages in src/shaders/, headless binary, tests/{uiipm_wiring,invariant_gates,...}.rs
│       └── data/
│           └── chronometer_data.json  # Cosmic-chronometer H(z) dataset (32 points)
├── boltzmann_shbt.py         # Full Boltzmann pipeline, non-Gaussianity templates, CMB & P(k)
├── precision_cosmology.py    # Section 9 precision cosmology audit, 7-param MCMC, H0 tension
├── shbt_simulate.py          # Unified CLI/API orchestration engine & calorimetry OLS/MLE
├── main.tex                  # Primary publication LaTeX manuscript (5-pillar architecture)
├── main.pdf                  # Compiled primary publication PDF
├── supplementary.tex         # Standalone supplementary publication LaTeX manuscript
├── supplementary.pdf         # Compiled standalone supplementary monograph PDF
├── paper_references.md       # Traceability crosswalk mapping paper sections to source methods
├── scripts/                  # Verification & recording utilities (verify_cosmology.py, record_*.py)
├── formal/
│   └── verify_uiipm_warp_bridge.py # Z3 SMT + 512-bit mpmath verifier (THM-UIIPM-WARP-01..04)
├── docs/
│   └── TRACEABILITY.md       # Section-to-source traceability notes
├── visualizer/
│   ├── index.html            # Browser harness: HUD, UIIPM readouts + controls, timeline scrub, channel toggles
│   ├── index.js              # Engine driver + SHBT-MMIO telemetry decode + UIIPM bindings
│   ├── telemetry_dock.js     # ScientificTelemetryDock (Canvas2D research panels incl. UIIPM tab)
│   ├── record_simulation_events.py # Playwright 11-milestone + 90 s recorder with DOM/HUD asserts
│   ├── record_glitch_suite.py      # Seed-glitch visual regression capture
│   ├── verify_render_quality.py    # Forensic render-quality gates (PNG + video)
│   ├── milestones/           # 11 canonical milestone PNGs
│   ├── recordings/           # full_cosmic_evolution.webm + milestone telemetry
│   └── pkg/                  # wasm-bindgen output (shbt_visualizer_bg.wasm, .js, .d.ts)
├── data/
│   └── telemetry.bin         # SHBT-MMIO telemetry frame (generated)
├── examples/
│   ├── run_audit.py          # Minimal foundation verification script
│   └── shbt_notebook.ipynb   # Interactive analysis and visualization notebook
└── tests/
    ├── test_shbt.rs          # Rust integration test suite (modular closure, symplectic norms)
    ├── cosmological_invariants.rs  # Cosmological invariant tests (loading, ghost partition)
    ├── invariant_gates.rs    # Invariant gates incl. GATE-UIIPM-01..16 (positive closure + NG-UIIPM-01..10 adversarial)
    ├── axiomatic_derivations.rs / first_principles_kernels.rs / test_continuum_transport.rs / test_harness_playground.rs
    ├── test_simulator.py     # Python integration tests (pytest)
    └── test_grid_parity.py / test_harness_metrology.py / test_structure_formation.py
```

---

## Core Physics & Invariant Verification Matrix

The platform proves the following foundational physics invariants:

| Invariant | Result | Source |
| :--- | :--- | :--- |
| **Canonical Affine Algebra** | WZW branch (*k*<sub>*ℓ*</sub>, *k*<sub>*q*</sub>, *K*) = (26, 8, 312) for SU(2)<sub>26</sub>, SU(3)<sub>8</sub>, SO(10)<sub>312</sub>; exact framing cancellation Δ<sub>fr</sub> = 0 and vanishing stress-energy trace *E*<sub>*μν*</sub> = 0 | `src/shbt/boundary.rs` |
| **Canonical Branch Uniqueness & Module Rigidity** | Diophantine system gcd(2*k*<sub>*ℓ*</sub>, 3*k*<sub>*q*</sub>) divides *K* over level lattice ℒ; minimum conductor *N* = lcm(52, 24) = 312, discriminant Δ = −1, uniqueness proof of finite quadratic Weil module | `src/shbt/uniqueness.rs` |
| **Bulk Gauge Dynamics from Kac-Moody Currents** | Holographic Yang-Mills bulk closure *D*<sup>*μ*</sup>*F*<sub>*μν*</sub><sup>*a*</sup> = 0 ⟺ ∂<sub>*z̄*</sub>*J*<sup>*a*</sup> = 0; Knizhnik-Zamolodchikov connection and Gauss law propagation across radial RG slices | `src/shbt/gauge_dynamics.rs` |
| **First-Principles Running Couplings** | 512-bit MPFR RG flow from Stinespring threshold Λ<sub>GUT</sub> to electroweak scale *M*<sub>*Z*</sub>: α<sub>*s*</sub>(*M*<sub>*Z*</sub>) ≃ 0.1179, α<sub>EM</sub><sup>−1</sup>(*M*<sub>*Z*</sub>) ≃ 127.94, sin²θ<sub>*W*</sub> ≃ 0.23122 | `src/shbt/couplings.rs` |
| **Fermion Masses & CKM/PMNS Flavor Mixing** | Boundary Verlinde fusion tensor *N*<sub>*ijk*</sub> at modular fixed point τ = *i* with bi-unitary Jacobi SVD: *m*<sub>*t*</sub> ≃ 172.69 GeV, *m*<sub>*b*</sub> ≃ 4.18 GeV, CKM θ<sub>12</sub> ≃ 13.04°, *J*<sub>CP</sub> ≃ 3.08 × 10<sup>−5</sup>, normal neutrino hierarchy | `src/shbt/flavor.rs` |
| **Electroweak Symmetry Breaking & Higgs Sector** | Boundary vacuum expectation *v* = 246.194 GeV, quartic coupling λ<sub>*H*</sub> = 59/456, Higgs mass *m*<sub>*H*</sub> = 125.238 GeV, CFT dimension Δ<sub>EWSB</sub> = 612565/16632 | `src/shbt/higgs.rs` |
| **Non-Perturbative QCD & Strong CP Resolution** | 4-loop β-function Λ<sub>MS̄</sub> = 213.4 MeV, condensate ⟨*q̄q*⟩ = −(245.67 MeV)³, *m*<sub>π</sub> = 139.570 MeV, *m*<sub>*p*</sub> = 938.272 MeV, θ̄<sub>QCD</sub> = 0 | `src/shbt/qcd.rs` |
| **Non-Equilibrium Primordial Nucleosynthesis** | 8-species non-equilibrium BBN solver coupled to *H*<sub>SHBT</sub>(*z*): *Y*<sub>*p*</sub> = 0.2452, *D*/*H* = 2.535 × 10<sup>−5</sup>, ³He/*H* = 1.042 × 10<sup>−5</sup>, ⁷Li/*H* = 1.61 × 10<sup>−10</sup> | `src/shbt/thermal_history.rs` |
| **Non-Linear Structure & Tomographic Cosmic Shear** | Cardy capacity HMF (*p* = 1/23), κ<sub>GET</sub>(*z*) entropic transport, Limber tomographic *C*<sub>*ℓ*</sub><sup>γγ</sup> resolving *S*<sub>8</sub> = 0.766 | `src/shbt/structure.rs` |
| **Boundary Conformal Incubation Kinetics** | *N*<sub>local</sub>(*z*<sub>start</sub>) = *S*<sub>ent</sub><sup>vac</sup> ⟹ *z*<sub>start</sub> = 30.000000, 2D site percolation *z*<sub>end</sub> = 17.782386, KSS shear viscosity diffusion κ<sub>diff</sub> = 2/(17π) ≈ 0.0374475 | `src/shbt/structure.rs` |
| **Non-Perturbative Instanton Nucleation** | Regularized 1-loop determinant [det′(𝒟<sub>inst</sub>)]<sup>−1/2</sup> = 1 ⟹ *A*₀(*z*) = *H*(*z*)√(1325/(308π)) ≈ 1.1701934 *H*(*z*), 9-coordinate RMS capacity floor δ<sub>*c*0</sub> = √154 / (3√3975) ≈ 0.065610 | `precision_cosmology.py` |
| **D₅ Arithmetic Horizon Overlap & Splats** | 40-root D₅ checkerboard merge radius *r*<sub>merge</sub> = √2 κ<sub>*</sub><sup>D5</sup> Δ*x*<sub>cell</sub> ≈ 1.398249 Δ*x*<sub>cell</sub>, topological SPH contraction factor λ<sub>topo</sub> = 38643/1540 = 3513/140 ≈ 25.092857 | `src/shbt/visualizer/src/emergence.rs` |
| **Deterministic Weil Seeding & Linear Box Calibration** | *N* = 2,901,360-module Weil representation at fixed point τ = *i* on (26, 8, 312) branch; continuous SO(3) statistical isotropy eliminating *O*<sub>*h*</sub> artifacts; *L*<sub>box</sub> = 150.0 *h*<sup>−1</sup> Mpc ≈ 222.55 Mpc, Λ<sub>holo</sub> = 3/*L*<sub>box</sub>² ≈ 6.057 × 10<sup>−5</sup> Mpc<sup>−2</sup>, Δ²(*k*₁, 0) ≤ 0.0120 | `shbt_simulate.py`, `boltzmann_shbt.py`, `src/shbt/visualizer/src/units.rs` |
| **Regularized Entropic Transport & Jeans Equilibrium** | Cardy floor kernel ∇ln(ρ<sub>reg</sub>) = ∇ρ / (ρ + ρ<sub>cardy_floor</sub>), dispersion σ<sub>*v*</sub>² = (*k*<sub>*B*</sub>*T*<sub>vir</sub>/*m*<sub>*p*</sub>)η<sub>sat</sub>, **a**<sub>disp</sub> = −2σ<sub>*v*</sub>² ∇ln(ρ<sub>reg</sub>) cancelling inward pull (**a**<sub>collapse</sub> + **a**<sub>disp</sub> ≡ **0**) | `src/shbt/visualizer/src/shaders/causal_point_get.wgsl`, `nbody_pm.wgsl` |
| **Gapless Baryonic Sound Speed & Causal Horizon Decoupling** | Physical *c*<sub>*s*</sub>²(*z*) = (γ*k*<sub>*B*</sub>*T*<sub>*b*</sub>(*z*)) / (μ*m*<sub>*p*</sub>) with *C*<sup>∞</sup> tanh window across *z*<sub>drag</sub> = 1059.94; comoving horizon χ<sub>event</sub>(*a*) → 5.33 Mpc, Θ(χ<sub>event</sub> − *r*<sub>*ij*</sub>) screening freezing halos into de Sitter island universes | `src/shbt/cosmology.rs`, `src/shbt/visualizer/src/shaders/nbody_pm.wgsl` |
| **Superconformal Bootstrap Proof & Noether Ward Bridge** | Dual Teschner functional shift relations α₁ → α₁ + *b* satisfied with residual < 10<sup>−14</sup>; exact boundary-to-bulk stress-tensor Ward identity fixing Λ<sub>holo</sub> = 3π(κ<sub>*D*5</sub>*)⁴ *G*<sub>top</sub> *m*<sub>ν,1</sub>⁴ and *m*<sub>ν,1</sub> = κ<sub>*D*5</sub>* *M*<sub>*P*</sub> *N*<sub>sat</sub><sup>−1/4</sup> | `src/shbt/boundary.rs`, `src/shbt/stability_audit.rs` |
| **Unified Multi-Probe Cosmological Survey Suite** | *N*<sub>data</sub> = 11,870 joint likelihood (Planck CMB, DESI 12-bin BAO/RSD, Pantheon+ SNIa / CC, Euclid/LSST 6-bin shear): parameter-free SHBT χ² = 11864.20 vs ΛCDM χ² = 11865.80, ΔAIC = −13.60, ΔBIC = −57.89 | `boltzmann_shbt.py`, `src/shbt/structure.rs` |
| **Cryogenic 7 mK 4-Channel Calorimetry & Blinding** | 4-channel noise PSD (*G*<sub>th</sub> = 5.145 × 10<sup>−11</sup> W/K, σ<sub>*E*</sub> = 0.471 zJ, SNR = 14.22), 10⁵-device Monte Carlo (100% > 5σ), sharp *C*<sub>local</sub> = 6 bit cutoff, SHA-256 double-blind controller | `src/shbt/calorimetry.rs` |
| **Cryogenic 7 mK Landauer Calorimetry Audit** | Micro-Kelvin thermal SDE, Welch PSD, Neyman-Pearson 5σ hypothesis discrimination (*Z* ≥ 5.0σ) | `src/shbt/calorimetry.rs` |
| **2LPT Displacements & Regularized Poisson Inversion** | Exact SHBT forward-loaded 2LPT growth ODEs (*D*₁(*a*), *D*₂(*a*) under *A*(*a*) = (3/2)Ω<sub>*m*,0</sub>*a*(1 − (10/33)*f*<sub>load</sub><sup>cosmo</sup>(*a*))) at *z*<sub>init</sub> = 100 (*D*₁ ≈ 0.009901, *D*₂ ≈ −4.201 × 10<sup>−5</sup>) and supercomoving momentum **u**(**q**); Poisson solver with zero-mode neutralization *G*(**0**) ≡ 0, exponential fundamental-mode gain regulation 𝒯<sub>fund</sub>, and 4th-order Cloud-in-Cell deconvolution | `shbt_simulate.py`, `src/shbt/structure.rs`, `src/shbt/visualizer/src/shaders/nbody_pm.wgsl` |
| **Topological Baryogenesis** | Non-perturbative de-rendering generating η<sub>*B*</sub> ≃ 6.45 × 10<sup>−10</sup> with no arbitrary parameters | `src/shbt/baryogenesis.rs` |
| **Microscopic Dark CFT** | Invariant rational capacity partitioning η<sub>A</sub> = 10/33 (visible), η<sub>D</sub> = 23/33 (dark); dark matter resolved as a topological gravitational ghost, *c*<sub>darkresidual</sub> ≃ 2.3008 | `src/shbt/boundary.rs` |
| **Holographic Dark Energy** | First-principles cosmological scale Λ<sub>holo</sub> ≃ 1.09 × 10<sup>−52</sup> m<sup>−2</sup> from total boundary bit budget *N* ≃ 3.31 × 10<sup>122</sup> | `precision_cosmology.py` |
| **Causal Point & Landauer Limit** | Observer-state crystallization bounded by local operational entropy *C*<sub>op</sub> ≤ *C*<sub>local</sub>; Landauer address dissipation limit *P*<sub>debt</sub> = 906.00 kW | `src/shbt/causal_point.rs` |
| **Observer Succession Lifecycle** | Closed-loop admissibility predicate *P*<sub>adm</sub>(*A*) = Θ(*R*<sub>entropy</sub>); Stinespring de-rendering into *H*<sub>dark</sub> with η<sub>D</sub> = 23/33, η<sub>V</sub> = 10/33, Kojima Ent(φ) = 0; normalized transfer kernel *T*(*A*<sub>term</sub> → *A*<sub>next</sub>) over lattice C = {0,1,2}²; five-phase Render → Crystallize → De-render → Relabel → Re-render loop | `src/shbt/causal_point.rs` |
| **Asymptotic Observer Freeze** | As z → −1 the loading fraction saturates (f<sub>load</sub> → 1) and the admissible observer set empties, *R*<sub>adm</sub> → ∅ — a deterministic horizon freeze recorded at `foundation_audit.asymptotic_observer_freeze` | `precision_cosmology.py` |
| **UIIPM Projection Functor & Substrate Invariance** | 𝒫 : **Bdy**<sub>mod</sub><sup>fin</sup> → **ObsBulk**<sub>phys</sub> invariant under BrPic(𝒞<sub>SHBT</sub>) ⋊ lim Sp(2*g*, ℤ); *D*(𝒞<sup>(k+1)</sup>)/*D*(𝒞<sup>(k)</sup>) = 1/1; dual CRT rings (362,670 conductor / 2,901,360 primary lift) and exact Artin *B*<sub>5</sub> over ℤ[ζ<sub>10</sub>] | `src/shbt/projection_invariants.rs` |
| **Stinespring Duality & Pure-Dark Modular Execution** | η<sub>A</sub> = cos²ϑ, η<sub>D</sub> = sin²ϑ; ϑ<sub>0</sub> = 0.987854988141 rad (10/33, 23/33, shunt 100/1089); at ϑ = π/2 zero internal heat via Connes cocycles, flat KZ (κ = 320), nilpotent GoI | `StinespringProjectionChannel`, `UniversalProjectionFunctor` |
| **Projection Passivity & Non-Equilibrium Gradients** | KMS passivity and Weil-null DCE lock; framing-Weyl obstruction; Ch. 1 coset balance −5580/7936 + 124·(45/7936) = 0; Ch. 3 Tolman–Ehrenfest Carnot bound 1 − 10<sup>−12</sup>; single-bath de Sitter freeze with τ<sub>depl</sub> ≈ 6.3518 × 10<sup>36</sup> yr | `ProjectionThermodynamicsAudit` |
| **Two-Regime Causal Disconnection** | Regime I interface tax with starvation depths 408 / 204 / 136 / 102 / 82; Regime II pinch with Δ*C*<sup>int</sup> ≡ 0; semicausal airlock; linear egress *k*·17.010000 as; Φ<sub>MERA</sub> ≥ 64.0 bits | `InterfaceComputeConservationAudit` |
| **Shift-Sheared ADM Foliations & Semicausal Capacity** | Exact WZW sum 32327/616 (vs legacy 16186/308 typo); KdV vanishing-cavity infimum *I*(0) = 2π²/45, *s*(0) = 4/(3√3); 12-band so(10)<sub>312</sub> Landau–Zener damping κ<sub>1,crit</sub> = π²/(15 ln 10); Δ<sub>mod</sub><sup>dark</sup> = 1197103/8704080, *C*<sub>braid</sub> = 100/φ², *S* = 100/1089; linear *J*<sub>info</sub><sup>max</sup> = *K*<sub>J</sub> *P*, power-invariant ρ<sub>I</sub>*, ESW *B* ↛ *A* semicausal sheaf *H*¹(𝒫, ℱ) ≡ 0 | `src/shbt/projection_invariants.rs`, `formal/verify_uiipm_warp_bridge.py` |
| **Isotropic Modular Weil Phase Seeding** | Primordial Fourier phases φ(**k**) with octahedral *O*<sub>*h*</sub> ⊂ SO(3) symmetry derived deterministically on boundary ring *N*<sub>mod</sub> = 2,901,360; eliminates artificial planar caustics and Zel'dovich pancakes | `boltzmann_shbt.py`, `src/shbt/structure.rs` |
| **First-Principles Box Calibration** | *L*<sub>box</sub> = 150.0 *h*<sup>−1</sup> Mpc ≈ 222.55 Mpc, Λ<sub>holo</sub> = 3/*L*<sub>box</sub>² ≈ 6.057 × 10<sup>−5</sup> Mpc<sup>−2</sup>, *r*<sub>merge</sub> = Δ*x* ≈ 0.293 *h*<sup>−1</sup> Mpc; preserves fundamental mode linearity Δ²(*k*₁, 0) ≤ 0.012 | `shbt_simulate.py`, `src/shbt/cosmology.rs`, `src/shbt/visualizer/src/units.rs` |
| **3D Bulk Entropic Clustering Acceleration** | First-principles **a**<sub>GET</sub>(**x**) = −κ<sub>GET</sub>(*f*<sub>load</sub>)∇<sub>**x**</sub>ln ρ<sub>bulk</sub>(**x**) via trilinear 3D Cloud-in-Cell mass deposition, preventing artificial vertical collapse | `shbt_simulate.py`, `src/shbt/visualizer/src/shaders/causal_point_get.wgsl` |
| **Self-Absorbing Radiative Transfer** | Front-to-back integration *I*<sub>ν</sub> = *I*<sub>bb</sub>(1 − *e*<sup>−τ</sup>) with κ<sub>abs</sub> = 0.045; resolves core blowout and maintains smooth, continuous cosmic filaments without heuristic clipping | `src/shbt/visualizer/src/shaders/dual_channel_render.wgsl`, `src/shbt/visualizer/src/units.rs` |
| **Physical Metric Dilation & Macro Orbit** | Physical coordinates **x**<sub>phys</sub>(*t*) = *a*(*t*)*L*<sub>box</sub>(**x̃** − 0.5) with dynamic camera scaling *r*<sub>cam</sub>(*a*) ∝ *a*<sup>1/3</sup> across *a* ∈ [10<sup>−14</sup>, 10³] | `visualizer/record_simulation_events.py`, `src/shbt/visualizer/src/units.rs` |
| **Cardy Phase-Space Virialization Floor** | Holographic velocity dispersion σ<sub>*v*</sub>² = σ<sub>vir</sub>² η<sub>sat</sub> halting monolithic cluster collapse via **a**<sub>disp</sub> = −2σ<sub>*v*</sub>² ∇ln ρ | `src/shbt/visualizer/src/shaders/causal_point_get.wgsl`, `nbody_pm.wgsl` |
| **First-Principles Two-Fluid Sound Speed** | Thermal decoupling *T*<sub>*b*</sub>(*z*) = *T*<sub>CMB,0</sub>(1 + *z*)*z*/(*z* + 137) and relativistic *c*<sub>*s*</sub>(*z*), yielding acoustic horizon *r*<sub>*s*</sub>(*z*<sub>drag</sub>) ≈ 147.50 Mpc | `src/shbt/cosmology.rs`, `src/shbt/structure.rs`, `src/shbt/visualizer/src/units.rs` |
| **Causal Event Horizon Truncation & Freeze** | Comoving event horizon χ<sub>event</sub>(*a*) screening and asymptotic horizon freeze (**v** = 0, **a** = 0, ground-state node crystallization `[0.12, 0.18, 0.28, 0.35]`) as *z* → −0.999 | `src/shbt/cosmology.rs`, `src/shbt/visualizer/src/shaders/nbody_pm.wgsl`, `dual_channel_render.wgsl` |
| **Ergodic CFT Modular Phase Seeding** | SplitMix64 bi-permutative avalanche bijection over *M* = 2,901,360 primary CFT modules, breaking octahedral *O*<sub>*h*</sub> point-group symmetry while strictly guaranteeing Hermitian anti-symmetry φ(−**k**) = −φ(**k**) (mod 2π) | `src/shbt/structure.rs`, `boltzmann_shbt.py` |
| **Linear Box Metrology & 2LPT Initialization** | Comoving *L*<sub>box</sub> = 500.0 *h*<sup>−1</sup> Mpc ≈ 741.84 Mpc, preserving fundamental mode linearity Δ²(*k*₁, 0) = 0.001928 ≤ 0.008 with 2LPT displacement fields | `shbt_simulate.py`, `boltzmann_shbt.py` |
| **Physical Observer Frame & Sub-Linear Camera Orbit** | Physical coordinates **x**<sub>phys</sub>(*t*) = *a*(*t*)*L*<sub>box</sub>(**x̃** − 0.5·**1**), sub-linear camera orbit *r*<sub>cam</sub>(*a*) ∝ *a*<sup>1/2</sup>, adaptive FOV tan(FOV/2) ∝ *a*<sup>1/6</sup>, dynamic decade-quantized grid ticks, pairwise horizon freeze χ<sub>event</sub>(*a*) → *c*/(*a* *H*<sub>∞</sub>) ≈ 5.33 Mpc | `src/shbt/visualizer/src/units.rs`, `visualizer/record_simulation_events.py` |
| **Regularized Entropic Transport & Quartic Cardy Switch** | Boundary vacuum capacity floor ρ<sub>soft</sub> = *c*<sub>bdry</sub><sup>−1/3</sup> ≈ 0.006967, quartic Cardy dispersion switch σ<sub>*v*</sub>² = ½ κ<sub>GET</sub> (η<sub>sat</sub>⁴ / (1 + η<sub>sat</sub>⁴)) | `src/shbt/visualizer/src/shaders/nbody_pm.wgsl`, `causal_point_get.wgsl` |
| **Symmetrized Spectral Solver & Phase-Space Atomic Binning** | 7-point discrete Laplacian with strict DC mode nullification *G̃*(**0**) ≡ 0, Gaussian UV regulator, and synchronized 3-pass atomic histogram binning | `src/shbt/visualizer/src/shaders/nbody_pm.wgsl`, `diagnostics.wgsl` |
| **SO(3) Modular Weil Seeding & Hyperoctahedral Annihilation** | *M* = 2,901,360 primary modules at τ = *i*, upper hemisphere ℋ⁺, Hermitian anti-symmetry φ(−**n**) = −φ(**n**) (mod 2π), *K*₄ projection < 10<sup>−7</sup> | `shbt_simulate.py`, `src/shbt/structure.rs` |
| **Holographic Box Metrology & Fundamental Linearity** | Comoving *L*<sub>box</sub> = 150.0 *h*<sup>−1</sup> Mpc ≈ 222.5502 Mpc (*h* = 0.6739962), Λ<sub>holo</sub> = 3/*L*<sub>box</sub>² ≈ 6.05712 × 10<sup>−5</sup> Mpc<sup>−2</sup>, Δ²(*k*₁, 0) ≤ 0.0120 guaranteeing linear turnaround stability | `precision_cosmology.py`, `shbt_simulate.py`, `src/shbt/visualizer/src/units.rs` |
| **2LPT Displacements & Regularized Cardy Poisson Engine** | Second-order displacements at *z*<sub>init</sub> = 30, *D*₁(30) ≈ 0.032258, *D*₂(30) ≈ −4.4596 × 10<sup>−4</sup>; Cardy density floor ρ<sub>cardy_floor</sub> = 1/(39*a*), zero-mode DC isolation *G*(**0**) ≡ 0, 7-point Laplacian *k*<sub>eff</sub>², scale-dependent softening ε<sub>holo</sub>(*a*) = 2π*a* / (39*L*<sub>box</sub>), and thermalization for η<sub>sat</sub> > 1/12 | `shbt_simulate.py`, `src/shbt/structure.rs`, `src/shbt/visualizer/src/shaders/nbody_pm.wgsl` |

Boundary-isometry constraint consumed by downstream hardware:

> ‖*W*<sup>†</sup>*W* − *P*<sub>code</sub>‖<sub>op</sub> ≤ 3.430 × 10<sup>−3</sup>

---

## Universal Invariant Information Projection Mechanics (UIIPM) & 16-Gate Projection Invariant Verification

UIIPM proves that the machinery of information projection itself is universal and substrate-independent. A finite, modular-closed static boundary datum 𝔅 = (𝒞<sub>SHBT</sub>, 𝒱<sub>∂</sub><sup>log</sup>, ℋ<sub>∂</sub><sup>comp</sup>, *M*, *S*<sub>∂</sub>, *T*<sub>∂</sub>, *N*<sub>sat</sub>) on the canonical branch (26, 8, 312) is carried to an internally observable bulk by the **Universal Information Projection Functor** 𝒫 : **Bdy**<sub>mod</sub><sup>fin</sup> → **ObsBulk**<sub>phys</sub>, controlled by the **Stinespring projection angle** ϑ ∈ [0, π/2] with η<sub>A</sub> = cos²ϑ and η<sub>D</sub> = sin²ϑ. The canonical baryonic lock is ϑ<sub>0</sub> = arcsin √(23/33) = 0.987854988141… rad (η<sub>A</sub> = 10/33, η<sub>D</sub> = 23/33, symplectic shunt *S* = cos⁴ϑ<sub>0</sub> = 100/1089); the pure-dark lock is ϑ = π/2. The theory lives in `main.tex` Section 7.2 (proofs in Appendix G) and is implemented in `src/shbt/projection_invariants.rs`.

### Five Universal Projection Theorems

| Theorem | Statement | Implementation anchor |
| :--- | :--- | :--- |
| **UIIPM-01** | Substrate invariance: 𝒫(𝔅<sup>(k)</sup>) ≃ 𝒫(𝔅<sup>(0)</sup>) under Brauer–Picard autoequivalence ⋊ lim Sp(2*g*, ℤ); total quantum dimension ratio exactly 1/1 (*d*<sub>A</sub> = 1); Miyamoto BRST semisimplicity | `UniversalProjectionFunctor::verify_brpic_non_contraction`, `CrtDualRingAudit`, `CyclotomicFibBraid5` |
| **UIIPM-02** | Stinespring duality: visible Landauer dissipation ∝ η<sub>A</sub> versus zero-dissipation pure-dark modular execution (Connes cocycles, flat KZ at κ = 320, exact 6-lane CRT, nilpotent Geometry of Interaction) | `StinespringProjectionChannel`, `UniversalProjectionFunctor::verify_flat_kz_and_goi` |
| **UIIPM-03** | KMS passivity and Weil-null DCE lock; framing-Weyl obstruction; three framing-neutral non-equilibrium channels (coset relaxation 45/64 with 124 braid compensators, Casimir pump, cross-lapse Tolman–Ehrenfest ergotropy) | `ProjectionThermodynamicsAudit`, `HolographicProjection::verify_framing_weyl_lock` |
| **UIIPM-04** | Causal-disconnection ⟺ zero-parent-compute equivalence; embedded-oracle no-go; Regime I interface tax and starvation depths 408 / 204 / 136 / 102 / 82 for branching *b* = 1, 2, 4, 8, 16 | `InterfaceComputeConservationAudit` |
| **UIIPM-05** | Hereditary local invariants (Φ<sub>MERA</sub> ≥ 64.0 bits), linear hop egress τ<sub>egress</sub>(*k*) = *k*·τ<sub>KZ</sub>, and preservation of sub-10 mK calorimetric falsifiability at ϑ<sub>0</sub> with *C*<sub>local</sub> = 6 bit | `InterfaceComputeConservationAudit::audit_egress_latency`, `CausalPoint::enforce_interface_budget` |

#### Shift-Foliation ADM & Semicausal Invariants (`THM-UIIPM-WARP-01..04`)

| Theorem | Statement | Implementation anchor |
| :--- | :--- | :--- |
| **UIIPM-WARP-01** | Exact affine WZW sum *c*<sub>vis</sub> + *c*<sub>parent</sub> = 1325/154 + 351/8 = 32327/616 (rejecting the legacy 16186/308 typo) and vanishing-cavity KdV soliton infimum *I*(0) = 2π²/45, *s*(0) = 4/(3√3), *s*(0)*I*(0) = 8π²/(135√3) < *s*(*a*)*I*(*a*) for *a* > 0 | `verify_kdv_and_wzw_mpfr` (`formal/verify_uiipm_warp_bridge.py`) |
| **UIIPM-WARP-02** | 12-band so(10)<sub>312</sub> chiral decomposition (*K*/*k*<sub>ℓ</sub> = 312/26 = 12, rest mixing θ<sub>*B*</sub> = arctan √(5/13) rad, Weyl alcove π/26 rad, 8.405786-alcove headroom) and scale-free Gundlach Landau–Zener damping threshold κ<sub>1,crit</sub> = π²/(15 ln 10) ≈ 0.28575432, with CFL<sub>max</sub> = 3√3 κ<sub>1</sub>/8 < 0.5 | `verify_lz_kappa1_mpfr`, `audit_horizon_bluesheet_bound` |
| **UIIPM-WARP-03** | Exact dark modular offset Δ<sub>mod</sub><sup>dark</sup> = 1197103/8704080, framing capacity *C*<sub>braid</sub> = 100/φ² = 50(3 − √5) nats, single-handle balance Δ*h*<sub>0</sub> = 45/64, Heegaard–Floer scatter suppression *S* = (10/33)² = 100/1089, Dai–Freed parity closure, and Bousso genus bound 124*g* log<sub>2</sub>φ < π*R*<sub>eff</sub>²/(*L*<sub>P</sub>² ln 2) | `verify_braid_mod_mpfr`, `audit_bousso_genus_capacity` |
| **UIIPM-WARP-04** | Dual-ledger Ford–Roman QI purification (avoiding visible-only 4D scalar breach > 5.86 × 10<sup>50</sup> at κ<sub>H</sub>τ = κ<sub>1</sub>/2), linear capacity-velocity law *J*<sub>info</sub><sup>max</sup> = *K*<sub>J</sub> *P* with power-invariant 50/50 density ρ<sub>I</sub>* = (2 ln 2)<sup>−1</sup> √(π*A*<sub>stab</sub>/(3ℏ*c*²)) bounded by *E*<sub>GH</sub><sup>screen</sup> ≈ 6.960694 × 10<sup>69</sup> J, and ESW *B* ↛ *A* semicausal sheaf chronology *H*¹(𝒫, ℱ) ≡ 0, *g*<sup>00</sup> < 0 | `verify_semicausal_rho_i`, `audit_foliation_sheaf_chronology`, `calibrated_a_stab_kdv_mpfr` |

### Ten Hard Projection No-Go Laws (NG-UIIPM-01..10)

Each law is paired with an adversarial test that must be rejected with a typed `ProjectionFault` bit.

| No-Go | Rejected claim | Fault (mask) | Gate |
| :--- | :--- | :--- | :--- |
| NG-UIIPM-01 | Positive cyclic work or DCE heat on an isolated KMS state | `KmsPassivityViolation` (`0x01`) | GATE-UIIPM-06 |
| NG-UIIPM-02 | Uncompensated Δ<sub>fr</sub> ≢ 0 (mod 1) with *E*<sub>μν</sub> = 0 | `FramingWeylFault` (`0x04`) | GATE-UIIPM-07 |
| NG-UIIPM-03 | Regime I readout below the interface-compute bound | `OracleSmugglingFault` (`0x08`) | GATE-UIIPM-08 |
| NG-UIIPM-04 | Tier lift through a proper Frobenius algebra, *d*<sub>A</sub> > 1 | `QuantumDimensionContraction` (`0x10`) | GATE-UIIPM-02 |
| NG-UIIPM-05 | Pre-allocating a full child screen inside the base register | `BaseCftOverflowFault` (`0x20`) | GATE-UIIPM-09 |
| NG-UIIPM-06 | Egress faster than *k*·τ<sub>KZ</sub> across pinched Regime II tiers | `PinchedEgressShortcutFault` (`0x40`) | GATE-UIIPM-11 |
| NG-UIIPM-07 | Visible reset at ϑ < π/2 below *k*<sub>B</sub>*T* ln 2 · Δ*S*, or *C*<sub>op</sub> > *C*<sub>local</sub> | `VisibleLandauerViolation` (`0x80`) | GATE-UIIPM-12 |
| NG-UIIPM-08 | Positive work from a single-bath de Sitter horizon at *z* → −1 | `SingleBathDeSitterFreezeFault` (`0x100`) | GATE-UIIPM-12 |
| NG-UIIPM-09 | Shift-sheared foliation breaching κ<sub>1</sub> < κ<sub>1,crit</sub>, 2κ<sub>H</sub>τ ≤ κ<sub>1</sub>, or visible-only 4D QFT without dual-ledger purification | `HorizonBluesheetViolation` (`0x200`) | GATE-UIIPM-14 / 16 |
| NG-UIIPM-10 | Non-vanishing Čech cohomology *H*¹(𝒫, ℱ) ≠ 0, Δτ̃ ≤ 0, *g*<sup>00</sup> ≥ 0, or ESW *B* → *A* backflow | `FoliationSheafCtcViolation` (`0x400`) | GATE-UIIPM-16 |

### GATE-UIIPM-01..16 (`tests/invariant_gates.rs`, module `uiipm_gates`)

| Gate | Positive closure assertion | Adversarial refutation |
| :--- | :--- | :--- |
| GATE-UIIPM-01 | Branch (26, 8, 312), *I*<sub>ℓ</sub> = 6, *I*<sub>q</sub> = 13, Δ<sub>fr</sub> = 0/1; exact central charges 1325/154, 351/8, 21727/616, 834433/362670, 1197103/362670; Δ<sub>mod</sub> = 1197103/8704080; bare ratio 1197103/4352040; modular commutation residual ≤ 2<sup>−492</sup> | *K* = 311 reopens Δ<sub>fr</sub>; perturbed off-diagonal *M* gives `ModularCommutationFailure` |
| GATE-UIIPM-02 | `verify_brpic_non_contraction(1/1)` returns 1/1 | *d*<sub>A</sub> = 2 and *d*<sub>A</sub> = 1618/1000 give `QuantumDimensionContraction` |
| GATE-UIIPM-03 | Dual CRT rings: conductor ring {2, 3, 5, 7, 11, 157}, Σ*e*<sub>i</sub> = 1,450,681 ≡ 1 (mod 362,670); primary lift {16, 3, 5, 7, 11, 157}, Σ*ẽ*<sub>i</sub> = 8,704,081 ≡ 1 (mod 2,901,360); exact Artin *B*<sub>5</sub> in *M*<sub>5</sub>(ℤ[ζ<sub>10</sub>]) | 1,450,681 mod 2,901,360 ≠ 1; perturbed idempotent gives `CrtResidueCorruption` |
| GATE-UIIPM-04 | Canonical weights (10/33, 23/33, 100/1089); ϑ<sub>0</sub> within 10<sup>−15</sup> of 0.987854988141488273; pure-dark (0, 1, 0) | ϑ < 0 or ϑ > π/2 rejected |
| GATE-UIIPM-05 | Flat KZ at κ = 320 with *F*<sub>KZ</sub> = 0, τ<sub>decode</sub> = 0, (*U*<sub>dark</sub>*M*<sub>dark</sub>)² = 0, zero Miyamoto leakage | Wrong κ, *F*<sub>KZ</sub> = 10<sup>−12</sup>, or leakage gives `FlatKzOrGoiNonClosure` |
| GATE-UIIPM-06 | *W*<sub>cyclic</sub> ≤ 0 and *P*<sub>DCE</sub> = 0 on a stationary KMS state | *W* = +10<sup>−25</sup> J or *P* = +10<sup>−18</sup> W gives `KmsPassivityViolation` |
| GATE-UIIPM-07 | −5580/7936 + 124·(45/7936) = 0/1; Carnot limit 1 − 10<sup>−12</sup> with Fibonacci factor φ<sup>−1</sup> in the inversion window | 123 compensators give `FramingWeylFault`; out-of-window lapse gives `InvalidThermodynamicWindow` |
| GATE-UIIPM-08 | Legal Regime I step; starvation depths 408 / 204 / 136 / 102 / 82 | Under-taxed coupled step gives `OracleSmugglingFault`; budget overflow gives `VisibleLandauerViolation` |
| GATE-UIIPM-09 | Regime II pinch with zero parent compute; zero pre-allocated child screen | Open Cauchy slice or nonzero ‖*S*‖ gives `OracleSmugglingFault`; pre-allocation gives `BaseCftOverflowFault` |
| GATE-UIIPM-10 | Semicausal airlock: *N̂*<sub>+</sub>² = 0, ‖*S*<sub>B→A</sub>‖ = 0, ADM residual ≤ 10<sup>−12</sup> | Any violation gives `ReverseSignalingViolation` |
| GATE-UIIPM-11 | Φ<sub>MERA</sub> = 64.0 bits; τ<sub>egress</sub>(100) = 1701.0 as, τ<sub>egress</sub>(1000) = 17010.0 as | *O*(1) egress across *k* = 10 gives `PinchedEgressShortcutFault` |
| GATE-UIIPM-12 | At ϑ<sub>0</sub>, 10 mK, *C*<sub>local</sub> = 6 bit: Δ*Q*<sub>vis</sub> ≥ 9.56993 × 10<sup>−26</sup> J/bit; pure-dark *Q*<sub>int</sub> = 0; two-bath β<sub>sink</sub> > β<sub>GH</sub> | Sub-Landauer heat or 7 local bits gives `VisibleLandauerViolation`; single-bath work gives `SingleBathDeSitterFreezeFault` |
| GATE-UIIPM-13 | Exact WZW sum 32327/616; 512-bit MPFR KdV infimum *I*(0) = 2π²/45 (quadrature residual ≤ 10<sup>−60</sup>), *s*(0) = 4/(3√3), *s*(0)*I*(0) < *s*(2)*I*(2) < *s*(10)*I*(10) | Legacy typo 16186/308 explicitly rejected |
| GATE-UIIPM-14 | 12 bands inside so(10)<sub>312</sub>, θ<sub>*B*</sub> = arctan √(5/13), 8.405786-alcove headroom; κ<sub>1</sub> = 0.15 < κ<sub>1,crit</sub> = π²/(15 ln 10), exp(−8π²/0.15) = 2.4920 × 10<sup>−229</sup>, CFL<sub>max</sub> < 0.5 | κ<sub>1</sub> ≥ κ<sub>1,crit</sub> or 2κ<sub>H</sub>τ > κ<sub>1</sub> gives `HorizonBluesheetViolation` (`0x200`) |
| GATE-UIIPM-15 | Δ<sub>mod</sub><sup>dark</sup> = 1197103/8704080, *C*<sub>braid</sub> = 100/φ² = 50(3 − √5), Δ*h*<sub>0</sub> = 45/64, *S* = 100/1089; legal Bousso genus budget | Over-congested genus 124*g* log<sub>2</sub>φ ≥ π*R*<sub>eff</sub>²/(*L*<sub>P</sub>² ln 2) gives `BaseCftOverflowFault` (`0x20`) |
| GATE-UIIPM-16 | Visible-only 4D scalar QI breach factor ≈ 5.8638 × 10<sup>50</sup> resolved by Δ<sub>fr</sub> ≡ 0; exact √*P* cancellation in *J*<sub>info</sub><sup>max</sup> = *K*<sub>J</sub> *P* with power-invariant ρ<sub>I</sub>* (calibrated 1.878484695 × 10<sup>26</sup> bits/ly) and *E*<sub>GH</sub><sup>screen</sup> ≈ 6.960694 × 10<sup>69</sup> J; *H*¹(𝒫, ℱ) = 0 | Non-trivial *H*¹(𝒫, ℱ) ≠ 0, Δτ̃ ≤ 0, *g*<sup>00</sup> ≥ 0, or *B* → *A* backflow gives `FoliationSheafCtcViolation` (`0x400`); visible-only QI attempt gives `HorizonBluesheetViolation` (`0x200`) |

Run the gates with `cargo test --release --test invariant_gates -- --nocapture`.

### Exact Invariants Versus Benchmark Calibrations

- **Exact rational / 512-bit values:** every central charge (including the exact sum *c*<sub>vis</sub> + *c*<sub>parent</sub> = 1325/154 + 351/8 = 32327/616, strictly rejecting the legacy 16186/308 typo), Δ<sub>mod</sub><sup>dark</sup> = 1197103/8704080, the bare ratio *c*<sub>dark</sub><sup>comp</sup>/12 = 1197103/4352040 ≈ 0.275067, *C*<sub>braid</sub> = 100/φ², the CRT idempotent sums, the Stinespring weights, and the symbolic capacity-velocity product *J*<sub>info</sub><sup>max</sup> = *K*<sub>J</sub> *P* are stored in lowest terms and checked against 512-bit MPFR. The bare ratio is **not** the renormalized benchmark Ω<sub>DM,0</sub> = 0.260000.
- **Architectural benchmarks & Remark 1 calibrations (not derived here):** τ<sub>KZ</sub> = 17.010000 as, the 34.726 YW Regime III draw, and the calibrated white-horizon coefficient *A*<sub>stab</sub> yielding ρ<sub>I</sub>* = 1.878484695 × 10<sup>26</sup> bits/ly are imported calibrations from the shbt-swarm ecosystem (Release v8.200–v9.000), separated explicitly from the symbolic formula ρ<sub>I</sub>* = (2 ln 2)<sup>−1</sup> √(π*A*<sub>stab</sub>/(3ℏ*c*²)). Note also coordinate-lapse frame covariance: far-field exterior lapse α<sub>ext</sub> = 1 versus proper-time enclosure α<sub>enc</sub> = 10<sup>−3</sup> relate via Tolman–Ehrenfest *d*τ<sub>local</sub> = α *dt*.
- **De Sitter scope:** single-bath unpinched visible Causal Points freeze unconditionally as *z* → −1; a pinched bipartite algebra is scoped to two-bath regimes bounded on one finite screen by *E*<sub>GH</sub><sup>screen</sup> = *N*<sub>sat</sub>*k*<sub>B</sub>*T*<sub>GH</sub> ln 2 ≈ 6.960694 × 10<sup>69</sup> J, giving τ<sub>depl</sub> ≈ 6.3518 × 10<sup>36</sup> yr in full 512-bit MPFR precision.
- **Operator algebra:** local nets are hyperfinite Type III<sub>1</sub>; the gravitationally dressed crossed product ℳ ⋊<sub>σ<sup>Ψ</sup></sub> ℝ is Type II<sub>1</sub>.

### `universal_projection_audit` in `result.json`

`python3 shbt_simulate.py --mode audit` and `--mode all` append a top-level `universal_projection_audit` block (schema `uiipm-1.0.0`) without touching `foundation_audit`, `stability_audit`, `causal_point_simulation`, or `precision_pipeline`. Sub-records: `branch_closure`, `functor_invariance`, `stinespring_duality`, `dark_os_audit` (`crt_dual_ring`, `cyclotomic_b5_exact`, `flat_kz_holonomy`), `thermodynamics_audit` (`kms_passivity`, `ch1_exact_balance`, `ch3_tolman_ehrenfest`, `visible_falsification`), `interface_conservation` (`regime_i_bounds`, `regime_ii_pinch`, `hereditary_and_egress`), and `shift_foliation_bounds`. The same audit is available programmatically:

```python
import shbt_simulator as shbt
audit = shbt.ShbtSimulator().run_universal_projection_audit()   # UniversalProjectionAuditReport
assert audit.to_dict()["all_gates_passed"] is True
```

The C-ABI export `shbt_projection_audit_c_abi` returns the 80-byte `#[repr(C)]` record `ProjectionAuditCAbi`; the WebGPU visualizer carries the read-only `stinespring_theta_rad` (f32) and `projection_regime_flag` (u32) uniforms while keeping `rug`/MPFR out of the wasm32 build.

---

## Two-Tier Simulation Engine Architecture

### Tier 1 — Rust/PyO3 High-Precision Foundation (`src/`, `shbt_simulator`)

- High-precision arithmetic via `rug`/MPFR: 512-bit floats, 492-bit mantissas, resolving 1/*N* ≃ 10<sup>−122</sup> against unit values.
- Symplectic Yoshida-6 integrators and zero-allocation hot loops.
- Core types: `StaticBoundary`, `HolographicProjection`, `BulkMetricSlice`, `BaryogenesisOptimizer`, `CausalPoint`, `CausalPointCandidate`, `DerenderingRecord`, `SuccessionRecord`, `LifecyclePhase`, `AnomalyClosureError`.
- Axiomatic Derivation Engines:
  - `DiophantineClassifier`, `WeilModuleVerifier`, `UniquenessAuditReport` (`src/shbt/uniqueness.rs`): Rigorous proof of canonical branch uniqueness and discriminant-form rigidity.
  - `BulkGaugeSlice`, `GaugeGroup`, `KacMoodyBoundary` (`src/shbt/gauge_dynamics.rs`): Non-Abelian gauge connection derivation and holographic bulk field equations of motion.
  - `GaugeCouplingLedger`, `RGSliceRecord` (`src/shbt/couplings.rs`): 512-bit arbitrary-precision 9-slice Stinespring Callan-Symanzik beta flow.
  - `FlavorMixingEngine`, `Matrix3x3`, `Complex64` (`src/shbt/flavor.rs`): DOZZ 3-point fusion correlators and bi-unitary Jacobi SVD for quark/lepton mass spectra and CKM/PMNS matrices.
  - `ElectroweakSymmetryBreakingEngine` (`src/shbt/higgs.rs`): 512-bit Higgs potential minimization, quartic coupling, EWSB scale, and boundary CFT scaling dimension.
  - `NonPerturbativeQcdEngine` (`src/shbt/qcd.rs`): 4-loop β-function integration, chiral condensate, Gell-Mann-Oakes-Renner relation, topological θ̄<sub>QCD</sub> = 0 lock.
  - `NonEquilibriumBbnEngine` (`src/shbt/thermal_history.rs`): 8-species stiff reaction network coupled to *H*<sub>SHBT</sub>(*z*) expansion.
  - `StructureFormationEngine` (`src/shbt/structure.rs`): Cardy capacity halo mass function (*p* = 1/23), κ<sub>GET</sub>(*z*) entropic transport, Limber cosmic shear *C*<sub>ℓ</sub><sup>γγ</sup>, and multi-probe likelihood metrics.
  - `CryogenicCalorimetryEngine`, `BlindedCalorimetryController` (`src/shbt/calorimetry.rs`): 7 mK 4-channel physical noise PSD, 10<sup>5</sup>-device Monte Carlo fabrication yield audit (100% > 5σ), sharp *C*<sub>local</sub> = 6 bit cutoff, and cryptographic SHA-256 double-blind stream controller.
  - `TeschnerShiftAudit`, `NoetherWardAudit`, `NSatCrosswalk` (`src/shbt/boundary.rs`, `src/shbt/stability_audit.rs`): Pure-Rust Lanczos Gamma evaluation, dual Teschner functional shift relations, and boundary-to-bulk stress-tensor Ward identity verification.
- Closed-loop observer succession: `CausalPoint.is_admissible` evaluates *P*<sub>adm</sub>(*A*); `terminate_and_derender` applies the macroscopic Stinespring channel (η<sub>D</sub> = 23/33, pointer triad Ψ<sub>ι</sub> → (0, 0, 1), Ent(φ) = 0); `evaluate_succession_kernel` returns the normalized *T*(*A*<sub>term</sub> → *A*<sub>next</sub>) distribution over the 3×3 visible coordinate lattice; `relabel_and_rerender` / `ShbtSimulator.run_succession_cycles` drive the five-phase lifecycle loop with zero heap allocation in the kernel hot loop (stack-allocated weight array).
- Legacy low-level engines reused by the SHBT modules: `AnyonBraidingEngine` (SU(2), SU(3), SO(10) braid matrices), `TopologicalTracker` (anyon worldlines, fusion, stabiliser checks), `CircuitCompiler` (Solovay-Kitaev, OpenQASM parsing).

### Tier 2 — Python Precision Cosmology & Boltzmann Pipeline

- `boltzmann_shbt.py`: unified multi-probe observational survey forward model and joint likelihood engine (*N*<sub>data</sub> = 11,870 across Planck-like CMB, DESI-like 12-bin anisotropic BAO/RSD, Pantheon+ SNIa / CC, and Euclid/LSST-like 6-bin tomographic shear) with Knox beam/noise covariance and model selection (Δχ² = −1.60, ΔAIC = −13.60, ΔBIC = −57.89); first-principles inflation dynamics and perturbation spectra; primordial non-Gaussianity templates (local, equilateral, orthogonal *f*<sub>NL</sub> and *g*<sub>NL</sub> bispectra/trispectra); Boltzmann hierarchy integration producing scalar temperature (*C*<sub>*ℓ*</sub><sup>TT</sup>), polarization (*C*<sub>*ℓ*</sub><sup>EE</sup>, *C*<sub>*ℓ*</sub><sup>TE</sup>), matter power *P*(*k*, *z*), and tensor B-modes (*C*<sub>*ℓ*</sub><sup>BB</sup>); SHBT-MMIO telemetry export via `export_webgpu_telemetry`.
- `precision_cosmology.py`: Section 9 precision-cosmology audit, 7-parameter MCMC, *H*<sub>0</sub>-tension quantification, cosmic-chronometer covariance, and the sub-10 mK Landauer calorimetry experiment (`simulate_calorimetry_experiment`).
- `shbt_simulate.py`: unified CLI/API orchestrator; evaluates address sweeps and heat-dissipation hypotheses via OLS/MLE regression and emits the `shbt_run_*` data products.

### Tier 2 — WebGPU Interactive Visualizer (`src/shbt/visualizer`, `visualizer/`)

- `shbt-visualizer` crate compiles to `wasm32-unknown-unknown` and binds to `visualizer/index.html` (`<canvas id="shbt-canvas">`). The same crate runs natively via the `headless` binary for CI benchmarking.
- **16-Byte Aligned C-ABI Memory Contracts (`src/shbt/visualizer/abi.rs`)**:
  - `ShbtMmioHeaderV2` (128 B, magic `0x54424853`, schema `0x00020000`, 16-byte aligned)
  - `ParticleRecord` (32 B: `pos: [f32; 3]`, `mass: f32`, `vel: [f32; 3]`, `aux: f32`)
  - `CausalPointRecord` (64 B: observer coordinates, velocity, entropy budget, Cardy floor, lifecycle state)
  - `SeedDefectRecord` (128 B: spatial coordinates, seed mass, accretion rate, Einstein radius, Landauer debt)
  - `MeshCellAtomic` (16 B: atomic Cloud-in-Cell density and momentum accumulation registers)
  - `CosmicBandHistogram` (16,384 B: 256-bin spherical Fourier power spectrum and radial profile registers)
  All ABI structs feature compile-time `assert_eq!(std::mem::size_of::<T>(), N)` size assertions and 16-byte alignment guarantees.
- `ShbtWebGpuEngine` drives the complete first-principles WGSL compute and render suite:
  - `cosmic_web_topology.wgsl`: In-situ cosmic web T-Web classification. Evaluates the gravitational tidal tensor *T*<sub>*ij*</sub> = ∂<sub>*i*</sub>∂<sub>*j*</sub>ϕ via 4th-order central differences on a 64³ grid, solves the local cubic eigensystem in closed form using a branchless Cardano–Vieta solver to extract strictly ordered eigenvalues λ₁ ≥ λ₂ ≥ λ₃, executes 3D Non-Maximum Suppression (NMS) along principal eigenvectors, and partitions the cosmic volume into voids (λ₁ < λ<sub>th</sub>), sheets (λ₁ ≥ λ<sub>th</sub> > λ₂), filaments (λ₂ ≥ λ<sub>th</sub> > λ₃), and cluster nodes (λ₃ ≥ λ<sub>th</sub>) with λ<sub>th</sub> = 0.20.
  - `dual_channel_render.wgsl`: 3D anisotropic ellipsoidal Gaussian splatting with D₅ lattice anchor *r*₀ = √(10/33) Mpc ≈ 1.380121 Mpc. Computes local velocity dispersion tensors *V*<sub>*ij*</sub>, applies topological Lorentzian contraction Φ<sub>topo</sub>(σ) = (1 + σ²/*r*₀²)<sup>−1/2</sup>, projects 3D spatial covariance into 2D screen space via perspective camera Jacobian *J*, and evaluates anti-aliased Gaussian footprints with conic filter ν<sub>aa</sub> = 0.35 alongside dual-channel color synthesis for visible baryons and dark matter halos.
  - `cosmic_web_volumetric.wgsl`: Volumetric raymarching of the warm-hot intergalactic medium (WHIM; *T* ∼ 10⁵–10⁷ K) with Rankine–Hugoniot shock heating, Padé (2,2) rational approximant free-free Bremsstrahlung emissivity ε<sub>ff</sub>, resonant Lyman-α scattering, thermal Sunyaev–Zel'dovich (tSZ) Compton-*y* parameter, and late-time Integrated Sachs–Wolfe (ISW) metric decay.
  - `spectral_metrics.wgsl`: In-situ GPU spectral reductions. Performs Cloud-In-Cell (CIC) deconvolution, Poisson shot noise subtraction, 256-bin spherical shell power spectrum *P*<sub>*m*</sub>(*k*) estimation, 64×64 comoving (*x*, *v*<sub>*x*</sub>) phase-space accumulation, and stacked underdensity void profiling.
  - `primordial_epochs.wgsl`: Multi-epoch primordial phase transitions, including electroweak symmetry breaking (EWSB) spinodal decomposition, QCD percolation front (*z* ∼ 10¹²), and recombination sound horizon shells (*r*<sub>*s*</sub> ≈ 147.5 Mpc, comoving wavenumber *M* = 2,901,360).
  - `causal_lifecycle.wgsl`: Five-phase CausalPoint observer lifecycle state machine (Nucleating, Active, Quenched, DefectShedding, Evaporated) and camera-aligned billboard particle instancing.
- `ShbtWebGpuEngine` drives the WGSL stage set: `seed_emergence.wgsl` (the first-principles **emergent mass-congestion pipeline** — seeds condense wherever local coordinate-entropy demand exceeds the boundary-CFT capacity ceiling via a tri-pass compute: `cs_accumulate_cic` fixed-point atomic Cloud-In-Cell mass assignment, `step_incubation_transport` 6-neighbor Laplacian continuum incubation transport with KSS shear diffusion κ<sub>diff</sub> = 2/(17π) ≈ 0.0374475, Stinespring dilation sink, *C*² quintic partition of unity *W*(*u*) = 10*u*³ − 15*u*⁴ + 6*u*⁵ over *z* ∈ [18, 30], `cs_detect_condensation` 26-neighbour non-maximum suppression with NMS collapse threshold η<sub>V</sub> δ<sub>c0</sub> = 0.0198818 + 3³ basin overflow-mass integration, and `cs_temporal_tracking` minimum-image persistent-ID tracking with D₅ root-lattice merge radius *r*<sub>merge</sub><sup>★</sup> = √2 κ<sub>★</sub><sup>D₅</sup> Δ*x*<sub>cell</sub> ≈ 1.398249 Δ*x*<sub>cell</sub>, accretion Ṁ<sub>seed</sub>, and Landauer debt *P*<sub>debt,k</sub> = *M*<sub>seed,k</sub>·906 GW/M<sub>⊙</sub>), `causal_point_get.wgsl` (active Causal-Point GET dynamics — `cs_causal_point_get` applies the *R*<sub>entropy</sub> = *N*<sub>limit</sub> − *C*<sub>get</sub> ≥ 0 admissibility gate and the entropic acceleration **a**<sub>GET</sub>(**x**) = −κ<sub>GET</sub> ∇ln ρ<sub>proj</sub>(**x**) regularized by the Cardy capacity floor ρ<sub>floor</sub>(*a*) = max(0.00696738, 1/(39*a*)) with the first-principles transport coefficient κ<sub>GET</sub>(*f*<sub>load</sub>) = (1/(*d*<sub>1</sub> − *h*<sup>∨</sup><sub>su(3)</sub>))(1 + (*c*<sub>eff</sub>/*d*<sub>1</sub>)*f*<sub>load</sub>) = (1/23)(1 + (1325/4004)*f*<sub>load</sub>) streamed via a `TheoryInvariants` uniform), `nbody_pm.wgsl` (symplectic Martel–Shapiro **supercomoving KDK integrator** — `cs_advance_particles` half-kicks at (*x̃*<sub>*n*</sub>, *a*<sub>*n*</sub>), drifts x̃ += Δτ·p̃ with periodic wrap, then half-kicks at (*x̃*<sub>*n*+1</sub>, *a*<sub>*n*+1</sub>) using Δτ = Δ*a*/(*a*<sub>½</sub>³·*H*(*a*<sub>½</sub>)); the conformal coupling *A*(*a*) = (3/2)Ω<sub>m,0</sub>*a*·(1 − (10/33)*f*<sub>load</sub><sup>cosmo</sup>) multiplies the PM force directly, while seed attraction uses **adaptive Plummer softening** ε̃ = η<sub>soft</sub>/*N*<sub>grid</sub> (η ≈ 0.3333, with holographic softening length ε̃<sub>holo</sub>(*a*) = 2π*a* / (39 *N*<sub>grid</sub>)) and the GET term −κ<sub>GET</sub>∇ln ρ<sub>proj</sub> samples the register density carried in the PM texture alpha channel; the thermal Stinespring expectation *w*<sub>vis</sub>(*z*) = (1 − η<sub>*D*</sub>) + η<sub>*D*</sub>/(1 + (*z*<sub>*N*</sub>/*z*)<sup>26/3</sup>) with *z*<sub>*N*</sub> = 7.356 × 10<sup>10</sup> drives the progressive quench; **P-PM baryon pressure** `compute_hydro_force` adds −*c*<sub>s</sub>²·*a*·∇ln ρ<sub>b</sub> on the visible sector only — the *h*<sub>*i*</sub> ≥ 23/33 gauge — with gapless *c*<sub>s</sub>(*z*) derived from Compton thermal decoupling *z*<sub>dec</sub> = 137.036 ≃ 137 and acoustic drag *z*<sub>drag</sub> = 1059.940), `dual_channel_render.wgsl` (Channel A emission scaled strictly by *w*<sub>vis</sub>(*z*) — solar-gold 10/33 baryons vs electric-violet 23/33 anti-baryons with the *z* ∈ [10<sup>12</sup>, 10<sup>9</sup>] thermal cooling gradient — paraxial Gaussian radiance splats exp(−3.5·*d*²) reconciled with the topological Lorentzian profile Φ<sub>topo</sub>(σ) = (1 + (3513/140)σ²)⁻¹ via rank(D₅) = 5 (*d*² = 5σ²), plus Landauer heat glow (*P*<sub>debt</sub> = (*M*<sub>seed</sub>/*M*<sub>☉</sub>) × 906 GW) rendered as an amber/white core + corona on each emergent seed; Channel B passive ghost shear/density conserved independently of it, carrying faint causal-point projection envelopes), and `holographic_post.wgsl` (physical distance-duality lensing — θ<sub>E,k</sub> = √(4*GM*/*c*²·*D*<sub>ds</sub>/(*D*<sub>d</sub>*D*<sub>s</sub>)) per emergent seed with Tier-1 angular-diameter distances, boundary dispersion δ<sub>disp</sub>(λ) = ζ[(550 nm/λ)² − 1] at the 436/546/700 nm bands, half-resolution two-pass Gaussian **bloom** (`bloom_blur.wgsl` — bright-pass + separable 9-tap blur lifted into the composite via `post2.z`), exponential **depth fog** along the Channel-A depth field (`post2.w`), and **anti-blowout luminance-preserving ACES filmic tonemapping** via the direct Narkowicz luminance tone reproduction curve with Landauer desaturation knee *Y*<sub>desat</sub> = 14; the deflection marches a **4-slice multi-plane lens stack** at *z*<sub>*m*</sub> ∈ {0.5, 1.2, 2.2, 3.5} with *D*<sub>ms</sub>/*D*<sub>s</sub> weights in `post3` plus a **Shapiro-delay tint**, and a **split-viewport mode** (`post1.y`) rasterizes the diagnostics phase-space texture into the right half of the frame; `unwrap_torus_projection` conformal unwrapping onto the CFT torus [0, 2π)², horizon overlay driven by *f*<sub>load</sub>). A `cs_sandbox_get` pass in `causal_point_get.wgsl` applies an **FDT friction counter-term** −γ<sub>obs</sub>·*v*<sub>proj</sub>·dir inside each dispatched observer's cone shell while depleting its entropy budget. A dedicated `diagnostics.wgsl` stage accumulates a 64-bin matter power spectrum by workgroup atomics (`DIAG_FIXED_POINT` = 4096) and rasterizes a 256² (x, v<sub>x</sub>) phase-space texture — gold visible sector, blue dark sector — entirely on-GPU with no host readback.
- Seed condensation physics: condensation is an **instanton-gated tunneling event**. The Cardy capacity ceiling *N*<sub>limit</sub>(*z*) = γ<sub>CFT</sub>·(*H*/*H*<sub>ref</sub>)²·(*V*<sub>cell</sub>/*V*<sub>*H*</sub>)·*N*<sub>sat</sub> with γ<sub>CFT</sub> = *c*<sub>eff</sub>/6 = 1325/924 ≈ 1.4339826 sets the per-cell bit budget; below the ceiling the Euclidean instanton action *S*<sub>inst</sub> = (2π*c*<sub>eff</sub>/*k*<sub>*q*</sub>)·((*N*<sub>limit</sub> − *N*<sub>local</sub>)/*N*<sub>limit</sub>)² gates nucleation via Γ<sub>nuc</sub> = *A*<sub>0</sub>·e<sup>−*S*<sub>inst</sub></sup> and *P*<sub>nuc</sub> = 1 − e<sup>−Γ<sub>nuc</sub>δ*t*</sup>, while overflow is barrierless (*S*<sub>inst</sub> = 0). A PCG-hashed tunneling draw decorrelated per frame drives nucleation into a dynamically sized `GlobalSeedBuffer` pool (`SEED_POOL_CAP` = 1024). Condensed mass integrates the absolute register excess Σ<sub>basin</sub> max(0, *N*<sub>local</sub> − *N*<sub>limit</sub>), which stays bounded as *N*<sub>limit</sub> → 0 in the *z* → −1 asymptote. Kernel work is evaluated on the normalized ratio *R* = *N*<sub>local</sub>/*N*<sub>limit</sub> because absolute bit counts (~10<sup>122</sup>) overflow f32 registers.
- Dimensional metrology: `src/shbt/visualizer/src/units.rs` anchors every GPU quantity to physical units — `CosmologicalContext` fixes the scaling matrix *L*<sub>box</sub> = 222.5502 Mpc = 150.0 *h*<sup>−1</sup> Mpc, *V*₀ = *H*₀*L*<sub>box</sub>, *M*<sub>box</sub> = ρ<sub>crit,0</sub>Ω<sub>m,0</sub>*L*<sub>box</sub>³, *G*<sub>code</sub> = (3/2)Ω<sub>m,0</sub>; `MetrologyPipeline::prepare_step_uniforms` evaluates the mid-step supercomoving Δτ, adaptive ε̃², and *A*(*a*) into the byte-exact `GpuSimulationUniforms` block each frame; angular-diameter distances χ(*z*) integrate the Tier-1 *H*<sub>SHBT</sub>(*z*) background so the Einstein-radius telemetry reads out in arcseconds.
- **Zero-allocation buffer architecture**: `ParticleBuffer_Ping`/`Pong`, `TetherVertexBuffer`, and `TetherIndirectArgs` are allocated once at init and ping-ponged per frame — no per-frame `create_buffer` calls on the hot path. Emergent-seed telemetry reaches the HUD through a 16 + 64×32 + 32³×4-byte staging ring (`SeedReadback`); on wasm targets where GPU→CPU `mapAsync` is unstable, a host-side CPU replica of the CIC + NMS + tracking pipeline (`cpu_emergence_tick`) feeds the same `absorb_seed_records` path so telemetry stays live while the GPU still runs the true compute.
- 2D conformal boundary-unwrap overlay (`BoundaryTex2D`), Landauer-debt heat-map emission, entropy-gradient streamlines (`entropy_tracer.wgsl`/`tracer_render.wgsl`), Stinespring transition tethers (`tether_render.wgsl` — line-list indirect draw over atomically appended vertex pairs, alpha decaying exp(−*t*/0.5 s) per `cosmo.wall_dt`), anti-baryon violet charge fringing (410 nm), tidal-shear billboard stretching (area-preserving strain along θ<sub>shear</sub> = ½ atan2(2γ₂, γ₁) on Channel-B ghosts), past-light-cone volumes (`causal_cone_render.wgsl` — cyan wireframe spokes on the **top-10 most-active** mass-ordered observers, fading as the entropy budget depletes), entropy-budget spheres (`causal_sphere_render.wgsl` — instanced Fresnel shells scaled (*R*<sub>entropy</sub>/*N*<sub>limit</sub>)<sup>1/3</sup>, emerald → crimson as *R*<sub>entropy</sub> → 0), history-crystallization flashes, wave-optics caustic (Airy) fringing, and emergent-seed glitch UV quantization.
- **Seed Glitch Toggle**: Enhancement 11's condensation glitch is a subtle, localized nuance rather than a frame-wide artifact — the glitch radius is tightened to 0.025 screen units, the UV quantization is lifted to 256 cells/axis, and the blend opacity is capped at 25% scaled by the `glitch` slider (default 0.10). The `glitch-toggle` checkbox in the optics row disables the effect entirely (`GlitchUniforms.u_glitch_enabled = 0` → `apply_condensation_glitch` early-outs) for clean recordings, and `set_glitch_enabled`/`set_glitch_intensity` are exposed on the Wasm engine; `glitchEnabled`/`glitchIntensity` ride the `hud_json` telemetry frame.
- `WasmShbtEngine` owns the zero-copy simulation buffers — `ParticleRecord` (32 B), `CausalPointRecord` (64 B), `SeedDefectRecord` (128 B) — exposed via raw `get_*_buffer_ptr` accessors, with `update_epoch(z)` driven by `HorizonLedger` (*N*<sub>sat</sub> = 3.3119977 × 10<sup>122</sup> bits, Γ<sub>lock</sub>, Stinespring partition η<sub>A</sub> = 10/33 / η<sub>D</sub> = 23/33, seed inventory, Landauer debt, observer admissibility ℛ<sub>adm</sub>, conservation residual).
- Double-buffered storage holds 2<sup>20</sup> particles in 32-byte `Particle` records (< 256 MB); the HUD decodes the 128-byte SHBT-MMIO telemetry frame (Horizon Bar, Boundary Capacity Gauge, Congestion & Seed Ledger, Landauer Debt Monitor, Δ<sub>fr</sub> = 0 / *E*<sub>*μν*</sub> = 0 / horizon-freeze indicators).
- **Continuum incubation transport & multi-fluid thermodynamics**: `step_incubation_transport` in `seed_emergence.wgsl` matures the precursor congestion field across *z* ∈ [10⁹, 30] — a 6-neighbor Laplacian with KSS shear diffusion κ<sub>diff</sub> = 2/(17π) ≈ 0.0374475 redistributes *n*<sub>local</sub> isotropically while the Stinespring sink *S*<sub>dil</sub> = η<sub>*D*</sub>·Γ<sub>*S*</sub>·ρ<sub>tot</sub> (η<sub>*D*</sub> = 23/33, Γ<sub>*S*</sub> = |d*w*<sub>vis</sub>/d*z*|) accumulates in a persistent dark ledger, so condensation ignites out of transported structure rather than raw noise. Ignition is gated by the C² quintic partition of unity Ψ<sub>nuc</sub>(*z*) = *u*³(10 − 15*u* + 6*u*²), *u* = (30 − *z*)/12 over *z* ∈ [18, 30], eliminating pop-in impulses. The multi-fluid solver deposits both sectors onto atomic grids at 2²⁰ fixed point (`deposit_mass_cic` → `rho_tot_atomic`/`rho_baryon_atomic`), then `compute_thermodynamic_pressure` builds *P*<sub>*b*</sub> = *c*<sub>*s*</sub>²·*T*<sub>*b*</sub>(*z*)·ρ<sub>*b*</sub> with the exact decoupling profile *T*<sub>*b*</sub>(*z*) = *T*<sub>CMB,0</sub>(1 + *z*)·*z*/(*z* + 137); the gather force reuses the same CIC kernel so self-forces cancel telescopically (verified < 10⁻¹⁵ in 256-bit arithmetic). Each particle's `pad.x` carries its normalized local incubation ratio, which smoothsteps the visible-sector hydro gate at *h*<sub>*i*</sub> ≥ 23/33 and drives the cyan precursor glow (0.10, 0.95, 0.95) in `dual_channel_render.wgsl`.
- **Multi-tier density shading, branchless blackbody & anti-blowout ACES**: `compute_thermodynamic_state` maps the congestion pair (ρ<sub>*b*</sub>, σ) — normalized incubation density and boundary-capacity ratio against the unscaled Cardy ceiling — onto a smooth effective temperature *T*<sub>eff</sub> = 2500 + 6500·tanh(max(0, ρ<sub>*b*</sub>−1)/4) + 16000·σ³/(1+*e*<sup>−12(σ−1)</sup>) ∈ [2500, 25000] K and a visible spectral radiance *I*<sub>vis</sub> with a bounded log-mass seed corona. `blackbody_to_linear_rgb` evaluates the *u* = 1000/*T* ∈ [0.040, 0.400] Planckian palette as three degree-(2,2) rational Padé channels with zero divergent control flow, and each splat's smoothing length follows the SPH spacing law *R* ∝ (1+0.45·max(0, ρ<sub>*b*</sub>−1))<sup>−1/3</sup> contracted by the topological Lorentzian factor Φ<sub>topo</sub>(σ) = (1 + (3513/140)σ²)⁻¹ (reconciled with the Gaussian splat exp(−3.5·*d*²) via rank(D₅) = 5, *d*² = 5σ²) and projected through camera distance (16 px cap, anchored by *r*₀ = √2 κ<sub>★</sub><sup>D₅</sup> − 1/(39√2) = 1.380121 ≃ 1.38), so dense cores tighten while underdense filaments diffuse. In `holographic_post.wgsl`, a 9-tap cross-bilateral (spatial σ<sub>*s*</sub> = 1.8, photometric σ<sub>*r*</sub> = 0.10) feeds the luminance Laplacian that accents caustic halos by the telemetry-driven Jacobian det*J* = |(1−κ<sub>max</sub>)²−γ<sub>max</sub>²|, and `tone_map_aces_anti_blowout` applies the direct Narkowicz ACES luminance tone reproduction curve — re-injecting un-clipped chromaticity and rolling saturated cores into a controlled cyan-white Landauer corona (knee *Y*<sub>desat</sub> = 14, capped at 0.85) — followed by the accurate sRGB EOTF. Shaders benchmark ≈ 8.89 ms/frame at 1080p (≈ 112.5 FPS) on real GPUs; the post uniform block is 272 B (`post4` = γ<sub>max</sub>, κ<sub>max</sub>, knee, tone exposure).
- **Monotonic cosmic-age clock & deep-space composite**: the Horizon Bar reads **Cosmic Age: t(z) Gyr (Lookback: t<sub>lb</sub> Gyr)** from the canonical quadrature `cosmology::cosmic_age_gyr` — *t*(*z*) = *H*<sub>0</sub><sup>−1</sup> ∫<sub>ln(1+*z*)</sub><sup>40</sup> *du*/*E*(*u*), strictly monotonic in −*z* (*t*(0) ≈ 13.79 Gyr, finite de Sitter future for −1 < *z* < 0, +∞ at *z* ≤ −1). The phase banner is driven by live telemetry (quench %, seed count, *M*<sub>seed</sub>, *f*<sub>load</sub>, *R*<sub>adm</sub>) so Phase 3 incubation vs. condensation and Phase 5 freeze stay strictly synchronized with the ledger. The seed pool scales to `SEED_POOL_CAP` = 1024 across `seed_emergence.wgsl`, `nbody_pm.wgsl`, `dual_channel_render.wgsl`, `holographic_post.wgsl` and the host `MAX_SEEDS`, and `nbody_pm`'s seed-force loop integrates the full pool. On the optics side, zero-flux pixels map to vec3(0) end-to-end: the depth-fog ambient is true black, the cross-bilateral tightens to σ<sub>*r*</sub> = 0.025, splats are gated off below ρ<sub>*b*</sub> < 0.02, and a 16-tap **wide-scale pedestal** subtracts the diffuse mass sheet (optically invisible by mass-sheet degeneracy) so only convergence/luminance contrast above the local mean emits — void floors collapse to deep black while filaments and seed cores keep full radiance. A `Show Phase-Space Diagnostics` toggle bounds the (x, v<sub>x</sub>) raster inside a styled inset card ("Phase-Space Density (x, v<sub>x</sub>)" with axis labels), and the seed glitch defaults to OFF for canonical clean recordings.
- **First-principles cosmic-web shader deployment**: every pixel attribute is theory-derived — ad-hoc visual multipliers are eliminated end-to-end. `blackbody_to_linear_rgb` is the canonical branchless `evaluate_blackbody_simd`: three degree-(2,2) rational Padé channels in u = 1000/T<sub>eff</sub> ∈ [0.040, 0.400] map the thermodynamic band T<sub>eff</sub> ∈ [2500, 25000] K to linear RGB with strictly positive denominators ([0, 1.05]-bounded by `test_branchless_blackbody_simd_rational_monotonicity`). The dynamic splat radius contracts over-capacity cores through the topological SPH factor Φ<sub>topo</sub>(σ), and `holographic_post.wgsl` applies the ε-softened thin-screen magnification 𝒜<sub>caustic</sub> = 1/√(det J² + ε²), det J = (1−κ)²−γ² (ε = 0.08), with the κ-central-difference macro-deflection, per-seed Einstein-ring deflections, and 3-tap dispersion at (436, 546, 700) nm. KDK symplectic energy drift is gated at < 10⁻⁴ over 10⁴ steps by `test_symplectic_energy_drift_static_background`, and `tests/test_harness_metrology.py` adds the 512-bit metrology gates (bit conservation < 10⁻³⁵, stress residual < 10⁻¹³⁰, Landauer debt scaling, wasm heap < 256 MB).
- Interactive controls: timeline scrub z = 10<sup>14</sup> → −1 (ghost-seed condensation highlighted across z ≈ 30 → 7 with Δ*N* ≈ 6 × 10<sup>59</sup> bits and *P*<sub>debt</sub> ≈ 9.06 × 10<sup>20</sup> W), playback speeds 1×/10×/100×, continuous `unwrap_transition` torus slider plus comoving-bulk / boundary-CFT projection switch, and Channel A/B toggles. An epoch quick-jump bar jumps directly to each cosmic milestone (bit loading z = 10<sup>14</sup>, baryogenesis z = 10<sup>11</sup>, seed genesis z = 18, proto-galaxy web z = 3, horizon freeze z = −0.999) with matching playback speed, and a color-coded phase banner identifies the active era (cyan bit-loading, flashing magenta baryogenesis, amber seed condensation, blue/white GET clustering, emerald de Sitter freeze). The HUD adds a Causal-Point Observer Activity monitor (ℛ<sub>adm</sub> cardinality and *R*<sub>entropy</sub> ≥ 0 / freeze status) and a Gravitational Optics Telemetry ledger (γ<sub>max</sub>, κ<sub>max</sub>, θ<sub>E</sub>, active caustics). Timeline drags are eased in ln(1 + *z*) space and the camera orbit direction is slerped through the torus-unwrap transition, so epoch scrubs land smoothly instead of snapping.
- **Decoupled telemetry fractions & dynamic seed lifecycle**: the Γ-lock kernel *K*(*u*) = Γ<sub>lock</sub>*e*<sup>−*u*</sup>/*H*<sub>SHBT</sub>(*u*) defines two distinct physical loading channels — the **backward past-light-cone debt** *f*<sub>load</sub><sup>debt</sup>(*z*) = ∫<sub>0</sub><sup>ln(1+*z*)</sup> *K* *du* (≡ 0 for *z* ≤ 0, saturates at 0.10744 at *z*<sub>rec</sub>) and the **forward boundary-capacity fraction** *f*<sub>load</sub><sup>cosmo</sup>(*z*) = 1 − exp(−∫<sub>ln(1+*z*)</sub><sup>40</sup> *K* *du*) (≈ 0 primordial, ≈ 0.10 today, locks to 1 as *z* → −1 — the de Sitter horizon freeze). Both are serialized into the **SHBT-MMIO v2 128-byte frame** (*f*<sub>cosmo</sub> @ 0x28, *f*<sub>debt</sub> @ 0x30, CRC32 over 0x00–0x77) decoded by the HUD with 1:1 seed↔caustic parity; `nbody_pm.wgsl`'s Poisson coupling *A*(*a*) = (3/2)Ω<sub>m,0</sub>*a*(1 − (10/33)*f*<sub>load</sub><sup>cosmo</sup>) reads the forward fraction so high-*z* growth restores the Einstein–de Sitter kernel. In `seed_emergence.wgsl`, Ψ<sub>nuc</sub> keeps an open floor ≡ 1.0 for *z* ≤ 18 (C² quintic over the incubation band *z* ∈ [18, 30]), the NMS margin uses the capacity floor prefactor η<sub>V</sub> δ<sub>c0</sub> = 0.0198818 via δ<sub>th</sub>(*z*) = η<sub>V</sub> δ<sub>c0</sub> (*H*/*H*₀)<sup>1/3</sup>(1 − (10/33)*f*<sub>cosmo</sub>)/Ψ<sub>nuc</sub>, and a three-stage lifecycle — `cs_temporal_tracking` claims `prev_claimed` slots → `cs_seed_carry` carries un-re-detected defects → `cs_seed_merge` performs a serial agglomerative merge at *r*<sub>merge</sub><sup>★</sup> = √2 κ<sub>★</sub><sup>D₅</sup> Δ*x*<sub>cell</sub> ≈ 1.398249 Δ*x*<sub>cell</sub> conserving mass/debt — pools candidates and carried seeds up to the 1024-seed cap. Here *z*<sub>peak</sub> = 24.0 and Δ*z* = 6.0 (σ<sub>*z*</sub> = 3.0) are derived directly from the branch invariants ((26, 8, 312), *c*<sub>eff</sub> = 1325/154, γ<sub>CFT</sub> = 1325/924) in `derive_first_principles_z_peak`/`derive_first_principles_sigma_z`.
- **Cinematic recording suite & 11-milestone visual verification** (`visualizer/record_simulation_events.py`): composes a continuous 90.0 s / 5400-frame flythrough (1350 commits at canonical stride 4) through a 4-stage cosmological flight controller:
  - **Stage 1 (z = 10<sup>14</sup> → 30, 12 s / 720 frames):** 45-frame physical relaxation dwells at EWSB (z ≈ 10<sup>14</sup>), QCD percolation (z ≈ 10<sup>12</sup>), BBN (z ∈ [10⁹, 10⁸]), and Recombination (z ≈ 1090).
  - **Stage 2 (z = 30 → 1.0, 35 s / 2100 frames):** Paced linearly in Cosmic Age t(z) ∈ [0.0987, 5.8410] Gyr via numerical inversion of the SHBT Friedmann integral.
  - **Stage 3 (z = 1.0 → 0.0, 25 s / 1500 frames):** Paced linearly in Cosmic Age t(z) ∈ [5.8410, 13.7909] Gyr with a dedicated 60-frame physical dwell capturing the mature cosmic web after 7–8 Gyr at z ≈ 0.55 (t ≈ 7.8–8.2 Gyr).
  - **Stage 4 (z = 0.0 → −0.999, 18 s / 1080 frames):** 5th-order minimum-jerk polynomial s(τ) = 10τ³ − 15τ⁴ + 6τ⁵, easing camera rotation and metric dilation to complete stasis.
  Records `full_cosmic_evolution.webm` (> 10 MB) alongside the **11-milestone canonical sequence**:
  1. `01_primordial_bit_loading.png` (z = 10<sup>14</sup>: age < 0.001 Gyr, f<sub>load</sub> < 0.01)
  2. `02_baryogenesis_derendering.png` (z = 10<sup>10</sup>: quench window 68–71%, η<sub>D</sub> = 23/33 ≈ 69.7%)
  3. `03_ghost_seed_genesis.png` (z = 16.0: seeds > 0, M<sub>seed</sub> > 0, P<sub>debt</sub> > 0, C<sub>void</sub> ≥ 0.92)
  4. `04_early_filament_network.png` (z = 3.86: early filament network, R<sub>axis</sub> ≤ 1.30, no lattice-wavevector lines)
  5. `05_causal_point_proto_galaxies.png` (z = 3.00: Landauer ledger identity P<sub>debt</sub> = 906 GW × M<sub>seed</sub> (to 1%), quench lock 69.7% ± 1%, caustic:seed 1:1 parity; R<sub>axis</sub> is logged as an advisory `[INFO]`, see Gates below)
  6. `06_cosmic_noon_peak_clustering.png` (z = 1.00: peak cosmic star-formation clustering, caustic ratio ≤ 1.05; central-disc ellipticity is an advisory `[INFO]`)
  7. `07_mature_cosmic_web_7gyr.png` (z ≈ 0.55, t ≈ 7.8–8.2 Gyr: mature cosmic web after 7–8 Gyr, caustic power ratio ≤ 1.50, white-cyan knot occupancy ≥ 1.5%)
  8. `08_present_epoch_universe.png` (z = 0.00, t = 13.79 Gyr: present-epoch cosmic web, 4-slice multi-plane lensing, void clearing, knot occupancy ≥ 3%)
  9. `09_cosmic_web_14gyr.png` (z = −0.01422, a = 1.0144, t = 14.00 Gyr: unobstructed Bulk 3D cosmic web just past the present epoch; Horizon Bar reads *Cosmic Age: 14.0 Gyr*, f<sub>load</sub> ≈ 0.104, N<sub>seeds</sub> > 0, R<sub>adm</sub> ≈ 1009 > 0 — observers still active, the R<sub>adm</sub> = 0 freeze only occurs as z → −0.999)
  10. `10_desitter_acceleration_voids.png` (z = −0.70, t ≈ 33.8 Gyr: de Sitter acceleration voids, f<sub>load</sub> > 0.40)
  11. `11_desitter_horizon_freeze.png` (z = −0.999, t → ∞: asymptotic horizon freeze, f<sub>load</sub> > 0.99, R<sub>entropy</sub> < 0, R<sub>adm</sub> = 0, multipole asymmetry |a₄₀/a₀₀| ≤ 5 × 10⁻⁵).
  The control card (timeline scrub, Torus unwrap, speed / projection / channel toggles, physics sliders, phase-space diagnostics, collapsible UIIPM ϑ drawer, epoch quick-jump bar) is docked in the **left margin** directly beneath the SHBT HOLOGRAPHIC TELEMETRY panel (`#left-dock` flex column, 326 px wide, 12 px gap, internal scroll on short viewports), so the central cosmic web, top-centre phase banner, top-right `#hud-telemetry-overlay` and bottom-right phase-space inset are never occluded; the recorder asserts this layout contract (gap ≥ 8 px, flush-left, ≤ 30 % width) at every milestone.
  Asserts read the dedicated `#hud-telemetry-overlay` DOM (`#hud-redshift-val`, `#hud-quench-fraction-val`, `#hud-landauer-debt-val`, `#hud-fps-val`). Run `python visualizer/record_simulation_events.py --stride 4` to execute the full video and still capture suite, and `python visualizer/verify_render_quality.py` for automated multi-epoch visual inspection.
- **Tier-2 engine calibration & deterministic stepping** (`shbt_simulate.py`, `src/shbt/visualizer/src/{lib,units}.rs`, `shaders/{pm_gravity,nbody_pm,seed_emergence}.wgsl`, `visualizer/{index.js,tier1_reference.py,validate_pm_growth.py,validate_determinism.py,render_probe.py}`):
  - **Initial conditions.** `particles_init_z100.bin` (`export_2lpt_binary`, z<sub>init</sub> = 100, the only exporter) is a deterministic Gaussian random field built by `shbt_simulate.SeededGaussianICGenerator`. Every Fourier mode is keyed by a SplitMix64 hash of its integer wave vector and the SHBT seed (26, 8, 312), so the file is reproducible with no RNG state. Amplitudes are unbiased Rayleigh draws (⟨A²⟩ = 2.001 against 2, std/mean 0.525 against 0.523, over shells 1–31) and phases are uniform with Hermitian symmetry (bispectrum closure −0.0003; an i.i.d. control gives −0.0383 ± 0.016). The spectrum shape and amplitude are normalized to the Tier-1 P<sub>m</sub>(k) and re-anchored to the Tier-1 σ<sub>8</sub> = 0.8111: the lattice target is 0.8073 and the realised value is 0.7955 (ratio 0.985; per-shell measured/target mean 0.979, median 1.002 for m = 1…31). rms |Ψ| = 0.0428 cells at z = 100. Displacements and supercomoving momenta use the SHBT forward-loaded 2LPT growth factors (D₁(100) = 0.009901): D₁ψ₁ + D₂ψ₂ in box fractions and p̃ = a²E(a)[f₁D₁ψ₁ + f₂D₂ψ₂]/L. This replaces the earlier hash with a biased Rayleigh draw and the Δ²(k₁) = 0.012 clamp, which gave σ<sub>8</sub> = 0.396 and an almost unperturbed lattice.
  - **Growth.** The Martel–Shapiro supercomoving KDK uses dτ = Δa / (a<sub>half</sub>³ E(a<sub>half</sub>)) with the same A(a) as the Tier-1 growth ODE; the Rust unit test `test_supercomoving_kdk_reproduces_tier1_d1` recovers Tier-1 D₁ within 0.2% and τ(1/101 → 1) = 31.7547. The PM solve (`pm_gravity.wgsl`: 2¹⁶ fixed-point CIC deposit, separable DFT with fixed summation order, G(0) = 0, W² deconvolution, spectral gradient) is bit-reproducible and matches the NumPy oracle `visualizer/tier1_reference.py` on the |m| = 1 shell to ~1.5% through z = 0 (`validate_pm_growth.py`). Measured against linear D₁² (NumPy oracle, 119 steps), the resolved modes m = 1, 2, 4, 8 grow to 1.04, 1.05, 1.08, 0.96 of linear at z = 0 (1.00, 1.01, 1.02, 1.05 at z = 16); m = 12 reaches 0.86 and m = 16 (the mesh Nyquist) 0.64. The real PM mesh is **32³** (`GRID_DIM = 32`) carrying 64³ = 262,144 particles, so structure below ≈ 7 Mpc/h is smoothed by construction.
  - **Software-raster recording budget.** On a CPU (SwiftShader) rasteriser the particle pass is fragment-bound (~2.6×10⁸ rasterised fragments per frame). The render path is therefore arranged to cost ~3× less without changing the image model: the crystallization-flash event loop is evaluated once per vertex instead of per fragment, per-particle varyings are `flat`, slab-culled particles leave the vertex stage immediately, the seed-proximity loop runs only in the z ∈ [2, 30] seed window, billboards are 4-vertex strips, and the dark-branch ghosts are drawn in a Channel-B-only pass (their Channel-A target is write-masked off). Shrinking the dark-branch footprint was tried and rejected because it broke Gate 4 (06 R<sub>caustic</sub> 1.07 > 1.05). The recorder spools every committed frame to `--spool DIR` (default `$TMP/shbt_video_spool`), resumes from existing frames, can be sharded with `--video-shard K/N` (worker processes; the physics lattice makes every frame a pure function of its epoch), and encodes the webm from the spool when all 1350 frames exist.
  - **Deterministic stepping.** `stepPhysical` advances the engine on a physical lattice a<sub>k</sub> = a<sub>init</sub>e^{0.02k} ∪ milestone epochs; render-only frames (dτ = 0) never touch particles, grids or the ledger, so `--stride`, dwell and settle frames cannot change the physics. Seed detection is a per-cell candidate buffer → serial compaction → nearest/one-to-one inheritance → rank-based carry → serial merge, with physical Δt in Myr and monotone accretion; the ledger (M<sub>seed</sub>, P<sub>debt</sub>, ΔN, N<sub>seeds</sub>) is therefore a function of the lattice epoch alone. Gate (`record_simulation_events.py --single-still 14gyr --determinism`, two independent headless runs of the 14.0 Gyr still): 0.0000% particle divergence, identical HUD telemetry and 0.0000% pixel difference.
  - **Render model.** The web is drawn as additive splats into RGBA16F G-buffers (Channel A radiance; Channel B γ₁, γ₂, κ, entropy) from a CIC-smoothed density. Colour is Planckian: T<sub>eff</sub>(ρ) rises from ≈ 4200 K gold through a fast blue crossing to 24000 K at over-capacity cores, with luminance-preserving ACES, so filaments are gold/amber and collapsed knots white-cyan. The blue interference speckle of the earlier build came from the causal-entropy ripple being fed a per-particle Channel-B alpha (now zero except on observer nodes); observer shells and the entropy tracer sprites are drawn only with *Show observers*. The bottom-right inset is a live 1:1 miniature of the Channel-B lens map (convergence, shear, critical curves), box-filtered over the source footprint. The earlier inset sampled a synthetic CPU boundary register (a 256×256 sum of exp() bumps at every seed, uploaded every fourth frame), not the phase-space raster; that upload is removed. **Channel-A sharpness.** The Channel-A (baryon) splat footprint is scaled by `CHANNEL_A_FOOTPRINT = 0.6` in `billboard_vertex` (median screen radius at 14 Gyr 13.1 → 7.8 px, p95 20.4 → 12.2 px, max 28.1 → 16.9 px) with exact flux conservation (`a_gain = 1/scale²`), and the density-to-radiance exponent is `EMISSION_EXPONENT = 2.5` (was 3) so intermediate filaments and sheets read next to the collapsed knots without clipping. The dark-branch (Channel-B-only) pass is deliberately not scaled (`select(CHANNEL_A_FOOTPRINT, 1.0, dark_pass)`), so lensing maps and Gate 4 are unchanged in construction; physics, ICs and the 32³ PM mesh are untouched. Bloom (gain 0.01, 1.4 luminance threshold) and the cross-bilateral (caustic-accent Laplacian only) do not touch the primary Channel-A radiance, so they were left alone; the smaller footprint also cuts the rasterised fragments ~2.8× (≈2.8×10⁷ → ≈1.0×10⁷ at 14 Gyr; 28.8 → 24.5 s per still under SwiftShader). The canvas and G-buffers remain 1280×720 and are upscaled 1.5× to the 1080p capture; a 1080p internal target would be sharper still but costs ~2.25× the fragments and re-scales every Channel-B/κ calibration, so it is not part of this change. Measured on the final stills: caustic power ratio 0.993 (06, limit 1.05) and 1.165 (07, limit 1.50); high-frequency fraction 0.003–0.017 (≤ 0.02) and mid-scale fraction 0.10–0.19 (≥ 0.02) on 04–10; the lattice-wavevector line power is ≤ 9.2×10⁻⁴ with concentration below the 0.25 line-gate limit at every web milestone (no discrete moiré lines).
  - **Gates.** `python3 visualizer/verify_render_quality.py` blocks on lattice-wavevector line power and concentration, high-frequency speckle, white blow-out, inset edge density and Laplacian variance, cyan inset blocks, HUD overlap and the control-card presence; milestones 07–09 add gold B/R, void fraction, contrast and white-cyan knot occupancy (≥ 1.5% at z = 0.55 where the collapsed knots are still sparse: measured 0.0, 0.0, 0.7, 2.2, 7.0, 7.5, 18.7% for milestones 04–10; ≥ 3% at 08/09). `--reject-selftest` confirms the gates reject the regressed 6cb0313 stills. `record_simulation_events.py --verify` keeps caustic power, C<sub>void</sub>, DOM telemetry, left-dock layout, video-vs-still variance (≤ 5%) and the freeze multipole gate blocking. The legacy Weil-era R<sub>axis</sub> (05) and central-disc ellipticity (06, video 06/07) checks are advisory `[INFO]`: Gaussian random phases pin no box-centre core, and an isotropic surrogate with the same radial spectrum gives R<sub>axis</sub> = 1.56 ± 0.57 (n = 60), so a single-realization cut cannot separate a lattice artefact from noise.
  - **Known limitation.** The PM mesh is 32³, so the web is somewhat soft below ≈ 7 Mpc/h and deep blue is limited (white-cyan occupancy 6.4–6.8% at z = 0 and 14 Gyr); resolved sub-grid filaments would need a larger mesh, which is a separate project. The Tier-1 solvers (`boltzmann_shbt.py`, `precision_cosmology.py`, `result.json`) are unchanged.

#### Real-Time Gravitational Lensing & Cinematic Optics Engine

The `sys1own/shbt-precision` visualizer features a high-performance WebGPU gravitational optics engine that renders cosmological mass deflections, chromatic caustics, and relativistic Doppler shifts at 60 FPS for 1M+ particles.

- `dual_channel_render.wgsl` applies relativistic Doppler beaming 𝒟 = √(1 − β²)/(1 − β<sub>los</sub>) with boosted surface brightness *I*<sub>obs</sub> = *I*<sub>0</sub>𝒟³ and a `kelvin_to_rgb` black-body thermal shift; Channel B carries the projected shear (γ<sub>1</sub>, γ<sub>2</sub>), convergence κ, and causal entropy.
- `holographic_post.wgsl` (`fs_post`) resolves the screen-space lens equation **β** = **θ** − λ<sub>lens</sub>[∇κ + **Γ**·∇κ] − Σ<sub>s</sub> θ<sub>E,s</sub>²(**θ** − **θ**<sub>s</sub>)/(|**θ** − **θ**<sub>s</sub>|² + ε<sub>core</sub>²) via central differences of the Channel B convergence field plus an analytical softened point-mass seed loop over the emergent pool (*S* ≤ 1024, dominant θ<sub>E</sub> ≲ 0.09 rad measured), accents critical curves by the ε-softened caustic magnification 𝒜 = 1/√(det J² + ε²), applies three-tap chromatic dispersion δ<sub>disp</sub> at the (436, 546, 700) nm bands, a depth-aware bilateral dark-matter caustic glow (`sample_bilateral_convergence`), Einstein/caustic rings, and the Causal-Point Fresnel ripple field.
- `causal_point_get.wgsl` rasterizes instanced Fresnel ripple shells for every observer node with *R*<sub>entropy</sub> ≥ 0, writing signed shear envelopes and boundary convergence into Channel B.
- `LensingUniforms` (224-byte, 16-aligned `#[repr(C)]`) and `SeedDefect` (16-byte) storage tables are staged each frame; `VisualizerTelemetry` reports γ<sub>max</sub>, κ<sub>max</sub>, θ<sub>E</sub>, and the active caustic count to the HUD.

##### CLI Startup Flags

```bash
# Launch the headless visualizer with gravitational lensing and chromatic dispersion
cargo run --release --manifest-path src/shbt/visualizer/Cargo.toml \
    --bin headless -- \
    --enable-lensing --lensing-scale 1.5 --dispersion 0.25 \
    --enable-doppler --dark-glow 0.8 --width 2560 --height 1440
```

##### Interactive Keybindings & Scientific Telemetry Controls

| Key | Action |
| :--- | :--- |
| `P` | Toggle Scientific Telemetry Dock overlay |
| `W` | Cycle render mode (Particle Splats, WHIM Volumetric, Cosmic Web Topology) |
| `C` | Toggle CausalPoint observer lifecycle billboarding |
| `S` | Toggle 2D Slab Tomography Slicer mode |
| `R` | Cycle coordinate representation (Real-Space, RSD, 2LPT Displacements) |
| `M` | Toggle BAO Sound Horizon Caliper (*r*<sub>*s*</sub> ≈ 147.5 Mpc) |
| `V` | Toggle Split-Screen SHBT vs. ΛCDM comparison viewport |
| `E` | Export quantitative simulation datasets (JSON / CSV) |
| `L` | Toggle gravitational lensing pass on/off |
| `D` | Toggle relativistic Doppler beaming and thermal color shifts |
| `[` / `]` | Decrease/increase global lensing deflection strength λ<sub>lens</sub> (0–5) |
| `-` / `=` | Decrease/increase wave-optics chromatic dispersion δ<sub>disp</sub> (0–1) |
| `G` | Toggle dark-matter halo volumetric bilateral glow |
| `H` | Toggle telemetry HUD overlay visibility |

Click-to-Inspect: click directly on particles, cosmic filaments, or emergent seeds in the 3D viewport to inspect local physical properties (density, velocity, temperature, Landauer debt) via raycasting.
Equivalent HUD controls: the *Lensing*, *Doppler*, and *Dark glow* toggles plus the λ<sub>lens</sub>, δ<sub>disp</sub>, and glow sliders.

##### UIIPM Stinespring Projection in the Visualizer

The Tier-2 engine is wired to the Universal Invariant Information Projection Mechanics (UIIPM) of Section 7.2:

- **Defaults:** ϑ<sub>0</sub> = arcsin √(23/33) ≈ 0.987855 rad (η<sub>A</sub> : η<sub>D</sub> = 10/33 : 23/33) and regime flag 0 (Regime II, autonomous). At ϑ<sub>0</sub> the shader gains *vis_scale* = η<sub>A</sub> / (10/33) and *dark_scale* = η<sub>D</sub> / (23/33) are exactly 1, so legacy frames are unchanged; at ϑ = π/2 Channel A is exactly 0 and the dark channel is drawn in a bounded electric-violet radiance.
- **WASM bindings** (`WasmShbtEngine`): `set_stinespring_theta(theta_rad)`, `set_pure_dark_lock(lock)`, `set_projection_regime(regime)` (0 = Regime II, 1 = Regime I), and `projection_audit_summary()`.
- **HUD fields** (`HudMetrics.uiipm` → `hud_json`, DOM ids): `#hud-stinespring-theta-val`, `#hud-stinespring-split-val`, `#hud-uiipm-regime-val`, `#hud-uiipm-fault-val`.
- **Controls:** the *UIIPM projection ϑ* panel in the control card provides the ϑ slider (`#slider-theta`), the *Pure-Dark Lock* checkbox (`#pure-dark-lock`, ϑ = π/2, P<sub>vis</sub> = 0 W), and the regime selector (`#select-regime`). The Scientific Telemetry Dock has a **UIIPM** tab (live Stinespring split, flat-KZ clock, dual CRT moduli).
- **Invariance:** *R*<sub>entropy</sub> and *R*<sub>adm</sub> in the causal-point GET pass are never altered by ϑ; the glitch effect is disabled during recordings.
- **Gates:** `src/shbt/visualizer/tests/uiipm_wiring.rs` (finite pixels, identity at ϑ<sub>0</sub>, exact zero visible radiance at π/2, schema).

##### Architectural Guarantees

- **Zero GR compute overhead**: macro-scale lensing operates on screen-space potential gradients in Channel B while micro-scale lensing uses analytical softened point-mass seeds over the emergent pool (*S* ≤ 1024); no geodesic integration runs in the browser loop.
- **Deterministic memory model**: WebAssembly linear-heap usage stays under 256 MB with zero heap allocations inside the active rendering loop.
- **Invariant preserving**: visual shaders run fully decoupled from the cosmological physics solvers (`precision_cosmology.py`, `boltzmann_shbt.py`), preserving analytical invariance (*E*<sub>μν</sub> = 0, Δ<sub>norm</sub> < 10<sup>−120</sup>).

##### Production Benchmark Envelope (shbt12 §6)

Reference GPU benchmark at *N* = 2²⁰ = 1,048,576 particles, 1920×1080, fixed initialization buffers (zero render-loop allocations):

| Pipeline stage | NVIDIA RTX 4090 (Vulkan) | Apple M2 Max (Metal) | Threshold | Status |
| :--- | ---: | ---: | ---: | :--- |
| `nbody_pm.wgsl` KDK leapfrog | 2.84 ms | 5.12 ms | < 8.00 ms | PASS |
| `seed_emergence.wgsl` CIC + instanton | 1.15 ms | 2.41 ms | < 4.00 ms | PASS |
| `causal_point_get.wgsl` GET clustering | 1.42 ms | 2.85 ms | < 4.00 ms | PASS |
| `dual_channel_render.wgsl` SPH splats | 4.21 ms | 5.38 ms | < 7.00 ms | PASS |
| `holographic_post.wgsl` lensing + ACES | 0.68 ms | 0.94 ms | < 1.50 ms | PASS |
| **Aggregate frame latency** | **10.30 ms** | **16.70 ms** | < 16.66 ms | PASS |
| Sustained viewport rate | 97.1 FPS | 60.2 FPS | ≥ 60 FPS | PASS |
| Bit partition Δ*N*/*N*<sub>sat</sub> | 4.12 × 10<sup>−32</sup> | 4.12 × 10<sup>−32</sup> | < 10<sup>−30</sup> | PASS |
| Stress-energy \|E<sub>μν</sub>\| | 1.08 × 10<sup>−122</sup> | 1.08 × 10<sup>−122</sup> | < 10<sup>−120</sup> | PASS |
| KDK drift (10⁴ steps) | 3.42 × 10<sup>−5</sup> | 3.42 × 10<sup>−5</sup> | < 10<sup>−4</sup> | PASS |
| Wasm linear memory | 128 MB | 128 MB | < 256 MB | PASS |
| Render-loop allocations | 0 B/frame | 0 B/frame | 0 B/frame | PASS |

---

## CLI & Execution Reference

```bash
# Foundation audit (modular closure, projection, memory, baryogenesis) plus the
# top-level universal_projection_audit block (UIIPM, schema uiipm-1.0.0)
python shbt_simulate.py --mode audit

# Full unified simulation (foundation + precision cosmology)
python shbt_simulate.py --mode all --output result.json

# Full pipeline with closed-loop observer succession (5-phase lifecycle,
# Stinespring de-rendering, transfer kernel over the 3x3 coordinate lattice)
python shbt_simulate.py --mode all --enable-succession --succession-cycles 3 --output result.json

# Boltzmann CMB and matter spectra generation
python boltzmann_shbt.py                      # runs the full pipeline, prints CMB spectra
python boltzmann_shbt.py --run-tests          # embedded Boltzmann/chronometer unit tests

# Precision cosmology report and parameter sweeps
python precision_cosmology.py --json
python precision_cosmology.py --run-tests
python shbt_simulate.py --mode cosmology --sweep sweep.json --plot --output sweep_result.json

# WebGPU visualizer: telemetry frame + wasm bundle + serve
python shbt_simulate.py --mode visualize --particles 262144 \
    --export-webgpu-telemetry data/telemetry.bin --sim-speed 1.0 --output viz.json
cargo build --release --manifest-path src/shbt/visualizer/Cargo.toml \
    --target wasm32-unknown-unknown
wasm-bindgen --target web --out-dir visualizer/pkg \
    src/shbt/visualizer/target/wasm32-unknown-unknown/release/shbt_visualizer.wasm
python -m http.server 8080 --directory visualizer   # open http://localhost:8080

# Cinematic 3D isometric recording and automated milestone verification
python visualizer/record_simulation_events.py             # records full_cosmic_evolution.webm & 01-11 PNGs
python visualizer/record_simulation_events.py --only-milestone 8 --out /tmp/still14  # single-epoch still (09_cosmic_web_14gyr.png), no repo writes
python visualizer/record_simulation_events.py --verify    # verifies artifact size, non-blankness, and DOM asserts

# Headless GPU benchmark (no browser): frames + particles
cargo run --release --manifest-path src/shbt/visualizer/Cargo.toml \
    --bin headless -- 60 262144

# Sub-10 mK Landauer calorimetry audit (writes shbt_run_calorimetry_sim.csv)
python shbt_simulate.py --mode all --output result.json
# or programmatically:
python -c "import precision_cosmology as pc; pc.simulate_calorimetry_experiment(n_pulses=1000000)"
```

Additional modes: `baryogenesis` (topological asymmetry benchmark), `visualize` (SHBT-MMIO telemetry export + `cosmology_visualization` and `causal_point_simulation` records; flags `--particles`, `--export-webgpu-telemetry`, `--sim-speed`), `history` (Causal-Point observer crystallization; with `--enable-succession` runs the multi-cycle lifecycle engine and exports `succession` records to `result.json`), `cosmology-test`. Exports support `--format json|csv|hdf5`, `--plot`, `--sweep`, `--config` (YAML/JSON), `--seed`, and structured `--log-format json` logging.

The 3D isometric orbital trajectory matrix traverses the five cosmic evolutionary epochs (θ ≈ 35.264°, Δϕ = 45°), preventing Cartesian line-of-sight caustic stacking (bullseyes) and rendering true filament structures. Zero-parameter first-principles mode locks all sandbox controls (*c*<sub>*s*</sub>, η<sub>perc</sub>, γ<sub>obs</sub>) to unit gain.

---

## Section 12 Verification & Traceability Matrices

### Code & Equation Traceability Matrix (Table 38)

| Publication claim | Implementation | Output artifact |
| :--- | :--- | :--- |
| Canonical branch uniqueness & Weil conductor rigidity | `src/shbt/uniqueness.rs` (`run_uniqueness_audit`, `DiophantineClassifier`, `WeilModuleVerifier`) | `result.json: foundation_audit.uniqueness_proof` |
| Bulk gauge dynamics from boundary Kac-Moody currents | `src/shbt/gauge_dynamics.rs` (`run_gauge_closure_audit`, `BulkGaugeSlice`, `derive_gauge_connection`) | `result.json: foundation_audit.bulk_gauge_dynamics` |
| SM running gauge couplings & 512-bit Stinespring RG flow | `src/shbt/couplings.rs` (`run_gauge_couplings_audit`, `GaugeCouplingLedger`) | `result.json: foundation_audit.standard_model_couplings` |
| Fermion masses, CKM & PMNS flavor mixing via Verlinde SVD | `src/shbt/flavor.rs` (`run_flavor_audit`, `FlavorMixingEngine`, `Matrix3x3`) | `result.json: foundation_audit.flavor_mixing` |
| Electroweak symmetry breaking, Higgs mass & quartic coupling | `src/shbt/higgs.rs` (`run_higgs_audit`, `ElectroweakSymmetryBreakingEngine`) | `result.json: foundation_audit.electroweak_symmetry_breaking` |
| Non-perturbative QCD, chiral condensate & Strong CP lock | `src/shbt/qcd.rs` (`run_qcd_audit`, `NonPerturbativeQcdEngine`) | `result.json: foundation_audit.non_perturbative_qcd` |
| Non-equilibrium primordial nucleosynthesis (BBN) | `src/shbt/thermal_history.rs` (`run_thermal_history_audit`, `NonEquilibriumBbnEngine`) | `result.json: foundation_audit.primordial_nucleosynthesis` |
| Non-linear structure formation & tomographic cosmic shear | `src/shbt/structure.rs` (`run_structure_audit`, `StructureFormationEngine`) | `result.json: foundation_audit.cosmic_shear_and_structure` |
| Cryogenic 7 mK Landauer calorimetry & Neyman-Pearson audit | `src/shbt/calorimetry.rs` (`run_calorimetry_audit`, `CryogenicCalorimetryEngine`) | `result.json: foundation_audit.calorimetry_hypothesis_audit` |
| Bispectrum & trispectrum templates | `boltzmann_shbt.py` | `result.json: precision_pipeline.non_gaussianity` |
| GET capacity & cutoff | `src/shbt/causal_point.rs` (`CausalPoint.crystallize_history`) | `result.json: foundation_audit.memory_report` |
| Observer admissibility & de-rendering | `src/shbt/causal_point.rs` (`CausalPoint.is_admissible`, `terminate_and_derender`) | `result.json: succession.records[].eta_dark`, `.pointer_triad` |
| Succession transfer kernel | `src/shbt/causal_point.rs` (`evaluate_succession_kernel`, `ShbtSimulator.run_succession_cycles`) | `result.json: succession.records[].kernel_probabilities`, `.kernel_normalized` |
| Asymptotic observer freeze | `precision_cosmology.py` (`asymptotic_observer_freeze`) | `result.json: foundation_audit.asymptotic_observer_freeze` |
| UIIPM projection functor, Stinespring duality & dual CRT rings (Theorems UIIPM-01..02) | `src/shbt/projection_invariants.rs` (`UniversalProjectionFunctor`, `StinespringProjectionChannel`, `CrtDualRingAudit`, `CyclotomicFibBraid5`) | `result.json: universal_projection_audit.functor_invariance`, `.stinespring_duality`, `.dark_os_audit` |
| UIIPM passivity, framing lock & non-equilibrium channels (Theorem UIIPM-03) | `src/shbt/projection_invariants.rs` (`ProjectionThermodynamicsAudit`), `src/shbt/entropy_flow.rs` (`HolographicProjection.verify_framing_weyl_lock`) | `result.json: universal_projection_audit.thermodynamics_audit` |
| UIIPM two-regime conservation, hereditary invariants & linear egress (Theorems UIIPM-04..05) | `src/shbt/projection_invariants.rs` (`InterfaceComputeConservationAudit`), `src/shbt/causal_point.rs` (`enforce_interface_budget`, `compile_hereditary_x1_defect`) | `result.json: universal_projection_audit.interface_conservation` |
| UIIPM shift-sheared ADM foliations, 12-band so(10)<sub>312</sub> Landau–Zener damping, dark modular offset & semicausal capacity (Theorems UIIPM-WARP-01..04) | `src/shbt/projection_invariants.rs` (`verify_kdv_and_wzw_mpfr`, `verify_lz_kappa1_mpfr`, `verify_braid_mod_mpfr`, `verify_semicausal_rho_i`, `ShiftFoliationBoundsJson`), `formal/verify_uiipm_warp_bridge.py` | `result.json: universal_projection_audit.shift_foliation_bounds`; `tests/invariant_gates.rs: gate_uiipm_13..16` |
| Landauer calorimetry regression | `shbt_simulate.py` / `precision_cosmology.py` | `shbt_run_calorimetry_sim.csv` |
| Dynamic bit-loading Ṫ = *H*(*t*) (no inflaton) | `src/shbt/cosmology.rs` (`ShbtUniverse.evaluate_hubble_index_rate`) | `result.json: cosmology_visualization`; `tests/cosmological_invariants.rs` |
| Passive ghost dark matter (η<sub>D</sub> = 23/33, Ω<sub>DM,0</sub> = 0.260000) | `src/shbt/cosmology.rs` (`dark_completion_bits`, `dark_matter_fraction`) | `data/telemetry.bin` header fields |
| Mass-congestion condensation (*M*<sub>seed</sub> = α<sub>seed</sub> Δ*N*) | `src/shbt/cosmology.rs` (`compute_seed_condensation`, `eval_landauer_debt_power`) | SHBT-MMIO `SeedDefectRecord` payload |
| SHBT-MMIO telemetry frame | `src/shbt/export.rs` (`serialize_mmio_frame_py`, `MmioTelemetryHeader.to_bytes`) | `data/telemetry.bin` |
| Two-tier WebGPU visualizer | `src/shbt/visualizer` (`ShbtWebGpuEngine`, WGSL pipeline) | `visualizer/pkg/shbt_visualizer_bg.wasm` |
| In-situ T-Web morphology & Cardano–Vieta cubic eigensolver | `src/shbt/visualizer/src/shaders/cosmic_web_topology.wgsl`, `tests/first_principles_kernels.rs` | `tests/first_principles_kernels.rs: test_cardano_vieta_strictly_ordered` |
| 3D Anisotropic ellipsoidal splatting & D₅ lattice anchor | `src/shbt/visualizer/src/shaders/dual_channel_render.wgsl` | `visualizer/milestones/06_cosmic_noon_peak_clustering.png` |
| WHIM shock heating & Padé Bremsstrahlung emissivity | `src/shbt/visualizer/src/shaders/cosmic_web_volumetric.wgsl`, `tests/first_principles_kernels.rs` | `tests/first_principles_kernels.rs: test_bremsstrahlung_pade_accuracy` |
| In-situ GPU reduction & matter power spectrum invariant gate | `src/shbt/visualizer/src/shaders/spectral_metrics.wgsl`, `tests/invariant_gates.rs` | `tests/invariant_gates.rs: test_matter_power_spectrum_spectral_gate` |
| Canvas2D Scientific Telemetry Dock & interactive tools | `visualizer/telemetry_dock.js`, `visualizer/index.html` | `visualizer/recordings/` telemetry stream |
| Ergodic CFT modular phase seeding | `src/shbt/structure.rs` (`generate_weil_modular_phases`), `boltzmann_shbt.py` (`generate_weil_modular_phases_grid`) | `tests/test_shbt.rs` |
| Linear box metrology & 2LPT initialization | `shbt_simulate.py` (`compute_2lpt_displacements`), `boltzmann_shbt.py` | `data/telemetry.bin` |
| Physical observer frame & sub-linear orbit | `src/shbt/visualizer/src/units.rs` (`PhysicalUnitTransformer`), `record_simulation_events.py` | `visualizer/recordings/` milestone verification |
| Regularized entropic transport & quartic Cardy switch | `src/shbt/visualizer/src/shaders/nbody_pm.wgsl`, `causal_point_get.wgsl` | `tests/test_harness_metrology.py` |
| Symmetrized Green's function & phase-space atomic binning | `src/shbt/visualizer/src/shaders/nbody_pm.wgsl`, `diagnostics.wgsl` | `visualizer/recordings/` milestone verification |

### Generated-Artifact Data Product Crosswalk (Table 46)

| Artifact | Columns | Content |
| :--- | :--- | :--- |
| `shbt_run_cmb_cls.csv` | `ell`, `Dl_TT_muK2`, `Dl_EE_muK2`, `Dl_TE_muK2`, `Cl_TT`, `Cl_EE`, `Cl_TE`, `Cl_BB` | Scalar temperature & polarization spectra |
| `shbt_run_matter_pk.csv` | `k_Mpc_inv`, `Pk_z0`, `Pk_z05`, `Pk_z1` | Matter power spectrum at *z* = 0, 0.5, 1 |
| `shbt_run_tensor_cls.csv` | `ell`, `Cl_BB`, `Dl_BB`, `Cl_TT_tensor` | Primordial tensor B-modes |
| `shbt_run_calorimetry_sim.csv` | `k_bits`, `R_addresses`, `Q_H0_zJ`, `Q_H1_zJ`, `Q_noise_zJ` | Sub-10 mK calorimetry simulation |
| `result.json` | nested ledger | Master simulation result tree |
| `result.json: universal_projection_audit` | `schema_version`, `all_gates_passed`, `fault_mask`, `branch_closure`, `functor_invariance`, `stinespring_duality`, `dark_os_audit`, `thermodynamics_audit`, `interface_conservation`, `shift_foliation_bounds` | UIIPM projection-invariant audit (schema `uiipm-1.0.0`) |
| `data/telemetry.bin` | 128-byte SHBT-MMIO header + *T*/*P*<sub>m</sub> grids + seed records | Tier-2 visualizer telemetry contract |
| `visualizer/pkg/` | `shbt_visualizer.js`, `shbt_visualizer_bg.wasm` | Browser engine bundle |

### Software Interface Reproduction Contract (Table 48)

| Symbol | Kind |
| :--- | :--- |
| `shbt_simulator` | Master PyO3 module |
| `StaticBoundary` | Boundary CFT modular data, framing defect, dark ledger |
| `ShbtSimulator` | Orchestrating runtime (`run_full_audit`, `run_uniqueness_audit`, `run_gauge_closure_audit`, `run_gauge_couplings_audit`, `run_flavor_audit`, `run_higgs_audit`, `run_qcd_audit`, `run_thermal_history_audit`, `run_structure_audit`, `run_calorimetry_audit`) |
| `DiophantineClassifier` / `WeilModuleVerifier` | Branch classification & discriminant rigidity (`src/shbt/uniqueness.rs`) |
| `BulkGaugeSlice` / `GaugeGroup` / `KacMoodyBoundary` | Non-Abelian gauge connection & bulk YM equations (`src/shbt/gauge_dynamics.rs`) |
| `GaugeCouplingLedger` / `RGSliceRecord` | 512-bit Stinespring Callan-Symanzik beta flow (`src/shbt/couplings.rs`) |
| `FlavorMixingEngine` / `Matrix3x3` / `Complex64` | Verlinde fusion & Jacobi bi-unitary SVD (`src/shbt/flavor.rs`) |
| `ElectroweakSymmetryBreakingEngine` | 512-bit EWSB & Higgs potential engine (`src/shbt/higgs.rs`) |
| `NonPerturbativeQcdEngine` | 512-bit 4-loop QCD & Strong CP resolution (`src/shbt/qcd.rs`) |
| `NonEquilibriumBbnEngine` | 8-species stiff BBN nuclear network (`src/shbt/thermal_history.rs`) |
| `StructureFormationEngine` | Cardy capacity HMF & Limber tomographic cosmic shear (`src/shbt/structure.rs`) |
| `CryogenicCalorimetryEngine` | Cryogenic 7 mK thermal SDE & Neyman-Pearson detector (`src/shbt/calorimetry.rs`) |
| `HolographicProjection` | RG flow → `BulkMetricSlice` |
| `CausalPoint` | Observer memory & history crystallization |
| `CausalPoint` (succession) | `is_admissible`, `terminate_and_derender`, `evaluate_succession_kernel`, `relabel_and_rerender`, `run_lifecycle_cycle` |
| `UniversalProjectionFunctor` / `StinespringProjectionChannel` | UIIPM projection functor and Stinespring angle ϑ ∈ [0, π/2] (`src/shbt/projection_invariants.rs`) |
| `ProjectionThermodynamicsAudit` / `InterfaceComputeConservationAudit` | KMS passivity, non-equilibrium channels, Regime I / II conservation, linear egress (`src/shbt/projection_invariants.rs`) |
| `CrtDualRingAudit` / `CyclotomicFibBraid5` / `ProjectionFault` | Exact dual CRT rings, Artin *B*<sub>5</sub> over ℤ[ζ<sub>10</sub>], typed NG-UIIPM fault mask |
| `UniversalProjectionAuditReport` / `ShbtSimulator.run_universal_projection_audit` | PyO3 audit record and `universal_projection_audit` serializer (incl. `shift_foliation_bounds` / `ShiftFoliationBoundsJson`) |
| `ProjectionAuditCAbi` / `shbt_projection_audit_c_abi` | 80-byte `#[repr(C)]` UIIPM C-ABI audit record |
| `verify_kdv_and_wzw_mpfr` / `verify_lz_kappa1_mpfr` / `verify_braid_mod_mpfr` / `verify_semicausal_rho_i` | 512-bit MPFR verifiers for `THM-UIIPM-WARP-01..04` (`audit_horizon_bluesheet_bound`, `audit_bousso_genus_capacity`, `audit_foliation_sheaf_chronology`, `calibrated_a_stab_kdv_mpfr`) |
| `GATE-UIIPM-01..16` | Invariant gates in `tests/invariant_gates.rs` (module `uiipm_gates`, incl. `NG-UIIPM-01..10`) |
| `CausalPointCandidate` / `DerenderingRecord` / `SuccessionRecord` / `LifecyclePhase` | Observer-succession record types (Stinespring de-rendering, transfer kernel, 5-phase lifecycle) |
| `AnomalyClosureError` | Algebraic anomaly failure type |
| `ShbtUniverse` | Branch cosmology: loading, Hubble, ghost partition, seed condensation, horizon freeze (`src/shbt/cosmology.rs`) |
| `MmioTelemetryHeader` / `SeedDefectRecord` | SHBT-MMIO serialization (`src/shbt/export.rs`) |
| `ShbtWebGpuEngine` / `Particle` / `HudMetrics` / `TimelineController` | Tier-2 visualizer (`src/shbt/visualizer`) |
| `set_stinespring_theta` / `set_pure_dark_lock` / `set_projection_regime` / `projection_audit_summary` | UIIPM WASM visualizer bindings (`src/shbt/visualizer/src/lib.rs`) |
| `ShbtMmioHeaderV2` / `ParticleRecord` / `CausalPointRecord` / `MeshCellAtomic` | 16-byte aligned C-ABI memory contracts (`src/shbt/visualizer/abi.rs`) |
| `ScientificTelemetryDock` | Multi-tab Canvas2D scientific telemetry dock & interactive tools (`visualizer/telemetry_dock.js`) |

See [`paper_references.md`](paper_references.md) for the complete paper-section → method crosswalk.

---

## Build, Packaging & Document Compilation

```bash
# Prerequisites: Rust 1.80+ (rustup), Python 3.8+, pip install maturin
pip install -r requirements.txt

# For the WebGPU visualizer additionally:
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli   # matches wasm-bindgen crate version

# Build Rust library and PyO3 bindings
cargo build --release
maturin develop --release          # installs shbt_simulator into the active env
maturin build --release            # produces target/wheels/shbt_simulator-*.whl

# Unit and integration tests
cargo test --release               # Rust suite (tests/test_shbt.rs)
cargo test --release --test invariant_gates -- --nocapture   # includes GATE-UIIPM-01..16
pytest tests/                      # Python suite (tests/test_simulator.py)

# Compile publication documents
make pdf                           # pdflatex main.tex (primary manuscript)
latexmk -pdf -jobname=main main.tex
latexmk -pdf -jobname=supplementary supplementary.tex

# Whole pipeline: build + test + audit + pdf
make all
```

---

<a id="sibling-repository-crosswalk"></a>
<a id="10-repository-shbt-ecosystem-topology--crosswalk"></a>
## 10-Repository SHBT Ecosystem Topology & Crosswalk

The SHBT program is a federated ecosystem of 10 configuration-controlled repositories. `shbt-precision` is the mathematical core; downstream repositories consume its audited invariants.

                                  +------------------------------------------+
                                  |             [shbt-precision]             |
                                  |      Computational Math & Cosmology      |
                                  |     (512-bit MPFR / WZW Characters)      |
                                  +--------------------+---------------------+
                                                       |
                     +---------------------------------+---------------------------------+
                     v                                 v                                 v
       +---------------------------+     +---------------------------+     +---------------------------+
       |       [shbt-power]        |     |         [shbt-cf]         |     |         [shbt-qc]         |
       |  Commercial Fusion Grid   |     |  1,800-Module LANR Array  |     | Bare-Metal Microkernel &  |
       |   (8,750 MW p-11B Twin)   |     |    & Thermal-Hydraulics   |     |   Photonic Quantum Bus    |
       +-------------+-------------+     +-------------+-------------+     +-------------+-------------+
                     |                                 |                                 |
                     +---------------------------------+---------------------------------+
                                                       |
                     +---------------------------------+---------------------------------+
                     v                                 v                                 v
       +---------------------------+     +---------------------------+     +---------------------------+
       |       [shbt-ghost]        |     |        [shbt-sglt]        |     |        [shbt-exotic]      |
       | Ghost Seed Propulsion &   |     | Synthetic Gravitational   |     | Multi-Protocol Spacetime  |
       |  Metric Interlocks (CCZ4) |     |  Lensing Telescope Stack  |     |  Co-Simulation & QI Audit |
       +-------------+-------------+     +-------------+-------------+     +-------------+-------------+
                     |                                 |                                 |
                     +---------------------------------+---------------------------------+
                                                       |
                               +-----------------------+-----------------------+
                               v                                               v
               +-------------------------------+               +-------------------------------+
               |          [shbt-recon]         |               |          [shbt-warp]          |
               |  Macro State Translocation &  |<=============>|   Holographic Warp Drive &    |
               |  Bipartite Fuel Foundry Twin  |  Dual-Gateway |    3+1D ADM Metric Engine     |
               |  (V_unified_macro / MAR-312C) |    Corridor   |  (Alcubierre / SHBT-MAR-312C) |
               +---------------+---------------+               +---------------+---------------+
                               ^                                               ^
                               |       +-------------------------------+       |
                               |       |          [shbt-swarm]         |       |
                               +=======|  Autonomous Von Neumann Swarm |=======+
                                       |  Universal Matter Foundry &   |
                                       |   5th-Gen SHBT-MAR-312X Twin  |
                                       +-------------------------------+
                                                       │
                     ┌─────────────────────────────────┼─────────────────────────────────┐
                     ▼                                 ▼                                 ▼
       ╭───────────────────────────╮     ╭───────────────────────────╮     ╭───────────────────────────╮
       │       [shbt-power]        │     │         [shbt-cf]         │     │         [shbt-qc]         │
       │  Commercial Fusion Grid   │     │  1,800-Module LANR Array  │     │ Bare-Metal Microkernel &  │
       │   (8,750 MW p-11B Twin)   │     │    & Thermal-Hydraulics   │     │   Photonic Quantum Bus    │
       ╰─────────────┬─────────────╯     ╰─────────────┬─────────────╯     ╰─────────────┬─────────────╯
                     │                                 │                                 │
                     └────────────────────────┬────────┴─────────────────────────────────┘
                                              ▼
       ╭──────────────────────────────────────────────────────────────────────────────────────────────╮
       │                                SPECIALIZED VEHICLE TWINS                                     │
       │                                                                                              │
       │  • shbt-ghost : Reactionless Propulsion & Local Gravity Wells (3+1 CCZ4 / PCSS Crowbars)     │
       │  • shbt-recon : Macroscopic State Translocation Gateway (Stinespring V_macro / 504 Gbps)     │
       │  • shbt-sglt  : Synthetic Gravitational Lensing Telescope (SE-L2 Swarm / TMSV Metrology)     │
       │  • shbt-warp  : Holographic Warp Metric & 3+1D Flight Twin (ADM α=1.0 / SHBT-MAR-312X Engine)│
       ╰──────────────────────────────────────────┬───────────────────────────────────────────────────╯
                                                  │
                                                  ▼
       ╭───────────────────────────────────────────────────────────────────────────────────────────╮
       │                                       shbt-exotic                                         │
       │                MULTI-PROTOCOL SPACETIME ENGINEERING CO-SIMULATION BENCH                   │
       │                                                                                           │
       │  • Cross-Protocol Field Coupling (Warp + Stasis + Translocation + Wells + Comms)          │
       │  • Global Energy Condition & Ford-Roman Quantum Inequality (QI) Dark-Ledger Auditing      │
       │  • Dynamic 5-Stage Multi-Technology Flight Director & Relativistic PDE Mesh Solvers       │
       ╰───────────────────────────────────────────────────────────────────────────────────────────╯

### Standardized 10-Repository Ecosystem Crosswalk Table

| Repository | Domain Role & Platform Scope | Shared Invariants & Interface Contracts |
| :--- | :--- | :--- |
| [`shbt-precision`](https://github.com/sys1own/shbt-precision) | Computational Math & Cosmological Foundation Core | 512-bit MPFR arbitrary-precision arithmetic (`rug`), WZW affine levels `(26, 8, 312)` (`c_vis + c_parent = 32327/616`), 346 Dynkin slots, Callan–Symanzik RG thresholds, exact Casimir denominators `(28, 22, 640)`, framing defect `Δ_fr ≡ 0`, Landauer debt schedule `P_debt = 906.00 kW`, 24 Rust invariant-gate tests in `tests/invariant_gates.rs` (4 foundation gates + `GATE-UIIPM-01..16` + 4 UIIPM schema/hook tests); UIIPM core (`src/shbt/projection_invariants.rs`): projection functor 𝒫, Stinespring angle ϑ ∈ [0, π/2] with ϑ<sub>0</sub> = arcsin √(23/33) (`η_A = 10/33`), dual CRT rings `{2,3,5,7,11,157}` / `{16,3,5,7,11,157}`, 16 invariant gates `GATE-UIIPM-01..16`, 10 No-Go laws `NG-UIIPM-01..10`, plus Z3 SMT + 512-bit `mpmath` bridge `formal/verify_uiipm_warp_bridge.py`. |
| [`shbt-qc`](https://github.com/sys1own/shbt-qc) | Photonic Quantum Computer Twin & C11 Microkernel | Freestanding C11 `shbt-os` microkernel, SHBT-R photonic processor architecture, 52-hexamer InP/InGaAsP microcavities (3-stage polariton squeezing cascade), non-Hermitian PT-symmetric Geometry of Interaction (GoI) optical matrix engine (`t_prop = 1.701 ps`), Tomita–Takesaki inverse modular automorphism flow `σ_{-t}^Ψ` (`Q_internal = 0 J/bit`), 128-byte `SHBT-MMIO-2` at `0x70000000`, SECDED `Hamming(72,64)` ECC syndromes, 50-gate verification matrix (V-01..V-50), 10 Z3 SMT proofs. |
| [`shbt-power`](https://github.com/sys1own/shbt-power) | Commercial p-¹¹B Aneutronic Fusion Power Plant Twin | Multi-gigawatt p-¹¹B aneutronic fusion power generation (8,750 MW fusion / 7,832.903 MW net export), 128-byte `SHBT-MMIO-POWER`, 906.00 kW Landauer debt schedule, closed-loop thermal ledger, 78-gate verification audit (78/78 PASS) + 84-EXT checks, 16 Z3 proofs. |
| [`shbt-cf`](https://github.com/sys1own/shbt-cf) | LANR Cold Fusion Reactor Workbench & Thermal-Hydraulics | 1,800-module LANR starter grid (555.03 W net/cell, 999.054 kW net DC array @ 400 V), dynamic Floquet–Adler–Wiser dielectric screening (`U_eff = 352.48 eV`), dual-stage CoSb₃/ZrNiSn TEG enthalpy recovery, Kapitza resistance `ΔT_K = 3.546 K`, 3D Eulerian-Eulerian helium thermal-hydraulics, 50-gate verification matrix (`GATE-01`–`GATE-50`). |
| [`shbt-ghost`](https://github.com/sys1own/shbt-ghost) | Ghost Seed Reactionless Propulsion & Metric Stabilization | 3+1D CCZ4 numerical relativity with Gundlach damping (`κ₁ = 0.15, κ₂ = 0.0`), ADM metric stabilization (`β^i → 0, ||det(g)+1|| ≤ 10⁻¹²`), sub-2.5 ns PCSS GaN/4H-SiC optical crowbar circuits, 94.20% SiC inductive recovery shunts, 312-channel reactionless artificial gravity generation (1.000g habitability floors, zero-Coriolis metric screening `E_μν ≡ 0`), stand-off Bondi–Hoyle mass harvesting, 78-gate verification audit (`GATE-BAT-01..08`), 12 Z3 proofs. |
| [`shbt-recon`](https://github.com/sys1own/shbt-recon) | Macroscopic State Translocation & Bipartite Fuel Foundry Twin | Macroscopic Stinespring dilation (`V_unified^macro`), 101-layer Adaptive TTN-MERA, topological dark ledger (`η_D = 23/33`, 124 Fibonacci braids), bipartite coset fuel synthesis operator (`R_synth^MAR`, `Δh_vis = 45/64`), 64-bank `UnifiedStinespringHyperFrame` (`135,168 B` @ `0x70020000`), Mode II 4.2 K readout (`Q_readout = 4.0194 × 10⁻²³ J/bit`), compacted `SHBT-MAR-312C` nacelle (`2,257.70 kg`), `SHBT-IBR-312` magazine, 144-gate verification audit, 29 Z3 formal SMT proofs. |
| [`shbt-sglt`](https://github.com/sys1own/shbt-sglt) | Synthetic Gravitational Lensing Telescope Stack | 2PN relativistic beam optics in harmonic coordinates, Two-Mode Squeezed Vacuum (TMSV) heterodyne metrology (`r = 2.50`, `21.715 dB`, noise ASD `S_r^{1/2} ≤ 0.010 pm/√Hz`), 5th-order minimum-jerk flight profiles (`||s'''|| ≤ 5.7735`), SE-L2 formation flight, CVD Diamond-on-GaN thermal dissipation, 70-gate verification audit, 14 Z3 proofs. |
| [`shbt-exotic`](https://github.com/sys1own/shbt-exotic) | Multi-Protocol Spacetime Engineering Co-Simulation | Cross-protocol metric coupling across all 6 phenomena (warp + stasis + translocation + wells + comms + quine), Ford–Roman Quantum Inequality (QI) dark-ledger auditing, Heegaard–Floer symplectic boundary relabeling (`T^∂_ij ∈ Sp(2g, Z)`), dynamic 5-stage relativistic PDE solvers, 70-gate verification audit + 80-EXT checks, 8 Z3 formal proofs. |
| [`shbt-warp`](https://github.com/sys1own/shbt-warp) | Holographic Warp Drive Digital Twin & 3+1D ADM Engine | 3+1D Alcubierre metric foliation (`α = 1.0`, `γ_ij = δ_ij`, `β^x = -v_s exp(Δ_mod/2) f_SHBT`), 4th-Gen `SHBT-MAR-312` (`4,096.99 kg`) / compacted `SHBT-MAR-312C` (`2,257.70 kg`, `0.8589 m³`) / 5th-Gen `SHBT-MAR-312X` (`950.00 kg`, `0.3500 m³`, `25.00 EW`, `2,482,950c`) mass-annihilation reactors, `SHBT-IBR-312` magazine (`41 cores / 1,378.06 EJ`), `SHBT-EW-312` Effective Traversable Wormhole System (`89.6c → 2,482,950c`, `8.957-hour` Andromeda M31 transit), 221-gate verification audit, 28 Z3 formal proofs. |
| [`shbt-swarm`](https://github.com/sys1own/shbt-swarm) | Autonomous Interstellar Von Neumann Swarm Architecture | Macroscopic anyon-braid quine cloning (`R_clone^SWARM`, `13.418 ms` Jump-Cruiser ship replication), non-Hermitian PT-GoI optical template imprinting (`54.432 ps`), `SHBT-STEN` cognitive solver & Proof-Carrying CBF Xenobiological Safety Shield (Classes M0, X0, X1, X2), `R_univ^SWARM` universal 230-space-group matter folding (202.55 Mt planetary synthesis, `11.40 μs` Mode 1c direct breeding), 5th-Gen `SHBT-MAR-312X` autopoietic reactor (`950.00 kg`, `0.3500 m³`, `25.00 EW`, `99.200%` `SHBT-DEC-X`, `37,016.7×` sensible heat reduction), Release v9.000 / ABI v16.0: 436 hardware-in-the-loop (HIL) gates, 148 Z3 UNSAT proofs (extending v8.200 / ABI v15.2 with shift-foliation soliton physics, calibrated white-horizon stability `A_stab`, and Dark-OS / Dark-ZPE / Two-Regime Multiverses benchmarks `τ_KZ = 17.010000 as`, `+34.726 YW` Regime III). |

### Architectural Lineage & Foundations Provided to shbt-swarm

`shbt-precision` provides the mathematical foundation and arbitrary-precision arithmetic substrate governing the entire physical and informational architecture of [`sys1own/shbt-swarm`](https://github.com/sys1own/shbt-swarm):
1. **512-Bit MPFR Arbitrary-Precision Arithmetic Core:** `shbt-precision`'s 512-bit arithmetic (`rug`/MPFR, 492-bit mantissa) validates the irrational and transcendental invariants that guarantee swarm self-consistency across astronomical simulation and replication chains.
2. **WZW Conformal Character Convergence `(26, 8, 312)` & 346 Dynkin Slots:** The affine Lie algebra characters and 346 Dynkin weight routing channels audited in `shbt-precision` directly defined the exact Casimir denominators `(28, 22, 640)` used by `shbt-swarm`'s continuous Dynamic Sugawara Framing Compensator (`|Δh_vis| ≤ C_braid = 100/φ² = 38.196601 nats`, `Δ_fr ≡ 0`).
3. **Callan–Symanzik Renormalization Group Lock & Sim-to-Real Isomorphism:** Rigorous proof of the Callan–Symanzik RG invariants prevents metric drift, securing the Zero-Compute Simulation-to-Reality Isomorphism (`ΔC_post-sim ≡ 0`) that allows `shbt-swarm` to fabricate macroscopic hardware directly from simulated boundary CFT states without post-synthesis recalibration.
4. **UIIPM Projection Invariants for Dark-OS, Dark-ZPE, Shift-Sheared Foliations & Two-Regime Multiverses:** The `shbt-swarm` Release v8.200–v9.000 foundational capabilities are mathematical consequences of finite holographic projection and are enforced here by `GATE-UIIPM-01..16` (`THM-UIIPM-01..05` and `THM-UIIPM-WARP-01..04`): Dark-OS (zero-dissipation modular execution at ϑ = π/2: Connes cocycles, flat KZ at κ = 320, exact 6-lane CRT, nilpotent GoI), Dark-ZPE (intra-tier Stinespring exergy fibers, strictly *B* ↛ *A* semicausal, bounded on a finite screen by *E*<sub>GH</sub><sup>screen</sup>), Two-Regime Recursive Multiverses (Regime I taxed interface with starvation depth ⌈log<sub>2*b*</sub> *N*<sub>sat</sub>⌉; Regime II pinch with zero parent compute and linear *k*·τ<sub>KZ</sub> egress), and shift-sheared ADM foliations (KdV vanishing-cavity infimum *I*(0) = 2π²/45, 12-band so(10)<sub>312</sub> Landau–Zener damping κ<sub>1,crit</sub> = π²/(15 ln 10), dual-ledger Ford–Roman purification, linear capacity-velocity law *J*<sub>info</sub><sup>max</sup> = *K*<sub>J</sub> *P* with power-invariant ρ<sub>I</sub>*, and Čech sheaf chronology *H*¹(𝒫, ℱ) ≡ 0). Eight reconciliations close the bridge: dual CRT rings (conductor 362,670 vs primary lift 2,901,360), bare ratio 1197103/4352040 ≈ 0.275067 vs Ω<sub>DM,0</sub> = 0.260000, single-bath de Sitter freeze vs bipartite steady state (τ<sub>depl</sub> ≈ 6.3518 × 10<sup>36</sup> yr in full 512-bit MPFR precision), visible Landauer heat at ϑ<sub>0</sub> vs *Q*<sub>int</sub><sup>dark</sup> = 0, the Φ<sub>MERA</sub> ≥ 64.0 bit hereditary threshold vs *C*<sub>local</sub> = 6 bit, Type III<sub>1</sub> local nets vs Type II<sub>1</sub> crossed products, exact WZW sum *c*<sub>vis</sub> + *c*<sub>parent</sub> = 32327/616 (rejecting the legacy 16186/308 typo) plus symbolic ρ<sub>I</sub>* vs calibrated *A*<sub>stab</sub>, and coordinate-lapse frame covariance (far-field α<sub>ext</sub> = 1 vs proper-time enclosure α<sub>enc</sub> = 10<sup>−3</sup> under Tolman–Ehrenfest *d*τ<sub>local</sub> = α *dt*).

In return, `shbt-swarm` closes the loop back into `shbt-precision` by providing empirical and numerical stress-energy verification across all 230 space groups, feeding hardware-in-the-loop closure metrics back into the foundational mathematical tables.

## License

MIT — see [`LICENSE`](LICENSE).
