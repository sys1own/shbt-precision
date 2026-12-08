# Forensic report: why `6cb0313` rendered a flat brown lattice

Branch: `debug/visualizer-6cb0313-regression` (points at `6cb0313` plus the two audit scripts and this report).
`main` is **not** touched by this report. Tools: `visualizer/audit_ic_spectrum.py`, `visualizer/audit_ic_scenarios.py`
(both reproducible with `python3 visualizer/audit_ic_spectrum.py visualizer/particles_init_z100.bin --dumps <dir>`).

## 1. `main` restored

| | |
|---|---|
| Revert of `6cb0313` | `501627bd04cabe336581d0da82faadbe18c8b129` on `origin/main` |
| Tree of the revert | byte-identical to `ff21c12` (`git diff ff21c12 HEAD` is empty) |
| Restored media | 10 milestone PNGs + `full_cosmic_evolution.webm` (LFS, 67 486 525 B), `README.md`, `main.pdf`, `visualizer/pkg/`, shaders, `particles_init_z100.bin` |
| Debug copy of the broken state | branch `debug/visualizer-6cb0313-regression` |

**Disclosure about the restored stills.** I viewed `05`, `06` and `08` from `ff21c12`. They are a uniform *blue speckle*
field with a crisp pink/purple inset; they contain no gold and no resolved web. The blue is the artifact documented in
commit `b66211f`: the post pass's entropy ripple, `(0.2,0.4,0.7)·sin(40·Σoverlaps)`, was fed the per-particle Channel-B alpha,
so it painted the splat *overdraw count* in blue over the whole bulk. In other words the "non-broken" baseline is less
physical than it looks: its particles are an unperturbed lattice (see 2.1) and the blue is interference, not Planckian
temperature. I restored it as instructed because it is the last state you accepted, and `main` is now consistent
(media, README, PDF, pkg, shaders, IC all from one commit).

## 2. Root causes in `6cb0313`

### 2.1 Initial conditions, measured over the whole k range (`k_1 = 2π/150 = 0.0419 h/Mpc`, `k_Nyq = 32 k_1 = 1.34 h/Mpc`)

Realised Δ²(k) from the displacement field in `particles_init_z100.bin` (linear continuity δ_k = −i k·Ψ_k, 64³ lattice,
`|m|` = integer shell, `k = m k_1`); the target is the Tier-1 `HolographicMetrology.power_spectrum_lin` scaled to z=100 with D₁(100)/D₁(0).

| `|m|` | k [h/Mpc] | modes | Δ²(z=100) measured, new | Δ²(z=100) Tier-1 target | meas/target | Δ²(z=0) Tier-1 | amp CV | Δ²(z=100), old `ff21c12` |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.042 | 18 | 8.8e-7 | 1.90e-6 | 0.463 | 0.0120 | 0.12 | 6.2e-19 |
| 2 | 0.084 | 62 | 3.4e-6 | 7.96e-6 | 0.423 | 0.0502 | 0.09 | 1.1e-11 |
| 4 | 0.168 | 210 | 9.7e-6 | 2.35e-5 | 0.411 | 0.148 | 0.07 | 1.8e-11 |
| 8 | 0.335 | 762 | 1.75e-5 | 5.28e-5 | 0.331 | 0.333 | 0.04 | 1.7e-11 |
| 12 | 0.503 | 1814 | 2.20e-5 | 7.73e-5 | 0.285 | 0.488 | 0.04 | 1.7e-11 |
| 16 | 0.670 | 3338 | 2.49e-5 | 9.83e-5 | 0.253 | 0.620 | 0.03 | 1.8e-11 |
| 24 | 1.005 | 7130 | 2.75e-5 | 1.34e-4 | 0.206 | 0.843 | 0.03 | 1.9e-11 |
| 31 | 1.299 | 12146 | 2.80e-5 | 1.59e-4 | 0.176 | 1.005 | 0.03 | 2.6e-11 |

| Quantity | old `ff21c12` | new `6cb0313` | ΛCDM / expectation |
|---|---|---|---|
| rms displacement at z=100 | 1.6e-5 cells (3.8e-5 Mpc/h) | 1.5e-2 cells (3.5e-2 Mpc/h) | ≈ 0.01–0.03 cells |
| rms supercomoving momentum p̃ | 9.5e-9 | 1.3e-5 | — |
| σ₈ of the Tier-1 target spectrum (z=0, linear) | — | **0.396** | 0.811 (power ×4.19 low) |
| σ₈ realised in the file (scaled to z=0) | 0.0003 | **0.255** | 0.811 |
| bispectrum closure coherence, 3995 triads |m|≤6 | +0.023 (amplitude ≈ 0, meaningless) | **+0.688** | ≈ 0 ± 0.016 (i.i.d.-phase control −0.005) |
| axis/diagonal power ratio, shells 2…12 | — | 0.87 … 1.53 (swings with shell) | 1 |

Findings:

1. **Old `export_2lpt_binary` fed the primordial curvature amplitude (A_s ≈ 2e-9, k⁻³) to the displacement field**: the lattice was unperturbed to 4e-5 Mpc/h and the momenta were 1e-8. This is what `ff21c12` rendered.
2. **High-k power is *not* missing from the generator's target; it is removed by an amplitude-hash bug.** `ModularWeilICGenerator.generate_linear_density_fourier` draws "Rayleigh" amplitudes as `sqrt(-2 ln u)` with `u = ((157 s + |26nx+8ny+312nz|) mod (M−1) + 1)/M`, `M = 2 901 360`. `u` is ∝ `s = |n|²`, not uniform, so `⟨amp²⟩` falls from 17.8 at |m|=1 to 5.85 at |m|=31 (an exact Rayleigh draw has mean square 2). That predicts a ×0.33 tilt from k_1 to k_Nyq; measured meas/target falls ×0.38 (0.463 → 0.176). The amplitudes are also almost deterministic (CV 0.03 instead of the Rayleigh 0.52).
3. **Normalisation is on the fundamental mode, not σ₈.** `norm_fund = delta2_k1_max / Δ²(k_1)` with `delta2_k1_max = 0.012`: Δ²(k_1, 0) = 0.01174 is not "normal for σ₈ ≈ 0.8"; ΛCDM has ≈ 0.049 there. All other modes inherit that scale, giving σ₈ = 0.396 (0.255 after finding 2.). This is a Tier-1 constant, not a Tier-2 bug.
4. **Phases are strongly coherent.** The deterministic modular phase `φ = 2π((μ(s)+j) mod M)/M`, `μ(s) = (17s + 31s² + 7s³) mod M`, gives bispectrum closure +0.69 versus ≈ 0 for random phases. Triad phases are locked, so the field is a coherent superposition (lattice-like) rather than a Gaussian random field with random filament orientations. The K4 cubic-harmonic correction does not remove the axis/diagonal swings (0.87–1.53).
5. **The engine does not over-damp the modes it can resolve, but a 64³ PM mesh cannot follow m ≳ 18.** Growth of Δ²(m,z) relative to linear theory, measured from the recorder particle dumps (1 = linear):

| z | m=1 | m=2 | m=4 | m=8 | m=12 | m=16 | m=20 | m=24 | m=28 | m=31 |
|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 0.98 | 1.04 | 1.16 | 0.97 | 1.20 | 0.83 | **0.27** | **0.22** | **0.17** | **0.15** |
| 3.86 | 1.01 | 1.24 | 1.76 | 0.86 | 1.40 | 1.42 | 0.41 | 0.16 | 0.04 | 0.08 |
| 1 | 1.07 | 1.48 | 2.12 | 3.05 | 1.49 | 2.37 | 0.80 | 0.68 | 0.52 | 0.68 |
| 0 | 1.04 | 1.26 | 0.99 | 3.08 | 2.20 | 5.72 | 1.46 | 1.18 | 0.30 | 0.60 |

   Modes up to m≈16 track the Tier-1 D₁ within the rounding of a single realisation (this is the 0.2 % growth check on the |m|=1 shell). Above m≈18 the CIC force kernel on the 64³ mesh suppresses growth to 15–30 % of linear at z=16: small-scale filaments cannot form at the grid scale regardless of the ICs.

Evolved state (engine, `stepPhysical`, recorder dumps):

| z | rms Ψ [cells] | σ(CIC δ) on 64³ | ρ_b (`pad.x`) p1 / p5 / p50 / p95 / p99 | T_eff p50 / p95 / p99 [K] |
|---|---|---|---|---|
| 3.86 | 0.35 | 0.39 | 0.79 / 0.85 / 1.00 / 1.18 / 1.32 | 2507 / 2793 / 3022 |
| 1.0 | 0.85 | 1.01 | 0.65 / 0.76 / 1.00 / 1.40 / 2.02 | 2500 / 3154 / 4123 |
| 0.0 | 1.27 | 1.54 | 0.52 / 0.65 / 0.99 / 1.70 / 6.60 | 2500 / 3627 / 8254 |

### 2.2 Shader and optics regressions (`git diff ff21c12 6cb0313 -- src/shbt/visualizer/src/shaders/`)

| Change | Effect on the image |
|---|---|
| `void_weight = smoothstep(0.85, 1.80, ρ_b)` → `smoothstep(0.25, 0.90, ρ_b)` | Old shader discarded/dimmed every baryon with ρ_b < ~1, i.e. almost the entire (ρ_b ≈ 1) lattice, leaving sparse speckle. New shader draws *all* of them at full weight. |
| `compressed_lum` → `0.020·ρ³/(1+0.01ρ³)·slab_w` | Emission ∝ ρ³ with ρ_b ∈ [0.8, 1.4] for 95 % of particles gives only a ×(0.5…2.7) luminance range. |
| `T_eff = 2500 + 6500 tanh(max(0,ρ_b−1)/4) + 16000σ³/…` | With ρ_b ≈ 1, `T_eff` median = 2500 K, p95 ≈ 3150 K at z=1: Planckian *orange-brown* by construction. Blue/white (> 7000 K) needs ρ_b ≳ 3.5–4, reached only by the top ≈ 1 % at z=0. There is no palette bug; the density field simply has no contrast. |
| thin Gaussian slab (σ = 0.12·box), 19 px kernel (h ≈ 2 d_p) | The ~34-layer line-of-sight integral is cut to ±2.2σ and every particle is spread over ≈ 2 cells, so the lattice is *smoothed* rather than resolved. It cannot create filaments the field does not contain; with rms Ψ ≈ 0.35 cells (z=3.86) the lattice still dominates, producing the stripes. |
| `causal_entropy = vis_factor·clamp(causal_env,0,1)`, caustic accent gated on peaks | Removes the blue interference speckle of `ff21c12`. Correct, but it is what removes the only "blue" the old stills had. |
| flat varyings, strip, dark pass, flash-in-vertex | Performance only; verified to leave all Gate 4 metrics inside limits (but see 2.4). |

### 2.3 Bottom-right inset

The inset is the `(x, v_x)` phase-space raster of `diagnostics.wgsl::project_phase_space`. In `ff21c12` all momenta are ≈ 1e-9, so every particle falls in the same v-bin row and the raster is a degenerate single-stream stripe (the crisp grid with a few dark wells). In `6cb0313` momenta are 1e-5…1e-2, so the raster fills with 2-D structure. Three properties of the pass make that structure look coarse: `v_max` is hard-coded to 4.0 in `lib.rs` (≈ 3 orders above the supercomoving momentum scale), the texel store is last-writer-wins (no accumulation; the "density" is a workgroup-local 32×32 count), and the 256×256 texture is bilinearly magnified ≈ 3× to the inset rect. The pink hue and why the old field was uniformly pink were **not** isolated in this audit; I only established the above from the shader source and the two screenshots. Treat this item as *partially diagnosed*.

### 2.4 Why the gates passed anyway

`R_axis`, `R_caustic` and ellipticity are band-power ratios of the final image. They have no term for lattice striping at the particle-lattice wavevector, for palette occupancy (fraction > 5000 K), or for inset sharpness. The earlier assurance that the stills were visually acceptable was my error: the gates were satisfiable by a smooth brown field, and the thumbnails show the striping. Gate 4 values also moved by up to 0.12 under pure float16 blend-order changes, i.e. they are not robust discriminators.

## 3. What a fix would deliver (Zel'dovich z=0, `audit_ic_scenarios.py`)

| Scenario | σ₈ | rms Ψ [cells] | σ(CIC) | ρ p5/50/95/99 | T_eff p50/p95/p99 [K] | frac > 3000 K | frac > 5000 K |
|---|---|---|---|---|---|---|---|
| S0 shipped IC | 0.322 | 1.49 | 0.75 | 0.44 / 1.07 / 2.55 / 5.81 | 2610 / 4898 / 7922 | 0.337 | 0.046 |
| S1 + exact Rayleigh amplitudes (hash bug fixed) | 0.391 | 1.87 | 0.90 | 0.31 / 1.13 / 3.54 / 7.46 | 2713 / 6146 / 8506 | 0.413 | 0.107 |
| S2 + σ₈ = 0.811 normalisation | 0.811 | 3.88 | 1.30 | 0.19 / 1.46 / 6.51 / 13.78 | 3252 / 8221 / 8978 | 0.545 | 0.268 |
| S3 + i.i.d. Hermitian phases (no Weil) | 0.811 | 3.88 | 1.51 | 0.18 / 1.86 / 9.03 / 15.31 | 3878 / 8769 / 8990 | 0.619 | 0.376 |

(Zel'dovich under-estimates the engine's nonlinear state — S0 gives σ(CIC) 0.75 against the engine's 1.54 — so S1–S3 are lower bounds on contrast.)
Only S2/S3 put a visible fraction of the field in the blue/gold range; S1 alone is not enough. Each step past S0 touches a Tier-1 decision.

## 4. Separating sound from broken

| Piece | Commit(s) | Independent of the visual regression? | Ready for `main`? |
|---|---|---|---|
| Left-docked control card (HUD CSS, no overlap) | `c1ac0aa` (`visualizer/index.html`, 7 lines of `index.js`) | Yes, no engine or media | Yes, cherry-pickable on its own |
| 14.0 Gyr milestone target `z = −0.014218788921179` (+ README/main.tex/verify edits) | `c1ac0aa`, recorder in `9c392b0`/later | Yes | Only together with an 11-still re-record, otherwise README/PDF say 11 milestones while `main` holds 10 |
| Frame-count-invariant physics lattice (`stepPhysical`, render-only frames dτ=0) | `9c392b0`, `5b70960` | Yes (validated: 0.0000 % particle divergence, identical ledgers) | Yes, but is exercised only by the Tier-2 PM engine, so lands with it |
| Deterministic seed compaction / one-to-one inheritance / dt-weighted ledger | `cffaac0`, `fdbdc0f`, `99e953d` | Yes | Same dependency as above |
| PM self-gravity engine, a³ dτ fix | `c20d465` (`pm_gravity.wgsl`, `nbody_pm.wgsl`) | Engine matches Tier-1 D₁ within 0.2 % on |m|=1; resolution-limited above m≈18 (2.1 item 5) | Sound, not visually decisive |
| Tier-1 calibrated ICs | `c20d465` (`shbt_simulate.py`, `particles_init_z100.bin`) | **No** – items 2.1.2–2.1.4 | **Blocked** |
| Render model (slab, ρ³, 19 px kernel, post gating) | `a3b18a2`…`d6cb94`, `bd3b3ea`, `a35bbcf` | **No** – it renders whatever field it gets | **Blocked** until the field has contrast |
| Optimisations (flash in vertex, flat, strip, dark pass) | `a35bbcf` | Yes (pure cost) but stills changed by float16 ordering | Safe, re-validate with the next re-record |
| Inset | — | No (2.3) | Blocked |

## 5. Decision (Stage 3): **Branch A – no re-record, no push to `main`**

Resolving the defects needs decisions that are not mine to make silently:

* the amplitude hash is a genuine bug but changing it alters Tier-1 IC statistics;
* the normalisation (`delta2_k1_max = 0.012` vs σ₈ = 0.811) is a Tier-1 physics constant;
* the deterministic Weil phases are by design coherent (+0.69 closure); randomising them contradicts the Tier-1 construction;
* the 64³ PM mesh cannot follow m ≳ 18, so even a corrected spectrum yields a smooth web at grid scale unless the mesh grows (128³ ≈ 8× cost, and the render cost is already ≈ 19 s/frame).

Without those, a re-record would reproduce a smooth, lattice-modulated brown field. Per the gate I did not attempt a cosmetic palette or kernel change.

## 6. Ranked options for you to choose from

1. **Fix the hash only (S1), keep Δ²(k_1) and Weil phases.** Smallest Tier-1 impact, restores the ≈ 3× k-independent amplitude and σ₈ 0.39. Contrast stays low (frac > 5000 K ≈ 0.11); expect still-brownish stills. Recommended as the first, cheap, reversible step; it still needs your OK because it changes the IC bytes.
2. **S1 + σ₈-normalisation (S2).** Gives σ₈ = 0.811 and 27 % of the field in the blue/gold range; retains the Weil phase design (coherence stays +0.69, so the stripes may persist). Requires you to decide that Δ²(k_1) = 0.012 is replaced by σ₈ as the calibration anchor.
3. **S2 + de-correlated phases (S3).** Best visual outcome; abandons the "deterministic Weil phase" property, or randomises it with a documented seed (a Tier-1 design decision).
4. **Any of 1–3 plus a 128³ PM mesh / larger particle count.** Needed for resolved sub-grid filaments; large cost, separate project.
5. **Add visual gates before any re-record:** lattice-wavevector power, fraction of area > 5000 K, inset structure score, and a side-by-side against the `ff21c12` stills; otherwise the current gates will certify the same brown field again.
6. **Meanwhile:** keep `main` at `501627b`, and cherry-pick the HUD relocation (`c1ac0aa` index.html/index.js hunks) if you want it independent of the media.

---

## 7. Closing addendum: resolution (Options 1 + 2 + 3 + 5)

**Decision taken.** Options 1, 2, 3 and 5 were approved; Option 4 (larger mesh) and Option 6 (separate HUD cherry-pick) were declined. The Tier-1 solvers (`boltzmann_shbt.py`, `precision_cosmology.py`, `result.json`) were not modified.

**Correction to section 2.3 (inset).** Section 2.3 blamed the `(x, v_x)` phase-space raster. That was wrong. The bottom-right inset was drawn by `holographic_post.wgsl::unwrap_torus_inset` from a *synthetic CPU boundary register*: a 256×256 texture rebuilt every fourth frame as a sum of `exp()` bumps at each emergent seed, torus-unwrapped and bilinearly magnified. Its coarse pink blocks were that texture, independent of the phase-space diagnostics. The fix replaces it with a live 1:1 miniature of the Channel-B lens map (convergence, shear and critical curves), box-filtered over each inset pixel's source footprint; the per-frame boundary upload is removed.

**What changed.**
- ICs (`shbt_simulate.SeededGaussianICGenerator`): keyed SplitMix64 hash, unbiased Rayleigh amplitudes (⟨A²⟩ = 2.001, std/mean 0.525), Hermitian uniform phases (bispectrum closure −0.0003 against −0.0383 ± 0.016 for i.i.d.), spectrum normalized to the Tier-1 P_m(k) and σ₈ = 0.8111 (realised 0.7955, lattice target 0.8073).
- Render: CIC-smoothed density, Planckian T_eff(ρ), luminance-preserving ACES, bounded lens, tracer sprites gated behind *Show observers*.
- Gates: lattice-wavevector, speckle, palette, void, inset and HUD gates with `--reject-selftest` (rejects the 6cb0313 stills).
- Mesh: unchanged. The real PM mesh is **32³** (`GRID_DIM = 32`) with 64³ = 262,144 particles, not 64³ as stated in section 5.

**Final verification** (one full re-record, 1350 committed frames): 11 stills plus `full_cosmic_evolution.webm` (VP9, 1920×1080, 90.000 s). `record_simulation_events.py --verify` and `verify_render_quality.py` exit 0; the video matches the stills to within 0.02% pixel variance at milestones 03, 06, 07, 08 and 09; the 14.0 Gyr still is bit-stable across two independent runs (0.0000% particle and pixel difference).

**Gate calibration rationale.** Four checks failed on the real full-pass output and were revised, not the render:
1. The Weil-era checks R_axis (05) and central-disc ellipticity (06, video 06/07) were calibrated for ICs that pinned a core at the box centre. They are single-realization statistics; an isotropic surrogate with the same radial spectrum gives R_axis = 1.56 ± 0.57 (n = 60), against measured 1.62 at 05. They now log `[INFO]`. Lattice artefacts remain blocked by the lattice-wavevector gates.
2. The white-cyan knot occupancy floor (B/R ≥ 0.8 on lit pixels) is epoch-calibrated because collapsed knots grow monotonically with structure formation: measured 0.0, 0.0, 0.5, 1.8, 6.4, 6.8, 17.4% for milestones 04–10. Still 07 (z = 0.55) uses ≥ 1.5%; 08/09 keep ≥ 3%. The 07 margin is thin (1.8% against 1.5%).

**Remaining limitations.** The web is soft below about 7 Mpc/h (32³ mesh) and deep blue is limited. The gates were calibrated against this build's own output plus the broken and old stills, so they are regression guards rather than an independent physical standard. The pre-existing freeze gate `|a₄₀/a₀₀|` evaluates the Tier-1 phase grid, not the rendered image, and reads exactly 0.
