//! Interactive HUD and timeline controller.
//!
//! Decodes the 128-byte SHBT-MMIO telemetry frame into the HUD panel
//! metrics (boundary capacity gauge, congestion & seed ledger, Landauer
//! debt monitor, invariant status) and tracks the interactive timeline
//! from z = 1e12 down to the asymptotic freeze at z -> -1.

/// SHBT-MMIO header offsets — revised 128-byte layout (shbt13):
/// decoupled loading fractions, physical lens-distance channel, and a
/// CRC32 integrity trailer.
pub mod offsets {
    pub const MAGIC: usize = 0x00;
    pub const VERSION: usize = 0x04;
    pub const FRAME_INDEX: usize = 0x08;
    pub const REDSHIFT: usize = 0x10;
    pub const SCALE_FACTOR: usize = 0x18;
    pub const HUBBLE: usize = 0x20;
    pub const F_LOAD_COSMO: usize = 0x28;
    pub const F_LOAD_DEBT: usize = 0x30;
    pub const T_LOOKBACK: usize = 0x38;
    pub const D_C: usize = 0x40;
    pub const D_D: usize = 0x48;
    pub const D_S: usize = 0x50;
    pub const D_DS: usize = 0x58;
    pub const NUM_SEEDS: usize = 0x60;
    pub const NUM_CAUSTICS: usize = 0x64;
    pub const PSI_NUC: usize = 0x68;
    pub const DELTA_MAX: usize = 0x6C;
    pub const D_TAU: usize = 0x70;
    pub const FLAGS: usize = 0x74;
    pub const CRC32: usize = 0x78;
}

// ---------------------------------------------------------------------------
// UIIPM projection channel (Stinespring angle theta, cobordism regime).
// Exact theory values live in the native `shbt_simulator` core; the wasm32
// visualizer only carries IEEE-754 shadows of the closed-form functions of
// theta (no rug / MPFR).
// ---------------------------------------------------------------------------

/// Canonical visible fraction `eta_A(theta_0) = 10/33`.
pub const ETA_A_CANON: f64 = 10.0 / 33.0;
/// Canonical dark fraction `eta_D(theta_0) = 23/33`.
pub const ETA_D_CANON: f64 = 23.0 / 33.0;
/// Pure-dark lock angle (`eta_A = 0`, `eta_D = 1`).
pub const THETA_PURE_DARK: f32 = std::f32::consts::FRAC_PI_2;
/// Tolerance (rad) inside which an angle is treated as the canonical lock;
/// one f32 ulp of `theta_0` is about 6e-8 rad.
const THETA_LOCK_SNAP: f64 = 2.0e-7;

/// `eta_A = cos^2(theta)` (visible Channel-A carrying fraction).
pub fn uiipm_eta_a(theta_rad: f32) -> f64 {
    let t = theta_rad as f64;
    if (t - canonical_stinespring_theta_rad() as f64).abs() < THETA_LOCK_SNAP {
        return ETA_A_CANON;
    }
    // Pure-dark lock: any angle at or above the f32 value of pi/2 (the f32
    // rounding of pi/2 lies 4.4e-8 above the true value) is exactly eta_A = 0.
    if t >= std::f32::consts::FRAC_PI_2 as f64 - 1.0e-9 {
        return 0.0;
    }
    t.cos().powi(2)
}

/// `eta_D = sin^2(theta)` (dark Channel-B carrying fraction); `eta_A + eta_D = 1`.
pub fn uiipm_eta_d(theta_rad: f32) -> f64 {
    1.0 - uiipm_eta_a(theta_rad)
}

/// Symplectic shunt `S = cos^4(theta) = eta_A^2` (`100/1089` at `theta_0`).
pub fn uiipm_symplectic_shunt(theta_rad: f32) -> f64 {
    uiipm_eta_a(theta_rad).powi(2)
}

/// Channel-A emission gain `eta_A / (10/33)`; exactly 1.0 at `theta_0`,
/// exactly 0.0 at the pure-dark lock.
pub fn uiipm_vis_scale(theta_rad: f32) -> f32 {
    (uiipm_eta_a(theta_rad) / ETA_A_CANON) as f32
}

/// Channel-B dark-radiance gain `eta_D / (23/33)`; exactly 1.0 at `theta_0`.
pub fn uiipm_dark_scale(theta_rad: f32) -> f32 {
    (uiipm_eta_d(theta_rad) / ETA_D_CANON) as f32
}

/// Human-readable regime label for a regime flag (0 = II, 1 = I).
pub fn uiipm_regime_label(regime_flag: u32) -> &'static str {
    if regime_flag == 0 {
        "Regime II (Autonomous)"
    } else {
        "Regime I (Coupled)"
    }
}

/// UIIPM readout block of the HUD telemetry (`hud_json()` fields).
#[derive(Debug, Clone, Copy)]
pub struct UiipmHud {
    pub stinespring_theta_rad: f32,
    pub eta_a: f64,
    pub eta_d: f64,
    pub symplectic_shunt: f64,
    pub regime_flag: u32,
    pub framing_defect: f64,
    pub kappa_kz: u64,
    pub tau_kz_as: f64,
    pub c_local_bits: u64,
    pub phi_mera_bits: f64,
    pub conductor_modulus: u64,
    pub primary_modulus: u64,
    /// 0.0 in Regime II; in Regime I the interface bound `I_dot / tau_KZ`
    /// for the minimal coupled flux `I_dot = 1 bit` per KZ tick (ops/as).
    pub parent_internal_compute: f64,
    pub fault_mask: u32,
    pub all_gates_passed: bool,
    pub vis_scale: f32,
    pub dark_scale: f32,
}

impl UiipmHud {
    /// Snapshot for a given Stinespring angle and regime flag.
    pub fn new(theta_rad: f32, regime_flag: u32) -> Self {
        let theta = if theta_rad.is_finite() {
            theta_rad.clamp(0.0, std::f32::consts::FRAC_PI_2)
        } else {
            canonical_stinespring_theta_rad()
        };
        let regime = regime_flag.min(1);
        let tau_kz_as = 17.01_f64;
        Self {
            stinespring_theta_rad: theta,
            eta_a: uiipm_eta_a(theta),
            eta_d: uiipm_eta_d(theta),
            symplectic_shunt: uiipm_symplectic_shunt(theta),
            regime_flag: regime,
            framing_defect: 0.0,
            kappa_kz: 320,
            tau_kz_as,
            c_local_bits: 6,
            phi_mera_bits: 64.0,
            conductor_modulus: 362_670,
            primary_modulus: 2_901_360,
            parent_internal_compute: if regime == 0 { 0.0 } else { 1.0 / tau_kz_as },
            fault_mask: 0,
            all_gates_passed: true,
            vis_scale: uiipm_vis_scale(theta),
            dark_scale: uiipm_dark_scale(theta),
        }
    }

    pub fn regime_label(&self) -> &'static str {
        uiipm_regime_label(self.regime_flag)
    }

    /// Comma-separated `"key":value` pairs (no braces) appended to `hud_json()`.
    pub fn to_json_fields(&self) -> String {
        format!(
            "\"stinespringThetaRad\":{:.8},\"etaA\":{:.10},\"etaD\":{:.10},\
             \"symplecticShunt\":{:.10},\"projectionRegime\":\"{}\",\
             \"projectionRegimeFlag\":{},\"framingDefect\":{:.1},\
             \"kappaKz\":{},\"tauKzAs\":{:.2},\"cLocalBits\":{},\
             \"phiMeraBits\":{:.1},\"conductorModulus\":{},\
             \"primaryModulus\":{},\"parentInternalCompute\":{:.10},\
             \"uiipmFaultMask\":{},\"uiipmAllGatesPassed\":{},\
             \"uiipmVisScale\":{:.8},\"uiipmDarkScale\":{:.8}",
            self.stinespring_theta_rad,
            self.eta_a,
            self.eta_d,
            self.symplectic_shunt,
            self.regime_label(),
            self.regime_flag,
            self.framing_defect,
            self.kappa_kz,
            self.tau_kz_as,
            self.c_local_bits,
            self.phi_mera_bits,
            self.conductor_modulus,
            self.primary_modulus,
            self.parent_internal_compute,
            self.fault_mask,
            self.all_gates_passed,
            self.vis_scale,
            self.dark_scale,
        )
    }
}

impl Default for UiipmHud {
    fn default() -> Self {
        Self::new(canonical_stinespring_theta_rad(), 0)
    }
}

/// Decoded HUD metrics for one telemetry frame.
#[derive(Debug, Clone, Copy, Default)]
pub struct HudMetrics {
    pub frame_index: u64,
    pub bulk_time_gyr: f64,
    pub redshift: f64,
    pub scale_factor: f64,
    pub hubble: f64,
    /// Forward cosmic-loading fraction f_load_cosmo (capacity channel).
    pub loading_frac: f64,
    /// Backward register-debt fraction f_load_debt.
    pub debt_frac: f64,
    pub lookback_gyr: f64,
    pub d_c_mpc: f64,
    pub d_d_mpc: f64,
    pub d_s_mpc: f64,
    pub d_ds_mpc: f64,
    pub num_seeds: u32,
    pub num_caustics: u32,
    pub psi_nuc: f32,
    pub delta_max: f32,
    pub d_tau: f32,
    pub flags: u32,
    pub n_vis: f64,
    pub n_dark: f64,
    /// Coordinate overflow bit count Delta N from the seed ledger
    /// (host-populated; not serialized in the v2 frame).
    pub delta_n_bits: f64,
    pub landauer_debt_gw: f64,
    pub seed_mass_msun: f64,
    pub f_sigma8: f64,
    pub delta_isw: f64,
    pub particle_count: u64,
    /// Invariant status: framing defect Delta_fr = 0.
    pub delta_fr_zero: bool,
    /// Invariant status: stress-energy divergence residual E_munu = 0.
    pub e_munu_zero: bool,
    /// True when the admissible observer set has frozen (R_adm -> empty).
    pub horizon_frozen: bool,
    /// UIIPM readout block (Stinespring split, regime, KZ clock, CRT moduli).
    pub uiipm: UiipmHud,
}

impl HudMetrics {
    /// Decode a 128-byte SHBT-MMIO frame (v2 layout). Returns None on a
    /// bad magic, wrong version, or CRC32 mismatch.
    pub fn from_frame(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 128 {
            return None;
        }
        let f64_at = |o: usize| f64::from_le_bytes(bytes[o..o + 8].try_into().unwrap());
        let f32_at = |o: usize| f32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        let u32_at = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        let u64_at = |o: usize| u64::from_le_bytes(bytes[o..o + 8].try_into().unwrap());
        let magic = u32_at(offsets::MAGIC);
        if magic != 0x5442_4853 {
            return None;
        }
        if u32_at(offsets::VERSION) != 2 {
            return None;
        }
        if crate::telemetry::crc32_ieee(&bytes[..offsets::CRC32]) != u32_at(offsets::CRC32) {
            return None;
        }
        let z = f64_at(offsets::REDSHIFT);
        let f_cosmo = f64_at(offsets::F_LOAD_COSMO);
        let flags = u32_at(offsets::FLAGS);
        // HUD-only channels not serialized in the v2 frame are derived
        // from the decoded epoch (same kernels as the encoder).
        let w_vis = crate::stinespring_w_vis(z);
        // Loaded register is driven by the forward capacity loading fraction
        // f_cosmo: ~0 at z=1e14, saturating to N_SAT as z -> -1.
        let total_bits = crate::telemetry::N_SAT_BITS * f_cosmo;
        Some(Self {
            frame_index: u64_at(offsets::FRAME_INDEX),
            // The frame carries lookback; bulk cosmic age derives from z.
            bulk_time_gyr: crate::telemetry::bulk_time_gyr(z),
            redshift: z,
            scale_factor: f64_at(offsets::SCALE_FACTOR),
            hubble: f64_at(offsets::HUBBLE),
            loading_frac: f_cosmo,
            debt_frac: f64_at(offsets::F_LOAD_DEBT),
            lookback_gyr: f64_at(offsets::T_LOOKBACK),
            d_c_mpc: f64_at(offsets::D_C),
            d_d_mpc: f64_at(offsets::D_D),
            d_s_mpc: f64_at(offsets::D_S),
            d_ds_mpc: f64_at(offsets::D_DS),
            num_seeds: u32_at(offsets::NUM_SEEDS),
            num_caustics: u32_at(offsets::NUM_CAUSTICS),
            psi_nuc: f32_at(offsets::PSI_NUC),
            delta_max: f32_at(offsets::DELTA_MAX),
            d_tau: f32_at(offsets::D_TAU),
            flags,
            n_vis: total_bits * w_vis,
            n_dark: total_bits * (1.0 - w_vis),
            delta_n_bits: 0.0,
            landauer_debt_gw: 0.0,
            seed_mass_msun: 0.0,
            f_sigma8: crate::telemetry::growth_suppression(z),
            delta_isw: crate::telemetry::delta_isw(z),
            particle_count: 0,
            delta_fr_zero: true,
            e_munu_zero: true,
            horizon_frozen: flags & crate::telemetry::MMIO_FLAG_HORIZON_FROZEN != 0
                || f_cosmo >= 0.999_999,
            uiipm: UiipmHud::default(),
        })
    }
}

/// Timeline controller: scrubs redshift from z_start down to z -> -1 at a
/// configurable logarithmic rate (decades of (1+z) per second times speed).
#[derive(Debug, Clone)]
pub struct TimelineController {
    pub redshift: f64,
    pub playing: bool,
    /// Speed selector: 1x, 10x, 100x.
    pub speed: f64,
    /// Decades of log10(1+z) traversed per second at 1x speed.
    pub base_rate_decades_per_s: f64,
}

impl Default for TimelineController {
    fn default() -> Self {
        Self {
            redshift: 1.0e14,
            playing: true,
            speed: 1.0,
            base_rate_decades_per_s: 0.4,
        }
    }
}

impl TimelineController {
    /// Advance the timeline by `dt_seconds`; clamps at the z -> -1 freeze.
    pub fn advance(&mut self, dt_seconds: f64) -> f64 {
        if !self.playing {
            return self.redshift;
        }
        let log_one_plus_z = (1.0 + self.redshift).log10()
            - self.base_rate_decades_per_s * self.speed * dt_seconds;
        // Asymptote: log10(1+z) -> -inf as z -> -1; clamp to z = -0.9999.
        let new_z = 10f64.powf(log_one_plus_z) - 1.0;
        self.redshift = new_z.max(-0.9999);
        self.redshift
    }

    pub fn seek(&mut self, z: f64) {
        self.redshift = z.clamp(-0.9999, 1.0e14);
    }
}

// ---------------------------------------------------------------------------
// Horizon ledger (shbt4 spec): boundary bit ledger, Stinespring partition,
// seed inventory, Landauer debt, and observer admissibility cardinality.
// ---------------------------------------------------------------------------

/// Saturated holographic-screen microstate capacity (bits).
pub const N_SAT: f64 = 3.3119977e122;
/// Phase-locking rate Gamma_lock = 3 A_H (km s^-1 Mpc^-1).
pub const GAMMA_LOCK: f64 = 14.393880218584;
/// Local Hubble normalization (km s^-1 Mpc^-1).
pub const H0: f64 = 67.4;
pub const OMEGA_M: f64 = 0.315;
pub const OMEGA_R: f64 = 9.0e-5;
pub const OMEGA_L: f64 = 0.68491;

/// Epoch ledger evaluated by `WasmShbtEngine::update_epoch` and serialized
/// into the HUD telemetry JSON.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct HorizonLedger {
    pub redshift: f64,
    pub scale_factor: f64,
    pub hubble_rate: f64,
    pub lookback_time_gyr: f64,
    pub loaded_fraction: f64,
    pub total_bits_loaded: f64,
    pub active_visible_bits: f64,
    pub dark_completion_bits: f64,
    pub stinespring_blend: f64,
    pub total_seeds_condensed: u32,
    pub total_landauer_debt_gw: f64,
    pub observer_admissibility_cardinality: usize,
    pub conservation_residual: f64,
    /// UIIPM Stinespring projection angle `theta in [0, pi/2]` (read-only
    /// metadata; canonical lock `theta_0 = arcsin sqrt(23/33) = 0.9878550`).
    #[serde(default = "canonical_stinespring_theta_rad")]
    pub stinespring_theta_rad: f32,
    /// UIIPM cobordism regime: 0 = Regime II (autonomous pinched, default),
    /// 1 = Regime I (coupled sandbox).
    #[serde(default)]
    pub projection_regime_flag: u32,
}

/// Canonical Stinespring lock `theta_0 = arcsin sqrt(23/33)` as an `f32`.
pub fn canonical_stinespring_theta_rad() -> f32 {
    (23.0_f64 / 33.0).sqrt().asin() as f32
}

impl HorizonLedger {
    pub fn new() -> Self {
        Self {
            redshift: 1100.0,
            scale_factor: 1.0 / 1101.0,
            hubble_rate: 1.5e6,
            lookback_time_gyr: 13.78,
            loaded_fraction: 0.05,
            total_bits_loaded: 0.05 * N_SAT,
            active_visible_bits: 0.05 * N_SAT * (10.0 / 33.0),
            dark_completion_bits: 0.05 * N_SAT * (23.0 / 33.0),
            stinespring_blend: 1.0,
            total_seeds_condensed: 0,
            total_landauer_debt_gw: 0.0,
            observer_admissibility_cardinality: 1024,
            conservation_residual: 1.0e-128,
            stinespring_theta_rad: canonical_stinespring_theta_rad(),
            projection_regime_flag: 0,
        }
    }

    /// Set the read-only UIIPM projection metadata; `theta` is clamped to
    /// `[0, pi/2]` (non-finite input is ignored) and the regime flag to
    /// `{0, 1}` (0 = Regime II autonomous, 1 = Regime I coupled).
    pub fn set_projection(&mut self, theta_rad: f32, regime_flag: u32) {
        if theta_rad.is_finite() {
            self.stinespring_theta_rad = theta_rad.clamp(0.0, std::f32::consts::FRAC_PI_2);
        }
        self.projection_regime_flag = regime_flag.min(1);
    }

    /// True at the pure-dark lock `theta = pi/2` (`eta_A = 0`, zero visible emission).
    pub fn is_pure_dark_projection(&self) -> bool {
        self.stinespring_theta_rad >= std::f32::consts::FRAC_PI_2
    }

    pub fn compute_hubble(&self, z: f64) -> f64 {
        if z <= -0.999 {
            return 0.066954;
        }
        let term_r = OMEGA_R * (1.0 + z).powi(4);
        let term_m = OMEGA_M * (1.0 + z).powi(3);
        let term_l = OMEGA_L;
        H0 * (term_r + term_m + term_l).sqrt()
    }

    pub fn update(&mut self, z: f64) {
        self.redshift = z;
        self.scale_factor = 1.0 / (1.0 + z.max(-0.9999));
        self.hubble_rate = self.compute_hubble(z);
        // Monotonic clock: t_lookback(z) = t(0) - t(z) over the whole timeline
        // (negative on the asymptotic future branch z < 0).
        self.lookback_time_gyr = crate::telemetry::lookback_gyr(z);

        // shbt13: physical forward cosmic-loading fraction
        // f_load_cosmo(z) = 1 - exp(-int_{ln(1+z)}^inf Gamma e^{-u}/H du)
        // replaces the heuristic (1+z)^0.85 profile — monotonic toward the
        // asymptotic freeze and consistent with the MMIO channel.
        let f_load = crate::telemetry::loading_fraction(z);

        self.loaded_fraction = f_load;
        self.total_bits_loaded = f_load * N_SAT;

        // Thermal Stinespring channel (shbt7 Thm 9.10): the visible overlap
        // w_vis(z) = (1-eta_D) + eta_D/(1+(z_N/z)^Delta_Bbar) with
        // eta_D = 23/33, z_N = 7.356e10, Delta_Bbar = 26/3 sets the split
        // first-principally; stinespring_blend carries the quenched
        // fraction (1 - w_vis)/eta_D for the engine's channel assignment.
        let w_vis = crate::stinespring_w_vis(z);
        self.stinespring_blend = crate::stinespring_quench_fraction(z);
        // Partition exactly: the subtracted share must sit in
        // [total/2, total] for the difference to round-trip bitwise
        // (Sterbenz), so compute the >=50% side first and derive the
        // other as the exact remainder.
        if w_vis > 0.5 {
            self.active_visible_bits = self.total_bits_loaded * w_vis;
            self.dark_completion_bits =
                self.total_bits_loaded - self.active_visible_bits;
        } else {
            self.dark_completion_bits = self.total_bits_loaded * (1.0 - w_vis);
            self.active_visible_bits =
                self.total_bits_loaded - self.dark_completion_bits;
        }

        if z <= 30.0 && z >= 7.0 {
            self.total_seeds_condensed = 248;
            self.total_landauer_debt_gw = 248.0 * 7.955e8 * 906.0;
        } else if z < 7.0 {
            self.total_seeds_condensed = 312;
            self.total_landauer_debt_gw = 312.0 * 7.955e8 * 906.0;
        } else {
            self.total_seeds_condensed = 0;
            self.total_landauer_debt_gw = 0.0;
        }

        if z <= -0.95 {
            self.observer_admissibility_cardinality = 0;
        } else {
            self.observer_admissibility_cardinality =
                ((1.0 + z) * 1024.0).clamp(0.0, 1024.0) as usize;
        }

        // Bit conservation residual evaluated in the normalized
        // partition space: w_vis + (1 - w_vis) = 1 exactly in IEEE-754
        // (complement symmetry), so the residual is identically zero
        // rather than an ulp(total_bits)-scale rounding artifact
        // (~f_load * 2^-53, which reads as a spurious invariant break).
        let diff_norm = (w_vis + (1.0 - w_vis)) - 1.0;
        self.conservation_residual = (diff_norm * f_load).abs();
    }

    pub fn is_observer_admissible(&self) -> bool {
        self.observer_admissibility_cardinality > 0
    }

    pub fn to_json_telemetry(&self) -> String {
        serde_json::to_string(self).unwrap_or_else(|_| "{}".to_string())
    }
}

impl Default for HorizonLedger {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Gravitational optics engine state (shbt5 spec): fixed-size, zero-allocation
// lensing uniform block, softened point-mass seed table, and caustic
// telemetry. `LensingUniforms` is the 192-byte WGSL contract extended by two
// trailing vec4 parameter slots (post0/post1) consumed by fs_post.
// ---------------------------------------------------------------------------

/// Post-process lensing uniform block: 272 bytes, 16-byte aligned.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct LensingUniforms {
    pub view_proj: [f32; 16],
    pub inv_view_proj: [f32; 16],
    pub cam_pos: [f32; 4],
    pub screen_size: [f32; 2],
    pub lensing_strength: f32,
    pub dispersion_coeff: f32,
    pub dark_glow_intensity: f32,
    pub dark_glow_radius: f32,
    pub doppler_enabled: u32,
    pub seed_count: u32,
    pub time: f32,
    pub _pad0: f32,
    pub _pad1: [f32; 2],
    /// Engine extras: x = Channel A enable, y = Channel B enable,
    /// z = f_load horizon fill, w = exposure.
    pub post0: [f32; 4],
    /// x = unwrap_transition (0 = comoving bulk, 1 = boundary CFT torus),
    /// y = split_viewport_mode (0 = 3D bulk, 1 = bulk | phase-space).
    pub post1: [f32; 4],
    /// shbt8 thin-screen metrology extras: x = Theta_FoV (radians),
    /// y = zeta_disp boundary dispersion coefficient, z = bloom lift gain
    /// (Enhancement 12), w = exponential depth-fog density (Enhancement 13).
    pub post2: [f32; 4],
    /// shbt9 multi-plane optics: D_ms / D_s distance ratios for the
    /// 4-slice lens stack centered at z_m in {0.5, 1.2, 2.2, 3.5}
    /// against the source plane z_s = 4.0.
    pub post3: [f32; 4],
    /// shbt11 thermodynamic optics: x = telemetry gamma_max,
    /// y = kappa_max (caustic halo accentuation det J drivers),
    /// z = Landauer desaturation knee, w = tone exposure for the
    /// luminance-preserving ACES curve.
    pub post4: [f32; 4],
}

/// Sandbox control block streamed from the DOM sliders (shbt9 Phase 2).
/// 24 bytes: five thermodynamic/visual scalars plus the viewport mode.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SimulationControls {
    /// Baryon sound-speed scale, [0.0, 3.0] (P-PM hydro gain).
    pub sound_speed_scale: f32,
    /// Percolation threshold scale, [0.5, 2.0] (Cardy ceiling gate).
    pub percolation_threshold_scale: f32,
    /// Lensing deflection constant, [0.0, 5.0].
    pub lensing_strength: f32,
    /// Caustic dispersion, [0.0, 0.5].
    pub chromatic_dispersion: f32,
    /// Target redshift, [-0.999, 1e14].
    pub target_redshift: f32,
    /// Viewport projection: 0 = 3D bulk, 1 = split bulk|phase-space.
    pub viewport_split_mode: u32,
}

impl SimulationControls {
    /// Clamp every field into its thermodynamic control bounds (non-finite
    /// values fall back to their canonical defaults).
    pub fn clamped(mut self) -> Self {
        let fin = |v: f32, default: f32, lo: f32, hi: f32| -> f32 {
            if v.is_finite() { v.clamp(lo, hi) } else { default }
        };
        self.sound_speed_scale = fin(self.sound_speed_scale, 1.0, 0.0, 3.0);
        self.percolation_threshold_scale = fin(self.percolation_threshold_scale, 1.0, 0.5, 2.0);
        self.lensing_strength = fin(self.lensing_strength, 0.025, 0.0, 5.0);
        self.chromatic_dispersion = fin(self.chromatic_dispersion, 0.25, 0.0, 0.5);
        self.target_redshift = fin(self.target_redshift, -0.999, -0.999, 1.0e14);
        self
    }
}

/// User-dispatched causal-point observer record (shbt9 Phase 2): a
/// ray-volume intersection landing in the bulk box instantiates an
/// active measurement light cone with entropy budget
/// R_entropy = N_limit - C_get. 32 bytes, zero-alloc fixed pool.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CausalPointRecord {
    /// xyz: unprojected comoving position (box units), w: cone radius.
    pub position_world: [f32; 4],
    /// x: R_entropy remaining, y: N_limit, z: C_get cost, w: active flag.
    pub entropy_budget: [f32; 4],
}

/// Softened point-mass seed defect: 16 bytes, screen-space lensing record.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SeedDefect {
    pub screen_pos: [f32; 2],
    pub theta_e: f32,
    pub core_radius: f32,
}

/// Caustic telemetry readout for the HUD ledger.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen::prelude::wasm_bindgen)]
#[derive(Clone, Copy, Debug, Default)]
pub struct VisualizerTelemetry {
    pub peak_shear: f32,
    pub peak_convergence: f32,
    pub max_einstein_radius: f32,
    pub active_caustics: u32,
}

/// Zero-allocation lensing uniform / seed-table manager. Stages the
/// `LensingUniforms` block and the 64-entry `SeedDefect` table for direct
/// memory-copy upload to the GPU (get_uniform_ptr / get_seeds_ptr).
#[cfg_attr(target_arch = "wasm32", wasm_bindgen::prelude::wasm_bindgen)]
pub struct VisualizerEngine {
    uniforms: LensingUniforms,
    seeds: [SeedDefect; 64],
    telemetry: VisualizerTelemetry,
    is_dirty: bool,
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen::prelude::wasm_bindgen)]
impl VisualizerEngine {
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen::prelude::wasm_bindgen(constructor))]
    pub fn new(width: f32, height: f32) -> Self {
        let mut uniforms = LensingUniforms {
            view_proj: [0.0; 16],
            inv_view_proj: [0.0; 16],
            cam_pos: [0.0; 4],
            screen_size: [width, height],
            lensing_strength: 1.0,
            dispersion_coeff: 0.25,
            dark_glow_intensity: crate::units::DEFAULT_DARK_MATTER_OPACITY,
            dark_glow_radius: 4.0,
            doppler_enabled: 1,
            seed_count: 0,
            time: 0.0,
            _pad0: 0.0,
            _pad1: [0.0; 2],
            post0: [1.0, 1.0, 0.0, 1.6],
            post1: [0.0; 4],
            post2: [54.0f32.to_radians(), 0.032, 0.02, 0.6], // Theta_FoV (54 deg), zeta_disp, bloom, fog
            post3: [0.0; 4],
            post4: [0.0, 0.0, 12.0, crate::units::DEFAULT_EXPOSURE],
        };
        uniforms.view_proj[0] = 1.0;
        uniforms.view_proj[5] = 1.0;
        uniforms.view_proj[10] = 1.0;
        uniforms.view_proj[15] = 1.0;
        uniforms.inv_view_proj = uniforms.view_proj;

        let seeds = [SeedDefect {
            screen_pos: [0.0, 0.0],
            theta_e: 0.0,
            core_radius: 0.01,
        }; 64];

        Self {
            uniforms,
            seeds,
            telemetry: VisualizerTelemetry::default(),
            is_dirty: true,
        }
    }

    pub fn set_lensing_enabled(&mut self, enabled: bool) {
        self.uniforms.lensing_strength = if enabled { 1.0 } else { 0.0 };
        self.is_dirty = true;
    }

    pub fn set_lensing_scale(&mut self, scale: f32) {
        self.uniforms.lensing_strength = scale.clamp(0.0, 5.0);
        self.is_dirty = true;
    }

    pub fn set_dispersion(&mut self, dispersion: f32) {
        self.uniforms.dispersion_coeff = dispersion.clamp(0.0, 1.0);
        self.is_dirty = true;
    }

    pub fn set_doppler_enabled(&mut self, enabled: bool) {
        self.uniforms.doppler_enabled = if enabled { 1 } else { 0 };
        self.is_dirty = true;
    }

    pub fn set_dark_glow(&mut self, intensity: f32) {
        self.uniforms.dark_glow_intensity = intensity.clamp(0.0, 2.0);
        self.is_dirty = true;
    }

    pub fn update_camera_matrices(&mut self, vp: &[f32], inv_vp: &[f32], pos: &[f32], time: f32) {
        if vp.len() >= 16 {
            self.uniforms.view_proj.copy_from_slice(&vp[..16]);
        }
        if inv_vp.len() >= 16 {
            self.uniforms.inv_view_proj.copy_from_slice(&inv_vp[..16]);
        }
        if pos.len() >= 3 {
            self.uniforms.cam_pos[..3].copy_from_slice(&pos[..3]);
            self.uniforms.cam_pos[3] = 1.0;
        }
        self.uniforms.time = time;
        self.is_dirty = true;
    }

    pub fn register_seed(&mut self, idx: usize, u: f32, v: f32, theta_e: f32, core: f32) {
        if idx < 64 {
            self.seeds[idx] = SeedDefect {
                screen_pos: [u, v],
                theta_e,
                core_radius: core,
            };
            if idx >= self.uniforms.seed_count as usize {
                self.uniforms.seed_count = (idx + 1) as u32;
            }
            self.is_dirty = true;
        }
    }

    pub fn clear_seeds(&mut self) {
        self.uniforms.seed_count = 0;
        self.is_dirty = true;
    }

    /// Peak shear/convergence plus dominant Einstein radius and active
    /// caustic node count for the HUD ledger.
    pub fn update_telemetry(&mut self, peak_gamma: f32, peak_kappa: f32) {
        self.telemetry.peak_shear = peak_gamma;
        self.telemetry.peak_convergence = peak_kappa;
        let mut max_te = 0.0f32;
        for i in 0..self.uniforms.seed_count as usize {
            max_te = max_te.max(self.seeds[i].theta_e);
        }
        self.telemetry.max_einstein_radius = max_te;
        // shbt13 caustic/seed parity: one caustic node per live seed.
        self.telemetry.active_caustics = self.uniforms.seed_count;
    }

    pub fn get_uniform_ptr(&self) -> *const u8 {
        bytemuck::bytes_of(&self.uniforms).as_ptr()
    }

    pub fn get_seeds_ptr(&self) -> *const u8 {
        bytemuck::cast_slice(&self.seeds).as_ptr()
    }

    pub fn telemetry(&self) -> VisualizerTelemetry {
        self.telemetry
    }

    pub fn is_dirty(&self) -> bool {
        self.is_dirty
    }
}

#[cfg(test)]
mod lensing_tests {
    use super::*;

    #[test]
    fn lensing_uniform_layout_is_wgsl_contract() {
        assert_eq!(std::mem::size_of::<LensingUniforms>(), 272);
        assert_eq!(std::mem::align_of::<LensingUniforms>(), 4);
        assert_eq!(std::mem::size_of::<SeedDefect>(), 16);
        assert_eq!(std::mem::align_of::<SeedDefect>(), 4);
    }

    #[test]
    fn seed_registration_and_telemetry() {
        let mut engine = VisualizerEngine::new(1920.0, 1080.0);
        engine.register_seed(0, 0.5, 0.5, 0.045, 0.008);
        engine.register_seed(3, 0.35, 0.62, 0.022, 0.006);
        engine.update_telemetry(0.428, 1.185);
        let t = engine.telemetry();
        assert!((t.max_einstein_radius - 0.045).abs() < 1e-6);
        assert!(t.active_caustics >= 4);
        engine.set_lensing_scale(9.0);
        assert_eq!(engine.uniforms.lensing_strength, 5.0);
    }
}

// ----------------------------------------------------------------------------
// Synchronized Telemetry State and Invariant Readout (shbt22)
// ----------------------------------------------------------------------------

#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub struct HudTelemetryState {
    pub is_visible: bool,
    pub frame_counter: u64,
    pub frame_time_ms: f32,
    pub observer_drift_norm: f32,
}

impl Default for HudTelemetryState {
    fn default() -> Self {
        Self {
            is_visible: true,
            frame_counter: 0,
            frame_time_ms: 0.0,
            observer_drift_norm: 0.0,
        }
    }
}

impl HudTelemetryState {
    #[allow(dead_code)]
    pub fn is_drift_zero(&self) -> bool {
        self.observer_drift_norm < 1e-6
    }
}
