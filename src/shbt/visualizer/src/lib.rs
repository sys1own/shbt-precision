//! SHBT WebGPU visualizer engine (Tier 2 of the two-tier topology).
//!
//! Consumes 128-byte SHBT-MMIO telemetry frames produced by the Tier-1
//! `shbt_simulator` core and drives the Fast-PM compute pipeline, the
//! emergent mass-congestion condensation pipeline (`seed_emergence.wgsl`,
//! shbt6 Sections 1-3), the dual-channel render pass, and the holographic
//! composite pass.
//!
//! Emergent seeds (no hardcoded positions): every frame the tri-pass
//! kernel accumulates a fixed-point Cloud-In-Cell mass field
//! (`cs_accumulate_cic`), runs 26-neighborhood Non-Maximum Suppression with
//! 3x3x3 basin integration (`cs_detect_condensation`), and resolves
//! persistent identities via minimum-image tracking (`cs_temporal_tracking`)
//! into the `active_seeds` buffer that `nbody_pm.wgsl`,
//! `dual_channel_render.wgsl`, and `holographic_post.wgsl` all read.

#![allow(clippy::all, unused)]

pub mod abi;
mod emergence;
mod engine;
mod hud;
mod particle;
mod telemetry;
mod units;

pub use abi::{CosmicBandHistogram, MeshCellAtomic, ProjectionAuditCAbi, ShbtMmioHeaderV2};
pub use emergence::{EmergenceUniforms, HaloMerger, D5_MERGE_COEFFICIENT, KAPPA_STAR_D5};
pub use engine::{CausalPointRecord, ParticleRecord, SeedDefectRecord, WasmShbtEngine};
pub use units::{
    AdaptiveViewport, CosmoParams, CosmoShaderUniforms, CosmologicalBackground,
    GpuLensUniforms, GpuSeedLensBuffer, GpuSimulationUniforms, SimUnits,
};
pub use hud::{
    canonical_stinespring_theta_rad, uiipm_dark_scale, uiipm_eta_a, uiipm_eta_d,
    uiipm_regime_label, uiipm_symplectic_shunt, uiipm_vis_scale,
    CausalPointRecord as HudCausalRecord, HorizonLedger, HudMetrics, LensingUniforms,
    SeedDefect, SimulationControls, TimelineController, UiipmHud, VisualizerEngine,
    VisualizerTelemetry, GAMMA_LOCK, N_SAT,
};
pub use particle::Particle;
pub use telemetry::encode_mmio_frame;

use bytemuck::{Pod, Zeroable};
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::{
    atomic::{AtomicBool, AtomicU32, Ordering},
    Arc,
};
use wgpu::util::{BufferInitDescriptor, DeviceExt};
use wgpu::*;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

const GRID_DIM: u32 = 32;
const BOX_SIZE: f32 = 200.0; // comoving Mpc/h
const TARGET_FORMAT: TextureFormat = TextureFormat::Rgba16Float;
const MAX_SEEDS: usize = 1024;
/// 1 / H0 in Myr for H0 = 67.4 km/s/Mpc (977.792 Gyr km/s/Mpc / 67.4).
const HUBBLE_TIME_MYR: f32 = 14_506.8;
/// Seed accretion relaxation time as a fraction of the local Hubble time 1/H(a).
const SEED_RELAX_HUBBLE_FRACTION: f32 = 0.02;
const CAUSAL_NODE_COUNT: usize = 8;
const TRACER_COUNT: u32 = 10_000;
/// Wireframe past-light-cone spokes are drawn only for the top N
/// most-active causal observers (mass-ordered observer table).
const TOP_CONE_OBSERVERS: u32 = 10;
/// Half-resolution bloom chain targets.
const BLOOM_WIDTH: u32 = 640;
const BLOOM_HEIGHT: u32 = 360;
const TETHER_CAP: u32 = 65_536;
const BOUNDARY_RES: u32 = 256;

// Canonical WZW triple (k_l, k_q, K) = (26, 8, 312) and the geometric
// saturation constants from shbt6 Section 2.
#[allow(dead_code)]
const WZW_K_L: f64 = 26.0;
#[allow(dead_code)]
const WZW_K_Q: f64 = 8.0;
#[allow(dead_code)]
const WZW_K: f64 = 312.0;
#[allow(dead_code)]
const GAMMA_GEOM: f64 = std::f64::consts::PI * std::f64::consts::PI / 4.0; // ~2.467401
/// N_sat expressed in scaled bits (1 scaled bit = 1e30 physical bits) so
/// all GPU register arithmetic stays inside f32 dynamic range.
#[allow(dead_code)]
const N_SAT_SCALED: f64 = 3.3119977e122 / 1.0e30; // 3.3119977e92
/// alpha_seed scaled: 1.3258316e-51 M_sun/bit * 1e30 = M_sun per scaled bit.
const ALPHA_SEED_SCALED: f64 = 1.3258316e-21;
/// Delta N condensation threshold: 1e57 bits = 1e27 scaled bits.
#[allow(dead_code)]
const DELTA_N_THRESH_SCALED: f64 = 1.0e27;
/// Normalized condensation threshold (fraction of the N_limit ceiling the
/// 3x3x3 basin must exceed before a candidate seed is registered):
/// eta_V * delta_c0 = (10/33) * 0.065610 = 0.019881818.
const DELTA_N_THRESH_NORM: f32 = 0.019881818;
/// Seed mass per unit of normalized overflow sum_{Omega} (N_local/N_limit - 1),
/// chosen so a condensation basin integrates to ~1e8-1e9 M_sun per the
/// canonical alpha_seed coupling in scaled-bit units.
const SEED_MASS_NORM: f32 = 1.0e4;
const LANDAUER_RATE: f64 = 906.0; // GW per M_sun of collapsed register mass
const FIXED_POINT_SCALE: f64 = 65536.0; // S = 2^16 (shbt9 CIC scale)
const TRACK_RADIUS_MPC: f32 = 12.0;

// shbt7 first-principles invariants (coset CFT SO(10)_312/SU(3)_8).
#[allow(dead_code)]
const C_EFF: f64 = 1325.0 / 154.0;            // coset central charge
const GAMMA_CFT: f64 = 1325.0 / 924.0;        // c_eff/6 Cardy ceiling
const Z_REF: f64 = 17.0;                       // modular onset reference
const S_INST_PREFACTOR: f64 = 6.7576509;      // 2*pi*c_eff/k_q = 1325pi/616
/// Instanton nucleation attempt rate A_0 (per unit normalized timestep).
const ATTEMPT_FREQ: f64 = 0.5;
/// Thermal Stinespring channel constants (shbt7 Section 4 / Thm 9.10).
const ETA_D: f64 = 23.0 / 33.0;
const Z_N: f64 = 7.356e10;
const DELTA_BBAR: f64 = 26.0 / 3.0;

/// Thermal Stinespring visible overlap w_vis(z) = (1-eta_D) +
/// eta_D/(1+(z_N/z)^Delta_Bbar) — shared by the HUD ledger, the engine
/// channel-assignment quench fraction, and the CPU telemetry replica.
fn stinespring_w_vis(z: f64) -> f64 {
    if z <= 0.0 {
        return 1.0 - ETA_D;
    }
    (1.0 - ETA_D) + ETA_D / (1.0 + (Z_N / z).powf(DELTA_BBAR))
}

/// Quenched fraction of the register: (1 - w_vis)/eta_D, 0 -> 1 as z -> 0.
fn stinespring_quench_fraction(z: f64) -> f64 {
    ((1.0 - stinespring_w_vis(z)) / ETA_D).clamp(0.0, 1.0)
}

/// Modular restoration rate |dw_vis/dz|(z) (Thm 9.13): the Stinespring
/// dilation source Gamma_S driving the dark ledger in the incubation
/// transport kernel. dw_vis/dz = eta_D * Delta * p / (z (1+p)^2) with
/// p = (Z_N/z)^Delta.
fn stinespring_dw_vis_dz(z: f64) -> f64 {
    if z <= 0.0 {
        return 0.0;
    }
    let zz = z.max(1.0e-3);
    let power = (Z_N / zz).powf(DELTA_BBAR);
    let denom = 1.0 + power;
    ETA_D * power * DELTA_BBAR / (zz * denom * denom)
}

// shbt8 Phase 1: the n-body uniform block is the byte-exact
// `GpuSimulationUniforms` defined in `units.rs` (Martel-Shapiro
// supercomoving KDK contract).

/// Mirrors `SimulationParameters` in seed_emergence.wgsl (16 x 4B = 64B).
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct EmergenceParams {
    grid_dim: u32,
    particle_count: u32,
    box_size: f32,
    delta_t: f32,
    redshift: f32,
    f_load: f32,
    gamma_geom: f32,
    delta_n_thresh: f32,
    alpha_mass: f32,
    landauer_rate: f32,
    track_radius: f32,
    fixed_point_scale: f32,
    // Repurposed slots (shbt7): A_0 nucleation attempt rate and the
    // per-frame decorrelation seed for the instanton tunneling draw.
    attempt_freq: f32,
    frame_seed: f32,
    mean_density: f32,
    // shbt9 slots: Wendland filter radius in grid cells and the sandbox
    // percolation-threshold scale (0.5 - 2.0).
    r_filter_cells: f32,
    percolation_scale: f32,
    // WGSL vec2 pad -> 80-byte uniform block (20 x f32).
    _pad2: [f32; 3],
}

/// Mirrors `SandboxGetParams` in causal_point_get.wgsl (32 bytes).
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct SandboxGetParams {
    particle_count: u32,
    sandbox_count: u32,
    dt: f32,
    kappa_get: f32,
    /// FDT 1/(3 sigma_v^2) prefactor.
    gamma_scale: f32,
    /// Comoving box size (Mpc/h).
    box_size: f32,
    /// UIIPM Stinespring projection angle (read-only; was `pad[0]`).
    stinespring_theta_rad: f32,
    /// UIIPM cobordism regime flag: 0 = Regime II (autonomous), 1 = Regime I (coupled).
    projection_regime_flag: u32,
}

/// GPU-side sandbox observer record (48 bytes, causal_point_get.wgsl
/// `SandboxObserver`). Upload-converted from the spec's 32-byte
/// `hud::CausalPointRecord` pool.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct SandboxObserverGpu {
    position: [f32; 3],
    cone_radius: f32,
    entropy_budget: f32,
    active_flag: u32,
    direction: [f32; 3],
    cone_angle: f32,
    decay_rate: f32,
    pad: f32,
}

impl From<HudCausalRecord> for SandboxObserverGpu {
    fn from(r: HudCausalRecord) -> Self {
        let [x, y, z, cone_radius] = r.position_world;
        let [r_entropy, _n_limit, c_get, active] = r.entropy_budget;
        // Cone axis: radially inward toward the box center.
        let center = [BOX_SIZE * 0.5; 3];
        let d = [center[0] - x, center[1] - y, center[2] - z];
        let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1.0e-4);
        Self {
            position: [x, y, z],
            cone_radius,
            entropy_budget: r_entropy,
            active_flag: active as u32,
            direction: [d[0] / len, d[1] / len, d[2] / len],
            cone_angle: 0.5,
            decay_rate: c_get.max(1.0e-3),
            pad: 0.0,
        }
    }
}

/// Mirrors `DiagUniforms` in diagnostics.wgsl (16 bytes).
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct DiagParams {
    particle_count: u32,
    k_min: f32,
    k_max: f32,
    v_max: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct CameraParams {
    view_proj: [[f32; 4]; 4],
    params: [f32; 4], // x: point extent, y: box_size, z: unwrap_transition, w: redshift
    aux: [f32; 4],    // xyz: camera world position, w: doppler beaming flag
    // x/y: viewport size in px; z/w: min/max SPH splat radius in px.
    params2: [f32; 4],
    // UIIPM projection channel: x = Stinespring angle theta (rad),
    // y = vis_scale = eta_A / (10/33), z = dark_scale = eta_D / (23/33),
    // w = regime flag (0 = Regime II autonomous, 1 = Regime I coupled).
    uiipm: [f32; 4],
    // Interactive research tools (0.0 in canonical default mode):
    // x = render_mode, y = rsd_mode, z = slab_active, w = slab_depth.
    research: [f32; 4],
}

// UIIPM uniform layout gates: uniform blocks are multiples of 16 bytes and the
// projection scalars sit inside 16-byte-aligned rows (std140-compatible with
// the WGSL `Camera` / `SandboxGetParams` blocks).
const _: () = assert!(std::mem::size_of::<CameraParams>() == 144);
const _: () = assert!(std::mem::size_of::<CameraParams>() % 16 == 0);
const _: () = assert!(std::mem::offset_of!(CameraParams, uiipm) == 112);
const _: () = assert!(std::mem::offset_of!(CameraParams, uiipm) % 16 == 0);
const _: () = assert!(std::mem::offset_of!(CameraParams, research) == 128);
const _: () = assert!(std::mem::size_of::<SandboxGetParams>() == 32);
const _: () = assert!(std::mem::size_of::<SandboxGetParams>() % 16 == 0);
const _: () = assert!(std::mem::offset_of!(SandboxGetParams, stinespring_theta_rad) == 24);
const _: () = assert!(std::mem::offset_of!(SandboxGetParams, projection_regime_flag) == 28);
const _: () = assert!(std::mem::offset_of!(SandboxGetParams, stinespring_theta_rad) / 16 == 1);
const _: () = assert!(std::mem::offset_of!(SandboxGetParams, projection_regime_flag) / 16 == 1);

/// Causal-observer render node (f64-free mirror of the WGSL CausalPoint
/// record): 64 bytes, 16-byte aligned.
#[repr(C, align(16))]
#[derive(Copy, Clone, Pod, Zeroable)]
struct CausalRenderNode {
    center: [f32; 3],
    radius: f32,
    entropy_budget: f32,
    get_cost: f32,
    collapse_phase: f32,
    active_flag: u32,
    seed_index: u32,
    pad: [u32; 3],
    projection_dir: [f32; 3],
    pad2: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct CausalRenderUniforms {
    view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    // x: box size, y: time, z: entropy master scale, w: billboard half-extent.
    params: [f32; 4],
}

/// Mirrors the `CausalObserver` records of causal_cone_render.wgsl and
/// causal_sphere_render.wgsl: 48 bytes, 16-byte aligned.
#[repr(C, align(16))]
#[derive(Copy, Clone, Default, Pod, Zeroable)]
struct CausalObserver {
    position: [f32; 3],
    radius: f32,
    entropy_budget: f32,
    active_flag: u32,
    cone_direction: [f32; 3],
    cone_angle: f32,
    pad: [f32; 2],
}

/// Mirrors `CrystallizationEvent` in dual_channel_render.wgsl (32B stride).
#[repr(C, align(16))]
#[derive(Copy, Clone, Default, Pod, Zeroable)]
struct CrystallizationEventGpu {
    origin: [f32; 3],
    start_time: f32,
    intensity: f32,
    pad: [f32; 3],
}

/// Mirrors `CondensationSeed` in holographic_post.wgsl (32B stride):
/// screen-space glitch emitters fed from the emergent seed table.
#[repr(C, align(16))]
#[derive(Copy, Clone, Default, Pod, Zeroable)]
struct CondensingSeedGpu {
    screen_pos: [f32; 2],
    saturation: f32,
    lifetime: f32,
    pad: [f32; 4],
}

/// Mirrors `GlitchUniforms` in holographic_post.wgsl (48B): the
/// condensation-glitch emitters' count plus the toggle/intensity
/// controls (shbt8 refinement — subtle, localized nuance).
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct GlitchUniforms {
    count: u32,
    intensity: f32,
    enabled: u32,
    _pad: [u32; 9],
}

/// Mirrors `Tracer` in entropy_tracer.wgsl (32B stride).
#[repr(C, align(16))]
#[derive(Copy, Clone, Default, Pod, Zeroable)]
struct TracerGpu {
    pos: [f32; 3],
    lifetime: f32,
    vel: [f32; 3],
    entropy_val: f32,
    pad: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct TracerParams {
    dt: f32,
    max_lifetime: f32,
    grid_dim: u32,
    step_scale: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct TracerCamera {
    view_proj: [[f32; 4]; 4],
    params: [f32; 4],
}

/// One decoded emergent seed record from the GPU `active_seeds` buffer
/// (32 bytes: position vec4 + dynamics vec4).
#[derive(Copy, Clone, Default)]
struct EmergentSeed {
    pos: [f32; 3],
    mass_msun: f32,
    #[allow(dead_code)]
    m_dot: f32,
    p_debt_gw: f32,
    seed_id: f32,
}

/// Asynchronous GPU readback slot for the emergent-seed telemetry channel
/// (tracking state + active seed table). On native targets the map is
/// completed synchronously each frame; on wasm32 the completion callback
/// drops the bytes into `slot` for the next frame.
struct SeedReadback {
    staging: Buffer,
    slot: Rc<RefCell<Option<Vec<u8>>>>,
    /// Set by the map_async completion callback; cleared on unmap.
    mapped: Arc<AtomicBool>,
    map_calls: Arc<AtomicU32>,
    map_errors: Arc<AtomicU32>,
    map_err_text: Arc<std::sync::Mutex<String>>,
    in_flight: bool,
    map_started: bool,
}

/// WebGPU engine driving the SHBT cosmological visualizer.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub struct ShbtWebGpuEngine {
    device: Device,
    queue: Queue,
    #[allow(dead_code)] // surface is only consumed on wasm32 targets
    surface: Option<Surface<'static>>,
    #[allow(dead_code)]
    surface_config: Option<SurfaceConfiguration>,

    // Compute + render pipelines.
    emergence_cic_pipeline: ComputePipeline,
    emergence_detect_pipeline: ComputePipeline,
    emergence_track_pipeline: ComputePipeline,
    emergence_compact_pipeline: ComputePipeline,
    emergence_resolve_pipeline: ComputePipeline,
    // shbt13 Stage-3 lifecycle: carry + agglomerative merge passes.
    emergence_carry_pipeline: ComputePipeline,
    emergence_merge_pipeline: ComputePipeline,
    /// shbt9 Pass 1.5: Wendland C4 percolation convolution.
    emergence_convo_pipeline: ComputePipeline,
    /// shbt10 continuum: incubation diffusion + Stinespring ledger and
    /// the regularized seed-potential solve (Thms 9.13/9.14).
    incubation_pipeline: ComputePipeline,
    seed_potential_pipeline: ComputePipeline,
    /// shbt10 continuum hydro: fixed-point CIC deposition and the
    /// thermodynamic pressure solve feeding the KDK pressure force.
    hydro_deposit_pipeline: ComputePipeline,
    hydro_pressure_pipeline: ComputePipeline,
    /// shbt9 sandbox observer GET + FDT backaction pass.
    sandbox_get_pipeline: ComputePipeline,
    /// shbt9 diagnostics: clear / P(k) reduce / phase-space raster.
    diag_clear_pipeline: ComputePipeline,
    diag_power_pipeline: ComputePipeline,
    diag_phase_pipeline: ComputePipeline,
    compute_pipeline: ComputePipeline,
    /// Second half of the true-KDK step (kick 2 after the PM field is re-solved at the drifted x).
    advance_kick2_pipeline: ComputePipeline,
    /// Particle-mesh self-gravity (pm_gravity.wgsl): deterministic fixed-point CIC deposit, separable
    /// DFT Poisson solve with G(0) = 0, spectral gradient into the force_grid texture.
    pm_bgl: BindGroupLayout,
    pm_pipelines: Vec<ComputePipeline>,
    pm_params_buffer: Buffer,
    pm_dens_buffer: Buffer,
    pm_wa_buffer: Buffer,
    pm_wb_buffer: Buffer,
    pm_rho_buffer: Buffer,
    /// Validation mode: gravity only (PM); seed / GET / incubation / pressure channels and the
    /// emergence passes are switched off.
    pm_only: bool,
    /// compute-only frame (no render passes): used by `advance_physical`
    physics_only_frame: bool,
    render_pipeline: RenderPipeline,
    render_pipeline_dark: RenderPipeline,
    post_pipeline: RenderPipeline,
    bloom_pipeline: RenderPipeline,
    bloom_bgl: BindGroupLayout,
    bloom_a_tex: Texture,
    bloom_b_tex: Texture,
    bloom_ubo_h: Buffer,
    bloom_ubo_v: Buffer,
    causal_pipeline: RenderPipeline,
    tether_pipeline: RenderPipeline,
    cone_pipeline: RenderPipeline,
    sphere_pipeline: RenderPipeline,
    tracer_compute_pipeline: ComputePipeline,
    tracer_render_pipeline: RenderPipeline,

    // Bind group layouts.
    emergence_g0_bgl: BindGroupLayout,
    emergence_g1_bgl: BindGroupLayout,
    sandbox_bgl: BindGroupLayout,
    diag_bgl: BindGroupLayout,
    compute_bgl: BindGroupLayout,
    compute_g1_bgl: BindGroupLayout,
    render_bgl: BindGroupLayout,
    render_g1_bgl: BindGroupLayout,
    post_bgl: BindGroupLayout,
    causal_bgl: BindGroupLayout,
    tether_bgl: BindGroupLayout,
    observer_bgl: BindGroupLayout,
    tracer_compute_bgl: BindGroupLayout,
    tracer_render_bgl: BindGroupLayout,
    tracer_cam_bgl: BindGroupLayout,
    #[allow(dead_code)]
    empty_bgl: BindGroupLayout,
    empty_bg: BindGroup,

    // Zero-allocation ping-pong particle buffers (ParticleBuffer_Ping /
    // ParticleBuffer_Pong in the shbt6 spec).
    particle_buffers: [Buffer; 2],

    // Emergent condensation buffers.
    emergence_params_buffer: Buffer,
    grid_density_buffer: Buffer,
    /// Wendland-smoothed overflow field (shbt9 resolution invariance).
    smoothed_buffer: Buffer,
    tracking_state_buffer: Buffer,
    seed_candidates_buffer: Buffer,
    active_seeds_buffer: Buffer,
    prev_seeds_buffer: Buffer,

    // shbt10 continuum transport + hydrodynamic grids (Thms 9.13-9.15).
    rho_tot_atomic_buffer: Buffer,
    rho_baryon_atomic_buffer: Buffer,
    rho_baryon_buffer: Buffer,
    pressure_baryon_buffer: Buffer,
    dark_ledger_buffer: Buffer,
    seed_mass_grid_buffer: Buffer,
    seed_potential_buffer: Buffer,

    // Sandbox observer + diagnostics buffers (shbt9 Phase 1-2).
    sandbox_params_buffer: Buffer,
    sandbox_observers_buffer: Buffer,
    diag_params_buffer: Buffer,
    power_spectrum_buffer: Buffer,
    phase_space_tex: Texture,

    // Stinespring tether buffers.
    tether_vertex_buffer: Buffer,
    tether_indirect_buffer: Buffer,

    // History crystallization / glitch buffers.
    events_buffer: Buffer,
    event_count_buffer: Buffer,
    condensing_buffer: Buffer,
    glitch_buffer: Buffer,

    // Causal observer buffers (cones + entropy spheres + fresnel shells).
    observer_buffer: Buffer,
    causal_buffer: Buffer,
    causal_uniform_buffer: Buffer,
    causal_observer_uniform_buffer: Buffer,

    // Tracer buffers.
    tracer_buffer: Buffer,
    tracer_params_buffer: Buffer,
    tracer_camera_buffer: Buffer,

    cosmo_buffer: Buffer,
    /// Physical metrology context: code-unit conversions, Tier-1
    /// background distances, and per-step KDK uniform assembly.
    metrology: units::MetrologyPipeline,
    camera_buffer: Buffer,
    post_buffer: Buffer,
    seed_buffer: Buffer,
    telemetry_buffer: Buffer,

    #[cfg(target_arch = "wasm32")]
    capture_target: Option<Texture>,
    #[cfg(target_arch = "wasm32")]
    capture_staging: Option<Buffer>,
    #[cfg(target_arch = "wasm32")]
    capture_post_pipeline: Option<RenderPipeline>,
    #[cfg(target_arch = "wasm32")]
    capture_post_bgl: Option<BindGroupLayout>,

    density_tex: Texture,
    force_tex: Texture,
    entropy_tex: Texture,
    boundary_tex: Texture,
    visible_tex: Texture,
    distortion_tex: Texture,
    sampler: Sampler,
    readback: SeedReadback,

    num_particles: u32,
    /// UIIPM read-only Stinespring angle / regime metadata streamed into the
    /// sandbox GET uniform (canonical lock theta_0, base tier by default).
    ledger_stinespring_theta_rad: f32,
    ledger_projection_regime_flag: u32,
    mean_raw_total: f64,
    timeline: TimelineController,
    frame_index: u64,
    redshift: f64,
    delta_n_bits: f64,
    seed_count: u32,
    debug_grid_stats: String,
    drain_ticks: u32,
    /// wasm-only: cumulative mapAsync rejections; above a threshold the
    /// seed telemetry channel falls back to a CPU replica of the
    /// condensation kernel (headless-Chromium mapAsync limitation).
    cpu_fallback_errors: u32,
    #[allow(dead_code)] // read only under the wasm32 CPU fallback
    /// (seed_id, comoving position, banked mass) for CPU tracking.
    #[allow(dead_code)] // read only under the wasm32 CPU fallback
    emergent_seeds: Vec<EmergentSeed>,
    known_seed_ids: Vec<f32>,
    events: Vec<CrystallizationEventGpu>,
    channel_a: f32,
    channel_b: f32,
    unwrap_transition: f32,
    lensing_strength: f32,
    dispersion_coeff: f32,
    dark_glow_intensity: f32,
    dark_glow_radius: f32,
    doppler_enabled: bool,
    glitch_intensity: f32,
    glitch_enabled: bool,
    bloom_intensity: f32,
    fog_density: f32,
    pub show_observers: bool,
    render_mode: u32,
    rsd_mode: u32,
    slab_active: bool,
    slab_depth: f32,
    split_lcdm: bool,
    /// shbt9 sandbox control block (DOM sliders -> engine state).
    controls: hud::SimulationControls,
    /// User-dispatched causal-point observer pool (click-to-measure):
    /// fixed-capacity, zero heap allocation inside the frame loop.
    sandbox_observers: [HudCausalRecord; 1024],
    sandbox_count: usize,
    /// Cached inverse view-projection for click unprojection.
    inv_view_proj: [[f32; 4]; 4],
    /// Cinematic camera override (shbt10 `update_cosmic_state`):
    /// (eye, look-at) in world coordinates; `None` resumes the
    /// procedural orbit.
    camera_override: Option<([f32; 3], [f32; 3])>,
    /// Offline deterministic stepping frame counter (Theorem 15 fixed increments).
    pub deterministic_step: usize,
    /// D_ms/D_s ratios for the 4-slice lens stack (z_s = 4.0).
    lens_slice_ratios: [f32; 4],
    telemetry: VisualizerTelemetry,
    buffer_index: usize,
    width: u32,
    height: u32,
}

// Shared pipeline construction (target-independent).
impl ShbtWebGpuEngine {
    fn uniform_entry(binding: u32, visibility: ShaderStages) -> BindGroupLayoutEntry {
        BindGroupLayoutEntry {
            binding,
            visibility,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }
    }

    fn storage_entry(binding: u32, visibility: ShaderStages, read_only: bool) -> BindGroupLayoutEntry {
        BindGroupLayoutEntry {
            binding,
            visibility,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }
    }

    fn tex3d_entry(binding: u32, visibility: ShaderStages) -> BindGroupLayoutEntry {
        BindGroupLayoutEntry {
            binding,
            visibility,
            ty: BindingType::Texture {
                sample_type: TextureSampleType::Float { filterable: true },
                view_dimension: TextureViewDimension::D3,
                multisampled: false,
            },
            count: None,
        }
    }

    fn tex2d_entry(binding: u32, visibility: ShaderStages) -> BindGroupLayoutEntry {
        BindGroupLayoutEntry {
            binding,
            visibility,
            ty: BindingType::Texture {
                sample_type: TextureSampleType::Float { filterable: true },
                view_dimension: TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        }
    }

    fn sampler_entry(binding: u32, visibility: ShaderStages) -> BindGroupLayoutEntry {
        BindGroupLayoutEntry {
            binding,
            visibility,
            ty: BindingType::Sampler(SamplerBindingType::Filtering),
            count: None,
        }
    }

    fn additive_blend() -> Option<BlendState> {
        Some(BlendState {
            color: BlendComponent {
                src_factor: BlendFactor::One,
                dst_factor: BlendFactor::One,
                operation: BlendOperation::Add,
            },
            alpha: BlendComponent {
                src_factor: BlendFactor::One,
                dst_factor: BlendFactor::One,
                operation: BlendOperation::Add,
            },
        })
    }

    fn dual_target_desc() -> [Option<ColorTargetState>; 2] {
        [
            Some(ColorTargetState {
                format: TARGET_FORMAT,
                blend: Self::additive_blend(),
                write_mask: ColorWrites::ALL,
            }),
            Some(ColorTargetState {
                format: TARGET_FORMAT,
                blend: Self::additive_blend(),
                write_mask: ColorWrites::ALL,
            }),
        ]
    }

    /// Bind group layouts for the emergent condensation tri-pass kernel.
    fn build_emergence_layouts(device: &Device) -> (BindGroupLayout, BindGroupLayout) {
        let g0 = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("emergence group0 layout"),
            entries: &[
                Self::uniform_entry(0, ShaderStages::COMPUTE),
                Self::storage_entry(1, ShaderStages::COMPUTE, true),
                Self::storage_entry(2, ShaderStages::COMPUTE, false),
            ],
        });
        let g1 = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("emergence group1 layout"),
            entries: &[
                Self::storage_entry(0, ShaderStages::COMPUTE, false),
                Self::storage_entry(1, ShaderStages::COMPUTE, false),
                Self::storage_entry(2, ShaderStages::COMPUTE, true),
                Self::storage_entry(3, ShaderStages::COMPUTE, false),
                // shbt9: Wendland-smoothed overflow field.
                Self::storage_entry(4, ShaderStages::COMPUTE, false),
                // shbt10: dark ledger, seed mass, and regularized seed
                // potential grids (Thms 9.13/9.14).
                Self::storage_entry(5, ShaderStages::COMPUTE, false),
                Self::storage_entry(6, ShaderStages::COMPUTE, false),
                Self::storage_entry(7, ShaderStages::COMPUTE, false),
            ],
        });
        (g0, g1)
    }

    fn build_emergence_pipelines(
        device: &Device,
        g0: &BindGroupLayout,
        g1: &BindGroupLayout,
    ) -> (
        ComputePipeline,
        ComputePipeline,
        ComputePipeline,
        ComputePipeline,
        ComputePipeline,
        ComputePipeline,
        ComputePipeline,
        ComputePipeline,
    ) {
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("seed_emergence.wgsl"),
            source: ShaderSource::Wgsl(include_str!("shaders/seed_emergence.wgsl").into()),
        });
        let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("emergence pipeline layout"),
            bind_group_layouts: &[g0, g1],
            push_constant_ranges: &[],
        });
        let mk = |label: &str, entry: &str| {
            device.create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                module: &shader,
                entry_point: entry,
            })
        };
        (
            mk("cic accumulate", "cs_accumulate_cic"),
            mk("condensation detect", "cs_detect_condensation"),
            mk("temporal tracking", "cs_temporal_tracking"),
            mk("wendland convolve", "cs_convolve_overflow"),
            mk("incubation transport", "step_incubation_transport"),
            mk("seed potential solve", "solve_seed_potential"),
            mk("defect carry", "cs_seed_carry"),
            mk("defect merge", "cs_seed_merge"),
        )
    }

    /// Serial, cell-ordered candidate compaction (`cs_compact_candidates`): makes the seed
    /// candidate order independent of thread scheduling.
    fn build_compact_pipeline(
        device: &Device,
        g0: &BindGroupLayout,
        g1: &BindGroupLayout,
        entry: &str,
    ) -> ComputePipeline {
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("seed_emergence.wgsl (extra entry)"),
            source: ShaderSource::Wgsl(include_str!("shaders/seed_emergence.wgsl").into()),
        });
        let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("emergence compaction layout"),
            bind_group_layouts: &[g0, g1],
            push_constant_ranges: &[],
        });
        device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&layout),
            module: &shader,
            entry_point: entry,
        })
    }

    /// cs_sandbox_get (causal_point_get.wgsl): group 0 bindings 4-6 —
    /// sandbox observer records, the sandbox params uniform, and the
    /// engine particle buffer under its 48-byte layout.
    fn build_sandbox_pipeline(device: &Device) -> (BindGroupLayout, ComputePipeline) {
        let bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("sandbox GET layout"),
            entries: &[
                Self::storage_entry(4, ShaderStages::COMPUTE, false),
                Self::uniform_entry(5, ShaderStages::COMPUTE),
                Self::storage_entry(6, ShaderStages::COMPUTE, false),
            ],
        });
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("causal_point_get.wgsl (sandbox pass)"),
            source: ShaderSource::Wgsl(include_str!("shaders/causal_point_get.wgsl").into()),
        });
        let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("sandbox GET pipeline layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("cs_sandbox_get pipeline"),
            layout: Some(&layout),
            module: &shader,
            entry_point: "cs_sandbox_get",
        });
        (bgl, pipeline)
    }

    /// diagnostics.wgsl (shbt9): P(k) reduction + (x, v_x) phase-space
    /// rasterization into a 256x256 RGBA8 storage texture.
    fn build_diag_pipelines(
        device: &Device,
    ) -> (BindGroupLayout, ComputePipeline, ComputePipeline, ComputePipeline) {
        let bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("diagnostics layout"),
            entries: &[
                Self::uniform_entry(0, ShaderStages::COMPUTE),
                Self::storage_entry(1, ShaderStages::COMPUTE, true),
                Self::storage_entry(2, ShaderStages::COMPUTE, false),
                BindGroupLayoutEntry {
                    binding: 3,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::StorageTexture {
                        access: StorageTextureAccess::WriteOnly,
                        format: TextureFormat::Rgba8Unorm,
                        view_dimension: TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("diagnostics.wgsl"),
            source: ShaderSource::Wgsl(include_str!("shaders/diagnostics.wgsl").into()),
        });
        let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("diagnostics pipeline layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let mk = |label: &str, entry: &str| {
            device.create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                module: &shader,
                entry_point: entry,
            })
        };
        (
            bgl,
            mk("diag clear", "clear_diagnostics"),
            mk("diag P(k)", "reduce_power_spectrum"),
            mk("diag phase-space", "project_phase_space"),
        )
    }

    /// nbody_pm bind group layouts: group 0 (cosmo + particles + PM grid +
    /// emergent seeds), group 1 (Stinespring tether emission buffers).
    fn build_compute_layouts(device: &Device) -> (BindGroupLayout, BindGroupLayout) {
        let g0 = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("nbody_pm group0 layout"),
            entries: &[
                Self::uniform_entry(0, ShaderStages::COMPUTE),
                Self::storage_entry(1, ShaderStages::COMPUTE, false),
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::StorageTexture {
                        access: StorageTextureAccess::WriteOnly,
                        format: TextureFormat::R32Float,
                        view_dimension: TextureViewDimension::D3,
                    },
                    count: None,
                },
                Self::tex3d_entry(3, ShaderStages::COMPUTE),
                Self::sampler_entry(4, ShaderStages::COMPUTE),
                Self::storage_entry(5, ShaderStages::COMPUTE, true),
                Self::storage_entry(6, ShaderStages::COMPUTE, true),
                // shbt10 continuum hydro grids: atomic CIC deposits,
                // unpacked baryon density, thermodynamic pressure, and
                // the regularized incubation seed potential (Thm 9.15).
                Self::storage_entry(7, ShaderStages::COMPUTE, false),
                Self::storage_entry(8, ShaderStages::COMPUTE, false),
                Self::storage_entry(9, ShaderStages::COMPUTE, false),
                Self::storage_entry(10, ShaderStages::COMPUTE, false),
                Self::storage_entry(11, ShaderStages::COMPUTE, true),
            ],
        });
        let g1 = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("nbody_pm tether group1 layout"),
            entries: &[
                Self::storage_entry(0, ShaderStages::COMPUTE, false),
                Self::storage_entry(1, ShaderStages::COMPUTE, false),
            ],
        });
        (g0, g1)
    }

    /// dual_channel_render layouts: group 0 (particles + camera), group 1
    /// (crystallization events + emergent seed table).
    fn build_render_layouts(device: &Device) -> (BindGroupLayout, BindGroupLayout) {
        let g0 = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("dual_channel group0 layout"),
            entries: &[
                Self::storage_entry(0, ShaderStages::VERTEX, true),
                Self::uniform_entry(1, ShaderStages::VERTEX_FRAGMENT),
            ],
        });
        let g1 = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("dual_channel group1 layout"),
            entries: &[
                Self::storage_entry(0, ShaderStages::VERTEX_FRAGMENT, true),
                Self::uniform_entry(1, ShaderStages::VERTEX_FRAGMENT),
                Self::storage_entry(2, ShaderStages::VERTEX, true),
                Self::storage_entry(3, ShaderStages::VERTEX, true),
            ],
        });
        (g0, g1)
    }

    fn build_post_layout(device: &Device) -> BindGroupLayout {
        device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("holographic_post bind group layout"),
            entries: &[
                Self::tex2d_entry(0, ShaderStages::FRAGMENT),
                Self::tex2d_entry(1, ShaderStages::FRAGMENT),
                Self::sampler_entry(2, ShaderStages::FRAGMENT),
                Self::uniform_entry(3, ShaderStages::FRAGMENT),
                Self::storage_entry(4, ShaderStages::FRAGMENT, true),
                Self::tex2d_entry(5, ShaderStages::FRAGMENT),
                Self::storage_entry(6, ShaderStages::FRAGMENT, true),
                Self::uniform_entry(7, ShaderStages::FRAGMENT),
                Self::tex2d_entry(8, ShaderStages::FRAGMENT),
                // shbt9: phase-space diagnostic texture (split viewport).
                Self::tex2d_entry(9, ShaderStages::FRAGMENT),
            ],
        })
    }

    /// Half-res render target for the bloom chain (Enhancement 12).
    fn mk_bloom_target(device: &Device, label: &str) -> Texture {
        device.create_texture(&TextureDescriptor {
            label: Some(label),
            size: Extent3d {
                width: BLOOM_WIDTH,
                height: BLOOM_HEIGHT,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TARGET_FORMAT,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
    }

    fn mk_bloom_ubo(device: &Device, label: &str, dir: [f32; 2], texel: [f32; 2], threshold: f32) -> Buffer {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::bytes_of(&[
                dir[0], dir[1], texel[0], texel[1], threshold, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ]),
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        })
    }

    /// Separable-Gaussian bloom pre-pass (Enhancement 12): tex@0 + sampler
    /// @1 + BloomUniforms@2 -> half-res Rgba16Float.
    fn build_bloom_pipeline(device: &Device) -> (BindGroupLayout, RenderPipeline) {
        let bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("bloom layout"),
            entries: &[
                Self::tex2d_entry(0, ShaderStages::FRAGMENT),
                Self::sampler_entry(1, ShaderStages::FRAGMENT),
                Self::uniform_entry(2, ShaderStages::FRAGMENT),
            ],
        });
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("bloom_blur.wgsl"),
            source: ShaderSource::Wgsl(include_str!("shaders/bloom_blur.wgsl").into()),
        });
        let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("bloom pipeline layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("bloom pipeline"),
            layout: Some(&layout),
            vertex: VertexState {
                module: &shader,
                entry_point: "vs_bloom",
                buffers: &[],
            },
            fragment: Some(FragmentState {
                module: &shader,
                entry_point: "fs_bloom",
                targets: &[Some(ColorTargetState {
                    format: TARGET_FORMAT,
                    blend: Some(BlendState::REPLACE),
                    write_mask: ColorWrites::ALL,
                })],
            }),
            primitive: PrimitiveState::default(),
            depth_stencil: None,
            multisample: MultisampleState::default(),
            multiview: None,
        });
        (bgl, pipeline)
    }

    fn bloom_bind_group(&self, src: &Texture, ubo: &Buffer) -> BindGroup {
        self.device.create_bind_group(&BindGroupDescriptor {
            label: Some("bloom bind group"),
            layout: &self.bloom_bgl,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(
                        &src.create_view(&TextureViewDescriptor::default()),
                    ),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Sampler(&self.sampler),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: ubo.as_entire_binding(),
                },
            ],
        })
    }

    fn build_aux_pipelines(
        device: &Device,
    ) -> (
        BindGroupLayout,
        RenderPipeline,
        BindGroupLayout,
        RenderPipeline,
        RenderPipeline,
        BindGroupLayout,
        ComputePipeline,
        BindGroupLayout,
        BindGroupLayout,
        RenderPipeline,
    ) {
        // Stinespring tether line list.
        let tether_bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("tether render layout"),
            entries: &[
                Self::uniform_entry(0, ShaderStages::VERTEX),
                Self::storage_entry(1, ShaderStages::VERTEX, true),
            ],
        });
        let tether_shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("tether_render.wgsl"),
            source: ShaderSource::Wgsl(include_str!("shaders/tether_render.wgsl").into()),
        });
        let tether_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("tether pipeline layout"),
            bind_group_layouts: &[&tether_bgl],
            push_constant_ranges: &[],
        });
        let tether_pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("stinespring tether pipeline"),
            layout: Some(&tether_layout),
            vertex: VertexState {
                module: &tether_shader,
                entry_point: "vs_tether",
                buffers: &[],
            },
            fragment: Some(FragmentState {
                module: &tether_shader,
                entry_point: "fs_tether",
                targets: &Self::dual_target_desc(),
            }),
            primitive: PrimitiveState {
                topology: PrimitiveTopology::LineList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: MultisampleState::default(),
            multiview: None,
        });

        // Causal observer cone + entropy sphere passes share one layout.
        let observer_bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("causal observer layout"),
            entries: &[
                Self::storage_entry(0, ShaderStages::VERTEX, true),
                Self::uniform_entry(1, ShaderStages::VERTEX_FRAGMENT),
            ],
        });
        let observer_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("observer pipeline layout"),
            bind_group_layouts: &[&observer_bgl],
            push_constant_ranges: &[],
        });

        let cone_shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("causal_cone_render.wgsl"),
            source: ShaderSource::Wgsl(
                include_str!("shaders/causal_cone_render.wgsl").into(),
            ),
        });
        let cone_pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("past light cone pipeline"),
            layout: Some(&observer_layout),
            vertex: VertexState {
                module: &cone_shader,
                entry_point: "vs_cone_wireframe",
                buffers: &[],
            },
            fragment: Some(FragmentState {
                module: &cone_shader,
                entry_point: "fs_cone_wireframe",
                targets: &Self::dual_target_desc(),
            }),
            primitive: PrimitiveState {
                topology: PrimitiveTopology::LineList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: MultisampleState::default(),
            multiview: None,
        });

        let sphere_shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("causal_sphere_render.wgsl"),
            source: ShaderSource::Wgsl(
                include_str!("shaders/causal_sphere_render.wgsl").into(),
            ),
        });
        let sphere_pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("entropy budget sphere pipeline"),
            layout: Some(&observer_layout),
            vertex: VertexState {
                module: &sphere_shader,
                entry_point: "vs_entropy_sphere",
                buffers: &[],
            },
            fragment: Some(FragmentState {
                module: &sphere_shader,
                entry_point: "fs_entropy_sphere",
                targets: &Self::dual_target_desc(),
            }),
            primitive: PrimitiveState::default(),
            depth_stencil: None,
            multisample: MultisampleState::default(),
            multiview: None,
        });

        // Entropy tracer compute + render pipelines.
        let tracer_compute_bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("tracer compute layout"),
            entries: &[
                Self::storage_entry(0, ShaderStages::COMPUTE, false),
                Self::tex3d_entry(1, ShaderStages::COMPUTE),
                Self::sampler_entry(2, ShaderStages::COMPUTE),
                Self::uniform_entry(3, ShaderStages::COMPUTE),
            ],
        });
        let tracer_render_bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("tracer render layout"),
            entries: &[Self::storage_entry(0, ShaderStages::VERTEX, true)],
        });
        let tracer_shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("entropy_tracer.wgsl"),
            source: ShaderSource::Wgsl(include_str!("shaders/entropy_tracer.wgsl").into()),
        });
        let tracer_compute_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("tracer compute layout"),
            bind_group_layouts: &[&tracer_compute_bgl],
            push_constant_ranges: &[],
        });
        let tracer_compute_pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("entropy tracer integrate"),
            layout: Some(&tracer_compute_layout),
            module: &tracer_shader,
            entry_point: "cs_integrate_streamlines",
        });
        let tracer_cam_bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("tracer camera layout"),
            entries: &[Self::uniform_entry(0, ShaderStages::VERTEX_FRAGMENT)],
        });
        let tracer_render_shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("tracer_render.wgsl"),
            source: ShaderSource::Wgsl(include_str!("shaders/tracer_render.wgsl").into()),
        });
        let tracer_render_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("tracer render layout"),
            bind_group_layouts: &[&tracer_render_bgl, &tracer_cam_bgl],
            push_constant_ranges: &[],
        });
        let tracer_render_pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("entropy streamline pipeline"),
            layout: Some(&tracer_render_layout),
            vertex: VertexState {
                module: &tracer_render_shader,
                entry_point: "vs_tracer",
                buffers: &[],
            },
            fragment: Some(FragmentState {
                module: &tracer_render_shader,
                entry_point: "fs_tracer",
                targets: &Self::dual_target_desc(),
            }),
            primitive: PrimitiveState::default(),
            depth_stencil: None,
            multisample: MultisampleState::default(),
            multiview: None,
        });

        (
            tether_bgl,
            tether_pipeline,
            observer_bgl,
            cone_pipeline,
            sphere_pipeline,
            tracer_compute_bgl,
            tracer_compute_pipeline,
            tracer_render_bgl,
            tracer_cam_bgl,
            tracer_render_pipeline,
        )
    }

    /// Causal-observer Fresnel shell pass (shbt5): instanced billboards
    /// that inject synthetic ripple shear/convergence rings into Channel B.
    /// Entry points live on @group(1) inside causal_point_get.wgsl, so the
    /// pipeline layout uses an empty bind-group-0 layout.
    fn build_causal_pipeline(
        device: &Device,
    ) -> (RenderPipeline, BindGroupLayout, BindGroupLayout) {
        let empty_bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("empty group0 layout"),
            entries: &[],
        });
        let causal_bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("causal render bind group layout"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::VERTEX_FRAGMENT,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::VERTEX,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let causal_shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("causal_point_get.wgsl (render stage)"),
            source: ShaderSource::Wgsl(include_str!("shaders/causal_point_get.wgsl").into()),
        });
        let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("causal pipeline layout"),
            bind_group_layouts: &[&empty_bgl, &causal_bgl],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("causal fresnel render pipeline"),
            layout: Some(&layout),
            vertex: VertexState {
                module: &causal_shader,
                entry_point: "vs_causal",
                buffers: &[],
            },
            fragment: Some(FragmentState {
                module: &causal_shader,
                entry_point: "fs_causal",
                targets: &Self::dual_target_desc(),
            }),
            primitive: PrimitiveState::default(),
            depth_stencil: None,
            multisample: MultisampleState::default(),
            multiview: None,
        });
        (pipeline, empty_bgl, causal_bgl)
    }

    /// Allocate the 3D force grid texture and fill it with the primordial
    /// PM potential field (low-frequency displacement ripples only — the
    /// emergent condensation kernel owns all seed gravity now).
    fn make_force_grid(device: &Device, queue: &Queue) -> Texture {
        let size = Extent3d {
            width: GRID_DIM,
            height: GRID_DIM,
            depth_or_array_layers: GRID_DIM,
        };
        let texture = device.create_texture(&TextureDescriptor {
            label: Some("force_grid"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D3,
            format: TextureFormat::Rgba16Float,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST | TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        // Pure PM background field: a smooth, low-amplitude curl-free
        // potential with zero embedded attractors.
        let mut voxels = vec![[0f32; 4]; (GRID_DIM * GRID_DIM * GRID_DIM) as usize];
        for z in 0..GRID_DIM {
            for y in 0..GRID_DIM {
                for x in 0..GRID_DIM {
                    let idx = (x + y * GRID_DIM + z * GRID_DIM * GRID_DIM) as usize;
                    // rgb: gradient of the PM potential. It is zero until the first PM solve
                    // (pm_gravity.wgsl) fills it from the evolved particle distribution; the former
                    // static sinusoidal ripple injected a fixed box-scale (|m| <= 2) force pattern.
                    voxels[idx] = [
                        0.0,
                        0.0,
                        0.0,
                        // Alpha: evolved projected density rho/rho_bar for the GET entropic
                        // channel (F_GET = -kappa_GET * grad ln rho_proj); uniform until the
                        // first PM solve.
                        1.0,
                    ];
                }
            }
        }
        let mut bytes = Vec::with_capacity(voxels.len() * 8);
        for v in &voxels {
            for c in v {
                bytes.extend_from_slice(&f32_to_f16(*c).to_le_bytes());
            }
        }
        queue.write_texture(
            ImageCopyTexture {
                texture: &texture,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            &bytes,
            ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(GRID_DIM * 8),
                rows_per_image: Some(GRID_DIM),
            },
            size,
        );
        texture
    }

    /// 3D entropic density texture sampled by the tracer advection kernel
    /// (`entropy_field_3d`): a smooth rho_E field with low-frequency basins.
    fn make_entropy_field(device: &Device, queue: &Queue) -> Texture {
        let size = Extent3d {
            width: GRID_DIM,
            height: GRID_DIM,
            depth_or_array_layers: GRID_DIM,
        };
        let texture = device.create_texture(&TextureDescriptor {
            label: Some("entropy_field_3d"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D3,
            format: TextureFormat::Rgba16Float,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let mut voxels = vec![[0f32; 4]; (GRID_DIM * GRID_DIM * GRID_DIM) as usize];
        for z in 0..GRID_DIM {
            for y in 0..GRID_DIM {
                for x in 0..GRID_DIM {
                    let p = [
                        x as f32 / GRID_DIM as f32,
                        y as f32 / GRID_DIM as f32,
                        z as f32 / GRID_DIM as f32,
                    ];
                    let idx = (x + y * GRID_DIM + z * GRID_DIM * GRID_DIM) as usize;
                    let e = 0.4
                        + 0.25 * (p[0] * 6.2831).sin() * (p[1] * 6.2831).cos()
                        + 0.25 * (p[1] * 12.566).sin() * (p[2] * 6.2831).cos()
                        + 0.1 * (p[2] * 18.849).sin();
                    voxels[idx] = [e.max(0.01), 0.0, 0.0, 0.0];
                }
            }
        }
        let mut bytes = Vec::with_capacity(voxels.len() * 8);
        for v in &voxels {
            for c in v {
                bytes.extend_from_slice(&f32_to_f16(*c).to_le_bytes());
            }
        }
        queue.write_texture(
            ImageCopyTexture {
                texture: &texture,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            &bytes,
            ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(GRID_DIM * 8),
                rows_per_image: Some(GRID_DIM),
            },
            size,
        );
        texture
    }

    /// 256x256 conformal boundary register texture (Enhancement 1). R =
    /// rho_B loading density, G = rho_E entanglement entropy density.
    fn make_boundary_tex(device: &Device) -> Texture {
        device.create_texture(&TextureDescriptor {
            label: Some("boundary_register_tex"),
            size: Extent3d {
                width: BOUNDARY_RES,
                height: BOUNDARY_RES,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
        })
    }

    /// Regenerate the boundary register field: rho_B tracks the loaded
    /// screen fraction and receives Gaussian congestion bumps at the
    /// emergent seed centroids; rho_E is the complementary entropy field.
    #[allow(dead_code)]
    fn upload_boundary_tex(&mut self) {
        let mut pixels = vec![0u8; (BOUNDARY_RES * BOUNDARY_RES * 4) as usize];
        let f_load = telemetry::loading_fraction(self.redshift) as f32;
        for y in 0..BOUNDARY_RES {
            for x in 0..BOUNDARY_RES {
                let u = x as f32 / BOUNDARY_RES as f32;
                let v = y as f32 / BOUNDARY_RES as f32;
                let mut rho_b = f_load * (0.55 + 0.45 * (u * 6.2831).sin() * (v * 6.2831).sin());
                for s in &self.emergent_seeds {
                    let su = s.pos[0] / BOX_SIZE;
                    let sv = s.pos[1] / BOX_SIZE;
                    let du = (u - su).abs().min(1.0 - (u - su).abs());
                    let dv = (v - sv).abs().min(1.0 - (v - sv).abs());
                    rho_b += 0.5 * (-(du * du + dv * dv) * 900.0).exp();
                }
                let rho_e = (1.0 - f_load) * (0.4 + 0.3 * (v * 12.566).cos())
                    + 0.1 * ((x * 31 + y * 17) % 7) as f32 / 7.0;
                let idx = ((x + y * BOUNDARY_RES) * 4) as usize;
                pixels[idx] = (rho_b.clamp(0.0, 1.0) * 255.0) as u8;
                pixels[idx + 1] = (rho_e.clamp(0.0, 1.0) * 255.0) as u8;
            }
        }
        self.queue.write_texture(
            ImageCopyTexture {
                texture: &self.boundary_tex,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            &pixels,
            ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(BOUNDARY_RES * 4),
                rows_per_image: Some(BOUNDARY_RES),
            },
            Extent3d {
                width: BOUNDARY_RES,
                height: BOUNDARY_RES,
                depth_or_array_layers: 1,
            },
        );
    }

    /// WZW-locked loading and capacity evaluation (shbt6 Section 2):
    ///   f_load(z) = 0.697 (1+z)^(-4/13)         [beta_load = K/(k_l K)]
    ///   N_limit = N_sat f_load gamma_geom / N_cells   (per-voxel ceiling)
    ///   K_bit   = N_sat f_load / raw_mass_total     (demand coupling)
    ///   delta_eff = delta * 31 / (1+z)             (linear growth)
    /// Boundary loading fraction f_load(z) and the instanton nucleation
    /// attempt rate A_0. The empirical sigmoid growth envelope is gone
    /// (shbt7): the Cardy ceiling cardy_limit_norm(z) in the shader sets
    /// the onset epoch first-principally through H(z)^5 scaling.
    fn update_redshift_and_loading(&self, z: f64) -> (f64, f64) {
        let f_load = telemetry::loading_fraction(z);
        (f_load, ATTEMPT_FREQ)
    }

    /// Cardy boundary capacity ceiling in normalized units (mirrors
    /// seed_emergence.wgsl): N_limit ~ gamma_CFT * H(z)^5, evaluated as
    /// gamma_CFT * ((1+z)/(1+z_ref))^7.5 in the matter-era H ~ (1+z)^1.5.
    #[allow(dead_code)]
    fn cardy_limit_norm(z: f64) -> f64 {
        GAMMA_CFT * ((1.0 + z).max(1.0e-3) / (1.0 + Z_REF)).powf(7.5)
    }

    /// Euclidean instanton action on the normalized density ratio
    /// R = N_local/N_limit: (2 pi c_eff/k_q) (1-R)^2 for R<1, else 0.
    #[allow(dead_code)]
    fn instanton_action(r_ratio: f64) -> f64 {
        if r_ratio >= 1.0 {
            return 0.0;
        }
        let d = 1.0 - r_ratio;
        S_INST_PREFACTOR * d * d
    }

    /// Quintic nucleation envelope Psi_nuc(z) — open floor: exactly 1 for
    /// z <= 18 (no suppression below the onset window), 0 for z >= 30,
    /// C^2-smooth between (mirrors `evaluate_psi_nuc` in the Tier-1 core
    /// and `compute_nucleation_weight` in seed_emergence.wgsl).
    fn psi_nuc(z: f64) -> f64 {
        let u = ((30.0 - z) / 12.0).clamp(0.0, 1.0);
        u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
    }

    /// Physical condensation threshold in normalized n = rho/rho_bar
    /// units (shbt13 Stage-3):
    ///   delta_th(z) = (delta_c0 / Psi_nuc(z)) * (H(z)/H0)^{1/3}
    ///                 * (1 - (10/33) f_load_cosmo)
    /// with delta_c0 = DELTA_N_THRESH_NORM — the canonical critical
    /// condensation threshold in normalized units. At z <= 18 the Psi
    /// floor opens (Psi_nuc = 1); the H^{1/3} factor scales the
    /// suppression margin with the physical background density so the
    /// comoving NMS stencil does not over-suppress thin-filament peaks.
    fn condensation_threshold_norm(z: f64, f_cosmo: f64) -> f64 {
        let psi = Self::psi_nuc(z).max(1.0e-3);
        let h_ratio = units::CosmologicalContext::h_of_z(z) / units::CosmologicalContext::h_of_z(0.0);
        let corr = 1.0 - (10.0 / 33.0) * f_cosmo;
        DELTA_N_THRESH_NORM as f64 * h_ratio.powf(1.0 / 3.0) * corr / psi
    }

    fn new_common(device: Device, queue: Queue, num_particles: u32) -> Self {
        let particles = Particle::seed_lattice(num_particles as usize, BOX_SIZE);
        let mean_raw_total = particles.iter().map(|p| p.grav_mass as f64).sum::<f64>();
        let particle_buffers = [
            device.create_buffer_init(&BufferInitDescriptor {
                label: Some("ParticleBuffer_Ping"),
                contents: bytemuck::cast_slice(&particles),
                usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            }),
            device.create_buffer_init(&BufferInitDescriptor {
                label: Some("ParticleBuffer_Pong"),
                contents: bytemuck::cast_slice(&particles),
                usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            }),
        ];
        let cosmo_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("cosmo uniform"),
            size: std::mem::size_of::<units::GpuSimulationUniforms>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let emergence_params_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("emergence SimulationParameters"),
            size: std::mem::size_of::<EmergenceParams>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let camera_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("camera uniform"),
            size: std::mem::size_of::<CameraParams>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let post_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("lensing uniforms buffer (224B)"),
            size: std::mem::size_of::<LensingUniforms>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let seed_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("seed defect table (64 x 16B)"),
            size: (MAX_SEEDS * std::mem::size_of::<SeedDefect>()) as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let condensing_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("condensing seed glitch table (64 x 32B)"),
            size: (MAX_SEEDS * std::mem::size_of::<CondensingSeedGpu>()) as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let glitch_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("glitch uniforms"),
            size: std::mem::size_of::<GlitchUniforms>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let events_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("crystallization event ring (64 x 32B)"),
            size: (MAX_SEEDS * std::mem::size_of::<CrystallizationEventGpu>()) as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let event_count_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("crystallization event count"),
            size: 16,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let observer_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("causal observer table (64 x 48B)"),
            size: (MAX_SEEDS * std::mem::size_of::<CausalObserver>()) as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let causal_observer_uniform_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("causal observer uniforms"),
            size: std::mem::size_of::<TracerCamera>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Emergent condensation buffers (zero-allocation: allocated once).
        let n_cells = (GRID_DIM * GRID_DIM * GRID_DIM) as u64;
        let grid_density_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("emergence grid_density"),
            size: n_cells * 4,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        // Tracking counters + the per-frame claim flags against
        // prev_seeds live in one buffer: a separate claimed array would
        // push the shared emergence layout to 11 storage buffers per
        // stage, over the 10 reported by spec-minimum adapters.
        let tracking_state_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("emergence tracking_state / seed_state"),
            size: 16 + (MAX_SEEDS * 4) as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let seed_candidates_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("emergence seed_candidates"),
            size: (GRID_DIM * GRID_DIM * GRID_DIM) as u64 * 32,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let active_seeds_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("emergence active_seeds"),
            size: (MAX_SEEDS * 32) as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let prev_seeds_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("emergence prev_seeds"),
            size: (MAX_SEEDS * 32) as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // shbt9 Pass 1.5: Wendland C4-smoothed overflow field.
        let smoothed_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("emergence smoothed_overflow"),
            size: n_cells * 4,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // shbt10 continuum transport + hydrodynamic grids (Thms 9.13-9.15).
        let rho_tot_atomic_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("rho_tot atomic CIC grid (2^20 fixed-point)"),
            size: n_cells * 4,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let rho_baryon_atomic_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("rho_baryon atomic CIC grid (2^20 fixed-point)"),
            size: n_cells * 4,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let rho_baryon_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("rho_baryon unpacked grid"),
            size: n_cells * 4,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let pressure_baryon_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("pressure_baryon grid p_gas = norm*T_b*rho_b"),
            size: n_cells * 4,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let dark_ledger_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("Stinespring dark ledger grid (persistent)"),
            size: n_cells * 4,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let seed_mass_grid_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("Psi_nuc seed mass grid"),
            size: n_cells * 4,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let seed_potential_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("regularized seed potential grid"),
            size: n_cells * 4,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // shbt9 sandbox observers + real-time diagnostics.
        let sandbox_params_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("sandbox GET params (32B)"),
            size: 32,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sandbox_observers_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("sandbox CausalPointRecord pool (1024 x 48B)"),
            size: 1024 * 48,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let diag_params_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("DiagUniforms (16B)"),
            size: 16,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let power_spectrum_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("diagnostics P(k) 64-bin accumulator"),
            size: 64 * 4,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let phase_space_tex = device.create_texture(&TextureDescriptor {
            label: Some("phase-space (x, v_x) diagnostic texture"),
            size: Extent3d {
                width: 256,
                height: 256,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });

        // Stinespring tether vertex buffer + indirect draw args.
        let tether_vertex_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("TetherVertexBuffer"),
            size: (TETHER_CAP as u64) * 32,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let tether_indirect_buffer = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("TetherIndirectArgs"),
            contents: bytemuck::cast_slice(&[0u32, 1u32, 0u32, 0u32]),
            usage: BufferUsages::STORAGE | BufferUsages::INDIRECT | BufferUsages::COPY_DST,
        });

        // Entropy tracer particles.
        let tracer_seed: Vec<TracerGpu> = (0..TRACER_COUNT)
            .map(|i| {
                let s = i as f32 * 1.61803398875;
                TracerGpu {
                    pos: [(s * 2.1).sin() * 0.9, (s * 3.7).cos() * 0.9, (s * 5.3).sin() * 0.9],
                    lifetime: 0.0,
                    vel: [0.0; 3],
                    entropy_val: 0.0,
                    pad: [0.0; 4],
                }
            })
            .collect();
        let tracer_buffer = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("entropy tracer buffer"),
            contents: bytemuck::cast_slice(&tracer_seed),
            usage: BufferUsages::STORAGE,
        });
        let tracer_params_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("tracer params"),
            size: std::mem::size_of::<TracerParams>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let tracer_camera_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("tracer camera"),
            size: std::mem::size_of::<TracerCamera>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Causal-observer Fresnel shell nodes (procedural, seeded off the
        // emergent centroid slot ring — no fixed attractor positions).
        let causal_nodes: Vec<CausalRenderNode> = (0..CAUSAL_NODE_COUNT)
            .map(|i| {
                let a = i as f32 * 0.7854;
                CausalRenderNode {
                    center: [0.5 + 0.3 * a.cos(), 0.5 + 0.3 * a.sin(), 0.5],
                    radius: 0.12,
                    entropy_budget: 1.0,
                    get_cost: 0.0,
                    collapse_phase: 0.0,
                    active_flag: 1,
                    seed_index: i as u32,
                    pad: [0; 3],
                    projection_dir: [0.0, 1.0, 0.0],
                    pad2: 0,
                }
            })
            .collect();
        let causal_buffer = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("causal render node table"),
            contents: bytemuck::cast_slice(&causal_nodes),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        });
        let causal_uniform_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("causal render uniforms"),
            size: std::mem::size_of::<CausalRenderUniforms>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let telemetry_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("SHBT-MMIO telemetry buffer"),
            size: 128,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let density_tex = device.create_texture(&TextureDescriptor {
            label: Some("density_grid"),
            size: Extent3d {
                width: GRID_DIM,
                height: GRID_DIM,
                depth_or_array_layers: GRID_DIM,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D3,
            format: TextureFormat::R32Float,
            usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let force_tex = Self::make_force_grid(&device, &queue);
        let entropy_tex = Self::make_entropy_field(&device, &queue);
        let boundary_tex = Self::make_boundary_tex(&device);
        let mk_target = |device: &Device, label: &str| {
            device.create_texture(&TextureDescriptor {
                label: Some(label),
                size: Extent3d {
                    width: 1280,
                    height: 720,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TARGET_FORMAT,
                // COPY_SRC lets the native UIIPM gates read the HDR G-buffer back.
                usage: TextureUsages::RENDER_ATTACHMENT
                    | TextureUsages::TEXTURE_BINDING
                    | TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        };
        let sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("default sampler"),
            address_mode_u: AddressMode::Repeat,
            address_mode_v: AddressMode::Repeat,
            address_mode_w: AddressMode::Repeat,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            ..Default::default()
        });

        let empty_bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("empty layout"),
            entries: &[],
        });
        let empty_bg = device.create_bind_group(&BindGroupDescriptor {
            label: Some("empty bind group"),
            layout: &empty_bgl,
            entries: &[],
        });

        let (emergence_g0_bgl, emergence_g1_bgl) = Self::build_emergence_layouts(&device);
        let (
            emergence_cic_pipeline,
            emergence_detect_pipeline,
            emergence_track_pipeline,
            emergence_convo_pipeline,
            incubation_pipeline,
            seed_potential_pipeline,
            emergence_carry_pipeline,
            emergence_merge_pipeline,
        ) = Self::build_emergence_pipelines(&device, &emergence_g0_bgl, &emergence_g1_bgl);
        let emergence_compact_pipeline = Self::build_compact_pipeline(
            &device, &emergence_g0_bgl, &emergence_g1_bgl, "cs_compact_candidates");
        let emergence_resolve_pipeline = Self::build_compact_pipeline(
            &device, &emergence_g0_bgl, &emergence_g1_bgl, "cs_track_resolve");
        let (sandbox_bgl, sandbox_get_pipeline) = Self::build_sandbox_pipeline(&device);
        let (diag_bgl, diag_clear_pipeline, diag_power_pipeline, diag_phase_pipeline) =
            Self::build_diag_pipelines(&device);

        let (compute_bgl, compute_g1_bgl) = Self::build_compute_layouts(&device);
        let compute_shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("nbody_pm.wgsl"),
            source: ShaderSource::Wgsl(include_str!("shaders/nbody_pm.wgsl").into()),
        });
        let compute_pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("compute pipeline layout"),
            bind_group_layouts: &[&compute_bgl, &compute_g1_bgl],
            push_constant_ranges: &[],
        });
        let compute_pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("nbody_pm compute pipeline"),
            layout: Some(&compute_pipeline_layout),
            module: &compute_shader,
            entry_point: "cs_advance_particles",
        });
        // shbt10 continuum hydro kernels on the same group-0 layout.
        let hydro_deposit_pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("nbody_pm fixed-point CIC deposit pipeline"),
            layout: Some(&compute_pipeline_layout),
            module: &compute_shader,
            entry_point: "deposit_mass_cic",
        });
        let hydro_pressure_pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("nbody_pm thermodynamic pressure pipeline"),
            layout: Some(&compute_pipeline_layout),
            module: &compute_shader,
            entry_point: "compute_thermodynamic_pressure",
        });
        let advance_kick2_pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("nbody_pm kick-2 pipeline"),
            layout: Some(&compute_pipeline_layout),
            module: &compute_shader,
            entry_point: "cs_advance_kick2",
        });
        let (pm_bgl, pm_pipelines) = Self::build_pm_pipelines(&device);
        let pm_n3 = (GRID_DIM * GRID_DIM * GRID_DIM) as u64;
        let pm_params_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("pm params"),
            size: 16,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let pm_dens_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("pm density (fixed point)"),
            size: pm_n3 * 4,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let pm_wa_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("pm work A"),
            size: pm_n3 * 3 * 8,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let pm_wb_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("pm work B"),
            size: pm_n3 * 3 * 8,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let pm_rho_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("pm projected density"),
            size: pm_n3 * 4,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let (render_bgl, render_g1_bgl) = Self::build_render_layouts(&device);
        let render_shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("dual_channel_render.wgsl"),
            source: ShaderSource::Wgsl(
                include_str!("shaders/dual_channel_render.wgsl").into(),
            ),
        });
        let render_pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("render pipeline layout"),
            bind_group_layouts: &[&render_bgl, &render_g1_bgl],
            push_constant_ranges: &[],
        });
        let render_pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("dual channel render pipeline"),
            layout: Some(&render_pipeline_layout),
            vertex: VertexState {
                module: &render_shader,
                entry_point: "vs_particle_billboard",
                buffers: &[],
            },
            fragment: Some(FragmentState {
                module: &render_shader,
                entry_point: "fs_render_dual_channel",
                targets: &Self::dual_target_desc(),
            }),
            // 4-vertex triangle strip per billboard (1.5x fewer vertex invocations than 2 triangles).
            primitive: PrimitiveState { topology: PrimitiveTopology::TriangleStrip, ..Default::default() },
            depth_stencil: None,
            multisample: MultisampleState::default(),
            multiview: None,
        });

        let render_pipeline_dark = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("dual channel render pipeline (dark branch, Channel B only)"),
            layout: Some(&render_pipeline_layout),
            vertex: VertexState {
                module: &render_shader,
                entry_point: "vs_particle_billboard_dark",
                buffers: &[],
            },
            fragment: Some(FragmentState {
                module: &render_shader,
                entry_point: "fs_render_dual_channel",
                targets: &[
                    Some(ColorTargetState {
                        format: TARGET_FORMAT,
                        blend: None,
                        write_mask: ColorWrites::empty(),
                    }),
                    Some(ColorTargetState {
                        format: TARGET_FORMAT,
                        blend: Self::additive_blend(),
                        write_mask: ColorWrites::ALL,
                    }),
                ],
            }),
            // 4-vertex triangle strip per billboard (1.5x fewer vertex invocations than 2 triangles).
            primitive: PrimitiveState { topology: PrimitiveTopology::TriangleStrip, ..Default::default() },
            depth_stencil: None,
            multisample: MultisampleState::default(),
            multiview: None,
        });

        let post_bgl = Self::build_post_layout(&device);
        let post_pipeline = Self::build_post_pipeline(&device, &post_bgl, TARGET_FORMAT);
        let (bloom_bgl, bloom_pipeline) = Self::build_bloom_pipeline(&device);
        let bloom_a_tex = Self::mk_bloom_target(&device, "bloom_a_tex");
        let bloom_b_tex = Self::mk_bloom_target(&device, "bloom_b_tex");
        // H pass: bright-pass + horizontal blur over the full-res channel;
        // V pass: plain vertical blur over the half-res intermediate.
        let bloom_ubo_h = Self::mk_bloom_ubo(
            &device,
            "bloom_ubo_h",
            [1.0, 0.0],
            [1.0 / 1280.0, 1.0 / 720.0],
            1.4,
        );
        let bloom_ubo_v = Self::mk_bloom_ubo(
            &device,
            "bloom_ubo_v",
            [0.0, 1.0],
            [1.0 / BLOOM_WIDTH as f32, 1.0 / BLOOM_HEIGHT as f32],
            0.0,
        );
        let (causal_pipeline, _e, causal_bgl) = Self::build_causal_pipeline(&device);
        let (
            tether_bgl,
            tether_pipeline,
            observer_bgl,
            cone_pipeline,
            sphere_pipeline,
            tracer_compute_bgl,
            tracer_compute_pipeline,
            tracer_render_bgl,
            tracer_cam_bgl,
            tracer_render_pipeline,
        ) = Self::build_aux_pipelines(&device);

        let visible_tex = mk_target(&device, "visible_tex");
        let distortion_tex = mk_target(&device, "distortion_tex");

        let readback = SeedReadback {
            staging: device.create_buffer(&BufferDescriptor {
                label: Some("seed readback staging"),
                size: 16 + (MAX_SEEDS as u64) * 32 + (GRID_DIM * GRID_DIM * GRID_DIM) as u64 * 4,
                usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            slot: Rc::new(RefCell::new(None)),
            mapped: Arc::new(AtomicBool::new(false)),
            map_calls: Arc::new(AtomicU32::new(0)),
            map_errors: Arc::new(AtomicU32::new(0)),
            map_err_text: Arc::new(std::sync::Mutex::new(String::new())),
            in_flight: false,
            map_started: false,
        };

        Self {
            device,
            queue,
            surface: None,
            surface_config: None,
            emergence_cic_pipeline,
            emergence_detect_pipeline,
            emergence_track_pipeline,
            emergence_compact_pipeline,
            emergence_resolve_pipeline,
            emergence_carry_pipeline,
            emergence_merge_pipeline,
            emergence_convo_pipeline,
            incubation_pipeline,
            seed_potential_pipeline,
            hydro_deposit_pipeline,
            hydro_pressure_pipeline,
            sandbox_get_pipeline,
            diag_clear_pipeline,
            diag_power_pipeline,
            diag_phase_pipeline,
            compute_pipeline,
            advance_kick2_pipeline,
            pm_bgl,
            pm_pipelines,
            pm_params_buffer,
            pm_dens_buffer,
            pm_wa_buffer,
            pm_wb_buffer,
            pm_rho_buffer,
            pm_only: false,
            physics_only_frame: false,
            render_pipeline,
            render_pipeline_dark,
            post_pipeline,
            bloom_pipeline,
            bloom_bgl,
            bloom_a_tex,
            bloom_b_tex,
            bloom_ubo_h,
            bloom_ubo_v,
            causal_pipeline,
            tether_pipeline,
            cone_pipeline,
            sphere_pipeline,
            tracer_compute_pipeline,
            tracer_render_pipeline,
            emergence_g0_bgl,
            emergence_g1_bgl,
            sandbox_bgl,
            diag_bgl,
            compute_bgl,
            compute_g1_bgl,
            render_bgl,
            render_g1_bgl,
            post_bgl,
            causal_bgl,
            tether_bgl,
            observer_bgl,
            tracer_compute_bgl,
            tracer_render_bgl,
            tracer_cam_bgl,
            empty_bgl,
            empty_bg,
            particle_buffers,
            emergence_params_buffer,
            grid_density_buffer,
            smoothed_buffer,
            tracking_state_buffer,
            seed_candidates_buffer,
            active_seeds_buffer,
            prev_seeds_buffer,
            rho_tot_atomic_buffer,
            rho_baryon_atomic_buffer,
            rho_baryon_buffer,
            pressure_baryon_buffer,
            dark_ledger_buffer,
            seed_mass_grid_buffer,
            seed_potential_buffer,
            sandbox_params_buffer,
            sandbox_observers_buffer,
            diag_params_buffer,
            power_spectrum_buffer,
            phase_space_tex,
            tether_vertex_buffer,
            tether_indirect_buffer,
            events_buffer,
            event_count_buffer,
            condensing_buffer,
            glitch_buffer,
            observer_buffer,
            causal_buffer,
            causal_uniform_buffer,
            causal_observer_uniform_buffer,
            tracer_buffer,
            tracer_params_buffer,
            tracer_camera_buffer,
            cosmo_buffer,
            metrology: units::MetrologyPipeline::new(
                units::CosmologicalContext::canonical(BOX_SIZE as f64),
            ),
            camera_buffer,
            post_buffer,
            seed_buffer,
            telemetry_buffer,
            #[cfg(target_arch = "wasm32")]
            capture_target: None,
            #[cfg(target_arch = "wasm32")]
            capture_staging: None,
            #[cfg(target_arch = "wasm32")]
            capture_post_pipeline: None,
            #[cfg(target_arch = "wasm32")]
            capture_post_bgl: None,
            density_tex,
            force_tex,
            entropy_tex,
            boundary_tex,
            visible_tex,
            distortion_tex,
            sampler,
            readback,
            num_particles,
            ledger_stinespring_theta_rad: hud::canonical_stinespring_theta_rad(),
            ledger_projection_regime_flag: 0,
            mean_raw_total,
            timeline: TimelineController::default(),
            frame_index: 0,
            redshift: 1.0e12,
            delta_n_bits: 0.0,
            seed_count: 0,
            debug_grid_stats: String::new(),
            drain_ticks: 0,
            cpu_fallback_errors: 0,
            emergent_seeds: Vec::new(),
            known_seed_ids: Vec::new(),
            events: Vec::new(),
            channel_a: 1.0,
            channel_b: 1.0,
            unwrap_transition: 0.0,
            lensing_strength: 1.0,
            dispersion_coeff: 0.25,
            dark_glow_intensity: 0.0,
            dark_glow_radius: 4.0,
            doppler_enabled: true,
            glitch_intensity: 0.1,
            glitch_enabled: true,
            bloom_intensity: 0.02,
            fog_density: 0.6,
            show_observers: false,
            render_mode: 0,
            rsd_mode: 0,
            slab_active: false,
            slab_depth: 0.5,
            split_lcdm: false,
            controls: hud::SimulationControls {
                sound_speed_scale: 1.0,
                percolation_threshold_scale: 1.0,
                lensing_strength: 1.0,
                chromatic_dispersion: 0.25,
                target_redshift: 30.0,
                viewport_split_mode: 0,
            },
            sandbox_observers: [HudCausalRecord::default(); 1024],
            sandbox_count: 0,
            inv_view_proj: [[0.0; 4]; 4],
            camera_override: None,
            deterministic_step: 0,
            // D_ms/D_s for the 4-slice stack z_m in {0.5, 1.2, 2.2, 3.5},
            // source plane z_s = 4.0 (Tier-1 angular-diameter distances).
            lens_slice_ratios: {
                let ds = units::CosmologicalContext::angular_diameter_distance_mpc(4.0);
                [
                    (units::CosmologicalContext::lens_source_distance_mpc(0.5, 4.0) / ds) as f32,
                    (units::CosmologicalContext::lens_source_distance_mpc(1.2, 4.0) / ds) as f32,
                    (units::CosmologicalContext::lens_source_distance_mpc(2.2, 4.0) / ds) as f32,
                    (units::CosmologicalContext::lens_source_distance_mpc(3.5, 4.0) / ds) as f32,
                ]
            },
            telemetry: VisualizerTelemetry::default(),
            buffer_index: 0,
            width: 1280,
            height: 720,
        }
    }

    fn build_post_pipeline(
        device: &Device,
        post_bgl: &BindGroupLayout,
        surface_format: TextureFormat,
    ) -> RenderPipeline {
        let post_shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("holographic_post.wgsl"),
            source: ShaderSource::Wgsl(include_str!("shaders/holographic_post.wgsl").into()),
        });
        let post_pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("post pipeline layout"),
            bind_group_layouts: &[post_bgl],
            push_constant_ranges: &[],
        });
        device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("holographic post pipeline"),
            layout: Some(&post_pipeline_layout),
            vertex: VertexState {
                module: &post_shader,
                entry_point: "vs_post",
                buffers: &[],
            },
            fragment: Some(FragmentState {
                module: &post_shader,
                entry_point: "fs_post",
                targets: &[Some(ColorTargetState {
                    format: surface_format,
                    blend: None,
                    write_mask: ColorWrites::ALL,
                })],
            }),
            primitive: PrimitiveState::default(),
            depth_stencil: None,
            multisample: MultisampleState::default(),
            multiview: None,
        })
    }

    /// Orbiting camera direction on the observation sphere, slerped
    /// toward the boundary-plane normal as unwrap_transition -> 1 so the
    /// bulk->CFT projection swap is a smooth arc (shbt7 Phase 2).
    fn camera_dir(&self) -> [f32; 3] {
        let (sy, cy) = (self.frame_index as f32 * 0.0004).sin_cos();
        let orbit = normalize([sy, 0.1786, -cy]);
        let cft_axis = [0.0, 0.0, 1.0];
        let t = self.unwrap_transition.clamp(0.0, 1.0);
        let t = t * t * (3.0 - 2.0 * t); // smoothstep ease
        slerp3(orbit, cft_axis, t)
    }

    /// World-space camera eye for the current orbiting view (or the
    /// cinematic override when the recorder drives the camera).
    fn camera_eye(&self) -> [f32; 3] {
        if let Some((eye, _)) = self.camera_override {
            return eye;
        }
        let dist = BOX_SIZE * 1.4;
        let dir = self.camera_dir();
        [dir[0] * dist, dir[1] * dist, dir[2] * dist]
    }

    /// Project the emergent seed centroids into normalized screen UVs and
    /// stage the 64-entry SeedDefect micro-lensing table for fs_post plus
    /// the CondensationSeed glitch table (Enhancement 11). The Einstein
    /// radius theta_E,k = sqrt(4 G M_k / c^2 * D_ds / (D_d D_s)) is
    /// evaluated per defect from its condensed mass.
    fn update_seed_table(&mut self, view_proj: &[[f32; 4]; 4]) -> u32 {
        let mut seeds = [SeedDefect {
            screen_pos: [0.0; 2],
            theta_e: 0.0,
            core_radius: 0.01,
        }; MAX_SEEDS];
        let mut condensing = [CondensingSeedGpu::default(); MAX_SEEDS];
        let mut active = 0u32;

        for (i, s) in self.emergent_seeds.iter().enumerate().take(MAX_SEEDS) {
            let world = [
                s.pos[0] - BOX_SIZE * 0.5,
                s.pos[1] - BOX_SIZE * 0.5,
                s.pos[2] - BOX_SIZE * 0.5,
                1.0,
            ];
            let mut clip = [0.0f32; 4];
            for r in 0..4 {
                clip[r] = (0..4).map(|c| view_proj[c][r] * world[c]).sum();
            }
            let w = clip[3].max(1.0e-4);
            let screen = [
                (clip[0] / w) * 0.5 + 0.5,
                0.5 - (clip[1] / w) * 0.5,
            ];
            // Distance-duality thin-screen metrology (shbt8 / Thm 9.12):
            //   theta_E,k = sqrt(4 G M_k / c^2 * D_ds / (D_d D_s))
            // with D_d, D_s, D_ds evaluated on the Tier-1 H_SHBT
            // background (units::CosmologicalContext). The source plane
            // sits at z_s = z_d + max(1.0, 0.5*z_d) — the conformal
            // boundary proxy for the lensed screen population — and the
            // screen-space radius is theta_E^screen = theta_E / Theta_FoV.
            let z_d = self.redshift.max(0.05);
            let z_s = z_d + (1.0_f64).max(0.5 * z_d);
            let ctx = &self.metrology.ctx;
            let d_d = units::CosmologicalContext::angular_diameter_distance_mpc(z_d);
            let d_s = units::CosmologicalContext::angular_diameter_distance_mpc(z_s);
            let d_ds = units::CosmologicalContext::lens_source_distance_mpc(z_d, z_s);
            let theta_fov = 54.0f64.to_radians();
            let theta_e_rad = ctx
                .compute_einstein_radius_rad(s.mass_msun as f64, d_d, d_s, d_ds);
            let theta_e = ((theta_e_rad as f64 * 1.5e5 / theta_fov) as f32)
                .clamp(0.015, 0.085);
            seeds[i] = SeedDefect {
                screen_pos: screen,
                theta_e,
                core_radius: 0.004 + theta_e * 0.18,
            };
            condensing[i] = CondensingSeedGpu {
                screen_pos: screen,
                saturation: 1.0,
                lifetime: self.frame_index as f32 / 60.0,
                pad: [0.0; 4],
            };
            active += 1;
        }

        self.queue
            .write_buffer(&self.seed_buffer, 0, bytemuck::cast_slice(&seeds));
        self.queue
            .write_buffer(&self.condensing_buffer, 0, bytemuck::cast_slice(&condensing));
        self.queue.write_buffer(
            &self.glitch_buffer,
            0,
            bytemuck::bytes_of(&GlitchUniforms {
                count: active,
                intensity: self.glitch_intensity,
                enabled: self.glitch_enabled as u32,
                _pad: [0; 9],
            }),
        );
        active
    }

    /// Rebuild the causal observer table (Enhancements 7 & 8): one observer
    /// per emergent seed centroid, entropy budget depleting as the defect
    /// mass saturates its register cell.
    fn update_observer_table(&mut self, view_proj: &[[f32; 4]; 4]) {
        let mut observers = [CausalObserver::default(); MAX_SEEDS];
        // Order by accretion mass so the cone subset below resolves to
        // the most active observers (spec: top ~10).
        let mut order: Vec<usize> = (0..self.emergent_seeds.len().min(MAX_SEEDS)).collect();
        order.sort_by(|&a, &b| {
            self.emergent_seeds[b]
                .mass_msun
                .total_cmp(&self.emergent_seeds[a].mass_msun)
        });
        for (i, &s_idx) in order.iter().enumerate() {
            let s = &self.emergent_seeds[s_idx];
            let norm = [
                s.pos[0] / BOX_SIZE,
                s.pos[1] / BOX_SIZE,
                s.pos[2] / BOX_SIZE,
            ];
            let dir = [
                norm[0] - 0.5,
                norm[1] - 0.5,
                (norm[2] - 0.5).abs().max(0.05),
            ];
            let l = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2])
                .sqrt()
                .max(1e-4);
            // Entropy budget depletes as the defect saturates N_limit
            // (budget in units of the per-cell capacity ceiling).
            let norm_mass = s.mass_msun / SEED_MASS_NORM;
            let budget = (2.0 - norm_mass).clamp(0.0, 2.0);
            observers[i] = CausalObserver {
                position: norm,
                radius: 0.12,
                entropy_budget: budget.max(1.0),
                active_flag: 1,
                cone_direction: [dir[0] / l, dir[1] / l, dir[2] / l],
                cone_angle: 0.6,
                pad: [0.0; 2],
            };
        }
        self.queue
            .write_buffer(&self.observer_buffer, 0, bytemuck::cast_slice(&observers));
        self.queue.write_buffer(
            &self.causal_observer_uniform_buffer,
            0,
            bytemuck::bytes_of(&TracerCamera {
                view_proj: *view_proj,
                params: [
                    BOX_SIZE,
                    1.0,
                    1.0,
                    self.frame_index as f32 / 60.0,
                ],
            }),
        );
    }

    /// Consume any completed GPU seed readback and refresh the cached
    /// emergent seed list + telemetry counters.
    fn drain_seed_readback(&mut self) {
        self.drain_ticks += 1;
        let data = self.readback.slot.borrow_mut().take();
        if let Some(bytes) = data {
            let cand = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            let gbase = 16 + MAX_SEEDS * 32;
            let mut gmax = 0u32;
            let mut gsum = 0u64;
            let mut gnz = 0u32;
            for i in 0..(GRID_DIM * GRID_DIM * GRID_DIM) as usize {
                let v = u32::from_le_bytes([
                    bytes[gbase + i * 4],
                    bytes[gbase + i * 4 + 1],
                    bytes[gbase + i * 4 + 2],
                    bytes[gbase + i * 4 + 3],
                ]);
                gmax = gmax.max(v);
                gsum += v as u64;
                if v > 0 { gnz += 1; }
            }
            self.debug_grid_stats = format!(
                "cand={cand} grid_mean={:.3} grid_max={:.3} nonzero={gnz} len={}",
                gsum as f64 / 1024.0 / 32768.0,
                gmax as f64 / 1024.0,
                bytes.len(),
            );
            let count = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
            let n = count.min(MAX_SEEDS);
            let mut seeds = Vec::with_capacity(n);
            for i in 0..n {
                let base = 16 + i * 32;
                let f = |o: usize| {
                    f32::from_le_bytes([
                        bytes[base + o],
                        bytes[base + o + 1],
                        bytes[base + o + 2],
                        bytes[base + o + 3],
                    ])
                };
                // position.w is the liveness flag — merged-away defects
                // keep their mass word but are cleared to 0 (shbt13).
                if f(12) < 0.5 {
                    continue;
                }
                let m = f(16);
                let p = f(24);
                if m.is_finite() && m > 0.0 && m < 1.0e15 && p.is_finite() && p > 0.0 && p < 1.0e18 {
                    seeds.push(EmergentSeed {
                        pos: [f(0), f(4), f(8)],
                        mass_msun: m,
                        m_dot: f(20),
                        p_debt_gw: p,
                        seed_id: f(28),
                    });
                }
            }
            if !seeds.is_empty() {
                self.absorb_seed_records(seeds);
            }
        }
    }

    /// Decode `[tracking_state(16B) | active_seeds(MAX_SEEDS x 32B)]` into the live seed list
    /// (position.w is the liveness flag; merged-away defects are skipped).
    fn decode_seed_table(bytes: &[u8]) -> Vec<EmergentSeed> {
        let count = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
        let n = count.min(MAX_SEEDS);
        let mut seeds = Vec::with_capacity(n);
        for i in 0..n {
            let base = 16 + i * 32;
            let f = |o: usize| {
                f32::from_le_bytes([bytes[base + o], bytes[base + o + 1], bytes[base + o + 2], bytes[base + o + 3]])
            };
            if f(12) < 0.5 {
                continue;
            }
            let m = f(16);
            let p = f(24);
            if m.is_finite() && m > 0.0 && m < 1.0e15 && p.is_finite() && p > 0.0 && p < 1.0e18 {
                seeds.push(EmergentSeed {
                    pos: [f(0), f(4), f(8)],
                    mass_msun: m,
                    m_dot: f(20),
                    p_debt_gw: p,
                    seed_id: f(28),
                });
            }
        }
        seeds
    }

    /// Apply a decoded batch of emergent seed records to the cached
    /// telemetry state (crystallization events, totals, counters).
    fn absorb_seed_records(&mut self, seeds: Vec<EmergentSeed>) {
        let mut total_mass = 0.0f64;
        let mut total_debt = 0.0f64;
        self.emergent_seeds.clear();
        for seed in seeds {
            if seed.mass_msun > 0.0 && seed.mass_msun.is_finite() && seed.mass_msun < 1.0e15
                && seed.p_debt_gw.is_finite() && seed.p_debt_gw < 1.0e18
            {
                // History crystallization event (Enhancement 9): a new
                // seed id entering the active table emits a GET flash.
                if !self.known_seed_ids.iter().any(|&k| k == seed.seed_id) {
                    self.known_seed_ids.push(seed.seed_id);
                    if self.events.len() < MAX_SEEDS {
                        self.events.push(CrystallizationEventGpu {
                            origin: seed.pos,
                            start_time: self.frame_index as f32 / 60.0,
                            intensity: (seed.mass_msun.max(1.0).log10() / 14.0).clamp(0.2, 1.0),
                            pad: [0.0; 3],
                        });
                    }
                }
                total_mass += seed.mass_msun as f64;
                total_debt += seed.p_debt_gw as f64;
                self.emergent_seeds.push(seed);
            }
        }
        if self.events.len() > MAX_SEEDS {
            self.events.drain(0..self.events.len() - MAX_SEEDS);
        }
        self.seed_count = self.emergent_seeds.len() as u32;
        self.delta_n_bits = total_mass / ALPHA_SEED_SCALED * 1.0e30;
        self.queue.write_buffer(
            &self.events_buffer,
            0,
            bytemuck::cast_slice(&self.events),
        );
        self.queue.write_buffer(
            &self.event_count_buffer,
            0,
            bytemuck::bytes_of(&(self.events.len() as u32)),
        );
        let _ = total_debt;
    }

    /// Enqueue the GPU->CPU copy of tracking state + active seed table and
    /// arm the async map (native targets resolve it on the next poll).
    fn issue_seed_readback(&mut self, encoder: &mut CommandEncoder) {
        if self.readback.in_flight {
            return;
        }
        encoder.copy_buffer_to_buffer(
            &self.tracking_state_buffer,
            0,
            &self.readback.staging,
            0,
            16,
        );
        encoder.copy_buffer_to_buffer(
            &self.active_seeds_buffer,
            0,
            &self.readback.staging,
            16,
            (MAX_SEEDS * 32) as u64,
        );
        encoder.copy_buffer_to_buffer(
            &self.grid_density_buffer,
            0,
            &self.readback.staging,
            16 + (MAX_SEEDS as u64) * 32,
            (GRID_DIM * GRID_DIM * GRID_DIM) as u64 * 4,
        );
        self.readback.in_flight = true;
    }

    /// Begin the async map of the staging buffer. The completion callback
    /// stashes the decoded bytes into `readback.slot` for the next frame.
    fn map_seed_readback(&mut self) {
        if !self.readback.in_flight {
            return;
        }
        if !self.readback.map_started {
            let slice = self.readback.staging.slice(..);
            let mapped = self.readback.mapped.clone();
            let calls = self.readback.map_calls.clone();
            let errors = self.readback.map_errors.clone();
            let err_text = self.readback.map_err_text.clone();
            slice.map_async(MapMode::Read, move |res| {
                calls.fetch_add(1, Ordering::SeqCst);
                let ok = res.is_ok();
                if let Err(e) = res {
                    errors.fetch_add(1, Ordering::SeqCst);
                    if let Ok(mut t) = err_text.lock() {
                        *t = format!("{e:?}");
                    }
                }
                mapped.store(ok, Ordering::SeqCst);
            });
            self.readback.map_started = true;
        }
        // Native targets resolve the map on the synchronous poll; on wasm the
        // callback fires on the browser's GPU timeline and the bytes are
        // harvested on a subsequent frame instead. `Wait` cannot block on
        // wasm — request a non-blocking poll instead.
        #[cfg(target_arch = "wasm32")]
        let _ = self.device.poll(Maintain::Poll);
        #[cfg(not(target_arch = "wasm32"))]
        let _ = self.device.poll(Maintain::Wait);
        if !self.readback.mapped.load(Ordering::SeqCst) {
            // If the map request was rejected (transient Dawn/workload
            // failure), drop back to the issue state so the next frame
            // re-enqueues the copy and retries a fresh map. A rejected map
            // leaves wgpu's map_context pinned ("already mapped"), so the
            // staging buffer itself is recycled with a fresh allocation.
            if self.readback.map_errors.load(Ordering::SeqCst) > 0 {
                self.readback.map_errors.store(0, Ordering::SeqCst);
                self.cpu_fallback_errors += 1;
                self.readback.in_flight = false;
                self.readback.map_started = false;
                self.readback.staging = self.device.create_buffer(&BufferDescriptor {
                    label: Some("seed readback staging (retry)"),
                    size: 16 + (MAX_SEEDS as u64) * 32 + (GRID_DIM * GRID_DIM * GRID_DIM) as u64 * 4,
                    usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
            }
            return;
        }
        {
            let data = self.readback.staging.slice(..).get_mapped_range();
            *self.readback.slot.borrow_mut() = Some(data.to_vec());
            self.drain_ticks += 1000;
        }
        self.readback.staging.unmap();
        self.readback.mapped.store(false, Ordering::SeqCst);
        self.readback.in_flight = false;
        self.readback.map_started = false;
    }

    fn view_proj(&self) -> [[f32; 4]; 4] {
        // Orthographic projection onto the boundary CFT plane.
        let s = 2.0 / BOX_SIZE;
        let ortho = [
            [s, 0.0, 0.0, 0.0],
            [0.0, s, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let f = 1.0 / (54.0f32.to_radians() / 2.0).tan();
        let aspect = self.width as f32 / self.height as f32;
        let near = 1.0f32;
        let far = 4000.0f32;
        let proj = [
            [f / aspect, 0.0, 0.0, 0.0],
            [0.0, f, 0.0, 0.0],
            [0.0, 0.0, far / (near - far), -1.0],
            [0.0, 0.0, near * far / (near - far), 0.0],
        ];
        let (eye, target) = match self.camera_override {
            Some((eye, target)) => (eye, target),
            None => {
                let dist = BOX_SIZE * 1.4;
                let dir = self.camera_dir();
                (
                    [dir[0] * dist, dir[1] * dist, dir[2] * dist],
                    [0.0, 0.0, 0.0],
                )
            }
        };
        let view = look_at(eye, target, [0.0, 1.0, 0.0]);
        let persp = mat_mul(proj, view);
        let t = self.unwrap_transition.clamp(0.0, 1.0);
        let mut out = persp;
        for r in 0..4 {
            for c in 0..4 {
                out[r][c] = persp[r][c] * (1.0 - t) + ortho[r][c] * t;
            }
        }
        out
    }

    fn emergence_bind_groups(&self) -> (BindGroup, BindGroup) {
        let g0 = self.device.create_bind_group(&BindGroupDescriptor {
            label: Some("emergence g0"),
            layout: &self.emergence_g0_bgl,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: self.emergence_params_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: self.particle_buffers[self.buffer_index].as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: self.grid_density_buffer.as_entire_binding(),
                },
            ],
        });
        let g1 = self.device.create_bind_group(&BindGroupDescriptor {
            label: Some("emergence g1"),
            layout: &self.emergence_g1_bgl,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: self.tracking_state_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: self.seed_candidates_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: self.prev_seeds_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: self.active_seeds_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 4,
                    resource: self.smoothed_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 5,
                    resource: self.dark_ledger_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 6,
                    resource: self.seed_mass_grid_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 7,
                    resource: self.seed_potential_buffer.as_entire_binding(),
                },
            ],
        });
        (g0, g1)
    }

    /// WGSL prelude with the exact N = 32 twiddle table (f64 -> f32) for the separable DFT.
    fn pm_twiddle_prelude() -> String {
        let n = GRID_DIM as usize;
        let lit = |v: f64| -> String {
            let v = if v.abs() < 1.0e-12 { 0.0 } else { v };
            let f = v as f32;
            if f == 0.0 { "0.0".to_string() } else { format!("{:e}", f) }
        };
        let mut re = Vec::with_capacity(n);
        let mut im = Vec::with_capacity(n);
        for k in 0..n {
            let ang = 2.0 * std::f64::consts::PI * (k as f64) / (n as f64);
            re.push(lit(ang.cos()));
            im.push(lit(ang.sin()));
        }
        format!(
            "var<private> TW_RE: array<f32, {n}> = array<f32, {n}>({});\nvar<private> TW_IM: array<f32, {n}> = array<f32, {n}>({});\n",
            re.join(", "),
            im.join(", "),
            n = n
        )
    }

    fn build_pm_pipelines(device: &Device) -> (BindGroupLayout, Vec<ComputePipeline>) {
        let storage = |binding: u32, read_only: bool| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::COMPUTE,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("pm gravity layout"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage(1, true),
                storage(2, false),
                storage(3, false),
                storage(4, false),
                BindGroupLayoutEntry {
                    binding: 5,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::StorageTexture {
                        access: StorageTextureAccess::WriteOnly,
                        format: TextureFormat::Rgba16Float,
                        view_dimension: TextureViewDimension::D3,
                    },
                    count: None,
                },
                storage(6, false),
            ],
        });
        let src = format!(
            "{}{}",
            Self::pm_twiddle_prelude(),
            include_str!("shaders/pm_gravity.wgsl")
        );
        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("pm_gravity.wgsl"),
            source: ShaderSource::Wgsl(src.into()),
        });
        let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("pm gravity pipeline layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let names = [
            "pm_clear", "pm_deposit", "pm_load", "fwd_x", "fwd_y", "fwd_z", "pm_greens", "inv_x",
            "inv_y", "inv_z", "pm_store",
        ];
        let pipelines = names
            .iter()
            .map(|n| {
                device.create_compute_pipeline(&ComputePipelineDescriptor {
                    label: Some(n),
                    layout: Some(&layout),
                    module: &module,
                    entry_point: n,
                })
            })
            .collect();
        (bgl, pipelines)
    }

    fn pm_bind_group(&self) -> BindGroup {
        let force_view = self.force_tex.create_view(&TextureViewDescriptor::default());
        self.device.create_bind_group(&BindGroupDescriptor {
            label: Some("pm gravity bind group"),
            layout: &self.pm_bgl,
            entries: &[
                BindGroupEntry { binding: 0, resource: self.pm_params_buffer.as_entire_binding() },
                BindGroupEntry {
                    binding: 1,
                    resource: self.particle_buffers[self.buffer_index].as_entire_binding(),
                },
                BindGroupEntry { binding: 2, resource: self.pm_dens_buffer.as_entire_binding() },
                BindGroupEntry { binding: 3, resource: self.pm_wa_buffer.as_entire_binding() },
                BindGroupEntry { binding: 4, resource: self.pm_wb_buffer.as_entire_binding() },
                BindGroupEntry { binding: 5, resource: BindingResource::TextureView(&force_view) },
                BindGroupEntry { binding: 6, resource: self.pm_rho_buffer.as_entire_binding() },
            ],
        })
    }

    /// Encode one complete PM solve from the current particle positions into the force_grid texture.
    /// Every stage is a fixed-order integer or per-output-element computation, so the field is a pure
    /// function of the particle positions (no dependence on thread scheduling).
    fn encode_pm_solve(&self, encoder: &mut CommandEncoder) {
        let bg = self.pm_bind_group();
        let n3 = GRID_DIM * GRID_DIM * GRID_DIM;
        let wg = |n: u32| (n + 63) / 64;
        let mut cpass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some("pm gravity solve"),
            timestamp_writes: None,
        });
        cpass.set_bind_group(0, &bg, &[]);
        let plan: [(usize, u32); 11] = [
            (0, wg(n3)),
            (1, wg(self.num_particles)),
            (2, wg(n3)),
            (3, wg(n3)),
            (4, wg(n3)),
            (5, wg(n3)),
            (6, wg(n3)),
            (7, wg(3 * n3)),
            (8, wg(3 * n3)),
            (9, wg(3 * n3)),
            (10, wg(n3)),
        ];
        for (i, groups) in plan {
            cpass.set_pipeline(&self.pm_pipelines[i]);
            cpass.dispatch_workgroups(groups, 1, 1);
        }
    }

    fn compute_bind_group(&self) -> (BindGroup, BindGroup) {
        let g0 = self.device.create_bind_group(&BindGroupDescriptor {
            label: Some("compute bind group"),
            layout: &self.compute_bgl,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: self.cosmo_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: self.particle_buffers[self.buffer_index].as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::TextureView(
                        &self.density_tex.create_view(&TextureViewDescriptor::default()),
                    ),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: BindingResource::TextureView(
                        &self.force_tex.create_view(&TextureViewDescriptor::default()),
                    ),
                },
                BindGroupEntry {
                    binding: 4,
                    resource: BindingResource::Sampler(&self.sampler),
                },
                BindGroupEntry {
                    binding: 5,
                    resource: self.active_seeds_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 6,
                    resource: self.tracking_state_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 7,
                    resource: self.rho_tot_atomic_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 8,
                    resource: self.rho_baryon_atomic_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 9,
                    resource: self.rho_baryon_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 10,
                    resource: self.pressure_baryon_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 11,
                    resource: self.seed_potential_buffer.as_entire_binding(),
                },
            ],
        });
        let g1 = self.device.create_bind_group(&BindGroupDescriptor {
            label: Some("compute tether group"),
            layout: &self.compute_g1_bgl,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: self.tether_vertex_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: self.tether_indirect_buffer.as_entire_binding(),
                },
            ],
        });
        (g0, g1)
    }

    fn render_bind_groups(&self) -> (BindGroup, BindGroup) {
        let g0 = self.device.create_bind_group(&BindGroupDescriptor {
            label: Some("render bind group"),
            layout: &self.render_bgl,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: self.particle_buffers[self.buffer_index].as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: self.camera_buffer.as_entire_binding(),
                },
            ],
        });
        let g1 = self.device.create_bind_group(&BindGroupDescriptor {
            label: Some("render emergent group"),
            layout: &self.render_g1_bgl,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: self.events_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: self.event_count_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: self.active_seeds_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: self.tracking_state_buffer.as_entire_binding(),
                },
            ],
        });
        (g0, g1)
    }

    fn post_bind_group(&self) -> BindGroup {
        self.device.create_bind_group(&BindGroupDescriptor {
            label: Some("post bind group"),
            layout: &self.post_bgl,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(
                        &self.visible_tex.create_view(&TextureViewDescriptor::default()),
                    ),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::TextureView(
                        &self
                            .distortion_tex
                            .create_view(&TextureViewDescriptor::default()),
                    ),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::Sampler(&self.sampler),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: self.post_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 4,
                    resource: self.seed_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 5,
                    resource: BindingResource::TextureView(
                        &self.boundary_tex.create_view(&TextureViewDescriptor::default()),
                    ),
                },
                BindGroupEntry {
                    binding: 6,
                    resource: self.condensing_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 7,
                    resource: self.glitch_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 8,
                    resource: BindingResource::TextureView(
                        &self.bloom_b_tex.create_view(&TextureViewDescriptor::default()),
                    ),
                },
                BindGroupEntry {
                    binding: 9,
                    resource: BindingResource::TextureView(
                        &self.phase_space_tex.create_view(&TextureViewDescriptor::default()),
                    ),
                },
            ],
        })
    }

    /// cs_sandbox_get bind group: observer records @4, params @5,
    /// engine particle buffer @6.
    fn sandbox_bind_group(&self) -> BindGroup {
        self.device.create_bind_group(&BindGroupDescriptor {
            label: Some("sandbox GET bind group"),
            layout: &self.sandbox_bgl,
            entries: &[
                BindGroupEntry {
                    binding: 4,
                    resource: self.sandbox_observers_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 5,
                    resource: self.sandbox_params_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 6,
                    resource: self.particle_buffers[self.buffer_index].as_entire_binding(),
                },
            ],
        })
    }

    /// diagnostics.wgsl bind group: DiagUniforms @0, particles @1,
    /// P(k) accumulator @2, phase-space storage tex @3.
    fn diag_bind_group(&self) -> BindGroup {
        self.device.create_bind_group(&BindGroupDescriptor {
            label: Some("diagnostics bind group"),
            layout: &self.diag_bgl,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: self.diag_params_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: self.particle_buffers[self.buffer_index].as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: self.power_spectrum_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: BindingResource::TextureView(
                        &self.phase_space_tex.create_view(&TextureViewDescriptor::default()),
                    ),
                },
            ],
        })
    }

    fn causal_bind_group(&self) -> BindGroup {
        self.device.create_bind_group(&BindGroupDescriptor {
            label: Some("causal render bind group"),
            layout: &self.causal_bgl,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: self.causal_uniform_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: self.causal_buffer.as_entire_binding(),
                },
            ],
        })
    }

    fn tether_bind_group(&self) -> BindGroup {
        self.device.create_bind_group(&BindGroupDescriptor {
            label: Some("tether bind group"),
            layout: &self.tether_bgl,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: self.camera_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: self.tether_vertex_buffer.as_entire_binding(),
                },
            ],
        })
    }

    fn observer_bind_group(&self) -> BindGroup {
        self.device.create_bind_group(&BindGroupDescriptor {
            label: Some("observer bind group"),
            layout: &self.observer_bgl,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: self.observer_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: self.causal_observer_uniform_buffer.as_entire_binding(),
                },
            ],
        })
    }

    fn tracer_compute_bind_group(&self) -> BindGroup {
        self.device.create_bind_group(&BindGroupDescriptor {
            label: Some("tracer compute bind group"),
            layout: &self.tracer_compute_bgl,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: self.tracer_buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::TextureView(
                        &self.entropy_tex.create_view(&TextureViewDescriptor::default()),
                    ),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::Sampler(&self.sampler),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: self.tracer_params_buffer.as_entire_binding(),
                },
            ],
        })
    }

    fn tracer_render_bind_group(&self) -> BindGroup {
        self.device.create_bind_group(&BindGroupDescriptor {
            label: Some("tracer render bind group"),
            layout: &self.tracer_render_bgl,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: self.tracer_buffer.as_entire_binding(),
            }],
        })
    }

    fn tracer_cam_bind_group(&self) -> BindGroup {
        self.device.create_bind_group(&BindGroupDescriptor {
            label: Some("tracer camera bind group"),
            layout: &self.tracer_cam_bgl,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: self.tracer_camera_buffer.as_entire_binding(),
            }],
        })
    }

    /// Advance the simulation timeline by `dt_seconds` and run one
    /// emergence -> nbody -> dual-channel -> composite frame.
    pub fn step(&mut self, dt_seconds: f64, target: Option<&TextureView>) {
        // The N-body integration is slaved to the cosmic clock: the scale-factor increment of this
        // frame is exactly the increment of the timeline, Delta tau = Delta a / (a_{1/2}^3 E(a_{1/2})).
        // A paused / pinned clock (Delta a = 0) therefore leaves every particle untouched.
        let a_prev = 1.0 / (1.0 + self.redshift.max(-0.9999));
        self.redshift = self.timeline.advance(dt_seconds);
        let a_new = 1.0 / (1.0 + self.redshift.max(-0.9999));
        let da = (a_new - a_prev).max(0.0);
        let a_half = 0.5 * (a_prev + a_new);
        let h_h0 = units::CosmologicalContext::h_of_z(self.redshift) as f32;
        let dtau = if a_prev < 0.0099 || da <= 0.0 {
            0.0
        } else {
            units::MetrologyPipeline::calculate_conformal_time_step(
                da as f32,
                a_half as f32,
                units::e_growth(a_half) as f32,
            )
        };
        self.step_with_params(a_prev as f32, da as f32, dtau, h_h0, dt_seconds, target);
    }

    /// Parameterized simulation step executing emergence and N-body PM compute passes,
    /// followed by dual-channel rendering and optional holographic composition.
    pub fn step_with_params(
        &mut self,
        a_now: f32,
        da: f32,
        dtau: f32,
        h_h0: f32,
        dt_seconds: f64,
        target: Option<&TextureView>,
    ) {
        self.drain_seed_readback();
        // Physical step <=> the cosmic clock advanced. Render-only frames (Delta tau = 0) never
        // touch the particle table, the density / pressure grids or the seed ledger.
        let evolve = dtau > 0.0 && da > 0.0;

        let frame = encode_mmio_frame(
            self.frame_index,
            self.redshift,
            self.num_particles as u64,
            self.delta_n_bits,
            self.seed_count,
        );
        self.queue
            .write_buffer(&self.telemetry_buffer, 0, &frame);

        let (f_load, attempt_freq) =
            self.update_redshift_and_loading(self.redshift);
        let mean_density = (self.mean_raw_total
            / (GRID_DIM * GRID_DIM * GRID_DIM) as f64) as f32;

        let mut cosmo: units::GpuSimulationUniforms = self.metrology.prepare_step_uniforms(
            a_now,
            da,
            h_h0,
            f_load as f32,
            GRID_DIM as f32,
            0.3333, // eta_soft: adaptive Plummer kernel eta/N_grid
            self.num_particles,
            self.emergent_seeds.len() as u32,
            units::kappa_get(f_load as f32),
            BOX_SIZE,
            dtau,
        );
        cosmo.dtau = dtau;
        cosmo.half_dtau = 0.5 * dtau;
        // Wall-clock step feeds the Stinespring tether fade clock
        // (alpha *= exp(-wall_dt / 0.5 s)) independent of sim time.
        cosmo.wall_dt = dt_seconds as f32;
        // First-principles P-PM hydro channel: c_s^2(a) in code units (scale = 1.0)
        cosmo.cs_sq_scaled = self.metrology.ctx.cs_sq_code(
            self.redshift,
            1.0_f32,
        );
        // First-principles thermodynamic hydro: k_B/(mu m_p)/V_0^2 normalizer (scale = 1.0)
        cosmo.pressure_norm = self.metrology.ctx.pressure_norm_code(
            1.0_f32,
        );
        cosmo.mean_cell_fixed = (self.mean_raw_total * 1048576.0
            / (GRID_DIM * GRID_DIM * GRID_DIM) as f64) as f32;
        if self.pm_only {
            // gravity-only validation: zero the SHBT-specific force channels
            cosmo.kappa_get = 0.0;
            cosmo.cs_sq_scaled = 0.0;
            cosmo.pressure_norm = 0.0;
            cosmo.inv_m_box_msun = 0.0;
        }
        self.queue
            .write_buffer(&self.cosmo_buffer, 0, bytemuck::bytes_of(&cosmo));
        self.queue.write_buffer(
            &self.pm_params_buffer,
            0,
            bytemuck::cast_slice(&[self.num_particles, BOX_SIZE.to_bits(), 0u32, 0u32]),
        );

        // Physical seed-ledger clock. `evolve` <=> the cosmic clock advanced (Delta tau > 0); the
        // whole emergence / ledger pipeline is a pure function of the evolved particle state, the
        // epoch and this Delta t, and is skipped (exact no-op) otherwise.
        let a_end = (a_now + da).max(1.0e-6);
        let a_half_p = 0.5 * (a_now + a_end);
        let h_half = units::CosmologicalContext::h_of_z(1.0 / a_half_p as f64 - 1.0).max(1.0e-6) as f32;
        // cosmic time of this step in Myr: dt = (1/H0) * da / (a_half * h(a_half))
        let dt_myr = if evolve { HUBBLE_TIME_MYR * da / (a_half_p * h_half) } else { 0.0 };
        // accretion relaxes over SEED_RELAX_HUBBLE_FRACTION of the local Hubble time:
        // w = 1 - exp(-dt / tau_relax) = 1 - exp(-(da / a_half) / fraction)
        let relax_w = if evolve {
            1.0 - (-(da / a_half_p) / SEED_RELAX_HUBBLE_FRACTION).exp()
        } else {
            0.0
        };
        let epoch_seed = ((a_end.to_bits().wrapping_mul(2_654_435_761)) >> 8) as f32; // 24-bit, exact in f32
        let eparams = EmergenceParams {
            grid_dim: GRID_DIM,
            particle_count: self.num_particles,
            box_size: BOX_SIZE,
            delta_t: dt_myr,
            redshift: self.redshift as f32,
            f_load: f_load as f32,
            // gamma_S: modular restoration rate |dw_vis/dz|(z) — the
            // Stinespring dilation source driving the dark ledger.
            gamma_geom: stinespring_dw_vis_dz(self.redshift) as f32,
            delta_n_thresh: DELTA_N_THRESH_NORM,
            alpha_mass: SEED_MASS_NORM,
            landauer_rate: LANDAUER_RATE as f32,
            track_radius: TRACK_RADIUS_MPC,
            fixed_point_scale: FIXED_POINT_SCALE as f32,
            attempt_freq: attempt_freq as f32,
            frame_seed: epoch_seed,
            mean_density,
            // shbt9 resolution invariance: R_filter(z) in grid cells,
            // clamped to the compiled stencil radius.
            r_filter_cells: (units::CosmologicalContext::r_filter_mpc(self.redshift)
                / (BOX_SIZE as f64 / GRID_DIM as f64))
            .clamp(1.0, 4.0) as f32,
            percolation_scale: 1.0_f32,
            // _pad2.x: incubation Laplacian diffusion coefficient (cell
            // units; < 1/6 keeps the explicit scheme stable).
            // _pad2.y: seed-core regularization radius in grid cells.
            // diffusion_coeff (cell units, < 1/6), seed core radius (cells), accretion weight
            _pad2: [0.05, 1.5, relax_w],
        };
        self.queue
            .write_buffer(&self.emergence_params_buffer, 0, bytemuck::bytes_of(&eparams));

        // shbt9 sandbox observers: stream the GET params and the active
        // record pool (only the populated prefix is uploaded).
        let active_sandbox = self
            .sandbox_observers
            .iter()
            .filter(|r| r.entropy_budget[3] > 0.5)
            .count() as u32;
        let sandbox_params = SandboxGetParams {
            particle_count: self.num_particles,
            sandbox_count: active_sandbox,
            dt: dt_seconds.max(1e-4) as f32,
            kappa_get: units::kappa_get(f_load as f32),
            gamma_scale: 1.0,
            box_size: BOX_SIZE,
            stinespring_theta_rad: self.ledger_stinespring_theta_rad,
            projection_regime_flag: self.ledger_projection_regime_flag,
        };
        self.queue.write_buffer(
            &self.sandbox_params_buffer,
            0,
            bytemuck::bytes_of(&sandbox_params),
        );
        if self.sandbox_count > 0 {
            let gpu_records: Vec<SandboxObserverGpu> = self
                .sandbox_observers
                .iter()
                .take(self.sandbox_count)
                .map(|r| SandboxObserverGpu::from(*r))
                .collect();
            self.queue.write_buffer(
                &self.sandbox_observers_buffer,
                0,
                bytemuck::cast_slice(&gpu_records),
            );
        }

        // shbt9 diagnostics uniforms: 64 log-spaced k bins across the
        // box's resolvable range, v_x phase-space extent at +/-4 sigma_v.
        let diag_params = DiagParams {
            particle_count: self.num_particles,
            k_min: 0.5,
            k_max: 64.0,
            v_max: 4.0,
        };
        self.queue.write_buffer(
            &self.diag_params_buffer,
            0,
            bytemuck::bytes_of(&diag_params),
        );

        let vp = self.view_proj();
        let eye = self.camera_eye();
        let camera = CameraParams {
            view_proj: vp,
            params: [
                // Halved point extent vs the hardcoded-well era: the
                // uniform pre-onset foam otherwise stacks ~11 quads/pixel
                // and additively saturates to white.
                0.003 - 0.001 * self.unwrap_transition,
                BOX_SIZE,
                self.unwrap_transition,
                self.redshift as f32,
            ],
            aux: [
                eye[0],
                eye[1],
                eye[2],
                if self.doppler_enabled { 1.0 } else { 0.0 },
            ],
            params2: [
                self.width as f32,
                self.height as f32,
                1.8, // min SPH splat radius (px)
                5.5, // max SPH splat radius (px; 16 px absolute cap in-shader)
            ],
            uiipm: [
                self.ledger_stinespring_theta_rad,
                hud::uiipm_vis_scale(self.ledger_stinespring_theta_rad),
                hud::uiipm_dark_scale(self.ledger_stinespring_theta_rad),
                self.ledger_projection_regime_flag as f32,
            ],
            research: [
                self.render_mode as f32,
                self.rsd_mode as f32,
                if self.slab_active { 1.0 } else { 0.0 },
                self.slab_depth,
            ],
        };
        self.queue
            .write_buffer(&self.camera_buffer, 0, bytemuck::bytes_of(&camera));

        // Per-frame zero-fill of the condensation registers.
        // (physical steps only: render frames keep the grids of the last step)
        if evolve {
            let zeros = vec![0u8; (GRID_DIM * GRID_DIM * GRID_DIM * 4) as usize];
            self.queue.write_buffer(&self.grid_density_buffer, 0, &zeros);
            // shbt10: atomic hydro deposition grids are cleared per step;
            // the dark ledger persists (time-integrated Stinespring record).
            self.queue
                .write_buffer(&self.rho_tot_atomic_buffer, 0, &zeros);
            self.queue
                .write_buffer(&self.rho_baryon_atomic_buffer, 0, &zeros);
            self.queue
                .write_buffer(&self.tracking_state_buffer, 0, &[0u8; 16]);
        }
        self.queue.write_buffer(
            &self.tether_indirect_buffer,
            0,
            bytemuck::cast_slice(&[0u32, 1u32, 0u32, 0u32]),
        );

        // Stage the emergent micro-lensing + observer tables (from the
        // latest completed GPU readback).
        let active_seeds = self.update_seed_table(&vp);
        self.update_observer_table(&vp);
        // The inset is now a live Channel-B (convergence / shear / critical-curve) miniature drawn by
        // the post pass; the former synthetic CPU "boundary register" (a per-frame 256x256 sum of
        // exp() bumps at every emergent seed) is no longer uploaded.

        let mut vp_flat = [0.0f32; 16];
        let mut inv_flat = [0.0f32; 16];
        let inv = mat_inv(vp);
        self.inv_view_proj = inv;
        for r in 0..4 {
            for c in 0..4 {
                vp_flat[c * 4 + r] = vp[c][r];
                inv_flat[c * 4 + r] = inv[c][r];
            }
        }
        let lensing = LensingUniforms {
            view_proj: vp_flat,
            inv_view_proj: inv_flat,
            cam_pos: [eye[0], eye[1], eye[2], 1.0],
            screen_size: [self.width as f32, self.height as f32],
            lensing_strength: self.lensing_strength,
            dispersion_coeff: self.dispersion_coeff,
            dark_glow_intensity: self.dark_glow_intensity,
            dark_glow_radius: self.dark_glow_radius,
            doppler_enabled: self.doppler_enabled as u32,
            seed_count: active_seeds,
            time: self.frame_index as f32 / 60.0,
            _pad0: if self.split_lcdm { 1.0 } else { 0.0 },
            _pad1: [0.0; 2],
            post0: [self.channel_a, self.channel_b, f_load as f32, 0.8],
            // post1.z = UIIPM dark_scale (eta_D / (23/33)); post1.w = vis_scale.
            post1: [
                self.unwrap_transition,
                self.controls.viewport_split_mode as f32,
                hud::uiipm_dark_scale(self.ledger_stinespring_theta_rad),
                hud::uiipm_vis_scale(self.ledger_stinespring_theta_rad),
            ],
            post2: [
                54.0f32.to_radians(), // Theta_FoV (rad)
                self.dispersion_coeff * 0.04, // zeta_disp boundary dispersion
                self.bloom_intensity,         // bloom lift gain (Enhancement 12)
                self.fog_density,             // exponential depth fog (Enhancement 13)
            ],
            post3: self.lens_slice_ratios,
            post4: [
                self.telemetry.peak_shear,
                self.telemetry.peak_convergence,
                12.0, // Landauer desaturation knee Y_desat
                units::DEFAULT_EXPOSURE, // tone exposure for the luminance-preserving ACES curve
            ],
        };
        self.queue
            .write_buffer(&self.post_buffer, 0, bytemuck::bytes_of(&lensing));

        let tracer_params = TracerParams {
            dt: dt_seconds.max(1e-4) as f32,
            max_lifetime: 240.0,
            grid_dim: GRID_DIM,
            step_scale: 0.6,
        };
        self.queue
            .write_buffer(&self.tracer_params_buffer, 0, bytemuck::bytes_of(&tracer_params));
        self.queue.write_buffer(
            &self.tracer_camera_buffer,
            0,
            bytemuck::bytes_of(&TracerCamera {
                view_proj: vp,
                // w = UIIPM vis_scale (1.0 exactly at theta_0, 0.0 at pi/2).
                params: [
                    0.004,
                    BOX_SIZE,
                    self.frame_index as f32 / 60.0,
                    hud::uiipm_vis_scale(self.ledger_stinespring_theta_rad),
                ],
            }),
        );

        // Caustic telemetry for the HUD ledger (analytic estimates — the
        // post pass itself never read-backs G-buffer data).
        // Epoch Gating: for a < 0.0099 (z > 100), convergence and shear are pinned to 0.0.
        let (peak_gamma, peak_kappa) = if a_now < 0.0099 {
            (0.0f32, 0.0f32)
        } else {
            let strength = self.channel_b;
            (
                0.428 * strength + 0.05 * strength * (self.frame_index as f32 * 0.1).sin(),
                1.185 * strength * (0.5 + 0.5 * f_load as f32)
                    + 0.08 * strength * (self.frame_index as f32 * 0.1).cos(),
            )
        };
        // Physical Einstein radii for the HUD ledger
        // (same distance-duality geometry as update_seed_table).
        let z_d = self.redshift.max(0.05);
        let z_s = z_d + (1.0_f64).max(0.5 * z_d);
        let d_d = units::CosmologicalContext::angular_diameter_distance_mpc(z_d);
        let d_s = units::CosmologicalContext::angular_diameter_distance_mpc(z_s);
        let d_ds = units::CosmologicalContext::lens_source_distance_mpc(z_d, z_s);
        let ctx = &self.metrology.ctx;
        let theta_fov = 54.0f64.to_radians();
        let mut max_te = 0.0f32;
        for s in &self.emergent_seeds {
            let te_rad = ctx.compute_einstein_radius_rad(s.mass_msun as f64, d_d, d_s, d_ds);
            let te_screen = ((te_rad as f64 * 1.5e5 / theta_fov) as f32).clamp(0.015, 0.085);
            max_te = max_te.max(te_screen);
        }
        // shbt13 Stage-4: caustic/seed parity — one analytically tracked
        // caustic node per live seed in the MMIO frame (the phantom +1
        // offset that desynchronized the HUD ledger is removed).
        let caustics = active_seeds;
        self.telemetry = VisualizerTelemetry {
            peak_shear: peak_gamma,
            peak_convergence: peak_kappa,
            max_einstein_radius: max_te,
            active_caustics: caustics,
        };

        let entropy_scale = if self.redshift <= 7.0 && self.redshift > 0.0 {
            1.0
        } else {
            0.0
        };
        let causal_uniforms = CausalRenderUniforms {
            view_proj: vp,
            cam_pos: [eye[0], eye[1], eye[2], 1.0],
            params: [
                BOX_SIZE,
                self.frame_index as f32 / 60.0,
                entropy_scale,
                0.05,
            ],
        };
        self.queue.write_buffer(
            &self.causal_uniform_buffer,
            0,
            bytemuck::bytes_of(&causal_uniforms),
        );

        // Epoch Gating: for a < 0.0099 (z > 100), bypass emergence condensation
        let epoch_active = a_now >= 0.0099;

        // ---- Encoder A: emergent condensation tri-pass + seed readback ----
        let mut encoder_a = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("emergence encoder"),
            });
        let run_emergence = epoch_active && evolve && !self.pm_only;
        if run_emergence {
            // Ping-pong the tracking table: last step's active seeds become this step's
            // prev_seeds for persistent-id matching.
            encoder_a.copy_buffer_to_buffer(
                &self.active_seeds_buffer,
                0,
                &self.prev_seeds_buffer,
                0,
                (MAX_SEEDS * 32) as u64,
            );
            // shbt13 Stage-3: clear the active pool and the claim flags (packed into
            // tracking_state at offset 16) so track/carry/merge rebuild a clean lifecycle
            // union each step.
            encoder_a.clear_buffer(&self.active_seeds_buffer, 0, None);
            encoder_a.clear_buffer(&self.tracking_state_buffer, 16, Some((MAX_SEEDS * 4) as u64));
        }
        if run_emergence {
            let (g0, g1) = self.emergence_bind_groups();
            let mut cpass = encoder_a.begin_compute_pass(&ComputePassDescriptor {
                label: Some("emergent condensation passes"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.emergence_cic_pipeline);
            cpass.set_bind_group(0, &g0, &[]);
            cpass.set_bind_group(1, &g1, &[]);
            cpass.dispatch_workgroups((self.num_particles + 255) / 256, 1, 1);
            // shbt9 Pass 1.5: Wendland C4 percolation convolution.
            cpass.set_pipeline(&self.emergence_convo_pipeline);
            cpass.dispatch_workgroups((GRID_DIM + 3) / 4, (GRID_DIM + 3) / 4, (GRID_DIM + 3) / 4);
            cpass.set_pipeline(&self.emergence_detect_pipeline);
            cpass.dispatch_workgroups((GRID_DIM + 3) / 4, (GRID_DIM + 3) / 4, (GRID_DIM + 3) / 4);
            // Stage-A: candidate-vs-pool matching, one thread per
            // candidate slot (shbt13: 16 workgroups cover all 1024).
            // Stage-A0: serial cell-order compaction of the per-cell candidates.
            cpass.set_pipeline(&self.emergence_compact_pipeline);
            cpass.dispatch_workgroups(1, 1, 1);
            cpass.set_pipeline(&self.emergence_track_pipeline);
            cpass.dispatch_workgroups((MAX_SEEDS as u32 + 63) / 64, 1, 1);
            // Stage-A2: one-to-one inheritance (no double counting of a defect's mass).
            cpass.set_pipeline(&self.emergence_resolve_pipeline);
            cpass.dispatch_workgroups((MAX_SEEDS as u32 + 63) / 64, 1, 1);
            // Stage-B: carry over unclaimed condensed defects.
            cpass.set_pipeline(&self.emergence_carry_pipeline);
            cpass.dispatch_workgroups((MAX_SEEDS as u32 + 63) / 64, 1, 1);
            // Stage-C: serial agglomerative merge at 1.25 dx_cell.
            cpass.set_pipeline(&self.emergence_merge_pipeline);
            cpass.dispatch_workgroups(1, 1, 1);
            // shbt10 Pass 1.6/1.7: incubation diffusion + Stinespring
            // ledger, then the regularized seed-potential solve
            // consumed by nbody_pm's grid force below.
            cpass.set_pipeline(&self.incubation_pipeline);
            cpass.dispatch_workgroups((GRID_DIM + 3) / 4, (GRID_DIM + 3) / 4, (GRID_DIM + 3) / 4);
            cpass.set_pipeline(&self.seed_potential_pipeline);
            cpass.dispatch_workgroups((GRID_DIM + 3) / 4, (GRID_DIM + 3) / 4, (GRID_DIM + 3) / 4);
        }
        // Entropy streamline advection (Enhancement 3): advances only with the cosmic clock.
        if epoch_active && evolve {
            let tbg = self.tracer_compute_bind_group();
            let mut cpass = encoder_a.begin_compute_pass(&ComputePassDescriptor {
                label: Some("entropy tracer pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.tracer_compute_pipeline);
            cpass.set_bind_group(0, &tbg, &[]);
            cpass.dispatch_workgroups((TRACER_COUNT + 63) / 64, 1, 1);
        }
        if run_emergence && !self.physics_only_frame {
            self.issue_seed_readback(&mut encoder_a);
        }
        self.queue.submit([encoder_a.finish()]);
        if run_emergence && !self.physics_only_frame {
            self.map_seed_readback();
        }

        // ---- Encoder B: Fast-PM + dual-channel render + composite ----
        let mut encoder = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("frame encoder"),
            });
        if epoch_active && evolve {
            let (g0, g1) = self.compute_bind_group();
            // shbt10 continuum hydro: fixed-point CIC deposit, then the thermodynamic pressure field
            // p_gas = norm*T_b(z)*rho_b before the KDK kick interpolates its central differences.
            {
                let mut cpass = encoder.begin_compute_pass(&ComputePassDescriptor {
                    label: Some("hydro pass"),
                    timestamp_writes: None,
                });
                cpass.set_bind_group(0, &g0, &[]);
                cpass.set_bind_group(1, &g1, &[]);
                cpass.set_pipeline(&self.hydro_deposit_pipeline);
                cpass.dispatch_workgroups((self.num_particles + 255) / 256, 1, 1);
                cpass.set_pipeline(&self.hydro_pressure_pipeline);
                cpass.dispatch_workgroups((GRID_DIM + 3) / 4, (GRID_DIM + 3) / 4, (GRID_DIM + 3) / 4);
            }
            // True KDK with PM self-gravity: solve the field at x_n -> kick 1 + drift -> re-solve at
            // x_{n+1} -> kick 2. With dtau = 0 (settle / paused frames) the PM solves are skipped and
            // the kicks vanish, so the particle state is untouched.
            self.encode_pm_solve(&mut encoder);
            {
                let mut cpass = encoder.begin_compute_pass(&ComputePassDescriptor {
                    label: Some("nbody_pm kick-1 + drift"),
                    timestamp_writes: None,
                });
                cpass.set_bind_group(0, &g0, &[]);
                cpass.set_bind_group(1, &g1, &[]);
                cpass.set_pipeline(&self.compute_pipeline);
                cpass.dispatch_workgroups((self.num_particles + 255) / 256, 1, 1);
            }
            self.encode_pm_solve(&mut encoder);
            {
                let mut cpass = encoder.begin_compute_pass(&ComputePassDescriptor {
                    label: Some("nbody_pm kick-2"),
                    timestamp_writes: None,
                });
                cpass.set_bind_group(0, &g0, &[]);
                cpass.set_bind_group(1, &g1, &[]);
                cpass.set_pipeline(&self.advance_kick2_pipeline);
                cpass.dispatch_workgroups((self.num_particles + 255) / 256, 1, 1);
            }
        }
        // shbt9 sandbox GET backaction (causal_point_get.wgsl Pass 3):
        // user-dispatched observers pull + FDT-stabilize nearby particles.
        if epoch_active && self.sandbox_count > 0 {
            let sbg = self.sandbox_bind_group();
            let mut cpass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("sandbox GET pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.sandbox_get_pipeline);
            cpass.set_bind_group(0, &sbg, &[]);
            cpass.dispatch_workgroups((self.num_particles + 255) / 256, 1, 1);
        }
        // shbt9 diagnostics: clear + P(k) reduce + phase-space raster.
        {
            let dbg = self.diag_bind_group();
            let mut cpass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("diagnostics pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.diag_clear_pipeline);
            cpass.set_bind_group(0, &dbg, &[]);
            cpass.dispatch_workgroups(1, 1, 1);
            cpass.set_pipeline(&self.diag_power_pipeline);
            cpass.dispatch_workgroups((self.num_particles + 255) / 256, 1, 1);
            cpass.set_pipeline(&self.diag_phase_pipeline);
            cpass.dispatch_workgroups((self.num_particles + 255) / 256, 1, 1);
        }
        // Double-buffered snapshot: copy the updated buffer to the shadow.
        let next = 1 - self.buffer_index;
        let byte_len = (self.num_particles as u64) * std::mem::size_of::<Particle>() as u64;
        encoder.copy_buffer_to_buffer(
            &self.particle_buffers[self.buffer_index],
            0,
            &self.particle_buffers[next],
            0,
            byte_len,
        );
        if self.physics_only_frame {
            self.queue.submit([encoder.finish()]);
            self.frame_index += 1;
            return;
        }
        {
            let visible_view = self
                .visible_tex
                .create_view(&TextureViewDescriptor::default());
            let distortion_view = self
                .distortion_tex
                .create_view(&TextureViewDescriptor::default());
            let (bg, bg1) = self.render_bind_groups();
            let tbg = self.tether_bind_group();
            let obg = self.observer_bind_group();
            let trbg = self.tracer_render_bind_group();
            let tcbg = self.tracer_cam_bind_group();
            let cbg = self.causal_bind_group();
            let mut rpass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("dual channel render pass"),
                color_attachments: &[
                    Some(RenderPassColorAttachment {
                        view: &visible_view,
                        resolve_target: None,
                        ops: Operations {
                            load: LoadOp::Clear(Color::BLACK),
                            store: StoreOp::Store,
                        },
                    }),
                    Some(RenderPassColorAttachment {
                        view: &distortion_view,
                        resolve_target: None,
                        ops: Operations {
                            load: LoadOp::Clear(Color::BLACK),
                            store: StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rpass.set_pipeline(&self.render_pipeline);
            rpass.set_bind_group(0, &bg, &[]);
            rpass.set_bind_group(1, &bg1, &[]);
            rpass.draw(0..4, 0..self.num_particles);
            // Dark-branch ghosts: Channel B only (Channel-A target write-masked off).
            rpass.set_pipeline(&self.render_pipeline_dark);
            rpass.draw(0..4, 0..self.num_particles);

            // Entropy streamline sprites (Enhancement 3). 10^4 teal/amber point sprites advected through
            // the void, i.e. a synthetic overlay: gated behind show_observers like the cones/spheres so the
            // canonical render shows only the particle field (no cyan flecks in the voids).
            if self.show_observers {
                rpass.set_pipeline(&self.tracer_render_pipeline);
                rpass.set_bind_group(0, &trbg, &[]);
                rpass.set_bind_group(1, &tcbg, &[]);
                rpass.draw(0..6, 0..TRACER_COUNT);
            }

            // Past light cone wireframes (Enhancement 7) and Entropy budget spheres (Enhancement 8).
            // Gated behind show_observers to eliminate unphysical concentric green shells.
            if self.show_observers {
                rpass.set_pipeline(&self.cone_pipeline);
                rpass.set_bind_group(0, &obg, &[]);
                rpass.draw(0..32, 0..TOP_CONE_OBSERVERS);

                rpass.set_pipeline(&self.sphere_pipeline);
                rpass.draw(0..6, 0..MAX_SEEDS as u32);
            }

            // Stinespring transition tethers (Enhancement 4).
            rpass.set_pipeline(&self.tether_pipeline);
            rpass.set_bind_group(0, &tbg, &[]);
            rpass.draw_indirect(&self.tether_indirect_buffer, 0);

            // Causal-observer Fresnel ripple shells -> Channel B only.
            if entropy_scale > 0.0 && self.show_observers {
                rpass.set_pipeline(&self.causal_pipeline);
                rpass.set_bind_group(0, &self.empty_bg, &[]);
                rpass.set_bind_group(1, &cbg, &[]);
                rpass.draw(0..6, 0..CAUSAL_NODE_COUNT as u32);
            }
        }
        // Bloom chain (Enhancement 12): bright-pass + horizontal Gaussian
        // from the Channel-A scene texture into bloom_a, then vertical
        // into bloom_b; fs_post lifts the composite by bloom_b.
        {
            let bloom_view_a = self.bloom_a_tex.create_view(&TextureViewDescriptor::default());
            let bg_h = self.bloom_bind_group(&self.visible_tex, &self.bloom_ubo_h);
            let mut rpass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("bloom bright+horizontal pass"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &bloom_view_a,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(Color::BLACK),
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rpass.set_pipeline(&self.bloom_pipeline);
            rpass.set_bind_group(0, &bg_h, &[]);
            rpass.draw(0..3, 0..1);
        }
        {
            let bloom_view_b = self.bloom_b_tex.create_view(&TextureViewDescriptor::default());
            let bg_v = self.bloom_bind_group(&self.bloom_a_tex, &self.bloom_ubo_v);
            let mut rpass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("bloom vertical pass"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &bloom_view_b,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(Color::BLACK),
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rpass.set_pipeline(&self.bloom_pipeline);
            rpass.set_bind_group(0, &bg_v, &[]);
            rpass.draw(0..3, 0..1);
        }
        if let Some(target_view) = target {
            let bg = self.post_bind_group();
            let mut rpass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("holographic composite pass"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: target_view,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(Color::BLACK),
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rpass.set_pipeline(&self.post_pipeline);
            rpass.set_bind_group(0, &bg, &[]);
            rpass.draw(0..3, 0..1);
        }
        self.queue.submit([encoder.finish()]);
        self.frame_index += 1;
    }

    /// Gravitational optics controls (shared native/wasm surface).
    pub fn apply_lensing_enabled(&mut self, enabled: bool) {
        self.lensing_strength = if enabled { 1.0 } else { 0.0 };
    }

    pub fn apply_lensing_scale(&mut self, scale: f32) {
        if scale.is_finite() {
            self.lensing_strength = scale.clamp(0.0, 5.0);
        }
    }

    pub fn apply_dispersion(&mut self, dispersion: f32) {
        if dispersion.is_finite() {
            self.dispersion_coeff = dispersion.clamp(0.0, 1.0);
        }
    }

    pub fn apply_doppler(&mut self, enabled: bool) {
        self.doppler_enabled = enabled;
    }

    pub fn apply_dark_glow(&mut self, intensity: f32) {
        if intensity.is_finite() {
            self.dark_glow_intensity = intensity.clamp(0.0, 2.0);
        }
    }

    /// Emergent seed-glitch toggle and master intensity (shbt8
    /// refinement): the effect is disabled wholesale when the flag is
    /// off; otherwise `intensity` in [0, 1] scales the blend opacity.
    pub fn apply_glitch_enabled(&mut self, enabled: bool) {
        self.glitch_enabled = enabled;
    }

    pub fn apply_glitch_intensity(&mut self, intensity: f32) {
        if intensity.is_finite() {
            self.glitch_intensity = intensity.clamp(0.0, 1.0);
        }
    }

    /// shbt9 sandbox control block: stream the DOM slider state into the
    /// engine (P-PM sound-speed scale, percolation threshold, lensing,
    /// chromatic dispersion, target redshift, viewport mode).
    pub fn apply_simulation_controls(&mut self, controls: hud::SimulationControls) {
        let c = controls.clamped();
        self.controls = c;
        // The lensing/dispersion sliders drive the same post uniforms as
        // the legacy setters so both interfaces stay consistent.
        self.lensing_strength = c.lensing_strength;
        self.dispersion_coeff = c.chromatic_dispersion;
        if c.target_redshift > 0.0 {
            // Same pin-the-epoch semantics as the wasm set_redshift.
            self.timeline.seek(c.target_redshift as f64);
            self.redshift = c.target_redshift as f64;
            self.timeline.playing = false;
        }
    }

    /// Unproject a canvas NDC point through the cached inverse
    /// view-projection and dispatch a sandbox causal-point observer when
    /// the ray-volume intersection lands inside the bulk box.
    pub fn dispatch_causal_point(
        &mut self,
        ndc_x: f32,
        ndc_y: f32,
        c_get: f32,
        n_limit: f32,
    ) -> bool {
        let m = self.inv_view_proj;
        let unproject = |ndc_z: f32| -> Option<[f32; 3]> {
            let mut w = [0.0f32; 4];
            for r in 0..4 {
                w[r] = m[0][r] * ndc_x + m[1][r] * ndc_y + m[2][r] * ndc_z + m[3][r];
            }
            if w[3].abs() < 1.0e-6 {
                return None;
            }
            Some([w[0] / w[3], w[1] / w[3], w[2] / w[3]])
        };
        // The click forms a world-space ray from the near to the far
        // clip plane; the observer is placed at the midpoint of the
        // ray's chord through the bulk box (box-centered coords,
        // side BOX_SIZE).
        let (Some(near), Some(far)) = (unproject(0.0), unproject(1.0)) else {
            return false;
        };
        let dir = [far[0] - near[0], far[1] - near[1], far[2] - near[2]];
        let half = BOX_SIZE * 0.5;
        let mut t_min = 0.0f32;
        let mut t_max = 1.0f32;
        for i in 0..3 {
            let d = dir[i];
            if d.abs() < 1.0e-9 {
                if near[i].abs() > half {
                    return false;
                }
            } else {
                let inv = 1.0 / d;
                let mut a = (-half - near[i]) * inv;
                let mut b = (half - near[i]) * inv;
                if a > b {
                    std::mem::swap(&mut a, &mut b);
                }
                t_min = t_min.max(a);
                t_max = t_max.min(b);
            }
        }
        if t_min > t_max {
            return false;
        }
        let t = (t_min.max(0.0) + t_max.min(1.0)) * 0.5;
        // Camera space is box-centered; comoving records live in
        // [0, BOX_SIZE].
        let pos = [
            near[0] + dir[0] * t + BOX_SIZE * 0.5,
            near[1] + dir[1] * t + BOX_SIZE * 0.5,
            near[2] + dir[2] * t + BOX_SIZE * 0.5,
        ];
        let inside = pos.iter().all(|&c| (0.0..=BOX_SIZE).contains(&c));
        let r_entropy = n_limit - c_get;
        if !inside || r_entropy <= 0.0 {
            return false;
        }
        let slot = self.sandbox_count.min(1023);
        self.sandbox_observers[slot] = HudCausalRecord {
            position_world: [pos[0], pos[1], pos[2], 8.0],
            entropy_budget: [r_entropy, n_limit, c_get, 1.0],
        };
        self.sandbox_count = (self.sandbox_count + 1).min(1024);
        true
    }

    /// Total condensed defect mass of the emergent seed population (M_sun).
    pub fn emergent_total_mass_msun(&self) -> f64 {
        let sum: f64 = self.emergent_seeds
            .iter()
            .map(|s| s.mass_msun as f64)
            .filter(|m| m.is_finite())
            .sum();
        if sum.is_finite() { sum } else { 0.0 }
    }

    /// Total Landauer dissipation of the emergent seed population (GW).
    pub fn emergent_landauer_debt_gw(&self) -> f64 {
        let sum: f64 = self.emergent_seeds
            .iter()
            .map(|s| s.p_debt_gw as f64)
            .filter(|p| p.is_finite())
            .sum();
        if sum.is_finite() { sum } else { 0.0 }
    }

    /// Latest HUD metrics decoded from the telemetry frame.
    pub fn hud_metrics(&self) -> HudMetrics {
        let frame = encode_mmio_frame(
            self.frame_index,
            self.redshift,
            self.num_particles as u64,
            self.delta_n_bits,
            self.seed_count,
        );
        let mut m = HudMetrics::from_frame(&frame).unwrap_or_default();
        // Host-side channels not serialized in the v2 MMIO frame: the
        // seed ledger values come straight from the live engine state so
        // the HUD reads them synchronously (shbt13 Stage-4).
        m.delta_n_bits = self.delta_n_bits;
        m.seed_mass_msun = self.emergent_total_mass_msun();
        m.landauer_debt_gw = self.emergent_landauer_debt_gw();
        m.particle_count = self.num_particles as u64;
        m.uiipm = hud::UiipmHud::new(
            self.ledger_stinespring_theta_rad,
            self.ledger_projection_regime_flag,
        );
        m
    }

    /// JSON view of the UIIPM `ProjectionAuditCAbi` summary plus the live
    /// Stinespring angle, split, regime and gain channels (the same object the
    /// wasm export `projection_audit_summary()` returns).
    pub fn projection_audit_summary_json(&self) -> String {
        let pod = ProjectionAuditCAbi::canonical();
        let ui = hud::UiipmHud::new(
            self.ledger_stinespring_theta_rad,
            self.ledger_projection_regime_flag,
        );
        let mut v = serde_json::to_value(pod).unwrap_or_default();
        if let Some(obj) = v.as_object_mut() {
            obj.insert("stinespring_theta_rad".into(), serde_json::json!(ui.stinespring_theta_rad));
            obj.insert("eta_a".into(), serde_json::json!(ui.eta_a));
            obj.insert("eta_d".into(), serde_json::json!(ui.eta_d));
            obj.insert("symplectic_shunt".into(), serde_json::json!(ui.symplectic_shunt));
            obj.insert("projection_regime_flag".into(), serde_json::json!(ui.regime_flag));
            obj.insert("projection_regime".into(), serde_json::json!(ui.regime_label()));
            obj.insert("framing_defect".into(), serde_json::json!(ui.framing_defect));
            obj.insert("parent_internal_compute".into(), serde_json::json!(ui.parent_internal_compute));
            obj.insert("vis_scale".into(), serde_json::json!(ui.vis_scale));
            obj.insert("dark_scale".into(), serde_json::json!(ui.dark_scale));
            obj.insert("all_gates_passed".into(), serde_json::json!(ui.all_gates_passed));
        }
        v.to_string()
    }

    /// Set the Stinespring angle (clamped to `[0, pi/2]`; NaN/Inf ignored).
    pub fn set_stinespring_theta_impl(&mut self, theta_rad: f32) {
        if theta_rad.is_finite() {
            self.ledger_stinespring_theta_rad = theta_rad.clamp(0.0, std::f32::consts::FRAC_PI_2);
        }
    }

    /// Pure-dark lock toggle: `true` -> pi/2 (eta_A = 0), `false` -> theta_0.
    pub fn set_pure_dark_lock_impl(&mut self, lock: bool) {
        self.ledger_stinespring_theta_rad = if lock {
            std::f32::consts::FRAC_PI_2
        } else {
            hud::canonical_stinespring_theta_rad()
        };
    }

    /// Regime selector: 0 = Regime II (autonomous), 1 = Regime I (coupled).
    pub fn set_projection_regime_impl(&mut self, regime: u32) {
        self.ledger_projection_regime_flag = regime.min(1);
    }
}

/// IEEE-754 binary16 -> binary32 (preserves Inf / NaN so gates can detect them).
#[cfg(not(target_arch = "wasm32"))]
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            // Subnormal: normalize.
            let mut e = 127 - 15 + 1;
            let mut m = mant;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            (sign << 31) | ((e as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 0x1f {
        (sign << 31) | 0x7f80_0000 | (mant << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = bits & 0x7f_ffff;
    if exp <= 0 {
        return sign; // underflow to signed zero
    }
    if exp >= 0x1f {
        return sign | 0x7c00; // overflow to inf
    }
    sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
}

fn look_at(eye: [f32; 3], center: [f32; 3], up: [f32; 3]) -> [[f32; 4]; 4] {
    let f = normalize([
        center[0] - eye[0],
        center[1] - eye[1],
        center[2] - eye[2],
    ]);
    let s = normalize(cross(f, up));
    let u = cross(s, f);
    [
        [s[0], u[0], -f[0], 0.0],
        [s[1], u[1], -f[1], 0.0],
        [s[2], u[2], -f[2], 0.0],
        [
            -dot(s, eye),
            -dot(u, eye),
            dot(f, eye),
            1.0,
        ],
    ]
}

/// General 4x4 inverse (Gauss-Jordan with partial pivoting). Matrices are
/// stored column-major as `m[c][r]` throughout the engine.
fn mat_inv(m: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut a = [[0f32; 4]; 4];
    for c in 0..4 {
        for r in 0..4 {
            a[r][c] = m[c][r];
        }
    }
    let mut inv = [[0f32; 4]; 4];
    for (i, row) in inv.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for col in 0..4 {
        let mut pivot = col;
        for r in col + 1..4 {
            if a[r][col].abs() > a[pivot][col].abs() {
                pivot = r;
            }
        }
        if pivot != col {
            a.swap(col, pivot);
            inv.swap(col, pivot);
        }
        let d = a[col][col];
        if d.abs() < 1.0e-12 {
            continue;
        }
        for j in 0..4 {
            a[col][j] /= d;
            inv[col][j] /= d;
        }
        for r in 0..4 {
            if r == col {
                continue;
            }
            let f = a[r][col];
            for j in 0..4 {
                a[r][j] -= f * a[col][j];
                inv[r][j] -= f * inv[col][j];
            }
        }
    }
    let mut out = [[0f32; 4]; 4];
    for c in 0..4 {
        for r in 0..4 {
            out[c][r] = inv[r][c];
        }
    }
    out
}

fn mat_mul(a: [[f32; 4]; 4], b: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut out = [[0f32; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            out[i][j] = (0..4).map(|k| a[k][j] * b[i][k]).sum();
        }
    }
    out
}

/// Spherical linear interpolation between two unit directions: keeps the
/// camera transition on the observation sphere instead of cutting
/// through it (shbt7 Phase 2, smooth orbit camera).
fn slerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let d = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]).clamp(-1.0, 1.0);
    if d > 0.9995 {
        return normalize([
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t,
        ]);
    }
    let theta = d.acos();
    let s = theta.sin().max(1.0e-9);
    let w0 = ((1.0 - t) * theta).sin() / s;
    let w1 = (t * theta).sin() / s;
    [
        a[0] * w0 + b[0] * w1,
        a[1] * w0 + b[1] * w1,
        a[2] * w0 + b[2] * w1,
    ]
}

fn normalize(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-9);
    [v[0] / l, v[1] / l, v[2] / l]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

// ---- WebAssembly bindings -------------------------------------------------

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
impl ShbtWebGpuEngine {
    /// Create an engine bound to `<canvas id="canvas_id">` (async factory).
    #[wasm_bindgen]
    pub async fn create(canvas_id: &str) -> Result<ShbtWebGpuEngine, JsValue> {
        console_error_panic_hook::set_once();
        let _ = console_log::init_with_level(log::Level::Info);

        let window = web_sys::window().ok_or("Global window missing")?;
        let document = window.document().ok_or("Document missing")?;
        let canvas = document
            .get_element_by_id(canvas_id)
            .ok_or("Canvas element not found")?
            .dyn_into::<web_sys::HtmlCanvasElement>()
            .map_err(|_| "element is not a canvas")?;

        let instance = Instance::new(InstanceDescriptor {
            backends: Backends::all(),
            dx12_shader_compiler: Default::default(),
            flags: InstanceFlags::default(),
            gles_minor_version: Gles3MinorVersion::Automatic,
        });

        let surface = instance
            .create_surface(wgpu::SurfaceTarget::Canvas(canvas.clone()))
            .map_err(|e| format!("Failed to create surface: {:?}", e))?;

        let adapter = instance
            .request_adapter(&RequestAdapterOptions {
                power_preference: PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
            .ok_or("Failed to locate compatible WebGPU adapter")?;

        let (device, queue) = adapter
            .request_device(
                &DeviceDescriptor {
                    label: Some("SHBT-Precision WebGPU Device"),
                    required_features: Features::empty(),
                    // shbt10: Dawn counts storage buffers across ALL bind
                    // groups of a pipeline layout (emergence: 2 + 8 = 10,
                    // nbody compute: 8 + 2 = 10), so request the adapter's
                    // advertised maximum rather than the default 8.
                    required_limits: Limits {
                        max_storage_buffers_per_shader_stage: adapter
                            .limits()
                            .max_storage_buffers_per_shader_stage
                            .max(10),
                        ..Limits::downlevel_defaults()
                    },
                },
                None,
            )
            .await
            .map_err(|e| format!("Device request error: {:?}", e))?;

        let width = canvas.width().max(1);
        let height = canvas.height().max(1);
        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);
        let surface_config = SurfaceConfiguration {
            usage: TextureUsages::RENDER_ATTACHMENT,
            format,
            width,
            height,
            present_mode: PresentMode::Fifo,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &surface_config);

        let mut engine = Self::new_common(device, queue, 262_144);
        engine.surface = Some(surface);
        engine.surface_config = Some(surface_config);
        engine.width = width;
        engine.height = height;
        // The post pass renders to the canvas surface format, not TARGET_FORMAT.
        let post_bgl = Self::build_post_layout(&engine.device);
        engine.post_pipeline = Self::build_post_pipeline(&engine.device, &post_bgl, format);
        engine.post_bgl = post_bgl;
        Ok(engine)
    }

    /// Write one 128-byte SHBT-MMIO telemetry frame into the GPU uniform
    /// region and refresh the engine timeline.
    #[wasm_bindgen]
    pub fn update_frame_telemetry(&mut self, header_bytes: &[u8]) -> Result<(), JsValue> {
        if header_bytes.len() < 128 {
            return Err(JsValue::from_str("Invalid telemetry header size"));
        }
        self.queue
            .write_buffer(&self.telemetry_buffer, 0, &header_bytes[0..128]);
        if let Some(metrics) = HudMetrics::from_frame(header_bytes) {
            self.redshift = metrics.redshift;
            self.timeline.seek(metrics.redshift);
            // seed_count is NOT taken from the static header: it is a function of the evolved seed table only
        }
        Ok(())
    }

    /// Advance the timeline and render one frame to the canvas.
    #[wasm_bindgen]
    pub fn step_frame(&mut self, dt_seconds: f64) -> Result<(), JsValue> {
        let surface = self.surface.as_ref().ok_or("no surface")?;
        let frame = match surface.get_current_texture() {
            Ok(frame) => frame,
            Err(_) => {
                surface.configure(&self.device, self.surface_config.as_ref().unwrap());
                surface
                    .get_current_texture()
                    .map_err(|e| JsValue::from_str(&format!("surface lost: {e}")))?
            }
        };
        let view = frame.texture.create_view(&TextureViewDescriptor::default());
        self.step(dt_seconds, Some(&view));
        frame.present();
        Ok(())
    }

    #[wasm_bindgen]
    pub fn set_redshift(&mut self, z: f64) {
        if !z.is_finite() {
            return;
        }
        let z = z.clamp(-0.9999, 1.0e14);
        // Scrubbing pins the epoch: pause the free-running timeline so the
        // reported redshift stays at the requested value until playback is
        // explicitly resumed (epoch buttons re-enable it).
        self.timeline.seek(z);
        self.redshift = z;
        self.timeline.playing = false;
        let a_start = 1.0 / (1.0 + 100.0);
        let a_end = 1.0 / (1.0 + (-0.999));
        let delta_a = (a_end - a_start) / 5400.0;
        let a_target = 1.0 / (1.0 + z.max(-0.9999));
        self.deterministic_step = (((a_target - a_start) / delta_a).round() as usize).clamp(0, 5400);
    }

    /// Advance one offline deterministic integration frame per Theorem 15:
    /// Delta a = (a_end - a_start) / 5400 (for 90 s @ 60 FPS).
    /// Supercomoving conformal time step Delta tau = Delta a / (a_{1/2}^{3/2} * H(a_{1/2})/H_0).
    #[wasm_bindgen]
    pub fn step_deterministic(&mut self) -> Result<(), JsValue> {
        const N_FRAMES: f64 = 5400.0;
        let a_start = 1.0 / (1.0 + 100.0);
        let a_end = 1.0 / (1.0 + (-0.999));
        let delta_a = (a_end - a_start) / N_FRAMES;

        let a_n = a_start + (self.deterministic_step as f64) * delta_a;
        let da = delta_a as f32;
        let a_half = (a_n + 0.5 * delta_a) as f32;
        let z_n = (1.0 / a_n.max(1e-4)) - 1.0;

        self.redshift = z_n;
        self.timeline.seek(z_n);

        let h_h0 = units::CosmologicalContext::h_of_z(z_n) as f32;
        let dtau = units::MetrologyPipeline::calculate_conformal_time_step(
            da,
            a_half,
            units::e_growth(a_half as f64) as f32,
        );

        self.deterministic_step = (self.deterministic_step + 1).min(5400);
        self.step_with_params(a_n as f32, da, dtau, h_h0, 1.0 / 60.0, None);
        Ok(())
    }

    /// Render and composite the current visualizer scene to the surface swapchain canvas.
    #[wasm_bindgen]
    pub fn render_frame(&mut self) -> Result<(), JsValue> {
        let surface = self.surface.as_ref().ok_or("no surface")?;
        let frame = match surface.get_current_texture() {
            Ok(frame) => frame,
            Err(_) => {
                surface.configure(&self.device, self.surface_config.as_ref().unwrap());
                surface
                    .get_current_texture()
                    .map_err(|e| JsValue::from_str(&format!("surface lost: {e}")))?
            }
        };
        let view = frame.texture.create_view(&TextureViewDescriptor::default());
        let mut encoder = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("render_frame composite encoder"),
            });
        {
            let bg = self.post_bind_group();
            let mut rpass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("holographic composite pass"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(Color::BLACK),
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rpass.set_pipeline(&self.post_pipeline);
            rpass.set_bind_group(0, &bg, &[]);
            rpass.draw(0..3, 0..1);
        }
        self.queue.submit([encoder.finish()]);
        frame.present();
        Ok(())
    }

    /// Query current redshift for the deterministic recorder harness.
    #[wasm_bindgen]
    pub fn get_current_redshift(&self) -> f64 {
        self.redshift
    }

    /// Query current scale factor for the deterministic recorder harness.
    #[wasm_bindgen]
    pub fn get_current_scale_factor(&self) -> f64 {
        1.0 / (1.0 + self.redshift.max(-0.9999))
    }

    /// Query current loaded fraction for the deterministic recorder harness.
    #[wasm_bindgen]
    pub fn get_current_f_load(&self) -> f64 {
        let (f_load, _) = self.update_redshift_and_loading(self.redshift);
        f_load
    }

    /// Query current maximum convergence kappa.
    #[wasm_bindgen]
    pub fn get_kappa_max(&self) -> f32 {
        self.telemetry.peak_convergence
    }

    /// Query current maximum shear gamma.
    #[wasm_bindgen]
    pub fn get_gamma_max(&self) -> f32 {
        self.telemetry.peak_shear
    }

    /// Reset deterministic frame counter and telemetry to redshift z.
    #[wasm_bindgen]
    pub fn reset_telemetry(&mut self, z: f64) {
        self.deterministic_step = 0;
        self.redshift = z;
        self.timeline.seek(z);
        self.telemetry = VisualizerTelemetry::default();
    }

    /// Clear density textures, potential grids, and seed defect buffers to pristine state.
    #[wasm_bindgen]
    pub fn clear_simulation_textures(&mut self) {
        let zeros_grid = vec![0u8; (GRID_DIM * GRID_DIM * GRID_DIM * 4) as usize];
        self.queue.write_buffer(&self.grid_density_buffer, 0, &zeros_grid);
        self.queue.write_buffer(&self.rho_tot_atomic_buffer, 0, &zeros_grid);
        self.queue.write_buffer(&self.rho_baryon_atomic_buffer, 0, &zeros_grid);
        self.queue.write_buffer(&self.tracking_state_buffer, 0, &[0u8; 16]);
        self.queue.write_buffer(
            &self.tether_indirect_buffer,
            0,
            bytemuck::cast_slice(&[0u32, 1u32, 0u32, 0u32]),
        );

        let zeros_seeds = vec![0u8; (MAX_SEEDS * 32) as usize];
        self.queue.write_buffer(&self.active_seeds_buffer, 0, &zeros_seeds);
        self.queue.write_buffer(&self.prev_seeds_buffer, 0, &zeros_seeds);
        // persistent continuum-incubation state (Stinespring ledger, precursor mass, potential)
        self.queue.write_buffer(&self.dark_ledger_buffer, 0, &zeros_grid);
        self.queue.write_buffer(&self.seed_mass_grid_buffer, 0, &zeros_grid);
        self.queue.write_buffer(&self.seed_potential_buffer, 0, &zeros_grid);
        self.known_seed_ids.clear();
        self.events.clear();

        self.emergent_seeds.clear();
        self.seed_count = 0;
        self.delta_n_bits = 0.0;
        self.telemetry = VisualizerTelemetry::default();
    }

    /// Upload clean primordial particle records from raw Float32Array (262,144 * 8 floats).
    #[wasm_bindgen]
    pub fn load_particle_data(&mut self, data: &[f32]) -> Result<u32, JsValue> {
        let count = data.len() / 8;
        if count == 0 {
            return Err(JsValue::from_str("empty particle buffer"));
        }
        let mut particles = Vec::with_capacity(count);
        let mut raw_sum = 0.0f64;

        for i in 0..count {
            let offset = i * 8;
            let px = data[offset];
            let py = data[offset + 1];
            let pz = data[offset + 2];
            let _mass = data[offset + 3];
            let vx = data[offset + 4];
            let vy = data[offset + 5];
            let vz = data[offset + 6];

            let pos_x = if px <= 1.05 { px * BOX_SIZE } else { px };
            let pos_y = if py <= 1.05 { py * BOX_SIZE } else { py };
            let pos_z = if pz <= 1.05 { pz * BOX_SIZE } else { pz };

            let branch_hash = ((i as f32 * 12.9898).sin() * 43758.5453).fract().abs();
            let dark = branch_hash < (23.0 / 33.0);
            let gmass = if dark { 1.0 } else { 0.45 };
            raw_sum += gmass as f64;

            particles.push(Particle {
                position: [pos_x % BOX_SIZE, pos_y % BOX_SIZE, pos_z % BOX_SIZE],
                channel: 0,
                velocity: [vx, vy, vz],
                charge_flags: if dark { 1 } else { 0 },
                shear: [0.0; 4],
                landauer_debt: 0.0,
                grav_mass: gmass,
                _pad: [0.0; 2],
            });
        }

        self.mean_raw_total = raw_sum;
        self.num_particles = count as u32;
        let bytes = bytemuck::cast_slice(&particles);
        self.queue.write_buffer(&self.particle_buffers[0], 0, bytes);
        self.queue.write_buffer(&self.particle_buffers[1], 0, bytes);
        Ok(count as u32)
    }

    /// Advance one offline step by delta_a.
    #[wasm_bindgen]
    pub fn step_offline(&mut self, delta_a: f32) {
        let a_curr = self.get_current_scale_factor() as f32;
        let a_next = a_curr + delta_a;
        let z_next = (1.0 / a_next.max(1e-14)) - 1.0;
        self.redshift = z_next as f64;
        self.timeline.seek(self.redshift);

        let h_h0 = units::CosmologicalContext::h_of_z(self.redshift) as f32;
        let a_half = (a_curr + 0.5 * delta_a).max(1e-14);
        let dtau = if a_half < 0.0099 {
            // For a < 0.0099, conformal drift / kick is bypassed by epoch gating anyway
            0.0
        } else {
            units::MetrologyPipeline::calculate_conformal_time_step(
                delta_a,
                a_half,
                units::e_growth(a_half as f64) as f32,
            )
        };

        self.step_with_params(a_curr, delta_a, dtau, h_h0, 1.0 / 60.0, None);
    }

    /// Reset deterministic frame counter back to z = 100.
    #[wasm_bindgen]
    pub fn reset_deterministic(&mut self) {
        self.deterministic_step = 0;
        self.redshift = 100.0;
        self.timeline.seek(100.0);
    }

    /// Cinematic director hook (shbt10 record_simulation_events.py):
    /// atomically sets the cosmic epoch and the camera eye/look-at in
    /// world coordinates. Passing eye == look keeps the previous orbit.
    #[wasm_bindgen]
    pub fn update_cosmic_state(
        &mut self,
        z: f64,
        px: f32,
        py: f32,
        pz: f32,
        lx: f32,
        ly: f32,
        lz: f32,
    ) {
        self.set_redshift(z);
        let eye = [px, py, pz];
        let target = [lx, ly, lz];
        let delta = [
            target[0] - eye[0],
            target[1] - eye[1],
            target[2] - eye[2],
        ];
        let len = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
        if len > 1.0e-6 {
            self.camera_override = Some((eye, target));
        }
    }

    /// Set interactive camera eye/look-at override without mutating redshift or playback.
    #[wasm_bindgen]
    pub fn set_camera_override(
        &mut self,
        px: f32,
        py: f32,
        pz: f32,
        lx: f32,
        ly: f32,
        lz: f32,
    ) {
        if !(px.is_finite() && py.is_finite() && pz.is_finite() && lx.is_finite() && ly.is_finite() && lz.is_finite()) {
            return;
        }
        let eye = [px, py, pz];
        let target = [lx, ly, lz];
        let delta = [target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]];
        let len = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
        if len > 1.0e-6 {
            self.camera_override = Some((eye, target));
        }
    }

    /// Clear the cinematic camera override (back to the procedural orbit).
    #[wasm_bindgen]
    pub fn clear_camera_override(&mut self) {
        self.camera_override = None;
    }

    /// Interactive render mode: 0 = Particle Splats, 1 = WHIM Volumetric, 2 = Cosmic Web Topology.
    #[wasm_bindgen]
    pub fn set_render_mode(&mut self, mode: u32) {
        self.render_mode = mode.min(2);
    }

    /// Coordinate representation: 0 = Real-Space, 1 = RSD, 2 = 2LPT.
    #[wasm_bindgen]
    pub fn set_rsd_mode(&mut self, mode: u32) {
        self.rsd_mode = mode.min(2);
    }

    /// 2D Slab Tomography Slicer toggle and normalized depth in [0, 1].
    #[wasm_bindgen]
    pub fn set_slab_slicer(&mut self, active: bool, depth: f32) {
        self.slab_active = active;
        if depth.is_finite() {
            self.slab_depth = depth.clamp(0.0, 1.0);
        }
    }

    /// Split-screen SHBT vs LCDM comparison viewport toggle.
    #[wasm_bindgen]
    pub fn set_split_lcdm(&mut self, enabled: bool) {
        self.split_lcdm = enabled;
    }

    #[wasm_bindgen]
    pub fn set_speed(&mut self, speed: f64) {
        if speed.is_finite() {
            self.timeline.speed = speed.clamp(0.0, 1000.0);
        }
    }

    #[wasm_bindgen]
    pub fn set_playing(&mut self, playing: bool) {
        self.timeline.playing = playing;
    }

    /// projection: 0 = comoving bulk, 1 = 2D boundary CFT.
    #[wasm_bindgen]
    pub fn set_projection(&mut self, mode: u32) {
        self.unwrap_transition = if mode != 0 { 1.0 } else { 0.0 };
    }

    /// Continuous torus-unwrap transition, 0.0 = comoving bulk,
    /// 1.0 = flat boundary CFT torus [0, 2pi)^2.
    #[wasm_bindgen]
    pub fn set_unwrap_transition(&mut self, value: f32) {
        if value.is_finite() {
            self.unwrap_transition = value.clamp(0.0, 1.0);
        }
    }

    /// Enable/disable Channel A (visible) and Channel B (dark ghost).
    #[wasm_bindgen]
    pub fn set_channels(&mut self, channel_a: bool, channel_b: bool) {
        self.channel_a = if channel_a { 1.0 } else { 0.0 };
        self.channel_b = if channel_b { 1.0 } else { 0.0 };
    }

    /// Toggle gravitational lensing (macro + seed deflection) on/off.
    #[wasm_bindgen]
    pub fn set_lensing_enabled(&mut self, enabled: bool) {
        self.apply_lensing_enabled(enabled);
    }

    /// Lensing strength scale (lambda_lens), clamped to [0.0, 5.0].
    #[wasm_bindgen]
    pub fn set_lensing_scale(&mut self, scale: f32) {
        self.apply_lensing_scale(scale);
    }

    /// Wave-optics chromatic dispersion coefficient, clamped to [0.0, 1.0].
    #[wasm_bindgen]
    pub fn set_dispersion(&mut self, dispersion: f32) {
        self.apply_dispersion(dispersion);
    }

    /// Toggle relativistic Doppler beaming + thermal color shift.
    #[wasm_bindgen]
    pub fn set_doppler_enabled(&mut self, enabled: bool) {
        self.apply_doppler(enabled);
    }

    /// Volumetric dark-matter halo glow intensity, clamped to [0.0, 2.0].
    #[wasm_bindgen]
    pub fn set_dark_glow(&mut self, intensity: f32) {
        self.apply_dark_glow(intensity);
    }

    /// Toggle the emergent seed-glitch post effect (Enhancement 11).
    #[wasm_bindgen]
    pub fn set_glitch_enabled(&mut self, enabled: bool) {
        self.apply_glitch_enabled(enabled);
    }

    /// Seed-glitch master intensity, clamped to [0.0, 1.0].
    #[wasm_bindgen]
    pub fn set_glitch_intensity(&mut self, intensity: f32) {
        self.apply_glitch_intensity(intensity);
    }

    /// shbt9 Phase 2: stream the six sandbox controls from the DOM
    /// (sound speed, percolation threshold, lensing strength, chromatic
    /// dispersion, target redshift, viewport split mode).
    #[wasm_bindgen]
    pub fn set_simulation_controls(
        &mut self,
        sound_speed_scale: f32,
        percolation_threshold_scale: f32,
        lensing_strength: f32,
        chromatic_dispersion: f32,
        target_redshift: f32,
        viewport_split_mode: u32,
    ) {
        self.apply_simulation_controls(SimulationControls {
            sound_speed_scale,
            percolation_threshold_scale,
            lensing_strength,
            chromatic_dispersion,
            target_redshift,
            viewport_split_mode,
        });
    }

    /// Viewport projection toggle: 0 = 3D bulk, 1 = split bulk | phase-space.
    #[wasm_bindgen]
    pub fn set_viewport_mode(&mut self, mode: u32) {
        self.controls.viewport_split_mode = mode;
    }

    /// shbt9 Phase 2 click-to-measure: unproject the canvas NDC point and
    /// dispatch a causal-point observer with entropy budget
    /// R_entropy = n_limit - c_get. Returns true when the ray-volume
    /// intersection landed inside the bulk box.
    #[wasm_bindgen]
    pub fn unproject_and_dispatch_causal_point(
        &mut self,
        ndc_x: f32,
        ndc_y: f32,
        c_get: f32,
        n_limit: f32,
    ) -> bool {
        self.dispatch_causal_point(ndc_x, ndc_y, c_get, n_limit)
    }

    /// Count of active sandbox observers (click-dispatched records whose
    /// entropy budget has not depleted).
    #[wasm_bindgen]
    pub fn get_active_observers_count(&self) -> u32 {
        self.sandbox_observers
            .iter()
            .take(self.sandbox_count)
            .filter(|r| r.entropy_budget[3] > 0.5)
            .count() as u32
    }

    /// JSON-encoded HUD metrics of the latest telemetry frame, including
    /// the emergent-seed telemetry channel (seedCount, totalMass,
    /// landauerDebt) read back from the condensation kernels.
    #[wasm_bindgen]
    pub fn hud_json(&self) -> String {
        self.hud_json_impl()
    }

    /// UIIPM read-only projection metadata: Stinespring angle
    /// `theta in [0, pi/2]` (clamped) and cobordism regime flag
    /// (0 base, 1 Regime I, 2 Regime II).  Streams into the sandbox GET
    /// uniform without altering any existing shader behavior.
    #[wasm_bindgen]
    pub fn set_projection_channel(&mut self, theta_rad: f32, regime_flag: u32) {
        self.set_stinespring_theta_impl(theta_rad);
        self.set_projection_regime_impl(regime_flag);
    }

    /// Stinespring angle control `theta in [0, pi/2]` (clamped; NaN/Inf ignored).
    #[wasm_bindgen]
    pub fn set_stinespring_theta(&mut self, theta_rad: f32) {
        self.set_stinespring_theta_impl(theta_rad);
    }

    /// Pure-Dark lock: `true` -> theta = pi/2, `false` -> theta_0 = 0.98785499.
    #[wasm_bindgen]
    pub fn set_pure_dark_lock(&mut self, lock: bool) {
        self.set_pure_dark_lock_impl(lock);
    }

    /// UIIPM regime selector: 0 = Regime II (Autonomous), 1 = Regime I (Coupled).
    #[wasm_bindgen]
    pub fn set_projection_regime(&mut self, regime: u32) {
        self.set_projection_regime_impl(regime);
    }

    /// UIIPM `ProjectionAuditCAbi` summary + live angle/regime as a JS object.
    #[wasm_bindgen]
    pub fn projection_audit_summary(&self) -> JsValue {
        js_sys::JSON::parse(&self.projection_audit_summary_json()).unwrap_or(JsValue::NULL)
    }

    /// Debug export: emergence uniform inputs + readback state as seen by
    /// the wasm host (diagnoses host-vs-GPU discrepancies in Dawn runs).
    #[wasm_bindgen]
    pub fn debug_eparams(&self) -> String {
        let (f_load, attempt_freq) = self.update_redshift_and_loading(self.redshift);
        let mean_density = (self.mean_raw_total
            / (GRID_DIM * GRID_DIM * GRID_DIM) as f64) as f32;
        format!(
            "{{\"attempt_freq\":{:.6e},\"mean_density\":{:.6e},\"f_load\":{:.6e},\"particles\":{},\"in_flight\":{},\"map_started\":{},\"map_calls\":{},\"map_errors\":{},\"map_err\":\"{}\",\"seed_count\":{},\"cpu_fallback\":{},\"grid\":\"{}\",\"drains\":{},\"redshift\":{:.4}}}",
            attempt_freq, mean_density, f_load, self.num_particles,
            self.readback.in_flight, self.readback.map_started,
            self.readback.map_calls.load(Ordering::SeqCst), self.readback.map_errors.load(Ordering::SeqCst),
            self.readback.map_err_text.lock().map(|t| t.clone()).unwrap_or_default(),
            self.seed_count, false, self.debug_grid_stats, self.drain_ticks, self.redshift,
        )
    }
}

fn clean_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

/// Keep hud_json valid JSON even when a telemetry channel overflows to
/// inf/NaN (e.g. runaway diagnostic sums): NaN/inf -> 0.0.
fn jnum(v: f64) -> f64 {
    if v.is_nan() || v.is_infinite() {
        0.0
    } else {
        v
    }
}

impl ShbtWebGpuEngine {
    fn hud_json_impl(&self) -> String {
        let m = self.hud_metrics();
        format!(
            "{{\"z\":{:.6e},\"a\":{:.6e},\"t_gyr\":{:.6e},\"lookback_gyr\":{:.6e},\"hubble\":{:.4},\
             \"f_load\":{:.8},\"n_vis\":{:.6e},\"n_dark\":{:.6e},\
             \"delta_n_bits\":{:.6e},\"seed_mass_msun\":{:.6e},\
             \"landauer_debt_gw\":{:.6e},\"f_sigma8\":{:.6e},\
             \"delta_isw\":{:.6e},\"particles\":{},\"frame\":{},\
             \"delta_fr_zero\":{},\"e_munu_zero\":{},\"horizon_frozen\":{},\
             \"peak_shear\":{:.6},\"peak_convergence\":{:.6},\
             \"max_einstein_radius\":{:.6},\"active_caustics\":{},\
             \"seedCount\":{},\"totalMass\":{:.6e},\"landauerDebt\":{:.6e},\
             \"glitchEnabled\":{},\"glitchIntensity\":{:.3},\
             \"sandboxObservers\":{},\"viewportSplit\":{},\
             \"soundSpeedScale\":{:.3},\"percolationScale\":{:.3},\
             \"renderMode\":{},\"rsdMode\":{},\"slabActive\":{},\"slabDepth\":{:.3},\
             \"splitLcdm\":{},\"showObservers\":{},\"playing\":{},\"speed\":{:.3},\
             \"redshift\":{:.6e},{}}}",
            jnum(m.redshift),
            jnum(m.scale_factor),
            jnum(m.bulk_time_gyr),
            jnum(telemetry::lookback_gyr(m.redshift)),
            jnum(m.hubble),
            jnum(m.loading_frac),
            jnum(m.n_vis),
            jnum(m.n_dark),
            jnum(m.delta_n_bits),
            jnum(m.seed_mass_msun),
            jnum(m.landauer_debt_gw),
            jnum(m.f_sigma8),
            jnum(m.delta_isw),
            m.particle_count,
            m.frame_index,
            m.delta_fr_zero,
            m.e_munu_zero,
            m.horizon_frozen,
            jnum(self.telemetry.peak_shear as f64),
            jnum(self.telemetry.peak_convergence as f64),
            jnum(self.telemetry.max_einstein_radius as f64),
            self.telemetry.active_caustics,
            self.seed_count,
            jnum(clean_zero(self.emergent_total_mass_msun())),
            jnum(clean_zero(self.emergent_landauer_debt_gw())),
            self.glitch_enabled,
            jnum(self.glitch_intensity as f64),
            self.sandbox_count.min(1024),
            self.controls.viewport_split_mode,
            jnum(self.controls.sound_speed_scale as f64),
            jnum(self.controls.percolation_threshold_scale as f64),
            self.render_mode,
            self.rsd_mode,
            self.slab_active,
            jnum(self.slab_depth as f64),
            self.split_lcdm,
            self.show_observers,
            self.timeline.playing,
            jnum(self.timeline.speed),
            jnum(m.redshift),
            m.uiipm.to_json_fields(),
        )
    }
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
impl ShbtWebGpuEngine {
    #[wasm_bindgen]
    pub fn particle_count(&self) -> u32 {
        self.num_particles
    }

    /// Upload initial 2LPT particle records from binary format (particles_init_z100.bin).
    #[wasm_bindgen]
    pub fn load_particles_binary(&mut self, data: &[u8]) -> Result<u32, JsValue> {
        if data.len() < 16 {
            return Err(JsValue::from_str("particles binary buffer too small"));
        }
        if &data[0..4] != b"SHBT" {
            return Err(JsValue::from_str("invalid SHBT magic header"));
        }
        let count = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
        let stride = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
        if data.len() < 16 + count * stride {
            return Err(JsValue::from_str("particles binary buffer truncated"));
        }
        let mut particles = Vec::with_capacity(count);
        let mut raw_sum = 0.0f64;
        for i in 0..count {
            let offset = 16 + i * stride;
            let px = f32::from_le_bytes(data[offset..offset + 4].try_into().unwrap());
            let py = f32::from_le_bytes(data[offset + 4..offset + 8].try_into().unwrap());
            let pz = f32::from_le_bytes(data[offset + 8..offset + 12].try_into().unwrap());
            let _mass = f32::from_le_bytes(data[offset + 12..offset + 16].try_into().unwrap());
            let vx = f32::from_le_bytes(data[offset + 16..offset + 20].try_into().unwrap());
            let vy = f32::from_le_bytes(data[offset + 20..offset + 24].try_into().unwrap());
            let vz = f32::from_le_bytes(data[offset + 24..offset + 28].try_into().unwrap());

            let pos_x = if px <= 1.05 { px * BOX_SIZE } else { px };
            let pos_y = if py <= 1.05 { py * BOX_SIZE } else { py };
            let pos_z = if pz <= 1.05 { pz * BOX_SIZE } else { pz };

            let branch_hash = ((i as f32 * 12.9898).sin() * 43758.5453).fract().abs();
            let dark = branch_hash < (23.0 / 33.0);
            let gmass = if dark { 1.0 } else { 0.45 };
            raw_sum += gmass as f64;

            particles.push(Particle {
                position: [pos_x % BOX_SIZE, pos_y % BOX_SIZE, pos_z % BOX_SIZE],
                channel: 0,
                velocity: [vx, vy, vz],
                charge_flags: if dark { 1 } else { 0 },
                shear: [0.0; 4],
                landauer_debt: 0.0,
                grav_mass: gmass,
                _pad: [0.0; 2],
            });
        }

        self.mean_raw_total = raw_sum;
        self.num_particles = count as u32;
        let bytes = bytemuck::cast_slice(&particles);
        self.queue.write_buffer(&self.particle_buffers[0], 0, bytes);
        self.queue.write_buffer(&self.particle_buffers[1], 0, bytes);
        Ok(count as u32)
    }

    /// Enable / disable gravity-only validation mode (PM only).
    #[wasm_bindgen]
    pub fn set_pm_only(&mut self, on: bool) {
        self.pm_only = on;
    }

    /// Physical, render-free KDK advance from redshift `z_from` to `z_target` in a single step
    /// (Delta tau = Delta a / (a_half^3 E(a_half)), Delta a = a(z_target) - a(current)).
    /// The epoch is pinned at `z_target` afterwards (timeline paused), so subsequent render
    /// frames have Delta a = 0 and leave every particle untouched. Callers keep
    /// Delta ln a <= ~0.04 per call so the symplectic step stays inside the validated regime.
    #[wasm_bindgen]
    pub async fn advance_physical(&mut self, z_from: f64, z_target: f64) -> Result<(), JsValue> {
        let a_prev = 1.0 / (1.0 + z_from.max(-0.9999));
        let a_new = 1.0 / (1.0 + z_target.max(-0.9999));
        let da = (a_new - a_prev).max(0.0);
        let a_half = 0.5 * (a_prev + a_new);
        self.redshift = z_target;
        self.timeline.seek(z_target);
        self.timeline.playing = false;
        let h_h0 = units::CosmologicalContext::h_of_z(z_target) as f32;
        let dtau = if a_prev < 0.0099 || da <= 0.0 {
            0.0
        } else {
            units::MetrologyPipeline::calculate_conformal_time_step(
                da as f32,
                a_half as f32,
                units::e_growth(a_half) as f32,
            )
        };
        self.physics_only_frame = true;
        self.step_with_params(a_prev as f32, da as f32, dtau, h_h0, 1.0 / 60.0, None);
        self.physics_only_frame = false;
        if dtau > 0.0 && a_prev >= 0.0099 && !self.pm_only {
            self.read_seed_state_blocking().await?;
        }
        Ok(())
    }

    /// Awaited, exact readback of the post-merge seed table after a physical step (the
    /// deterministic ledger source for the HUD): copy -> map_async -> decode -> absorb.
    async fn read_seed_state_blocking(&mut self) -> Result<(), JsValue> {
        let size = 16 + (MAX_SEEDS as u64) * 32;
        let staging = self.device.create_buffer(&BufferDescriptor {
            label: Some("seed state staging (awaited)"),
            size,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor { label: Some("seed state copy") });
        enc.copy_buffer_to_buffer(&self.tracking_state_buffer, 0, &staging, 0, 16);
        enc.copy_buffer_to_buffer(&self.active_seeds_buffer, 0, &staging, 16, (MAX_SEEDS * 32) as u64);
        self.queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        let (tx, rx) = futures_channel::oneshot::channel();
        slice.map_async(MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(Maintain::Poll);
        rx.await
            .map_err(|_| JsValue::from_str("seed state map channel dropped"))?
            .map_err(|e| JsValue::from_str(&format!("seed state map_async failed: {e:?}")))?;
        let bytes = slice.get_mapped_range().to_vec();
        staging.unmap();
        let seeds = Self::decode_seed_table(&bytes);
        self.absorb_seed_records(seeds);
        Ok(())
    }

    #[wasm_bindgen]
    pub fn set_show_observers(&mut self, show: bool) {
        self.show_observers = show;
    }

    /// Render one frame into an offscreen RGBA8 target and resolve the
    /// pixels to JS. Used when the WebGPU canvas cannot be composited
    /// (e.g. headless Chromium / SwiftShader): the page blits the bytes
    /// into a 2D overlay canvas for capture.
    #[wasm_bindgen]
    pub async fn capture_frame_rgba(&mut self, dt_seconds: f64) -> Result<js_sys::Uint8Array, JsValue> {
        if self.capture_target.is_none() {
            let tex = self.device.create_texture(&TextureDescriptor {
                label: Some("capture target"),
                size: Extent3d {
                    width: self.width,
                    height: self.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let bytes_per_row = (self.width * 4 + 255) / 256 * 256;
            let staging = self.device.create_buffer(&BufferDescriptor {
                label: Some("capture readback"),
                size: (bytes_per_row * self.height) as u64,
                usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let post_bgl = Self::build_post_layout(&self.device);
            let post = Self::build_post_pipeline(&self.device, &post_bgl, TextureFormat::Rgba8Unorm);
            self.capture_target = Some(tex);
            self.capture_staging = Some(staging);
            self.capture_post_pipeline = Some(post);
            self.capture_post_bgl = Some(post_bgl);
        }

        // Render through the offscreen-format post pipeline, then restore
        // the surface pipeline for normal canvas frames.
        let mut cap_post = self.capture_post_pipeline.take().unwrap();
        let mut cap_bgl = self.capture_post_bgl.take().unwrap();
        std::mem::swap(&mut self.post_pipeline, &mut cap_post);
        std::mem::swap(&mut self.post_bgl, &mut cap_bgl);
        let view = self
            .capture_target
            .as_ref()
            .unwrap()
            .create_view(&TextureViewDescriptor::default());
        self.step(dt_seconds, Some(&view));
        std::mem::swap(&mut self.post_pipeline, &mut cap_post);
        std::mem::swap(&mut self.post_bgl, &mut cap_bgl);
        self.capture_post_pipeline = Some(cap_post);
        self.capture_post_bgl = Some(cap_bgl);

        let bytes_per_row = (self.width * 4 + 255) / 256 * 256;
        let staging = self.capture_staging.as_ref().unwrap();
        let mut encoder = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor { label: None });
        encoder.copy_texture_to_buffer(
            ImageCopyTexture {
                texture: self.capture_target.as_ref().unwrap(),
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            ImageCopyBuffer {
                buffer: staging,
                layout: ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(self.height),
                },
            },
            Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit([encoder.finish()]);

        let slice = staging.slice(..);
        let (tx, rx) = futures_channel::oneshot::channel();
        slice.map_async(MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(Maintain::Wait);
        rx.await
            .map_err(|_| "capture map channel dropped")?
            .map_err(|e| format!("capture map_async failed: {e:?}"))?;

        let data = slice.get_mapped_range();
        let mut packed = Vec::with_capacity((self.width * self.height * 4) as usize);
        for row in 0..self.height {
            let start = (row * bytes_per_row) as usize;
            packed.extend_from_slice(&data[start..start + (self.width * 4) as usize]);
        }
        drop(data);
        staging.unmap();
        Ok(js_sys::Uint8Array::from(&packed[..]))
    }
}

// ---- Native (non-wasm) headless entry point --------------------------------

#[cfg(not(target_arch = "wasm32"))]
impl ShbtWebGpuEngine {
    /// Debug: read back the CIC density grid and tracking state.
    pub fn debug_emergence_stats(&self) -> String {
        let n = (GRID_DIM * GRID_DIM * GRID_DIM) as u64;
        let staging = self.device.create_buffer(&BufferDescriptor {
            label: Some("dbg grid staging"),
            size: n * 4 + 16 + (MAX_SEEDS as u64) * 64,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("dbg"),
        });
        enc.copy_buffer_to_buffer(&self.grid_density_buffer, 0, &staging, 0, n * 4);
        enc.copy_buffer_to_buffer(&self.tracking_state_buffer, 0, &staging, n * 4, 16);
        enc.copy_buffer_to_buffer(&self.active_seeds_buffer, 0, &staging, n * 4 + 16, (MAX_SEEDS * 32) as u64);
        self.queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        slice.map_async(MapMode::Read, |_| {});
        let _ = self.device.poll(Maintain::Wait);
        let bytes = slice.get_mapped_range().to_vec();
        staging.unmap();
        let data = &bytes[..];
        let cells: Vec<u32> = data[..(n * 4) as usize]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let max_v = *cells.iter().max().unwrap_or(&0) as f64 / 1024.0;
        let mean_v = cells.iter().map(|&v| v as f64).sum::<f64>() / cells.len() as f64 / 1024.0;
        let ts = &data[(n * 4) as usize..(n * 4) as usize + 16];
        let cand = u32::from_le_bytes([ts[0], ts[1], ts[2], ts[3]]);
        let act = u32::from_le_bytes([ts[4], ts[5], ts[6], ts[7]]);
        let mut seeds = String::new();
        for i in 0..(act.min(5) as usize) {
            let b = (n * 4 + 16 + i as u64 * 32) as usize;
            let f = |o: usize| f32::from_le_bytes([data[b + o], data[b + o + 1], data[b + o + 2], data[b + o + 3]]);
            seeds += &format!(" seed{i}: pos=({:.1},{:.1},{:.1}) m={:.3e} p={:.3e} id={:.0}", f(0), f(4), f(8), f(16), f(24), f(28));
        }
        format!(
            "grid: mean={:.3} max={:.3} nonzero={} | candidates={} active={} |{}",
            mean_v,
            max_v,
            cells.iter().filter(|&&v| v > 0).count(),
            cand,
            act,
            seeds
        )
    }

    /// Headless engine for CI benchmarking and native runners (no surface).
    pub async fn headless(num_particles: u32) -> Result<Self, String> {
        let primary = Instance::new(InstanceDescriptor {
            backends: Backends::PRIMARY,
            ..Default::default()
        });
        let adapter = match primary
            .request_adapter(&RequestAdapterOptions {
                power_preference: PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
        {
            Some(a) => a,
            None => match primary
                .request_adapter(&RequestAdapterOptions {
                    power_preference: PowerPreference::HighPerformance,
                    compatible_surface: None,
                    force_fallback_adapter: true,
                })
                .await
            {
                Some(a) => a,
                None => {
                    let fallback = Instance::new(InstanceDescriptor::default());
                    fallback
                        .request_adapter(&RequestAdapterOptions {
                            power_preference: PowerPreference::HighPerformance,
                            compatible_surface: None,
                            force_fallback_adapter: false,
                        })
                        .await
                        .ok_or("no WebGPU adapter available")?
                }
            },
        };
        let (device, queue) = adapter
            .request_device(
                &DeviceDescriptor {
                    label: Some("SHBT headless device"),
                    required_features: Features::empty(),
                    // See the wasm request site: 10 storage buffers per
                    // compute stage (cross-bind-group accounting).
                    required_limits: Limits {
                        max_storage_buffers_per_shader_stage: adapter
                            .limits()
                            .max_storage_buffers_per_shader_stage
                            .max(10),
                        ..Limits::downlevel_defaults()
                    },
                },
                None,
            )
            .await
            .map_err(|e| format!("device request error: {e}"))?;
        Ok(Self::new_common(device, queue, num_particles))
    }

    /// Render one frame into the offscreen composite texture and read back
    /// RGBA8 pixels via a post pass onto a color target.
    pub fn render_to_rgba(&mut self, dt_seconds: f64) -> Vec<u8> {
        let target = self.device.create_texture(&TextureDescriptor {
            label: Some("headless target"),
            size: Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        // Rebuild the post pipeline against Rgba8Unorm once.
        let post_bgl = Self::build_post_layout(&self.device);
        self.post_pipeline = Self::build_post_pipeline(&self.device, &post_bgl, TextureFormat::Rgba8Unorm);
        self.post_bgl = post_bgl;
        let view = target.create_view(&TextureViewDescriptor::default());
        self.step(dt_seconds, Some(&view));

        let bytes_per_row = (self.width * 4 + 255) / 256 * 256;
        let staging = self.device.create_buffer(&BufferDescriptor {
            label: Some("readback"),
            size: (bytes_per_row * self.height) as u64,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor { label: None });
        encoder.copy_texture_to_buffer(
            ImageCopyTexture {
                texture: &target,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            ImageCopyBuffer {
                buffer: &staging,
                layout: ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(self.height),
                },
            },
            Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit([encoder.finish()]);
        let slice = staging.slice(..);
        slice.map_async(MapMode::Read, |_| {});
        self.device.poll(Maintain::Wait);
        let data = slice.get_mapped_range().to_vec();
        staging.unmap();
        // Strip row padding.
        let mut out = Vec::with_capacity((self.width * self.height * 4) as usize);
        for row in 0..self.height as usize {
            let start = row * bytes_per_row as usize;
            out.extend_from_slice(&data[start..start + (self.width * 4) as usize]);
        }
        out
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl ShbtWebGpuEngine {
    /// Native mirror of the wasm `set_redshift`/`hud_json` bindings for the
    /// headless calibration sweep.
    pub fn set_redshift(&mut self, z: f64) {
        self.timeline.seek(z);
        self.redshift = z;
        self.timeline.playing = false;
    }

    pub fn set_show_observers(&mut self, show: bool) {
        self.show_observers = show;
    }

    pub fn hud_json(&self) -> String {
        self.hud_json_impl()
    }

    /// Read back a G-buffer (0 = Channel A `visible_tex`, 1 = Channel B
    /// `distortion_tex`; both Rgba16Float) as `width * height * 4` f32 values.
    /// Used by the UIIPM headless gates to prove the rendered radiance is
    /// finite (no NaN / Inf) at theta_0 and at the pure-dark lock.
    pub fn debug_read_gbuffer_f32(&self, which: u32) -> Vec<f32> {
        let tex = if which == 0 { &self.visible_tex } else { &self.distortion_tex };
        let (w, h) = (tex.width(), tex.height());
        let bytes_per_row = (w * 8 + 255) / 256 * 256;
        let staging = self.device.create_buffer(&BufferDescriptor {
            label: Some("gbuffer readback"),
            size: (bytes_per_row * h) as u64,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor { label: None });
        encoder.copy_texture_to_buffer(
            ImageCopyTexture {
                texture: tex,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            ImageCopyBuffer {
                buffer: &staging,
                layout: ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(h),
                },
            },
            Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit([encoder.finish()]);
        let slice = staging.slice(..);
        slice.map_async(MapMode::Read, |_| {});
        self.device.poll(Maintain::Wait);
        let data = slice.get_mapped_range().to_vec();
        staging.unmap();
        let mut out = Vec::with_capacity((w * h * 4) as usize);
        for row in 0..h as usize {
            let start = row * bytes_per_row as usize;
            for px in data[start..start + (w * 8) as usize].chunks_exact(2) {
                out.push(f16_to_f32(u16::from_le_bytes([px[0], px[1]])));
            }
        }
        out
    }

    /// Native mirror of the wasm `set_stinespring_theta` binding.
    pub fn set_stinespring_theta(&mut self, theta_rad: f32) {
        self.set_stinespring_theta_impl(theta_rad);
    }

    /// Native mirror of the wasm `set_pure_dark_lock` binding.
    pub fn set_pure_dark_lock(&mut self, lock: bool) {
        self.set_pure_dark_lock_impl(lock);
    }

    /// Native mirror of the wasm `set_projection_regime` binding.
    pub fn set_projection_regime(&mut self, regime: u32) {
        self.set_projection_regime_impl(regime);
    }

    /// Native mirror of the wasm `projection_audit_summary` binding (JSON text).
    pub fn projection_audit_summary(&self) -> String {
        self.projection_audit_summary_json()
    }
}
