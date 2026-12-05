//! Deterministic C-ABI structs strictly aligned to 16-byte boundaries for WebGPU MMIO.
//! Specification: src/shbt/visualizer/abi.rs

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ShbtMmioHeaderV2 {
    pub magic: u32,             // 0x54424853 ("SHBT")
    pub schema: u32,            // 0x00020000 (v2.0)
    pub frame_index: u32,
    pub particle_count: u32,
    pub causal_point_count: u32,
    pub seed_defect_count: u32,
    pub scale_factor_a: f32,
    pub redshift_z: f32,
    pub h_over_h0: f32,
    pub eta_a: f32,             // 10.0 / 33.0
    pub eta_d: f32,             // 23.0 / 33.0
    pub landauer_debt_gw: f32,
    pub n_sat_hi: f32,          // Multi-word float: hi-part of 3.3119977e122
    pub n_sat_lo: f32,          // Multi-word float: lo-part
    pub framing_defect: f32,    // Strictly 0.0
    pub padding: u32,
    pub _reserved: [u8; 64],    // Pads 64 -> 128 bytes
}

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ParticleRecord {
    pub position: [f32; 3],     // Comoving coordinates [Mpc/h]
    pub mass: f32,              // Code mass units
    pub velocity: [f32; 3],     // Peculiar velocity [km/s]
    pub fluid_type: u32,        // 0 = Baryon (A), 1 = Passive Ghost DM (D)
}

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CausalPointRecord {
    pub world_pos: [f32; 3],
    pub lifecycle_phase: u32,   // 0=Seeding, 1=Accretion, 2=Crystallizing, 3=Saturated, 4=Succession
    pub horizon_radius: f32,
    pub entropy_admissibility: f32, // R_entropy in [0, 1]
    pub get_acceleration: [f32; 2], // Packed a_GET vector
    pub projector_state: [f32; 4],  // Rank-one history projector |A, omega_iota>
    pub succession_arc: [f32; 4],   // Geodesic parameterization [t0, t1, curvature, target_id]
}

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SeedDefectRecord {
    pub root_anchor: [f32; 3],
    pub seed_mass_msun: f32,
    pub cardy_c_eff: f32,
    pub weil_phase_idx: u32,
    pub landauer_emission_rate: f32,
    pub d5_kappa_star: f32,
    pub lorentz_sigma: f32,
    pub topological_contraction: f32,
    pub padding: [f32; 2],
    pub defect_tensor: [f32; 16],   // 4x4 metric perturbation defect (64 bytes)
    pub _reserved: [f32; 4],        // 16 bytes -> total 128 bytes
}

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MeshCellAtomic {
    pub density_fixed: u32,
    pub velocity_x_fixed: u32,
    pub velocity_y_fixed: u32,
    pub velocity_z_fixed: u32,
}

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CosmicBandHistogram {
    pub bins: [u32; 4096],       // 64x64 phase-space bins
}

unsafe impl bytemuck::Pod for CosmicBandHistogram {}
unsafe impl bytemuck::Zeroable for CosmicBandHistogram {}

/// UIIPM projection-audit POD summary (zero GMP/MPFR dependency).
///
/// Byte-for-byte mirror of `shbt_simulator::shbt::ProjectionAuditCAbi`
/// (`src/shbt/projection_invariants.rs`, 80 bytes, no padding).  The native
/// theory core serializes exact rationals / 512-bit MPFR to JSON; across the
/// WASM / C-ABI boundary only integer numerators, denominators, fault masks
/// and IEEE-754 double shadows travel.  16-byte aligned for WebGPU uniforms.
#[repr(C, align(16))]
#[derive(
    Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable, serde::Serialize,
    serde::Deserialize,
)]
pub struct ProjectionAuditCAbi {
    pub abi_version_major: u16,
    pub abi_version_minor: u16,
    pub fault_mask: u32,                // 0x00000000 on closure
    pub conductor_modulus: u64,         // D_cond = 362,670
    pub primary_modulus: u64,           // N_prim^dark = 2,901,360
    pub stinespring_eta_a_num: u64,     // eta_A = 10/33 at theta_0
    pub stinespring_eta_a_den: u64,
    pub kappa_kz: u64,                  // K + h^v = 320
    pub c_local_bits: u64,              // C_local = 6 bit
    pub tau_kz_as: f64,                 // 17.010000 as
    pub phi_mera_threshold_bits: f64,   // 64.0 bits
    pub regime_ii_parent_internal_compute: f64, // 0.0
}

impl ProjectionAuditCAbi {
    /// Canonical closed UIIPM summary (fault mask 0, canonical lock theta_0).
    pub const fn canonical() -> Self {
        Self {
            abi_version_major: 1,
            abi_version_minor: 0,
            fault_mask: 0,
            conductor_modulus: 362_670,
            primary_modulus: 2_901_360,
            stinespring_eta_a_num: 10,
            stinespring_eta_a_den: 33,
            kappa_kz: 320,
            c_local_bits: 6,
            tau_kz_as: 17.01,
            phi_mera_threshold_bits: 64.0,
            regime_ii_parent_internal_compute: 0.0,
        }
    }
}

const _: () = assert!(std::mem::size_of::<ProjectionAuditCAbi>() == 80);
const _: () = assert!(std::mem::align_of::<ProjectionAuditCAbi>() == 16);
const _: () = assert!(std::mem::size_of::<ShbtMmioHeaderV2>() == 128);
const _: () = assert!(std::mem::size_of::<ParticleRecord>() == 32);
const _: () = assert!(std::mem::size_of::<CausalPointRecord>() == 64);
const _: () = assert!(std::mem::size_of::<SeedDefectRecord>() == 128);
const _: () = assert!(std::mem::size_of::<MeshCellAtomic>() == 16);
const _: () = assert!(std::mem::size_of::<CosmicBandHistogram>() == 16384);
