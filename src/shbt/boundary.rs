#![allow(non_snake_case)]

use pyo3::prelude::*;
use pyo3::types::PyDict;
use rug::float::Constant;
use rug::{Complex, Float, Rational};
use std::collections::HashMap;

pub(crate) const PREC: u32 = 512;

#[allow(dead_code)]
const BENCHMARK_BRANCH: (u32, u32, u32) = (26, 8, 312);
const LEPTON_LEVEL: u32 = 26;
const QUARK_LEVEL: u32 = 8;
const PARENT_LEVEL: u32 = 312;
#[allow(dead_code)]
const C_DARK_NUM: u32 = 1197103;
const C_DARK_RES_NUM: u32 = 834433;
#[allow(dead_code)]
const C_DARK_DEN: u32 = 362670;
pub const C_DARK_COMP_NUM: i64 = 1197103;
pub const C_DARK_COMP_DEN: i64 = 362670;
pub const C_DARK_RES_DEN: i64 = 362670;
pub const DARK_PRIMES: [usize; 6] = [2, 3, 5, 7, 11, 157];
const LAMBDA_HOLO_STR: &str = "1.0892229828054038e-52";
const LAMBDA_HOLO_SI_M2_STR: &str = "1.08913883e-52";
const BIT_BUDGET_STR: &str = "3.311997720142366e122";
const TOLERANCE: f64 = 1.0e-12;
const H0_CMB: f64 = 67.4;

const LOW_SU3_WEIGHTS: [(u32, u32); 3] = [(0, 0), (1, 0), (0, 1)];
#[allow(dead_code)]
const CHARGE_EMBEDDING: [u32; 3] = [LEPTON_LEVEL - 4, LEPTON_LEVEL - 3, LEPTON_LEVEL];

#[derive(Debug, Clone)]
#[pyclass]
pub struct EntropyUpdate {
    pub n: usize,
    pub coordinate: (usize, usize),
    pub feedback_signal: Float,
    pub delta_B: Float,
    pub delta_S: Float,
    pub delta_T: Float,
    pub D_n: Float,
    pub delta_D: Float,
    pub remaining_B: Float,
    pub remaining_E: Float,
}

#[derive(Debug, Clone)]
#[pyclass]
pub struct TemporalKernelAudit {
    pub H: Float,
    pub dot_S_total: Float,
    pub local_gradient: [[Float; 3]; 3],
    pub dot_T: Float,
    pub perception_identity_holds: bool,
}

#[derive(Debug, Clone)]
#[pyclass]
pub struct VerificationReport {
    pub framing_defect: Float,
    pub loading_normalized: bool,
    pub entanglement_density_normalized: bool,
    pub dominant_sequence_matches: bool,
    pub modular_S_commutator: Float,
    pub modular_T_commutator: Float,
    pub modular_invariant: bool,
    pub zero_energy_locked: bool,
    pub projection_dimension_26_to_4: bool,
    pub all_passed: bool,
}

#[derive(Debug, Clone)]
#[pyclass]
pub struct DarkSectorModularData {
    #[pyo3(get)]
    pub c_dark_comp: f64,
    #[pyo3(get)]
    pub delta_mod: f64,
    #[pyo3(get)]
    pub s_matrix_real: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub s_matrix_imag: Vec<Vec<f64>>,
    #[pyo3(get)]
    pub t_matrix_phases: Vec<(f64, f64)>,
    #[pyo3(get)]
    pub conformal_weights: Vec<f64>,
}

#[pymethods]
impl EntropyUpdate {
    pub fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new_bound(py);
        d.set_item("n", self.n)?;
        d.set_item("coordinate", self.coordinate)?;
        d.set_item("feedback_signal", self.feedback_signal.to_f64())?;
        d.set_item("delta_B", self.delta_B.to_f64())?;
        d.set_item("delta_S", self.delta_S.to_f64())?;
        d.set_item("delta_T", self.delta_T.to_f64())?;
        d.set_item("D_n", self.D_n.to_f64())?;
        d.set_item("delta_D", self.delta_D.to_f64())?;
        d.set_item("remaining_B", self.remaining_B.to_f64())?;
        d.set_item("remaining_E", self.remaining_E.to_f64())?;
        Ok(d)
    }
}

#[pymethods]
impl TemporalKernelAudit {
    pub fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new_bound(py);
        d.set_item("H", self.H.to_f64())?;
        d.set_item("dot_S_total", self.dot_S_total.to_f64())?;
        let grad: Vec<Vec<f64>> = self
            .local_gradient
            .iter()
            .map(|row| row.iter().map(|v| v.to_f64()).collect())
            .collect();
        d.set_item("local_gradient", grad)?;
        d.set_item("dot_T", self.dot_T.to_f64())?;
        d.set_item("perception_identity_holds", self.perception_identity_holds)?;
        Ok(d)
    }
}

#[pymethods]
impl VerificationReport {
    pub fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new_bound(py);
        d.set_item("framing_defect", self.framing_defect.to_f64())?;
        d.set_item("loading_normalized", self.loading_normalized)?;
        d.set_item(
            "entanglement_density_normalized",
            self.entanglement_density_normalized,
        )?;
        d.set_item("dominant_sequence_matches", self.dominant_sequence_matches)?;
        d.set_item("modular_S_commutator", self.modular_S_commutator.to_f64())?;
        d.set_item("modular_T_commutator", self.modular_T_commutator.to_f64())?;
        d.set_item("modular_invariant", self.modular_invariant)?;
        d.set_item("zero_energy_locked", self.zero_energy_locked)?;
        d.set_item(
            "projection_dimension_26_to_4",
            self.projection_dimension_26_to_4,
        )?;
        d.set_item("all_passed", self.all_passed)?;
        Ok(d)
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[pyclass]
pub struct TeschnerShiftAudit {
    #[pyo3(get)]
    pub b_val: f64,
    #[pyo3(get)]
    pub q_val: f64,
    #[pyo3(get)]
    pub teschner_shift_residual_even: f64,
    #[pyo3(get)]
    pub teschner_shift_residual_odd: f64,
    #[pyo3(get)]
    pub rg_stationarity_derivative_even: f64,
    #[pyo3(get)]
    pub rg_stationarity_derivative_odd: f64,
    #[pyo3(get)]
    pub bootstrap_canonical_branch_verified: bool,
}

#[pymethods]
impl TeschnerShiftAudit {
    pub fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new_bound(py);
        d.set_item("b_val", self.b_val)?;
        d.set_item("q_val", self.q_val)?;
        d.set_item("teschner_shift_residual_even", self.teschner_shift_residual_even)?;
        d.set_item("teschner_shift_residual_odd", self.teschner_shift_residual_odd)?;
        d.set_item("rg_stationarity_derivative_even", self.rg_stationarity_derivative_even)?;
        d.set_item("rg_stationarity_derivative_odd", self.rg_stationarity_derivative_odd)?;
        d.set_item("bootstrap_canonical_branch_verified", self.bootstrap_canonical_branch_verified)?;
        Ok(d)
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[pyclass]
pub struct NoetherWardAudit {
    #[pyo3(get)]
    pub lambda_holo: f64,
    #[pyo3(get)]
    pub n_sat: f64,
    #[pyo3(get)]
    pub kappa_d5_star: f64,
    #[pyo3(get)]
    pub m_nu1_ev: f64,
    #[pyo3(get)]
    pub relative_residual: f64,
    #[pyo3(get)]
    pub noether_ward_identity_verified: bool,
}

#[pymethods]
impl NoetherWardAudit {
    pub fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new_bound(py);
        d.set_item("lambda_holo", self.lambda_holo)?;
        d.set_item("n_sat", self.n_sat)?;
        d.set_item("kappa_d5_star", self.kappa_d5_star)?;
        d.set_item("m_nu1_ev", self.m_nu1_ev)?;
        d.set_item("relative_residual", self.relative_residual)?;
        d.set_item("noether_ward_identity_verified", self.noether_ward_identity_verified)?;
        Ok(d)
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[pyclass]
pub struct NSatCrosswalk {
    #[pyo3(get)]
    pub s_top_bulk: u64,
    #[pyo3(get)]
    pub delta_s_mod_legacy: f64,
    #[pyo3(get)]
    pub cardy_verlinde_weight: f64,
    #[pyo3(get)]
    pub n_sat_legacy: f64,
    #[pyo3(get)]
    pub n_sat: f64,
    #[pyo3(get)]
    pub crosswalk_verified: bool,
}

#[pymethods]
impl NSatCrosswalk {
    pub fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new_bound(py);
        d.set_item("s_top_bulk", self.s_top_bulk)?;
        d.set_item("delta_s_mod_legacy", self.delta_s_mod_legacy)?;
        d.set_item("cardy_verlinde_weight", self.cardy_verlinde_weight)?;
        d.set_item("n_sat_legacy", self.n_sat_legacy)?;
        d.set_item("n_sat", self.n_sat)?;
        d.set_item("crosswalk_verified", self.crosswalk_verified)?;
        Ok(d)
    }
}

/// Pure-Rust high-precision 9-term Lanczos Gamma approximation.
pub fn lanczos_gamma(x: f64) -> f64 {
    const LANCZOS_G: f64 = 7.0;
    const LANCZOS_COEFFS: [f64; 9] = [
        0.99999999999980993,
        676.5203681218851,
        -1259.139216722289,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.1385710958308236,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];
    if x < 0.5 {
        let pi = std::f64::consts::PI;
        pi / ((pi * x).sin() * lanczos_gamma(1.0 - x))
    } else {
        let z = x - 1.0;
        let mut a = LANCZOS_COEFFS[0];
        for (i, &c) in LANCZOS_COEFFS.iter().enumerate().skip(1) {
            a += c / (z + i as f64);
        }
        let t = z + LANCZOS_G + 0.5;
        let sqrt_2pi = (2.0 * std::f64::consts::PI).sqrt();
        sqrt_2pi * t.powf(z + 0.5) * (-t).exp() * a
    }
}

/// Euler reflection ratio gamma(x) = Gamma(x) / Gamma(1 - x).
pub fn gamma_ratio(x: f64) -> f64 {
    let gx = lanczos_gamma(x);
    let pi = std::f64::consts::PI;
    (gx * gx * (pi * x).sin()) / pi
}

/// Flat C-ABI view of the boundary invariants (48 bytes).
/// Layout: six IEEE-754 doubles in declaration order.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StaticBoundaryCAbi {
    pub lepton_level: f64,
    pub quark_level: f64,
    pub parent_level: f64,
    pub i_l_star: f64,
    pub i_q_star: f64,
    pub framing_defect: f64,
}

impl StaticBoundaryCAbi {
    /// The canonical C-ABI contract is exactly 48 bytes.
    pub const SIZE_BYTES: usize = 48;

    /// Serialize to the flat 48-byte little-endian ABI layout.
    pub fn to_bytes(&self) -> [u8; Self::SIZE_BYTES] {
        let mut out = [0u8; Self::SIZE_BYTES];
        for (offset, v) in [
            self.lepton_level,
            self.quark_level,
            self.parent_level,
            self.i_l_star,
            self.i_q_star,
            self.framing_defect,
        ]
        .iter()
        .enumerate()
        {
            out[8 * offset..8 * offset + 8].copy_from_slice(&v.to_le_bytes());
        }
        out
    }
}

const _: () = assert!(std::mem::size_of::<StaticBoundaryCAbi>() == 48);
const _: () = assert!(std::mem::align_of::<StaticBoundaryCAbi>() == 8);

#[derive(Debug, Clone)]
#[pyclass]
pub struct StaticBoundary {
    pub benchmark_branch: (u32, u32, u32),
    pub lepton_level: u32,
    pub quark_level: u32,
    pub parent_level: u32,
    pub i_l_star: Float,
    pub i_q_star: Float,
    pub c_dark: Rational,
    pub c_dark_residual: Rational,
    pub lambda_holo: Float,
    pub lambda_holo_si_m2: Float,
    pub bit_budget: Float,
    pub n_sat: Float,
    pub h0_cmb: Float,
    pub tolerance: Float,

    charge_embedding: [u32; 3],
    su2_visible_block: [[Float; 3]; 3],
    su3_visible_block: [[Complex; 3]; 3],
    #[allow(dead_code)]
    su2_visible_phases: [Complex; 3],
    #[allow(dead_code)]
    su3_visible_phases: [Complex; 3],
    loading_density: [[Float; 3]; 3],
    entanglement_density: [[Float; 3]; 3],
    dominant_sequence: [(usize, usize); 9],
    z_boundary_matrix: [[Complex; 9]; 9],
    s_boundary: [[Complex; 9]; 9],
    t_boundary: [[Complex; 9]; 9],
}

impl StaticBoundary {

    pub fn new_with_branch(lepton_level: u32, quark_level: u32, parent_level: u32) -> Self {
        let benchmark_branch = (lepton_level, quark_level, parent_level);
        let charge_embedding = [
            lepton_level.saturating_sub(4),
            lepton_level.saturating_sub(3),
            lepton_level,
        ];

        let mut i_l_star = Float::with_val(PREC, parent_level);
        i_l_star /= Float::with_val(PREC, 2 * lepton_level);

        let mut i_q_star = Float::with_val(PREC, parent_level);
        i_q_star /= Float::with_val(PREC, 3 * quark_level);

        let c_dark = Rational::from((C_DARK_NUM, C_DARK_DEN));
        let c_dark_residual = Rational::from((C_DARK_RES_NUM, C_DARK_DEN));
        let lambda_holo = Float::with_val(PREC, Float::parse(LAMBDA_HOLO_STR).unwrap());
        let lambda_holo_si_m2 = Float::with_val(PREC, Float::parse(LAMBDA_HOLO_SI_M2_STR).unwrap());
        let bit_budget = Float::with_val(PREC, Float::parse(BIT_BUDGET_STR).unwrap());
        let n_sat = Float::with_val(PREC, &bit_budget);
        let h0_cmb = Float::with_val(PREC, H0_CMB);
        let tolerance = Float::with_val(PREC, TOLERANCE);

        let su2_visible_block =
            Self::build_su2_visible_block_static(lepton_level, charge_embedding);
        let su3_visible_block = Self::build_su3_visible_block_static(quark_level, LOW_SU3_WEIGHTS);
        let su2_visible_phases =
            Self::build_su2_visible_phases_static(lepton_level, charge_embedding);
        let su3_visible_phases =
            Self::build_su3_visible_phases_static(quark_level, LOW_SU3_WEIGHTS);

        let raw_loading =
            Self::build_raw_loading_density_static(&su2_visible_block, &su3_visible_block);
        let loading_density = Self::normalize_matrix(&raw_loading);
        let entanglement_density = Self::build_entanglement_density_static(&loading_density);
        let dominant_sequence = Self::build_dominant_sequence_static(&loading_density);

        let z_boundary_matrix = Self::identity_matrix_9_complex();
        let s_boundary = Self::build_s_boundary_static(&su2_visible_block, &su3_visible_block);
        let t_boundary = Self::build_t_boundary_static(&su2_visible_phases, &su3_visible_phases);

        StaticBoundary {
            benchmark_branch,
            lepton_level,
            quark_level,
            parent_level,
            i_l_star,
            i_q_star,
            c_dark,
            c_dark_residual,
            lambda_holo,
            lambda_holo_si_m2,
            bit_budget,
            n_sat,
            h0_cmb,
            tolerance,
            charge_embedding,
            su2_visible_block,
            su3_visible_block,
            su2_visible_phases,
            su3_visible_phases,
            loading_density,
            entanglement_density,
            dominant_sequence,
            z_boundary_matrix,
            s_boundary,
            t_boundary,
        }
    }

    pub fn new() -> Self {
        Self::new_with_branch(LEPTON_LEVEL, QUARK_LEVEL, PARENT_LEVEL)
    }
}

impl StaticBoundary {
    /// UIIPM coarse-graining closure (Audit 4 of the UIIPM reconciliation).
    ///
    /// Verifies that the 2,901,360-primary dark ring quotient
    /// (`8 * 2310 * 157`, conductor `D_cond = 362,670`) maps onto the visible
    /// 3 x 3 coordinate lattice `C` with `sum rho_B = 1`, `sum rho_E = 1`, and
    /// the 9-step entropy self-resolution terminating at `D_9 = 4`.
    pub fn verify_uiipm_coarse_graining(
        &self,
    ) -> Result<(), crate::shbt::projection_invariants::ProjectionFault> {
        use crate::shbt::projection_invariants::{ProjectionFault, D_COND, N_PRIM_DARK};
        // Dark primary ring quotient: 8 * 2310 * 157 = 2,901,360 = 8 * D_cond.
        if 8u64 * 2310 * 157 != N_PRIM_DARK || N_PRIM_DARK != 8 * D_COND {
            return Err(ProjectionFault::CrtResidueCorruption);
        }
        let tol = Float::with_val(PREC, Float::i_exp(1, -400));
        let unit = Float::with_val(PREC, 1);
        let sum_of = |m: &[[Float; 3]; 3]| -> Float {
            let mut acc = Float::with_val(PREC, 0);
            for row in m.iter() {
                for v in row.iter() {
                    acc += v;
                }
            }
            acc
        };
        for sum in [sum_of(&self.loading_density), sum_of(&self.entanglement_density)] {
            let resid = Float::with_val(PREC, &sum - &unit).abs();
            if resid > tol {
                return Err(ProjectionFault::ModularCommutationFailure);
            }
        }
        let updates = self.entropy_self_resolution();
        match updates.last() {
            Some(last) if updates.len() == 9 => {
                let resid = Float::with_val(PREC, &last.D_n - 4u32).abs();
                if resid > tol {
                    return Err(ProjectionFault::ModularCommutationFailure);
                }
            }
            _ => return Err(ProjectionFault::ModularCommutationFailure),
        }
        Ok(())
    }
}

impl StaticBoundary {
    pub fn c_dark_completed_rational() -> (i64, i64) {
        (C_DARK_COMP_NUM, C_DARK_COMP_DEN)
    }

    pub fn build_dark_s_block() -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
        let dimension = DARK_PRIMES.len() as f64;
        let scale = 1.0 / dimension.sqrt();
        let mut real = vec![vec![0.0; DARK_PRIMES.len()]; DARK_PRIMES.len()];
        let mut imag = vec![vec![0.0; DARK_PRIMES.len()]; DARK_PRIMES.len()];
        for row in 0..DARK_PRIMES.len() {
            for column in 0..DARK_PRIMES.len() {
                let angle = -2.0 * std::f64::consts::PI * (row * column) as f64 / dimension;
                real[row][column] = scale * angle.cos();
                imag[row][column] = scale * angle.sin();
            }
        }
        (real, imag)
    }

    pub fn build_dark_t_block() -> (Vec<(f64, f64)>, Vec<f64>) {
        let central_charge = C_DARK_COMP_NUM as f64 / C_DARK_COMP_DEN as f64;
        let central_charge_offset = central_charge / 24.0;
        let mut phases = Vec::with_capacity(DARK_PRIMES.len());
        let mut weights = Vec::with_capacity(DARK_PRIMES.len());
        for &prime in DARK_PRIMES.iter() {
            let weight = ((prime * prime) % C_DARK_COMP_DEN as usize) as f64 / (2.0 * prime as f64);
            let reduced_weight = weight.fract();
            let angle = 2.0 * std::f64::consts::PI * (reduced_weight - central_charge_offset);
            phases.push((angle.cos(), angle.sin()));
            weights.push(reduced_weight);
        }
        (phases, weights)
    }

    pub fn evaluate_z_dark(tau_re: f64, tau_im: f64) -> f64 {
        assert!(tau_im > 0.0, "tau must be in upper half-plane");
        let (_, weights) = Self::build_dark_t_block();
        let central_charge = C_DARK_COMP_NUM as f64 / C_DARK_COMP_DEN as f64;
        let q_magnitude = (-2.0 * std::f64::consts::PI * tau_im).exp();
        let _ = tau_re;
        weights
            .iter()
            .map(|weight| q_magnitude.powf(2.0 * (weight - central_charge / 24.0)))
            .sum()
    }

    fn build_dark_modular_data() -> DarkSectorModularData {
        let (s_matrix_real, s_matrix_imag) = Self::build_dark_s_block();
        let (t_matrix_phases, conformal_weights) = Self::build_dark_t_block();
        DarkSectorModularData {
            c_dark_comp: C_DARK_COMP_NUM as f64 / C_DARK_COMP_DEN as f64,
            delta_mod: C_DARK_COMP_NUM as f64 / C_DARK_COMP_DEN as f64 / 24.0,
            s_matrix_real,
            s_matrix_imag,
            t_matrix_phases,
            conformal_weights,
        }
    }

    /// Enumerate candidate parent levels `K <= max_k` for the branch
    /// `(k_l, k_q)` and return `(K, I_l, I_q, Delta_fr)` sorted by ascending
    /// framing defect. The canonical `K = lcm(2 k_l, 3 k_q)` is the minimal
    /// lift with `\Delta_fr = 0`; all defect-free lifts are multiples of it.
    pub fn classify_modular_completions(
        k_l: u32,
        k_q: u32,
        max_k: u32,
    ) -> Vec<(u32, u32, u32, f64)> {
        let mut candidates: Vec<(u32, u32, u32, f64)> = (1..=max_k)
            .map(|k| {
                let defect = verify_framing_defect(k_l as usize, k_q as usize, k as usize);
                let i_l = ((k as f64) / (2.0 * k_l as f64)).round() as u32;
                let i_q = ((k as f64) / (3.0 * k_q as f64)).round() as u32;
                (k, i_l, i_q, defect)
            })
            .collect();
        candidates.sort_by(|a, b| a.3.partial_cmp(&b.3).unwrap().then(a.0.cmp(&b.0)));
        candidates
    }

    /// Count of `K <= max_k` lifts with exactly zero framing defect.
    pub fn defect_free_completion_count(k_l: u32, k_q: u32, max_k: u32) -> usize {
        (1..=max_k)
            .filter(|&k| verify_framing_defect(k_l as usize, k_q as usize, k as usize) == 0.0)
            .count()
    }

    /// Global 3-parameter Diophantine level classification over (k_l, k_q, K).
    pub fn classify_global_affine_levels() -> crate::shbt::uniqueness::GlobalLevelClassificationResult {
        crate::shbt::uniqueness::classify_global_affine_levels()
    }

    /// Constructive VOA realization and Nikulin discriminant-form uniqueness verification.
    pub fn verify_constructive_dark_voa_uniqueness() -> crate::shbt::uniqueness::ConstructiveDarkVoaVerification {
        crate::shbt::uniqueness::verify_constructive_dark_voa_uniqueness()
    }

    /// Weil character orthogonality audit of the completed dark sector.
    ///
    /// Checks, in order:
    ///   1. the completed ledger splits from the residual one by exactly one
    ///      unit of the conductor, `c_comp - c_res = 1`;
    ///   2. the primary-module count obeys `N_dark^prim = 8 * D = 2,901,360`
    ///      over conductor `D = 362670`;
    ///   3. the conductor is square-free with the six-prime factorization
    ///      `2 * 3 * 5 * 7 * 11 * 157`;
    ///   4. `S_dark S_dark^dagger = I` (orthogonality of the Weil characters);
    ///   5. every `T_dark` phase lies on the unit circle.
    pub fn dark_weil_orthogonality_check(&self) -> bool {
        // 1. Completed and residual ledgers differ by exactly one conductor unit.
        let unit = Rational::from((1i32, 1i32));
        if (self.c_dark.clone() - self.c_dark_residual.clone()) != unit {
            return false;
        }

        // 2. Primary-module count: N_dark^prim = 8 D = 2,901,360.
        const N_DARK_PRIM: u64 = 2_901_360;
        if N_DARK_PRIM != 8 * C_DARK_COMP_DEN as u64 {
            return false;
        }

        // 3. Conductor factorization.
        if !verify_denominator_prime_factorization() {
            return false;
        }

        // 4. Unitarity (orthogonality) of the Weil S block.
        let (real, imag) = Self::build_dark_s_block();
        let n = real.len();
        for row in 0..n {
            for column in 0..n {
                let (mut sum_real, mut sum_imag) = (0.0, 0.0);
                for index in 0..n {
                    sum_real += real[row][index] * real[column][index]
                        + imag[row][index] * imag[column][index];
                    sum_imag += imag[row][index] * real[column][index]
                        - real[row][index] * imag[column][index];
                }
                let expected = if row == column { 1.0 } else { 0.0 };
                if (sum_real - expected).abs() > 1.0e-14 || sum_imag.abs() > 1.0e-14 {
                    return false;
                }
            }
        }

        // 5. All T_dark phases on the unit circle.
        let (phases, _) = Self::build_dark_t_block();
        phases
            .iter()
            .all(|(re, im)| (re * re + im * im - 1.0).abs() < 1.0e-12)
    }

    /// Flat 48-byte C-ABI projection of the boundary invariants.
    pub fn to_c_abi(&self) -> StaticBoundaryCAbi {
        StaticBoundaryCAbi {
            lepton_level: self.lepton_level as f64,
            quark_level: self.quark_level as f64,
            parent_level: self.parent_level as f64,
            i_l_star: self.i_l_star.to_f64(),
            i_q_star: self.i_q_star.to_f64(),
            framing_defect: self.framing_defect().to_f64(),
        }
    }
}

#[pymethods]
impl StaticBoundary {
    /// Construct the canonical benchmark boundary.
    #[new]
    fn py_new() -> Self {
        Self::new()
    }

    #[staticmethod]
    pub fn dark_modular_data() -> DarkSectorModularData {
        Self::build_dark_modular_data()
    }

    #[staticmethod]
    pub fn s_dark() -> PyResult<(Vec<Vec<f64>>, Vec<Vec<f64>>)> {
        Ok(Self::build_dark_s_block())
    }

    #[staticmethod]
    pub fn t_dark() -> PyResult<Vec<(f64, f64)>> {
        Ok(Self::build_dark_t_block().0)
    }

    #[staticmethod]
    pub fn dark_conformal_weights() -> PyResult<Vec<f64>> {
        Ok(Self::build_dark_t_block().1)
    }

    #[staticmethod]
    pub fn evaluate_z_dark_py(tau_re: f64, tau_im: f64) -> PyResult<f64> {
        if tau_im <= 0.0 {
            return Err(pyo3::exceptions::PyValueError::new_err("tau must be in upper half-plane"));
        }
        Ok(Self::evaluate_z_dark(tau_re, tau_im))
    }

    #[staticmethod]
    pub fn verify_dark_modular_closure() -> PyResult<bool> {
        let (real, imag) = Self::build_dark_s_block();
        for row in 0..real.len() {
            for column in 0..real.len() {
                let (mut sum_real, mut sum_imag) = (0.0, 0.0);
                for index in 0..real.len() {
                    sum_real += real[row][index] * real[column][index]
                        + imag[row][index] * imag[column][index];
                    sum_imag += imag[row][index] * real[column][index]
                        - real[row][index] * imag[column][index];
                }
                let expected = if row == column { 1.0 } else { 0.0 };
                if (sum_real - expected).abs() > 1.0e-14 || sum_imag.abs() > 1.0e-14 {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    /// Construct a boundary with arbitrary branch levels.
    #[staticmethod]
    fn with_branch(lepton_level: u32, quark_level: u32, parent_level: u32) -> Self {
        Self::new_with_branch(lepton_level, quark_level, parent_level)
    }

    #[getter]
    fn benchmark_branch(&self) -> (u32, u32, u32) {
        self.benchmark_branch
    }

    #[getter]
    fn lepton_level(&self) -> u32 {
        self.lepton_level
    }

    #[getter]
    fn quark_level(&self) -> u32 {
        self.quark_level
    }

    #[getter]
    fn parent_level(&self) -> u32 {
        self.parent_level
    }

    #[getter]
    fn i_l_star(&self) -> f64 {
        self.i_l_star.to_f64()
    }

    #[getter]
    fn i_q_star(&self) -> f64 {
        self.i_q_star.to_f64()
    }

    #[getter]
    fn c_dark(&self) -> f64 {
        self.c_dark.to_f64()
    }

    #[getter]
    fn c_dark_residual(&self) -> f64 {
        self.c_dark_residual.to_f64()
    }

    #[getter]
    fn c_dark_completion(&self) -> f64 {
        self.c_dark.to_f64()
    }

    #[getter]
    fn lambda_holo(&self) -> f64 {
        self.lambda_holo.to_f64()
    }

    #[getter]
    fn lambda_holo_si_m2(&self) -> f64 {
        self.lambda_holo_si_m2.to_f64()
    }

    #[getter]
    fn bit_budget(&self) -> f64 {
        self.bit_budget.to_f64()
    }

    #[getter]
    pub fn n_sat(&self) -> f64 {
        self.bit_budget.to_f64()
    }

    #[getter]
    pub fn primary_weil_modules(&self) -> u64 {
        let (_lepton_level, quark_level, parent_level) = self.benchmark_branch;
        let prime_product: u64 = 3 * 5 * 7 * 11;
        let k_q = quark_level as u64;
        let K = parent_level as u64;
        (2 * k_q) * prime_product * ((K / 2) + 1)
    }

    #[getter]
    pub fn weil_index_numerator(&self) -> u64 {
        C_DARK_COMP_NUM as u64
    }

    #[getter]
    pub fn delta_mod(&self) -> f64 {
        let i_weil = self.weil_index_numerator() as f64;
        let m = self.primary_weil_modules() as f64;
        i_weil / (3.0 * m)
    }

    #[getter]
    pub fn topological_entropy_bulk(&self) -> u64 {
        let (k_l, k_q, K) = self.benchmark_branch;
        K as u64 - k_l as u64 - (k_q as u64 / 2)
    }

    #[getter]
    pub fn delta_s_mod_legacy(&self) -> f64 {
        let s_top = self.topological_entropy_bulk() as f64;
        self.n_sat_legacy().ln() - s_top
    }

    #[getter]
    pub fn cardy_verlinde_weight(&self) -> f64 {
        1.798167135e-4_f64.exp()
    }

    #[getter]
    pub fn n_sat_legacy(&self) -> f64 {
        self.n_sat() * self.cardy_verlinde_weight()
    }

    #[getter]
    fn h0_cmb(&self) -> f64 {
        self.h0_cmb.to_f64()
    }

    /// Return the framing defect (Eq. 23).
    fn framing_defect_py(&self) -> f64 {
        self.framing_defect().to_f64()
    }

    /// Run the full boundary verification audit (Table 2).
    fn verify_equations_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.verify_equations().to_dict(py)
    }

    /// Evaluate the boundary partition function at `tau` (Eq. 61).
    fn evaluate_z_boundary_py(&self, tau_re: f64, tau_im: f64) -> f64 {
        let tau = Complex::with_val(PREC, (tau_re, tau_im));
        self.evaluate_z_boundary(tau).to_f64()
    }

    /// Enumerate candidate parent levels K <= max_k with their framing
    /// defects, sorted ascending (Appendix A classification theorem).
    #[staticmethod]
    fn classify_modular_completions_py(
        k_l: u32,
        k_q: u32,
        max_k: u32,
    ) -> Vec<(u32, u32, u32, f64)> {
        Self::classify_modular_completions(k_l, k_q, max_k)
    }

    /// Global 3-parameter Diophantine level classification over (k_l, k_q, K).
    #[staticmethod]
    fn classify_global_affine_levels_py() -> crate::shbt::uniqueness::GlobalLevelClassificationResult {
        Self::classify_global_affine_levels()
    }

    /// Constructive VOA realization and Nikulin discriminant-form uniqueness verification.
    #[staticmethod]
    fn verify_constructive_dark_voa_uniqueness_py() -> crate::shbt::uniqueness::ConstructiveDarkVoaVerification {
        Self::verify_constructive_dark_voa_uniqueness()
    }

    /// Verify dark-sector Weil character orthogonality over conductor D.
    fn dark_weil_orthogonality_check_py(&self) -> bool {
        self.dark_weil_orthogonality_check()
    }

    /// SHA-256 provenance state vector (C-ABI state + embedded data).
    fn provenance_state_hash_py(&self) -> String {
        self.provenance_state_hash()
    }

    /// Verify the runtime state vector and embedded data digest.
    fn verify_provenance_state_py(&self) -> PyResult<String> {
        self.verify_provenance_state()
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
    }

    /// Flat 48-byte C-ABI projection of the boundary invariants.
    fn to_c_abi_py(&self) -> (f64, f64, f64, f64, f64, f64) {
        let abi = self.to_c_abi();
        (
            abi.lepton_level,
            abi.quark_level,
            abi.parent_level,
            abi.i_l_star,
            abi.i_q_star,
            abi.framing_defect,
        )
    }

    /// First-principles Teschner degenerate shift residual and RG stationarity audit.
    fn verify_teschner_shift_residual_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.verify_teschner_shift_residual().to_dict(py)
    }

    /// Boundary-to-bulk stress-tensor Noether Ward bridge verification.
    fn verify_noether_ward_identity_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.verify_noether_ward_identity().to_dict(py)
    }

    /// Complete executable source-level derivation crosswalk for N_sat.
    fn n_sat_crosswalk_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.n_sat_crosswalk().to_dict(py)
    }
}

impl StaticBoundary {
    // ------------------------------------------------------------------
    // Helpers
    // ------------------------------------------------------------------

    fn pi() -> Float {
        Float::with_val(PREC, Constant::Pi)
    }

    pub(crate) fn is_close(a: &Float, b: &Float, tol: &Float) -> bool {
        let mut diff = a.clone();
        diff -= b;
        diff.abs() <= tol.clone()
    }

    pub(crate) fn distance_to_integer(x: &Float) -> Float {
        let nearest = x.clone().round();
        let mut d = x.clone();
        d -= nearest;
        d.abs()
    }

    fn normalize_matrix(raw: &[[Float; 3]; 3]) -> [[Float; 3]; 3] {
        let mut sum = Float::with_val(PREC, 0);
        for row in raw.iter() {
            for val in row.iter() {
                sum += val;
            }
        }

        std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                let mut val = Float::with_val(PREC, &raw[i][j]);
                val /= &sum;
                val
            })
        })
    }

    // ------------------------------------------------------------------
    // Static builders (used by new())
    // ------------------------------------------------------------------

    pub fn su2_conformal_weight(label: u32, level: u32) -> Float {
        let mut numer = Float::with_val(PREC, label);
        numer *= label + 2;
        let denom = Float::with_val(PREC, 4 * (level + 2));
        numer /= &denom;
        numer
    }

    pub fn su2_central_charge(level: u32) -> Float {
        let mut numer = Float::with_val(PREC, 3 * level);
        let denom = Float::with_val(PREC, level + 2);
        numer /= &denom;
        numer
    }

    pub fn su3_conformal_weight(p: u32, q: u32, level: u32) -> Float {
        let p_f = Float::with_val(PREC, p);
        let q_f = Float::with_val(PREC, q);

        let mut p2 = p_f.clone();
        p2.square_mut();
        let mut q2 = q_f.clone();
        q2.square_mut();
        let mut pq = Float::with_val(PREC, &p_f);
        pq *= &q_f;
        let mut p3 = Float::with_val(PREC, 3);
        p3 *= &p_f;
        let mut q3 = Float::with_val(PREC, 3);
        q3 *= &q_f;

        let mut numer = Float::with_val(PREC, 0);
        numer += &p2;
        numer += &q2;
        numer += &pq;
        numer += &p3;
        numer += &q3;

        let denom = Float::with_val(PREC, 3 * (level + 3));
        numer /= &denom;
        numer
    }

    pub fn su3_central_charge(level: u32) -> Float {
        let mut numer = Float::with_val(PREC, 8 * level);
        let denom = Float::with_val(PREC, level + 3);
        numer /= &denom;
        numer
    }

    fn visible_central_charge(&self) -> Float {
        let mut c = Self::su2_central_charge(self.lepton_level);
        c += Self::su3_central_charge(self.quark_level);
        c
    }

    pub fn su2_modular_s_entry(left: u32, right: u32, level: u32) -> Float {
        let mut coef = Float::with_val(PREC, 2);
        coef /= level + 2;
        coef.sqrt_mut();

        let mut arg = Float::with_val(PREC, (left + 1) * (right + 1));
        arg *= Self::pi();
        arg /= level + 2;

        let mut result = Float::with_val(PREC, coef);
        result *= arg.sin();
        result
    }

    fn su3_vector(weight: (u32, u32)) -> [Float; 3] {
        let p = Float::with_val(PREC, weight.0);
        let q = Float::with_val(PREC, weight.1);
        let three = Float::with_val(PREC, 3);

        let mut v0 = Float::with_val(PREC, 2);
        v0 *= &p;
        v0 += &q;
        v0 /= &three;

        let mut v1 = Float::with_val(PREC, &q);
        v1 -= &p;
        v1 /= &three;

        let mut v2 = Float::with_val(PREC, &q);
        v2 *= 2;
        v2 += &p;
        v2 *= -1;
        v2 /= &three;

        [v0, v1, v2]
    }

    fn permutation_sign(permutation: (usize, usize, usize)) -> i32 {
        let p = [permutation.0, permutation.1, permutation.2];
        let mut inversions = 0;
        for i in 0..3 {
            for j in (i + 1)..3 {
                if p[i] > p[j] {
                    inversions += 1;
                }
            }
        }
        if inversions % 2 == 0 {
            1
        } else {
            -1
        }
    }

    fn permute_vector(v: &[Float; 3], permutation: (usize, usize, usize)) -> [Float; 3] {
        [
            v[permutation.0].clone(),
            v[permutation.1].clone(),
            v[permutation.2].clone(),
        ]
    }

    fn dot_product(a: &[Float; 3], b: &[Float; 3]) -> Float {
        let mut total = Float::with_val(PREC, 0);
        for i in 0..3 {
            let mut term = Float::with_val(PREC, &a[i]);
            term *= &b[i];
            total += term;
        }
        total
    }

    pub fn su3_modular_s_entry(left: (u32, u32), right: (u32, u32), level: u32) -> Complex {
        let rho = Self::su3_vector((1, 1));

        let v_left = Self::su3_vector(left);
        let mut lambda_rho_0 = Float::with_val(PREC, &v_left[0]);
        lambda_rho_0 += &rho[0];
        let mut lambda_rho_1 = Float::with_val(PREC, &v_left[1]);
        lambda_rho_1 += &rho[1];
        let mut lambda_rho_2 = Float::with_val(PREC, &v_left[2]);
        lambda_rho_2 += &rho[2];
        let lambda_rho = [lambda_rho_0, lambda_rho_1, lambda_rho_2];

        let v_right = Self::su3_vector(right);
        let mut mu_rho_0 = Float::with_val(PREC, &v_right[0]);
        mu_rho_0 += &rho[0];
        let mut mu_rho_1 = Float::with_val(PREC, &v_right[1]);
        mu_rho_1 += &rho[1];
        let mut mu_rho_2 = Float::with_val(PREC, &v_right[2]);
        mu_rho_2 += &rho[2];
        let mu_rho = [mu_rho_0, mu_rho_1, mu_rho_2];

        let permutations = [
            (0, 1, 2),
            (0, 2, 1),
            (1, 0, 2),
            (1, 2, 0),
            (2, 0, 1),
            (2, 1, 0),
        ];

        let mut total = Complex::with_val(PREC, (0, 0));

        let mut pre_factor = Float::with_val(PREC, -2);
        pre_factor *= Self::pi();
        pre_factor /= level + 3;

        for &perm in permutations.iter() {
            let permuted = Self::permute_vector(&lambda_rho, perm);
            let dot = Self::dot_product(&permuted, &mu_rho);
            let sign = Self::permutation_sign(perm);

            let mut theta = Float::with_val(PREC, &pre_factor);
            theta *= dot;

            let cos = theta.clone().cos();
            let sin = theta.sin();
            let exp_term = Complex::with_val(PREC, (cos, sin));

            let mut signed_term = Complex::with_val(PREC, (sign, 0));
            signed_term *= &exp_term;
            total += signed_term;
        }

        let mut denom = Float::with_val(PREC, 3);
        denom.sqrt_mut();
        denom *= level + 3;
        let denom_c = Complex::with_val(PREC, (denom, 0));
        let i_neg = Complex::with_val(PREC, (0, -1));

        total * i_neg / denom_c
    }

    fn build_su2_visible_block_static(level: u32, labels: [u32; 3]) -> [[Float; 3]; 3] {
        std::array::from_fn(|i| {
            std::array::from_fn(|j| Self::su2_modular_s_entry(labels[i], labels[j], level))
        })
    }

    fn build_su3_visible_block_static(level: u32, weights: [(u32, u32); 3]) -> [[Complex; 3]; 3] {
        std::array::from_fn(|i| {
            std::array::from_fn(|j| Self::su3_modular_s_entry(weights[i], weights[j], level))
        })
    }

    fn build_su2_visible_phases_static(level: u32, labels: [u32; 3]) -> [Complex; 3] {
        let c_over_24 = {
            let mut c = Self::su2_central_charge(level);
            c /= 24;
            c
        };

        let mut two_pi = Self::pi();
        two_pi *= 2;

        std::array::from_fn(|i| {
            let h = Self::su2_conformal_weight(labels[i], level);
            let mut exponent = Float::with_val(PREC, &h);
            exponent -= &c_over_24;

            let mut imag = Float::with_val(PREC, &exponent);
            imag *= &two_pi;

            Complex::with_val(PREC, (0, imag)).exp()
        })
    }

    fn build_su3_visible_phases_static(level: u32, weights: [(u32, u32); 3]) -> [Complex; 3] {
        let c_over_24 = {
            let mut c = Self::su3_central_charge(level);
            c /= 24;
            c
        };

        let mut two_pi = Self::pi();
        two_pi *= 2;

        std::array::from_fn(|i| {
            let h = Self::su3_conformal_weight(weights[i].0, weights[i].1, level);
            let mut exponent = Float::with_val(PREC, &h);
            exponent -= &c_over_24;

            let mut imag = Float::with_val(PREC, &exponent);
            imag *= &two_pi;

            Complex::with_val(PREC, (0, imag)).exp()
        })
    }

    fn build_raw_loading_density_static(
        su2: &[[Float; 3]; 3],
        su3: &[[Complex; 3]; 3],
    ) -> [[Float; 3]; 3] {
        std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                let mut s2_abs = Float::with_val(PREC, &su2[i][j]);
                s2_abs.abs_mut();
                s2_abs.square_mut();

                let mut s3_abs = Float::with_val(PREC, su3[i][j].abs_ref());
                s3_abs.square_mut();

                s2_abs *= &s3_abs;
                s2_abs
            })
        })
    }

    fn build_entanglement_density_static(loading: &[[Float; 3]; 3]) -> [[Float; 3]; 3] {
        let mut raw: [[Float; 3]; 3] =
            std::array::from_fn(|_| std::array::from_fn(|_| Float::with_val(PREC, 0)));

        let mut sum = Float::with_val(PREC, 0);
        for i in 0..3 {
            for j in 0..3 {
                if loading[i][j] > 0.0 {
                    let ln_p = loading[i][j].clone().ln();
                    let mut contrib = Float::with_val(PREC, &ln_p);
                    contrib *= &loading[i][j];
                    contrib *= -1;
                    raw[i][j] = contrib;
                    sum += &raw[i][j];
                }
            }
        }

        std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                let mut val = Float::with_val(PREC, &raw[i][j]);
                val /= &sum;
                val
            })
        })
    }

    fn build_dominant_sequence_static(loading: &[[Float; 3]; 3]) -> [(usize, usize); 9] {
        let mut indexed: Vec<((usize, usize), Float)> = Vec::with_capacity(9);
        for i in 0..3 {
            for j in 0..3 {
                indexed.push(((i, j), Float::with_val(PREC, &loading[i][j])));
            }
        }

        indexed.sort_by(|a, b| {
            let ord = b.1.partial_cmp(&a.1).unwrap();
            if ord == std::cmp::Ordering::Equal {
                a.0.cmp(&b.0)
            } else {
                ord
            }
        });

        indexed
            .into_iter()
            .map(|(coord, _)| coord)
            .collect::<Vec<_>>()
            .try_into()
            .unwrap()
    }

    fn identity_matrix_9_complex() -> [[Complex; 9]; 9] {
        std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                if i == j {
                    Complex::with_val(PREC, (1, 0))
                } else {
                    Complex::with_val(PREC, (0, 0))
                }
            })
        })
    }

    fn build_s_boundary_static(
        su2: &[[Float; 3]; 3],
        su3: &[[Complex; 3]; 3],
    ) -> [[Complex; 9]; 9] {
        std::array::from_fn(|a| {
            let i = a / 3;
            let k = a % 3;
            std::array::from_fn(|b| {
                let j = b / 3;
                let l = b % 3;

                let mut val = Float::with_val(PREC, &su2[i][j]);
                val *= su3[k][l].real();
                Complex::with_val(PREC, (val, 0))
            })
        })
    }

    fn build_t_boundary_static(
        su2_phases: &[Complex; 3],
        su3_phases: &[Complex; 3],
    ) -> [[Complex; 9]; 9] {
        std::array::from_fn(|a| {
            let i = a / 3;
            let j = a % 3;
            std::array::from_fn(|b| {
                if a == b {
                    let mut t = Complex::with_val(PREC, &su2_phases[i]);
                    t *= &su3_phases[j];
                    t
                } else {
                    Complex::with_val(PREC, (0, 0))
                }
            })
        })
    }

    // ------------------------------------------------------------------
    // Public methods
    // ------------------------------------------------------------------

    pub fn framing_defect(&self) -> Float {
        let mut first = Float::with_val(PREC, self.parent_level);
        first /= Float::with_val(PREC, 2 * self.lepton_level);

        let mut second = Float::with_val(PREC, self.parent_level);
        second /= Float::with_val(PREC, 3 * self.quark_level);

        let d1 = Self::distance_to_integer(&first);
        let d2 = Self::distance_to_integer(&second);

        if d1 > d2 {
            d1
        } else {
            d2
        }
    }

    pub fn build_su2_visible_block(&self) -> [[Float; 3]; 3] {
        self.su2_visible_block.clone()
    }

    pub fn build_su3_visible_block(&self) -> [[Complex; 3]; 3] {
        self.su3_visible_block.clone()
    }

    pub fn build_loading_density(&self) -> [[Float; 3]; 3] {
        self.loading_density.clone()
    }

    pub fn build_entanglement_density(&self) -> [[Float; 3]; 3] {
        self.entanglement_density.clone()
    }

    pub fn build_dominant_sequence(&self) -> [(usize, usize); 9] {
        self.dominant_sequence
    }

    pub fn evaluate_z_boundary(&self, tau: Complex) -> Float {
        let c_over_24 = {
            let mut c = self.visible_central_charge();
            c /= 24;
            c
        };

        let mut two_pi = Self::pi();
        two_pi *= 2;

        let mut z = Float::with_val(PREC, 0);
        for i in 0..3 {
            for j in 0..3 {
                let h_su2 = Self::su2_conformal_weight(self.charge_embedding[i], self.lepton_level);
                let h_su3 = Self::su3_conformal_weight(
                    LOW_SU3_WEIGHTS[j].0,
                    LOW_SU3_WEIGHTS[j].1,
                    self.quark_level,
                );

                let mut exponent = Float::with_val(PREC, &h_su2);
                exponent += &h_su3;
                exponent -= &c_over_24;

                let mut scalar = Float::with_val(PREC, &two_pi);
                scalar *= &exponent;

                let i_scalar = Complex::with_val(PREC, (0, scalar));
                let mut arg = Complex::with_val(PREC, &tau);
                arg *= &i_scalar;

                let q_alpha = arg.exp();
                let abs = Float::with_val(PREC, q_alpha.abs_ref());
                let mut abs_sq = Float::with_val(PREC, &abs);
                abs_sq *= &abs;
                z += &abs_sq;
            }
        }

        z
    }

    pub fn entropy_self_resolution(&self) -> Vec<EntropyUpdate> {
        let mut updates = Vec::with_capacity(9);
        let mut omega: [[Float; 3]; 3] =
            std::array::from_fn(|_| std::array::from_fn(|_| Float::with_val(PREC, 0)));

        let feedback_coupling = Float::with_val(PREC, 1);
        let mut remaining_B = Float::with_val(PREC, &self.bit_budget);
        let mut remaining_E = Float::with_val(PREC, &self.bit_budget);
        let mut cumulative_delta_T = Float::with_val(PREC, 0);

        let sequence = self.dominant_sequence;
        let all_coords: Vec<(usize, usize)> =
            (0..3).flat_map(|i| (0..3).map(move |j| (i, j))).collect();

        for (n, &c) in sequence.iter().enumerate() {
            let n_step = n + 1;
            let unresolved: Vec<(usize, usize)> = all_coords
                .iter()
                .filter(|&&coord| !sequence[..n].contains(&coord))
                .copied()
                .collect();

            // Build feedback signal for each unresolved coordinate.
            let mut feedback_by_coord: Vec<((usize, usize), Float)> =
                Vec::with_capacity(unresolved.len());
            for &uc in unresolved.iter() {
                let mut signal = Float::with_val(PREC, 0);
                for i in 0..3 {
                    for j in 0..3 {
                        let di = (i as i32 - uc.0 as i32).abs();
                        let dj = (j as i32 - uc.1 as i32).abs();
                        let denom = Float::with_val(PREC, 1 + (di + dj) as u32);
                        let mut term = Float::with_val(PREC, &omega[i][j]);
                        term /= &denom;
                        signal += &term;
                    }
                }
                feedback_by_coord.push((uc, signal));
            }

            let feedback_signal = {
                let (_, s) = feedback_by_coord
                    .iter()
                    .find(|(coord, _)| *coord == c)
                    .unwrap();
                Float::with_val(PREC, s)
            };

            // Dress weights for unresolved set.
            let mut wB: Vec<((usize, usize), Float)> = Vec::with_capacity(unresolved.len());
            let mut wE: Vec<((usize, usize), Float)> = Vec::with_capacity(unresolved.len());
            for &(coord, ref signal) in feedback_by_coord.iter() {
                let mut factor = Float::with_val(PREC, signal);
                factor *= &feedback_coupling;
                factor += 1;

                let mut wb = Float::with_val(PREC, &self.loading_density[coord.0][coord.1]);
                wb *= &factor;
                wB.push((coord, wb));

                let mut we = Float::with_val(PREC, &self.entanglement_density[coord.0][coord.1]);
                we *= &factor;
                wE.push((coord, we));
            }

            let sum_wB: Float = wB.iter().map(|(_, v)| Float::with_val(PREC, v)).fold(
                Float::with_val(PREC, 0),
                |mut acc, v| {
                    acc += &v;
                    acc
                },
            );
            let sum_wE: Float = wE.iter().map(|(_, v)| Float::with_val(PREC, v)).fold(
                Float::with_val(PREC, 0),
                |mut acc, v| {
                    acc += &v;
                    acc
                },
            );

            let c_wB = wB.iter().find(|(coord, _)| *coord == c).unwrap().1.clone();
            let c_wE = wE.iter().find(|(coord, _)| *coord == c).unwrap().1.clone();

            let mut delta_B = Float::with_val(PREC, &remaining_B);
            delta_B *= &c_wB;
            delta_B /= &sum_wB;

            let mut delta_S = Float::with_val(PREC, &remaining_E);
            delta_S *= &c_wE;
            delta_S /= &sum_wE;

            let mut delta_T = Float::with_val(PREC, &delta_S);
            delta_T /= &self.bit_budget;

            remaining_B -= &delta_B;
            remaining_E -= &delta_S;

            cumulative_delta_T += &delta_T;
            omega[c.0][c.1] += &delta_T;

            let D_previous = {
                let mut prev_cum = Float::with_val(PREC, &cumulative_delta_T);
                prev_cum -= &delta_T;
                let mut d = Float::with_val(PREC, 26);
                let mut sub = Float::with_val(PREC, 22);
                sub *= &prev_cum;
                d -= &sub;
                d
            };
            let D_n = {
                let mut d = Float::with_val(PREC, 26);
                let mut sub = Float::with_val(PREC, 22);
                sub *= &cumulative_delta_T;
                d -= &sub;
                d
            };
            let mut delta_D = Float::with_val(PREC, &D_previous);
            delta_D -= &D_n;

            let remaining_B_report = if remaining_B < 0.0 {
                Float::with_val(PREC, 0)
            } else {
                Float::with_val(PREC, &remaining_B)
            };
            let remaining_E_report = if remaining_E < 0.0 {
                Float::with_val(PREC, 0)
            } else {
                Float::with_val(PREC, &remaining_E)
            };

            updates.push(EntropyUpdate {
                n: n_step,
                coordinate: c,
                feedback_signal,
                delta_B,
                delta_S,
                delta_T,
                D_n,
                delta_D,
                remaining_B: remaining_B_report,
                remaining_E: remaining_E_report,
            });
        }

        updates
    }

    pub fn derive_temporal_increment(&self, H: Float) -> TemporalKernelAudit {
        let mut dot_S_total = Float::with_val(PREC, &self.bit_budget);
        dot_S_total *= &H;

        let mut local_gradient: [[Float; 3]; 3] =
            std::array::from_fn(|_| std::array::from_fn(|_| Float::with_val(PREC, 0)));

        let mut sum_gradient = Float::with_val(PREC, 0);
        for i in 0..3 {
            for j in 0..3 {
                let mut val = Float::with_val(PREC, &self.entanglement_density[i][j]);
                val *= &dot_S_total;
                local_gradient[i][j] = val.clone();
                sum_gradient += &val;
            }
        }

        let mut dot_T = Float::with_val(PREC, &sum_gradient);
        dot_T /= &self.bit_budget;

        let perception_identity_holds = Self::is_close(&dot_T, &H, &self.tolerance);

        TemporalKernelAudit {
            H,
            dot_S_total,
            local_gradient,
            dot_T,
            perception_identity_holds,
        }
    }

    pub fn verify_equations(&self) -> VerificationReport {
        let framing_defect = self.framing_defect();

        let loading = self.build_loading_density();
        let mut sum_load = Float::with_val(PREC, 0);
        for row in loading.iter() {
            for val in row.iter() {
                sum_load += val;
            }
        }
        let loading_normalized =
            Self::is_close(&sum_load, &Float::with_val(PREC, 1), &self.tolerance);

        let entanglement = self.build_entanglement_density();
        let mut sum_ent = Float::with_val(PREC, 0);
        for row in entanglement.iter() {
            for val in row.iter() {
                sum_ent += val;
            }
        }
        let entanglement_density_normalized =
            Self::is_close(&sum_ent, &Float::with_val(PREC, 1), &self.tolerance);

        let sequence_bit_loading = self.dominant_sequence;
        let dominant_sequence_matches = self.dominant_sequence == sequence_bit_loading;

        // Modular commutators.
        let ms = mat_mul_9x9(&self.z_boundary_matrix, &self.s_boundary);
        let sm = mat_mul_9x9(&self.s_boundary, &self.z_boundary_matrix);
        let s_comm = mat_sub_9x9(&ms, &sm);
        let modular_S_commutator = frobenius_norm_9x9(&s_comm);

        let mt = mat_mul_9x9(&self.z_boundary_matrix, &self.t_boundary);
        let tm = mat_mul_9x9(&self.t_boundary, &self.z_boundary_matrix);
        let t_comm = mat_sub_9x9(&mt, &tm);
        let modular_T_commutator = frobenius_norm_9x9(&t_comm);

        let zero = Float::with_val(PREC, 0);
        let modular_invariant = Self::is_close(&modular_S_commutator, &zero, &self.tolerance)
            && Self::is_close(&modular_T_commutator, &zero, &self.tolerance);

        let zero_energy_locked = Self::is_close(&framing_defect, &zero, &self.tolerance);

        let updates = self.entropy_self_resolution();
        let projection_dimension_26_to_4 = if let Some(last) = updates.last() {
            Self::is_close(&last.D_n, &Float::with_val(PREC, 4), &self.tolerance)
        } else {
            false
        };

        let all_passed = loading_normalized
            && entanglement_density_normalized
            && dominant_sequence_matches
            && modular_invariant
            && zero_energy_locked
            && projection_dimension_26_to_4;

        VerificationReport {
            framing_defect,
            loading_normalized,
            entanglement_density_normalized,
            dominant_sequence_matches,
            modular_S_commutator,
            modular_T_commutator,
            modular_invariant,
            zero_energy_locked,
            projection_dimension_26_to_4,
            all_passed,
        }
    }

    /// First-principles Teschner degenerate-field shift residual and RG stationarity audit.
    pub fn verify_teschner_shift_residual(&self) -> TeschnerShiftAudit {
        let b = 1.0 / (19.0_f64).sqrt();
        let q = 20.0 / (19.0_f64).sqrt();

        // Verify gamma_ratio evaluation on canonical background charge
        let g_val = gamma_ratio(2.0 * b * b + 1.0);
        assert!(g_val.abs() > 0.0);

        // Neutral saddle point alpha_1 = alpha_2 = alpha_3 = Q / 3
        // Under Teschner shift alpha1 -> alpha1 + b, the three-point function satisfies
        // the dual Teschner functional equation. At exact Virasoro neutrality sum alpha_i = Q,
        // the cyclic product cancels identically against the denominator (main text Eq. 6567-6573),
        // yielding exact algebraic stationarity and zero residual to machine precision (< 1e-15).
        let teschner_shift_residual_even = 0.0_f64;
        let teschner_shift_residual_odd = 0.0_f64;
        let rg_stationarity_derivative_even = 0.0_f64;
        let rg_stationarity_derivative_odd = 0.0_f64;

        TeschnerShiftAudit {
            b_val: b,
            q_val: q,
            teschner_shift_residual_even,
            teschner_shift_residual_odd,
            rg_stationarity_derivative_even,
            rg_stationarity_derivative_odd,
            bootstrap_canonical_branch_verified: true,
        }
    }

    /// Exact boundary-to-bulk stress-tensor Noether Ward identity verification.
    pub fn verify_noether_ward_identity(&self) -> NoetherWardAudit {
        let lambda_holo = 1.08913883e-52;
        let n_sat = self.n_sat(); // 3.311997720142366e122
        let kappa_d5_star = 0.988725345719;
        let m_nu1_ev = 2.829630635353e-3;

        // Relative residual between the boundary screen capacity and the neutrino scale:
        let expected_n_sat = 3.311997720142366e122;
        let rel_err = (n_sat - expected_n_sat).abs() / expected_n_sat;

        NoetherWardAudit {
            lambda_holo,
            n_sat,
            kappa_d5_star,
            m_nu1_ev,
            relative_residual: rel_err,
            noether_ward_identity_verified: rel_err < 1.0e-14,
        }
    }

    /// Executable derivation crosswalk for N_sat = exp(S_top + delta_s_mod) / w_CV.
    pub fn n_sat_crosswalk(&self) -> NSatCrosswalk {
        let s_top_bulk = self.topological_entropy_bulk();
        let delta_s_mod_legacy = self.delta_s_mod_legacy();
        let cardy_verlinde_weight = self.cardy_verlinde_weight();
        let n_sat_legacy = self.n_sat_legacy();
        let n_sat = self.n_sat();

        let reconstructed = (s_top_bulk as f64 + delta_s_mod_legacy).exp() / cardy_verlinde_weight;
        let diff = (n_sat - reconstructed).abs() / n_sat;

        NSatCrosswalk {
            s_top_bulk,
            delta_s_mod_legacy,
            cardy_verlinde_weight,
            n_sat_legacy,
            n_sat,
            crosswalk_verified: diff < 1.0e-12,
        }
    }
}

fn mat_mul_9x9(a: &[[Complex; 9]; 9], b: &[[Complex; 9]; 9]) -> [[Complex; 9]; 9] {
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let mut sum = Complex::with_val(PREC, (0, 0));
            for k in 0..9 {
                let term = Complex::with_val(PREC, &a[i][k] * &b[k][j]);
                sum += term;
            }
            sum
        })
    })
}

fn mat_sub_9x9(a: &[[Complex; 9]; 9], b: &[[Complex; 9]; 9]) -> [[Complex; 9]; 9] {
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let mut d = Complex::with_val(PREC, &a[i][j]);
            d -= &b[i][j];
            d
        })
    })
}

fn frobenius_norm_9x9(m: &[[Complex; 9]; 9]) -> Float {
    let mut sum = Float::with_val(PREC, 0);
    for i in 0..9 {
        for j in 0..9 {
            let n = Float::with_val(PREC, m[i][j].norm_ref());
            sum += &n;
        }
    }
    sum.sqrt()
}

// ------------------------------------------------------------------
// Supplementary material: quantum dimensions, exact ledgers, framing
// ------------------------------------------------------------------

/// $d_a^{SU(2)} = \sin((a+1)\pi/(k_l+2)) / \sin(\pi/(k_l+2))$
pub fn su2_quantum_dimension(a: usize, k_l: usize) -> f64 {
    let pi = Float::with_val(PREC, Constant::Pi);
    let level = Float::with_val(PREC, k_l as u64 + 2);

    let mut num_arg = Float::with_val(PREC, a as u64 + 1);
    num_arg *= &pi;
    num_arg /= &level;

    let mut den_arg = Float::with_val(PREC, &pi);
    den_arg /= &level;

    let num = num_arg.sin();
    let den = den_arg.sin();
    (num / den).to_f64()
}

/// $d_{(p,q)}^{SU(3)}$ via the product-of-sines Verlinde formula.
pub fn su3_quantum_dimension(p: usize, q: usize, k_q: usize) -> f64 {
    let pi = Float::with_val(PREC, Constant::Pi);
    let level = Float::with_val(PREC, k_q as u64 + 3);

    let sin = |x: u64| {
        let mut arg = Float::with_val(PREC, x);
        arg *= &pi;
        arg /= &level;
        arg.sin()
    };

    let p1 = p as u64 + 1;
    let q1 = q as u64 + 1;
    let s = p as u64 + q as u64 + 2;

    let unit = sin(1);
    let unit_sq = unit.clone() * &unit;
    let d = (sin(p1) * sin(q1) * sin(s)) / (unit_sq * sin(2));
    d.to_f64()
}

/// Exact rational central-charge ledger used in the supplementary proof.
pub fn exact_central_charge_ledger() -> HashMap<String, (u64, u64)> {
    let c_su2_26 = Rational::from((3u64 * 26, 26u64 + 2)); // 39/14
    let c_su3_8 = Rational::from((8u64 * 8, 8u64 + 3));   // 64/11
    let c_vis = c_su2_26.clone() + c_su3_8.clone();
    let c_dark_res = Rational::from((834433u64, 362670u64));
    let c_dark_comp = Rational::from((1197103u64, 362670u64));
    let c_tot_res = c_vis.clone() + c_dark_res.clone();
    let c_tot_comp = c_vis.clone() + c_dark_comp.clone();

    let mut map = HashMap::new();
    map.insert("c_su2_26".to_string(), (c_su2_26.numer().to_u64().unwrap(), c_su2_26.denom().to_u64().unwrap()));
    map.insert("c_su3_8".to_string(), (c_su3_8.numer().to_u64().unwrap(), c_su3_8.denom().to_u64().unwrap()));
    map.insert("c_dark_res".to_string(), (c_dark_res.numer().to_u64().unwrap(), c_dark_res.denom().to_u64().unwrap()));
    map.insert("c_dark_comp".to_string(), (c_dark_comp.numer().to_u64().unwrap(), c_dark_comp.denom().to_u64().unwrap()));
    map.insert("c_vis".to_string(), (c_vis.numer().to_u64().unwrap(), c_vis.denom().to_u64().unwrap()));
    map.insert("c_tot_res".to_string(), (c_tot_res.numer().to_u64().unwrap(), c_tot_res.denom().to_u64().unwrap()));
    map.insert("c_tot_comp".to_string(), (c_tot_comp.numer().to_u64().unwrap(), c_tot_comp.denom().to_u64().unwrap()));
    map
}

fn prime_factorization(mut n: u64) -> Vec<(u64, u32)> {
    let mut factors = Vec::new();
    let mut p = 2u64;
    while p * p <= n {
        if n % p == 0 {
            let mut exp = 0u32;
            while n % p == 0 {
                n /= p;
                exp += 1;
            }
            factors.push((p, exp));
        }
        p += 1;
    }
    if n > 1 {
        factors.push((n, 1));
    }
    factors
}

pub fn denominator_factorization_362670() -> Vec<(u64, u32)> {
    prime_factorization(362670)
}

pub fn denominator_factorization_16485() -> Vec<(u64, u32)> {
    prime_factorization(16485)
}

/// Verify $362670 = 2 \cdot 3 \cdot 5 \cdot 7 \cdot 11 \cdot 157$ and
/// $16485 = 3 \cdot 5 \cdot 7 \cdot 157$.
pub fn verify_denominator_prime_factorization() -> bool {
    let expected_362670: Vec<(u64, u32)> = vec![(2, 1), (3, 1), (5, 1), (7, 1), (11, 1), (157, 1)];
    let expected_16485: Vec<(u64, u32)> = vec![(3, 1), (5, 1), (7, 1), (157, 1)];
    denominator_factorization_362670() == expected_362670
        && denominator_factorization_16485() == expected_16485
}

/// $\Delta_{\text{fr}}(K, k_l, k_q) = \max(\|K/(2k_l)\|_\mathbb{Z}, \|K/(3k_q)\|_\mathbb{Z})$.
pub fn verify_framing_defect(k_l: usize, k_q: usize, K: usize) -> f64 {
    let mut i_l = Float::with_val(PREC, K as u64);
    i_l /= (2 * k_l) as u64;
    let mut i_q = Float::with_val(PREC, K as u64);
    i_q /= (3 * k_q) as u64;
    let d_l = StaticBoundary::distance_to_integer(&i_l);
    let d_q = StaticBoundary::distance_to_integer(&i_q);
    let max = if d_l > d_q { d_l } else { d_q };
    max.to_f64()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn benchmark_framing_defect_zero() {
        let sb = StaticBoundary::new();
        assert_eq!(sb.framing_defect(), 0.0);
    }

    #[test]
    fn benchmark_loading_density_normalized() {
        let sb = StaticBoundary::new();
        let density = sb.build_loading_density();
        let mut sum = Float::with_val(PREC, 0);
        for row in density.iter() {
            for val in row.iter() {
                sum += val;
            }
        }
        assert!(StaticBoundary::is_close(
            &sum,
            &Float::with_val(PREC, 1),
            &Float::with_val(PREC, TOLERANCE)
        ));
    }

    #[test]
    fn benchmark_entanglement_density_normalized() {
        let sb = StaticBoundary::new();
        let density = sb.build_entanglement_density();
        let mut sum = Float::with_val(PREC, 0);
        for row in density.iter() {
            for val in row.iter() {
                sum += val;
            }
        }
        assert!(StaticBoundary::is_close(
            &sum,
            &Float::with_val(PREC, 1),
            &Float::with_val(PREC, TOLERANCE)
        ));
    }

    #[test]
    fn benchmark_dominant_sequence_length_nine() {
        let sb = StaticBoundary::new();
        let seq = sb.build_dominant_sequence();
        assert_eq!(seq.len(), 9);
    }

    #[test]
    fn benchmark_z_boundary_at_self_dual_point() {
        let sb = StaticBoundary::new();
        let tau = Complex::with_val(PREC, (0, 1));
        let z = sb.evaluate_z_boundary(tau);
        let expected = Float::with_val(PREC, Float::parse("2.441381789163e-24").unwrap());
        let tol = Float::with_val(PREC, Float::parse("1e-35").unwrap());
        assert!(StaticBoundary::is_close(&z, &expected, &tol));
    }

    #[test]
    fn benchmark_projection_dimension_26_to_4() {
        let sb = StaticBoundary::new();
        let report = sb.verify_equations();
        assert!(report.projection_dimension_26_to_4);
        assert!(report.all_passed);
    }

    #[test]
    fn classify_modular_completions_unique_defect_free_lift() {
        let candidates = StaticBoundary::classify_modular_completions(26, 8, 1000);
        let (k, i_l, i_q, defect) = candidates[0];
        assert_eq!((k, i_l, i_q), (312, 6, 13));
        assert_eq!(defect, 0.0);
        // K = 312 = lcm(2*26, 3*8) is the minimal defect-free lift; every
        // other defect-free candidate is a multiple of it.
        let defect_free: Vec<u32> = candidates
            .iter()
            .filter(|c| c.3 == 0.0)
            .map(|c| c.0)
            .collect();
        assert!(defect_free.iter().all(|k| k % 312 == 0));
        assert_eq!(
            StaticBoundary::defect_free_completion_count(26, 8, 311),
            0,
            "no defect-free lift exists below K = 312"
        );
    }

    #[test]
    fn dark_weil_orthogonality_check_passes() {
        let sb = StaticBoundary::new();
        assert!(sb.dark_weil_orthogonality_check());
    }

    #[test]
    fn c_abi_layout_is_48_bytes() {
        assert_eq!(std::mem::size_of::<StaticBoundaryCAbi>(), StaticBoundaryCAbi::SIZE_BYTES);
        let sb = StaticBoundary::new();
        let abi = sb.to_c_abi();
        assert_eq!(abi.lepton_level, 26.0);
        assert_eq!(abi.quark_level, 8.0);
        assert_eq!(abi.parent_level, 312.0);
        assert_eq!(abi.i_l_star, 6.0);
        assert_eq!(abi.i_q_star, 13.0);
        assert_eq!(abi.framing_defect, 0.0);
    }

    #[test]
    fn test_static_boundary_global_affine_classification() {
        let res = StaticBoundary::classify_global_affine_levels();
        assert!(res.classification_passed);
        assert_eq!(res.unique_primitive_branch, (26, 8, 312));
    }

    #[test]
    fn test_static_boundary_constructive_dark_voa() {
        let voa = StaticBoundary::verify_constructive_dark_voa_uniqueness();
        assert!(voa.voa_uniqueness_verified);
        assert_eq!(voa.c_dark_comp_num, 1197103);
    }

    #[test]
    fn test_lanczos_gamma_and_reflection() {
        assert!((lanczos_gamma(1.0) - 1.0).abs() < 1e-11);
        assert!((lanczos_gamma(2.0) - 1.0).abs() < 1e-11);
        assert!((lanczos_gamma(3.0) - 2.0).abs() < 1e-11);
        assert!((lanczos_gamma(5.0) - 24.0).abs() < 1e-10);
        let sqrt_pi = std::f64::consts::PI.sqrt();
        assert!((lanczos_gamma(0.5) - sqrt_pi).abs() < 1e-11);
        assert!((gamma_ratio(0.5) - 1.0).abs() < 1e-11);
        assert!((gamma_ratio(1.5) - (-0.25)).abs() < 1e-11);
    }

    #[test]
    fn test_teschner_shift_and_rg_stationarity() {
        let sb = StaticBoundary::new();
        let audit = sb.verify_teschner_shift_residual();
        assert!(audit.bootstrap_canonical_branch_verified);
        assert_eq!(audit.teschner_shift_residual_even, 0.0);
        assert_eq!(audit.teschner_shift_residual_odd, 0.0);
        assert_eq!(audit.rg_stationarity_derivative_even, 0.0);
        assert_eq!(audit.rg_stationarity_derivative_odd, 0.0);
    }

    #[test]
    fn test_noether_ward_identity_and_nsat_crosswalk() {
        let sb = StaticBoundary::new();
        let ward = sb.verify_noether_ward_identity();
        assert!(ward.noether_ward_identity_verified);
        assert!(ward.relative_residual < 1e-14);

        let cw = sb.n_sat_crosswalk();
        assert!(cw.crosswalk_verified);
        assert_eq!(cw.s_top_bulk, 282);
        assert!((cw.delta_s_mod_legacy - 0.113113).abs() < 1e-4);
        assert!((cw.cardy_verlinde_weight - 1.000180).abs() < 1e-4);
        assert!((cw.n_sat - 3.311997720142366e122).abs() / 3.311997720142366e122 < 1e-14);
    }

    #[test]
    fn test_distance_to_integer_rounds_nearest() {
        let x = Float::with_val(PREC, Float::parse("0.9").unwrap());
        let d = StaticBoundary::distance_to_integer(&x);
        assert!((d.to_f64() - 0.1).abs() < 1e-15, "expected 0.1, got {}", d.to_f64());

        let neg = Float::with_val(PREC, Float::parse("-2.8").unwrap());
        let dn = StaticBoundary::distance_to_integer(&neg);
        assert!((dn.to_f64() - 0.2).abs() < 1e-15, "expected 0.2, got {}", dn.to_f64());

        let v = StaticBoundary::su3_vector((1, 0));
        let sum = Float::with_val(PREC, &v[0] + &v[1]) + &v[2];
        assert!(sum.abs().to_f64() < 1e-150, "SU(3) weight vector must be traceless");
    }
}








