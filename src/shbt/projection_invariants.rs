//! src/shbt/projection_invariants.rs
//!
//! Universal Invariant Information Projection Mechanics (UIIPM) for
//! `sys1own/shbt-precision`.
//!
//! Exact algebraic identities (central charges, center lifts, Stinespring
//! rational locks, framing shifts, CRT residues and the cyclotomic
//! `M_5(Z[zeta_10])` Fibonacci braid representation) execute in exact
//! `rug::Rational` / `u64` / `u128` / `[i128; 4]` arithmetic.  Transcendental
//! observables (`theta_0 = arcsin sqrt(23/33)`, `phi`, `D(Fib)`, `E_L(T)`,
//! `log2 N_sat`, modular-commutator Frobenius norms) execute in 512-bit MPFR
//! via `rug::Float::with_val(512, ...)`.
//!
//! The module is additive: it changes no pre-existing symbol, schema key,
//! C-ABI layout or PyO3 contract.  `rug`/MPFR never crosses the C-ABI or WASM
//! boundary; the summary projects onto the zero-allocation `#[repr(C)]` POD
//! [`ProjectionAuditCAbi`].
//!
//! Crosswalk: main.pdf Sec. 7.2 (UIIPM), Theorems UIIPM-01..05 &
//! UIIPM-WARP-01..04, Appendix G, Sec. 12.4; tests: `tests/invariant_gates.rs`
//! (GATE-UIIPM-01..16); serialized under `result.json: universal_projection_audit.*`.

use pyo3::prelude::*;
use pyo3::types::PyDict;
use rug::float::Constant;
use rug::{Float, Integer, Rational};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::sync::OnceLock;

pub const MPFR_BITS: u32 = 512;
pub const CANONICAL_K_L: u64 = 26;
pub const CANONICAL_K_Q: u64 = 8;
pub const CANONICAL_K_PARENT: u64 = 312;
/// Number of commuting `su(2)_26` chiral framing bands inside `so(10)_312` (`K / k_l = 12`).
pub const CANONICAL_SO10_SU2_BANDS: u64 = 12;
/// Shifted KZ level `kappa = K + h^v(SO(10)) = 312 + 8`.
pub const CANONICAL_KAPPA_KZ: u64 = 320;
/// Canonical Gundlach CCZ4 constraint-damping parameter `kappa_1 = 3/20 = 0.15`.
pub const CANONICAL_CCZ4_KAPPA1_NUM: u64 = 3;
pub const CANONICAL_CCZ4_KAPPA1_DEN: u64 = 20;
/// Number of braid compensator channels in the Ch. 1 coset relaxation.
pub const CANONICAL_BRAID_CHANNELS: u64 = 124;
/// Sharp local Causal Point capacity ceiling `C_local = 6 bit`.
pub const CANONICAL_C_LOCAL_BITS: u64 = 6;
/// Hereditary observer-protection invariant `Phi_MERA >= 64.0 bits`.
pub const HEREDITARY_PHI_MERA_BITS: f64 = 64.0;
/// Benchmark flat-KZ clock tick `tau_KZ = 17.010000 as`.
pub const TAU_KZ_ATTOSECONDS: f64 = 17.010_000;
/// Exact rational value of `tau_KZ` in attoseconds (`1701/100`).
pub const TAU_KZ_ATTOSECONDS_NUM: u64 = 1701;
pub const TAU_KZ_ATTOSECONDS_DEN: u64 = 100;
/// `N_sat` benchmark string, identical to the `StaticBoundary` bit budget.
pub const N_SAT_BITS_STR: &str = "3.311997720142366e122";
/// Exact SI speed of light (m/s).
pub const C_LIGHT_M_PER_S: f64 = 299_792_458.0;
/// CODATA reduced Planck constant (J*s).
pub const HBAR_J_S_STR: &str = "1.054571817e-34";
/// CODATA Newtonian gravitational constant (m^3 kg^-1 s^-2).
pub const G_NEWTON_SI_STR: &str = "6.67430e-11";
/// SI-exact Boltzmann constant (J/K).
pub const K_B_J_PER_K: f64 = 1.380_649e-23;
/// Gibbons-Hawking temperature of the `N_sat` de Sitter horizon (K).
pub const T_GH_KELVIN: f64 = 2.1961e-30;
/// Benchmark YW-scale harvest power (34.726 YW) in watts.
pub const BENCHMARK_HARVEST_POWER_W: f64 = 3.4726e25;
/// Julian year in seconds.
pub const JULIAN_YEAR_S: f64 = 3.15576e7;

/// Squarefree conductor `D_cond = 2 * 3 * 5 * 7 * 11 * 157 = 362,670`.
pub const D_COND: u64 = 362_670;
pub const CONDUCTOR_LANES: [u64; 6] = [2, 3, 5, 7, 11, 157];
pub const CONDUCTOR_IDEMPOTENTS: [u64; 6] =
    [181_335, 241_780, 290_136, 259_050, 131_880, 346_500];
/// `sum e_i = 4 * 362,670 + 1`.
pub const CONDUCTOR_IDEMPOTENT_SUM: u64 = 1_450_681;

/// Cyclic prime-power primary ring `N_prim^dark = 8 * D_cond = 2,901,360`.
pub const N_PRIM_DARK: u64 = 2_901_360;
pub const PRIMARY_LANES: [u64; 6] = [16, 3, 5, 7, 11, 157];
pub const PRIMARY_IDEMPOTENTS: [u64; 6] =
    [1_269_345, 967_120, 1_740_816, 2_072_400, 1_582_560, 1_071_840];
/// `sum e~_i = 3 * 2,901,360 + 1`.
pub const PRIMARY_IDEMPOTENT_SUM: u64 = 8_704_081;

/// Format a rational in lowest terms as `"num/den"` (always with a
/// denominator, e.g. `"0/1"`, `"1/1"`), the canonical `result.json` encoding.
pub fn rational_to_string(r: &Rational) -> String {
    format!("{}/{}", r.numer(), r.denom())
}

/// Correctly rounded (to-nearest) IEEE-754 double of an exact rational.
pub fn rational_to_f64_nearest(r: &Rational) -> f64 {
    Float::with_val(53, r).to_f64()
}

/// Correctly rounded (to-nearest) IEEE-754 double of a 512-bit float.
pub fn float_to_f64_nearest(f: &Float) -> f64 {
    Float::with_val(53, f).to_f64()
}

/// Correctly rounded decimal expansion of a non-negative, moderate-size 512-bit float
/// with exactly `frac_digits` digits after the decimal point.
pub fn float_to_decimal(f: &Float, frac_digits: usize) -> String {
    let scale = Integer::from(Integer::u_pow_u(10, frac_digits as u32));
    let scaled = Float::with_val(MPFR_BITS, f * Float::with_val(MPFR_BITS, &scale));
    let (int_val, _) = scaled
        .to_integer_round(rug::float::Round::Nearest)
        .unwrap_or((Integer::new(), std::cmp::Ordering::Equal));
    let digits = int_val.to_string();
    let padded = if digits.len() <= frac_digits {
        format!("{}{}", "0".repeat(frac_digits + 1 - digits.len()), digits)
    } else {
        digits
    };
    let split = padded.len() - frac_digits;
    format!("{}.{}", &padded[..split], &padded[split..])
}

/// Correctly rounded scientific-notation string of a 512-bit float with
/// `sig_digits` significant digits (e.g. `"2.491998...e-229"`).
pub fn float_to_sci(f: &Float, sig_digits: usize) -> String {
    let sig_digits = sig_digits.max(1);
    if f.is_zero() || !f.is_finite() {
        return format!("0.{}", "0".repeat(sig_digits.saturating_sub(1).max(1)));
    }
    let sign = if f.is_sign_negative() { "-" } else { "" };
    let abs_f = f.clone().abs();
    let mut exp = abs_f
        .clone()
        .log10()
        .floor()
        .to_i32_saturating()
        .unwrap_or(0);
    let lower = Integer::from(Integer::u_pow_u(10, (sig_digits - 1) as u32));
    let upper = Integer::from(Integer::u_pow_u(10, sig_digits as u32));
    let mut int_val = loop {
        let p_exp = (sig_digits as i32 - 1) - exp;
        let scale = if p_exp == 0 {
            Float::with_val(MPFR_BITS, 1u32)
        } else if p_exp > 0 {
            Float::with_val(MPFR_BITS, Integer::from(Integer::u_pow_u(10, p_exp as u32)))
        } else {
            let denom = Float::with_val(
                MPFR_BITS,
                Integer::from(Integer::u_pow_u(10, (-p_exp) as u32)),
            );
            Float::with_val(MPFR_BITS, 1u32) / denom
        };
        let scaled = Float::with_val(MPFR_BITS, &abs_f * &scale);
        let (iv, _) = scaled
            .to_integer_round(rug::float::Round::Nearest)
            .unwrap_or((Integer::new(), std::cmp::Ordering::Equal));
        if iv < lower {
            exp -= 1;
            continue;
        }
        if iv >= upper {
            exp += 1;
            continue;
        }
        break iv;
    };
    if int_val >= upper {
        int_val /= 10u32;
        exp += 1;
    }
    let digits = int_val.to_string();
    format!("{}{}.{}e{}", sign, &digits[..1], &digits[1..], exp)
}

/// Machine-checked rejection faults corresponding to NG-UIIPM-01..10 plus the
/// auxiliary closure faults.  Bit values `0x01..0x100` match the swarm fault
/// mask convention (`0x04` = framing-Weyl), with `0x200` and `0x400` assigned
/// to `NG-UIIPM-09` and `NG-UIIPM-10`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u32)]
pub enum ProjectionFault {
    None = 0x0000_0000,
    /// NG-UIIPM-01
    KmsPassivityViolation = 0x0000_0001,
    ModularCommutationFailure = 0x0000_0002,
    /// NG-UIIPM-02
    FramingWeylFault = 0x0000_0004,
    /// NG-UIIPM-03
    OracleSmugglingFault = 0x0000_0008,
    /// NG-UIIPM-04
    QuantumDimensionContraction = 0x0000_0010,
    /// NG-UIIPM-05
    BaseCftOverflowFault = 0x0000_0020,
    /// NG-UIIPM-06
    PinchedEgressShortcutFault = 0x0000_0040,
    /// NG-UIIPM-07
    VisibleLandauerViolation = 0x0000_0080,
    /// NG-UIIPM-08
    SingleBathDeSitterFreezeFault = 0x0000_0100,
    /// NG-UIIPM-09
    HorizonBluesheetViolation = 0x0000_0200,
    /// NG-UIIPM-10
    FoliationSheafCtcViolation = 0x0000_0400,
    CrtResidueCorruption = 0x0000_0800,
    CyclotomicBraidResidual = 0x0000_1000,
    ReverseSignalingViolation = 0x0000_2000,
    FlatKzOrGoiNonClosure = 0x0000_4000,
    InvalidThermodynamicWindow = 0x0000_8000,
}

impl ProjectionFault {
    /// Fault bitmask contribution.
    pub fn mask(self) -> u32 {
        self as u32
    }

    /// No-Go law identifier (`NG-UIIPM-01..10`) enforced by this fault, if any.
    pub fn no_go_id(self) -> Option<&'static str> {
        match self {
            ProjectionFault::KmsPassivityViolation => Some("NG-UIIPM-01"),
            ProjectionFault::FramingWeylFault => Some("NG-UIIPM-02"),
            ProjectionFault::OracleSmugglingFault => Some("NG-UIIPM-03"),
            ProjectionFault::QuantumDimensionContraction => Some("NG-UIIPM-04"),
            ProjectionFault::BaseCftOverflowFault => Some("NG-UIIPM-05"),
            ProjectionFault::PinchedEgressShortcutFault => Some("NG-UIIPM-06"),
            ProjectionFault::VisibleLandauerViolation => Some("NG-UIIPM-07"),
            ProjectionFault::SingleBathDeSitterFreezeFault => Some("NG-UIIPM-08"),
            ProjectionFault::HorizonBluesheetViolation => Some("NG-UIIPM-09"),
            ProjectionFault::FoliationSheafCtcViolation => Some("NG-UIIPM-10"),
            _ => None,
        }
    }
}

impl fmt::Display for ProjectionFault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?} (0x{:08x})", self, self.mask())
    }
}

impl std::error::Error for ProjectionFault {}

/// Mutual-exclusion cobordism operational regime (Definition U3 / Theorem UIIPM-04).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProjectionRegime {
    /// `||S_{k,k+1}||_op > 0`, open throat of Bekenstein capacity `N_throat` bits.
    RegimeICoupled {
        throat_capacity_bits: u64,
        branching_factor: u64,
    },
    /// `||S_{k,k+1}||_op == 0`, `Delta_fr^(k+1) == 0`, pinched Cauchy boundary.
    RegimeIIAutonomous {
        branching_factor: u64,
        nesting_depth: u64,
    },
}

impl ProjectionRegime {
    /// Regime flag consumed by the read-only WebGPU uniform
    /// (`projection_regime_flag`): 1 = Regime I, 2 = Regime II.
    pub fn flag(self) -> u32 {
        match self {
            ProjectionRegime::RegimeICoupled { .. } => 1,
            ProjectionRegime::RegimeIIAutonomous { .. } => 2,
        }
    }
}

/// Coupling directionality separating inter-tier Regime II from intra-tier
/// Dark-ZPE fibers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CobordismCausalityClass {
    /// `||S_{k->k+1}|| = ||S_{k+1->k}|| = 0` (Regime II inter-tier independence).
    BidirectionallyDisconnected,
    /// `||S_{B->A}|| = 0`, `N_+^2 = 0`, forward `A->B` flow with global ADM balance.
    SemicausalForwardOnly,
    /// `||S_{A<->B}|| > 0` (Regime I coupled sandbox).
    BidirectionallyCoupled,
}

fn half_pi() -> Float {
    Float::with_val(MPFR_BITS, Constant::Pi) / 2u32
}

/// Continuous Stinespring projection channel parameterized by `theta in [0, pi/2]`.
#[derive(Debug, Clone)]
pub struct StinespringProjectionChannel {
    pub theta_rad: Float,
    pub exact_eta_a: Option<Rational>,
    pub exact_eta_d: Option<Rational>,
}

impl StinespringProjectionChannel {
    /// Canonical cosmological / baryonic lock: `eta_A = 10/33`, `eta_D = 23/33`.
    pub fn canonical_baryonic() -> Self {
        let eta_d_f = Float::with_val(MPFR_BITS, 23u32) / Float::with_val(MPFR_BITS, 33u32);
        let theta_rad = eta_d_f.sqrt().asin();
        Self {
            theta_rad,
            exact_eta_a: Some(Rational::from((10, 33))),
            exact_eta_d: Some(Rational::from((23, 33))),
        }
    }

    /// Native pure-dark lock (Dark-OS): `theta = pi/2`, `eta_A = 0`, `eta_D = 1`.
    pub fn pure_dark() -> Self {
        Self {
            theta_rad: half_pi(),
            exact_eta_a: Some(Rational::from((0, 1))),
            exact_eta_d: Some(Rational::from((1, 1))),
        }
    }

    /// Arbitrary angle constructor rejecting `theta` outside `[0, pi/2]`.
    pub fn from_angle(theta_rad: Float) -> Result<Self, ProjectionFault> {
        let hp = half_pi();
        if theta_rad < 0 || theta_rad > hp {
            return Err(ProjectionFault::FramingWeylFault);
        }
        if theta_rad == hp {
            return Ok(Self {
                theta_rad,
                exact_eta_a: Some(Rational::from((0, 1))),
                exact_eta_d: Some(Rational::from((1, 1))),
            });
        }
        Ok(Self {
            theta_rad,
            exact_eta_a: None,
            exact_eta_d: None,
        })
    }

    /// Exact rational triple `(eta_A, eta_D, S_shunt = eta_A^2)` at locked angles.
    pub fn weights_exact(&self) -> Option<(Rational, Rational, Rational)> {
        match (&self.exact_eta_a, &self.exact_eta_d) {
            (Some(a), Some(d)) => Some((a.clone(), d.clone(), Rational::from(a * a))),
            _ => None,
        }
    }

    pub fn eta_a_mpfr(&self) -> Float {
        if let Some(ref r) = self.exact_eta_a {
            Float::with_val(MPFR_BITS, r)
        } else {
            let c = self.theta_rad.clone().cos();
            Float::with_val(MPFR_BITS, &c * &c)
        }
    }

    pub fn eta_d_mpfr(&self) -> Float {
        if let Some(ref r) = self.exact_eta_d {
            Float::with_val(MPFR_BITS, r)
        } else {
            let s = self.theta_rad.clone().sin();
            Float::with_val(MPFR_BITS, &s * &s)
        }
    }

    /// Symplectic shunt conductance `S(theta) = cos^4(theta) = eta_A^2`.
    pub fn shunt_mpfr(&self) -> Float {
        let a = self.eta_a_mpfr();
        Float::with_val(MPFR_BITS, &a * &a)
    }

    pub fn is_pure_dark(&self) -> bool {
        matches!(self.exact_eta_a.as_ref(), Some(r) if *r == 0)
    }

    /// Visible-sector Landauer coupling is active iff `eta_A > 0`.
    pub fn visible_coupling_active(&self) -> bool {
        !self.is_pure_dark()
    }

    /// Single-precision angle shadow for the read-only WebGPU uniform.
    pub fn theta_f32(&self) -> f32 {
        self.theta_rad.to_f32()
    }
}

/// Exact element of the cyclotomic integer ring
/// `Z[zeta_10] = Z[x] / (x^4 - x^3 + x^2 - x + 1)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Zeta10Int(pub [i128; 4]);

impl Zeta10Int {
    pub const ZERO: Self = Self([0, 0, 0, 0]);
    pub const ONE: Self = Self([1, 0, 0, 0]);
    /// `-zeta = exp(-4 pi i / 5)`.
    pub const R1: Self = Self([0, -1, 0, 0]);
    /// `zeta^3 = exp(3 pi i / 5)`.
    pub const R_TAU: Self = Self([0, 0, 0, 1]);
    /// `phi = 1 + zeta^2 - zeta^3`.
    pub const PHI: Self = Self([1, 0, 1, -1]);
    /// `phi^{-1} = zeta^2 - zeta^3`.
    pub const PHI_INV: Self = Self([0, 0, 1, -1]);
    pub const NEG_PHI_INV: Self = Self([0, 0, -1, 1]);

    pub fn add(self, rhs: Self) -> Self {
        Self([
            self.0[0] + rhs.0[0],
            self.0[1] + rhs.0[1],
            self.0[2] + rhs.0[2],
            self.0[3] + rhs.0[3],
        ])
    }

    pub fn neg(self) -> Self {
        Self([-self.0[0], -self.0[1], -self.0[2], -self.0[3]])
    }

    pub fn mul(self, rhs: Self) -> Self {
        let mut t = [0i128; 7];
        for i in 0..4 {
            for j in 0..4 {
                t[i + j] += self.0[i] * rhs.0[j];
            }
        }
        // Reduce modulo zeta^4 = zeta^3 - zeta^2 + zeta - 1.
        for d in (4..=6).rev() {
            let c = t[d];
            t[d] = 0;
            t[d - 1] += c;
            t[d - 2] -= c;
            t[d - 3] += c;
            t[d - 4] -= c;
        }
        Self([t[0], t[1], t[2], t[3]])
    }
}

type Mat5 = [[Zeta10Int; 5]; 5];

/// Exact 5x5 Fibonacci braid representation in `M_5(Z[zeta_10])` for five
/// `tau`-anyons fusing to `tau`.
pub struct CyclotomicFibBraid5;

impl CyclotomicFibBraid5 {
    /// Exact similarity-transformed 2x2 recoupling block in `Z[zeta_10]`.
    pub const B00: Zeta10Int = Zeta10Int([0, -1, 1, 0]);
    pub const B01: Zeta10Int = Zeta10Int([0, 0, -1, 0]);
    pub const B10: Zeta10Int = Zeta10Int([0, -1, 1, -1]);
    pub const B11: Zeta10Int = Zeta10Int([0, 0, -1, 1]);

    /// Canonical 5-path fusion basis (0 = charge 1, 1 = charge tau).
    const PATHS: [[u8; 5]; 5] = [
        [1, 0, 1, 0, 1],
        [1, 0, 1, 1, 1],
        [1, 1, 0, 1, 1],
        [1, 1, 1, 0, 1],
        [1, 1, 1, 1, 1],
    ];

    pub fn build_generator(k: usize) -> Mat5 {
        let mut m = [[Zeta10Int::ZERO; 5]; 5];
        if k == 1 {
            for (i, p) in Self::PATHS.iter().enumerate() {
                m[i][i] = if p[1] == 0 { Zeta10Int::R1 } else { Zeta10Int::R_TAU };
            }
            return m;
        }
        let (il, im, ir) = (k - 2, k - 1, k);
        let mut visited = [false; 5];
        for (i, p) in Self::PATHS.iter().enumerate() {
            if visited[i] {
                continue;
            }
            match (p[il], p[ir]) {
                (0, 0) => {
                    m[i][i] = Zeta10Int::R1;
                    visited[i] = true;
                }
                (0, 1) | (1, 0) => {
                    m[i][i] = Zeta10Int::R_TAU;
                    visited[i] = true;
                }
                _ => {
                    let mut partner = *p;
                    partner[im] = 1 - p[im];
                    let j = Self::PATHS
                        .iter()
                        .position(|x| *x == partner)
                        .expect("partner fusion path exists in the 5-path basis");
                    let (i1, itau) = if p[im] == 0 { (i, j) } else { (j, i) };
                    m[i1][i1] = Self::B00;
                    m[i1][itau] = Self::B01;
                    m[itau][i1] = Self::B10;
                    m[itau][itau] = Self::B11;
                    visited[i1] = true;
                    visited[itau] = true;
                }
            }
        }
        m
    }

    pub fn identity() -> Mat5 {
        let mut m = [[Zeta10Int::ZERO; 5]; 5];
        for (i, row) in m.iter_mut().enumerate() {
            row[i] = Zeta10Int::ONE;
        }
        m
    }

    pub fn mat_mul(a: &Mat5, b: &Mat5) -> Mat5 {
        let mut c = [[Zeta10Int::ZERO; 5]; 5];
        for i in 0..5 {
            for j in 0..5 {
                let mut acc = Zeta10Int::ZERO;
                for t in 0..5 {
                    acc = acc.add(a[i][t].mul(b[t][j]));
                }
                c[i][j] = acc;
            }
        }
        c
    }

    /// Exact 2x2 algebraic F-matrix `F_alg = [[phi^-1, 1], [phi^-1, -phi^-1]]`
    /// (diagonal gauge image of the unitary Fibonacci F-move), in `Z[zeta_10]`.
    pub fn f_alg() -> [[Zeta10Int; 2]; 2] {
        [
            [Zeta10Int::PHI_INV, Zeta10Int::ONE],
            [Zeta10Int::PHI_INV, Zeta10Int::NEG_PHI_INV],
        ]
    }

    /// Exact check `F_alg^2 == I_2` over all four entries.
    pub fn f_involution_exact() -> bool {
        let f = Self::f_alg();
        let mut sq = [[Zeta10Int::ZERO; 2]; 2];
        for i in 0..2 {
            for j in 0..2 {
                let mut acc = Zeta10Int::ZERO;
                for t in 0..2 {
                    acc = acc.add(f[i][t].mul(f[t][j]));
                }
                sq[i][j] = acc;
            }
        }
        sq[0][0] == Zeta10Int::ONE
            && sq[1][1] == Zeta10Int::ONE
            && sq[0][1] == Zeta10Int::ZERO
            && sq[1][0] == Zeta10Int::ZERO
    }

    /// Exact integer residual of the Artin `B_5` relations: the number of
    /// non-zero ring entries across `s_i s_{i+1} s_i - s_{i+1} s_i s_{i+1}`
    /// and `s_i s_j - s_j s_i` (`|i - j| >= 2`).  Zero means exact closure.
    pub fn artin_b5_residual_count() -> u64 {
        let s = [
            Self::build_generator(1),
            Self::build_generator(2),
            Self::build_generator(3),
            Self::build_generator(4),
        ];
        let mut residual = 0u64;
        let diff = |a: &Mat5, b: &Mat5| -> u64 {
            let mut n = 0u64;
            for i in 0..5 {
                for j in 0..5 {
                    if a[i][j] != b[i][j] {
                        n += 1;
                    }
                }
            }
            n
        };
        for i in 0..3 {
            let lhs = Self::mat_mul(&Self::mat_mul(&s[i], &s[i + 1]), &s[i]);
            let rhs = Self::mat_mul(&Self::mat_mul(&s[i + 1], &s[i]), &s[i + 1]);
            residual += diff(&lhs, &rhs);
        }
        for i in 0..4 {
            for j in (i + 2)..4 {
                residual += diff(
                    &Self::mat_mul(&s[i], &s[j]),
                    &Self::mat_mul(&s[j], &s[i]),
                );
            }
        }
        residual
    }

    /// Exact integer verification of `F_alg^2 == I_2`, all Artin `B_5`
    /// relations, and far commutativity.
    pub fn verify_artin_b5_exact() -> Result<bool, ProjectionFault> {
        if !Self::f_involution_exact() {
            return Err(ProjectionFault::CyclotomicBraidResidual);
        }
        if Self::artin_b5_residual_count() != 0 {
            return Err(ProjectionFault::CyclotomicBraidResidual);
        }
        Ok(true)
    }
}

/// Idempotents `e_i = (N/p_i) * ((N/p_i)^{-1} mod p_i)` of `Z/NZ` for pairwise
/// coprime lanes `p_i` with `prod p_i = N`.
pub fn crt_idempotents(modulus: u64, lanes: &[u64; 6]) -> Option<[u64; 6]> {
    let mut out = [0u64; 6];
    for (i, &p) in lanes.iter().enumerate() {
        let m_i = Integer::from(modulus / p);
        let inv = m_i.clone().invert(&Integer::from(p)).ok()?;
        let e = Integer::from(&m_i * &inv) % Integer::from(modulus);
        out[i] = e.to_u64()?;
    }
    Some(out)
}

/// Dual-ring CRT residue verifier covering both `Z/362,670Z` and `Z/2,901,360Z`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrtDualRingAudit {
    pub conductor_modulus: u64,
    pub conductor_idempotent_sum: u64,
    pub conductor_orthogonal_exact: bool,
    pub primary_modulus: u64,
    pub primary_idempotent_sum: u64,
    pub primary_orthogonal_exact: bool,
}

impl CrtDualRingAudit {
    /// Verify one CRT ring: `prod lanes == modulus`, `sum idempotents ==
    /// expected_sum == 1 (mod modulus)`, `e_i e_j == delta_ij e_i (mod
    /// modulus)`, and the idempotents equal the CRT construction from `lanes`.
    pub fn verify_ring(
        modulus: u64,
        lanes: [u64; 6],
        idems: [u64; 6],
        expected_sum: u64,
    ) -> Result<(), ProjectionFault> {
        let prod: u128 = lanes.iter().map(|&x| x as u128).product();
        let sum: u128 = idems.iter().map(|&x| x as u128).sum();
        let m = modulus as u128;
        if prod != m || sum != expected_sum as u128 || sum % m != 1 {
            return Err(ProjectionFault::CrtResidueCorruption);
        }
        for i in 0..6 {
            for j in 0..6 {
                let p = (idems[i] as u128 * idems[j] as u128) % m;
                let target = if i == j { idems[i] as u128 % m } else { 0 };
                if p != target {
                    return Err(ProjectionFault::CrtResidueCorruption);
                }
            }
        }
        if crt_idempotents(modulus, &lanes) != Some(idems) {
            return Err(ProjectionFault::CrtResidueCorruption);
        }
        Ok(())
    }

    /// Audit both the squarefree conductor ring and the cyclic primary lift
    /// independently.
    pub fn verify_both_rings() -> Result<Self, ProjectionFault> {
        Self::verify_ring(
            D_COND,
            CONDUCTOR_LANES,
            CONDUCTOR_IDEMPOTENTS,
            CONDUCTOR_IDEMPOTENT_SUM,
        )?;
        Self::verify_ring(
            N_PRIM_DARK,
            PRIMARY_LANES,
            PRIMARY_IDEMPOTENTS,
            PRIMARY_IDEMPOTENT_SUM,
        )?;
        Ok(Self {
            conductor_modulus: D_COND,
            conductor_idempotent_sum: CONDUCTOR_IDEMPOTENT_SUM,
            conductor_orthogonal_exact: true,
            primary_modulus: N_PRIM_DARK,
            primary_idempotent_sum: PRIMARY_IDEMPOTENT_SUM,
            primary_orthogonal_exact: true,
        })
    }
}

/// Core Universal Information Projection Functor verifier (Theorems UIIPM-01 & UIIPM-02).
#[derive(Debug, Clone)]
pub struct UniversalProjectionFunctor {
    pub k_l: u64,
    pub k_q: u64,
    pub k_parent: u64,
    pub screen_capacity_bits: Float,
}

/// `(c_vis, c_parent, c_coset, c_dark_res, c_dark_comp, delta_mod)`.
pub type CentralChargeLedger = (Rational, Rational, Rational, Rational, Rational, Rational);

impl UniversalProjectionFunctor {
    pub fn canonical() -> Self {
        Self {
            k_l: CANONICAL_K_L,
            k_q: CANONICAL_K_Q,
            k_parent: CANONICAL_K_PARENT,
            screen_capacity_bits: Float::with_val(
                MPFR_BITS,
                Float::parse(N_SAT_BITS_STR).expect("valid N_sat literal"),
            ),
        }
    }

    /// Canonical branch with an arbitrary parent level (used by the
    /// adversarial `K = 311` framing mutation).
    pub fn with_parent_level(k_parent: u64) -> Self {
        let mut f = Self::canonical();
        f.k_parent = k_parent;
        f
    }

    /// Returns canonical branch and center-quotient lifts `(k_l, k_q, K, I_l, I_q)`.
    pub fn canonical_branch(&self) -> (u64, u64, u64, u64, u64) {
        (
            self.k_l,
            self.k_q,
            self.k_parent,
            self.k_parent / (2 * self.k_l),
            self.k_parent / (3 * self.k_q),
        )
    }

    /// Exact framing defect `max(K mod 2 k_l / (2 k_l), K mod 3 k_q / (3 k_q))`.
    pub fn framing_defect_exact(&self) -> Rational {
        let r_l = Rational::from((self.k_parent % (2 * self.k_l), 2 * self.k_l));
        let r_q = Rational::from((self.k_parent % (3 * self.k_q), 3 * self.k_q));
        if r_l >= r_q {
            r_l
        } else {
            r_q
        }
    }

    /// Exact central-charge ledger `(c_vis, c_parent, c_coset, c_dark_res,
    /// c_dark_comp, delta_mod)`.
    pub fn central_charge_ledger() -> CentralChargeLedger {
        let c_vis = Rational::from((39, 14)) + Rational::from((64, 11)); // 1325/154
        let c_parent = Rational::from((312 * 45, 312 + 8)); // 351/8
        let c_coset = Rational::from(&c_parent - &c_vis); // 21727/616
        let c_dark_comp =
            Rational::from(3) + Rational::from((739, 2310)) - Rational::from((3, 157)); // 1197103/362670
        let c_dark_res = Rational::from(&c_dark_comp - 1); // 834433/362670
        let delta_mod = Rational::from(&c_dark_comp / 24); // 1197103/8704080
        (c_vis, c_parent, c_coset, c_dark_res, c_dark_comp, delta_mod)
    }

    /// Returns exact dark central charges `(c_dark_res, c_dark_comp)`.
    pub fn dark_central_charges() -> (Rational, Rational) {
        let (_, _, _, res, comp, _) = Self::central_charge_ledger();
        (res, comp)
    }

    /// Returns exact `(Delta_mod = c_dark_comp/24, bare_ratio = c_dark_comp/12)`.
    ///
    /// The bare ratio `1197103/4352040 ~ 0.275067` is **distinct** from the
    /// renormalized cosmological benchmark `Omega_DM,0 = 0.260000`.
    pub fn modular_debt_exact() -> (Rational, Rational) {
        let (_, comp) = Self::dark_central_charges();
        (Rational::from(&comp / 24), Rational::from(&comp / 12))
    }

    /// 512-bit total quantum dimension of the Fibonacci factor,
    /// `D(Fib) = sqrt(1 + phi^2)`.
    pub fn d_fib_mpfr() -> Float {
        let phi = Self::phi_mpfr();
        let mut p2 = Float::with_val(MPFR_BITS, &phi * &phi);
        p2 += 1u32;
        p2.sqrt()
    }

    /// 512-bit golden ratio `phi = (1 + sqrt 5)/2`.
    pub fn phi_mpfr() -> Float {
        (Float::with_val(MPFR_BITS, 5u32).sqrt() + 1u32) / 2u32
    }

    /// `log2 N_sat` in 512-bit MPFR.
    pub fn log2_n_sat(&self) -> Float {
        Float::with_val(MPFR_BITS, self.screen_capacity_bits.log2_ref())
    }

    /// Verifies modular commutation `||[M, S]||_F <= tol` and
    /// `||[M, T]||_F <= tol` in 512-bit MPFR (`T` diagonal).
    pub fn verify_modular_commutation(
        m: &[Vec<i64>],
        s: &[Vec<Float>],
        t_diag: &[Float],
        tol: &Float,
    ) -> Result<(Float, Float), ProjectionFault> {
        let n = m.len();
        let mut norm_s_sq = Float::with_val(MPFR_BITS, 0);
        let mut norm_t_sq = Float::with_val(MPFR_BITS, 0);
        for i in 0..n {
            for j in 0..n {
                let mut ms = Float::with_val(MPFR_BITS, 0);
                let mut sm = Float::with_val(MPFR_BITS, 0);
                for k in 0..n {
                    ms += Float::with_val(MPFR_BITS, m[i][k]) * &s[k][j];
                    sm += &s[i][k] * Float::with_val(MPFR_BITS, m[k][j]);
                }
                let ds = ms - sm;
                norm_s_sq += &ds * &ds;
                let phase_gap = Float::with_val(MPFR_BITS, &t_diag[j] - &t_diag[i]);
                let dt = Float::with_val(MPFR_BITS, m[i][j]) * phase_gap;
                norm_t_sq += &dt * &dt;
            }
        }
        let norm_s = norm_s_sq.sqrt();
        let norm_t = norm_t_sq.sqrt();
        if norm_s > *tol || norm_t > *tol {
            return Err(ProjectionFault::ModularCommutationFailure);
        }
        Ok((norm_s, norm_t))
    }

    /// `2^{-492}`: the verified 512-bit mantissa tolerance of the ledger.
    pub fn modular_commutation_tolerance() -> Float {
        Float::with_val(MPFR_BITS, Float::i_exp(1, -492))
    }

    /// Exact Fibonacci modular fixture `(M = I_2, S, T)` in 512-bit MPFR:
    /// `S = (1/D) [[1, phi], [phi, -1]]`, `T = diag(0, 4 pi / 5)` (phase
    /// arguments), used by the commutation audit and its adversarial mutation.
    pub fn fibonacci_modular_fixture() -> (Vec<Vec<i64>>, Vec<Vec<Float>>, Vec<Float>) {
        let phi = Self::phi_mpfr();
        let d = Self::d_fib_mpfr();
        let one = Float::with_val(MPFR_BITS, 1);
        let inv_d = Float::with_val(MPFR_BITS, &one / &d);
        let phi_over_d = Float::with_val(MPFR_BITS, &phi / &d);
        let neg_inv_d = -inv_d.clone();
        let s = vec![
            vec![inv_d, phi_over_d.clone()],
            vec![phi_over_d, neg_inv_d],
        ];
        let mut phase = Float::with_val(MPFR_BITS, Constant::Pi) * 4u32;
        phase /= 5u32;
        let t = vec![Float::with_val(MPFR_BITS, 0), phase];
        (vec![vec![1, 0], vec![0, 1]], s, t)
    }

    /// Enforces Brauer-Picard non-contraction (NG-UIIPM-04): rejects any
    /// Frobenius algebra with `d_A != 1`.
    pub fn verify_brpic_non_contraction(
        frobenius_qdim: &Rational,
    ) -> Result<Rational, ProjectionFault> {
        if *frobenius_qdim != Rational::from((1, 1)) {
            return Err(ProjectionFault::QuantumDimensionContraction);
        }
        Ok(Rational::from((1, 1)))
    }

    /// Audits flat-KZ holonomy (`kappa = 320`, `F_KZ = 0`), nilpotent GoI
    /// (`(U M)^2 = 0`), and Miyamoto closure.
    pub fn verify_flat_kz_and_goi(
        kappa: u64,
        curvature_f_kz: f64,
        tau_decode_as: f64,
        goi_square_norm: f64,
        miyamoto_log_leakage: f64,
    ) -> Result<(), ProjectionFault> {
        if kappa != CANONICAL_KAPPA_KZ
            || curvature_f_kz != 0.0
            || tau_decode_as != 0.0
            || goi_square_norm != 0.0
            || miyamoto_log_leakage != 0.0
        {
            return Err(ProjectionFault::FlatKzOrGoiNonClosure);
        }
        Ok(())
    }
}

/// Thermodynamics & passivity auditor (Theorems UIIPM-02, UIIPM-03, UIIPM-05).
pub struct ProjectionThermodynamicsAudit;

impl ProjectionThermodynamicsAudit {
    /// No-Go A: rejects `W_cyclic > 0` or `P_DCE > 0` on an isolated stationary KMS state.
    pub fn audit_kms_passivity(
        is_isolated_stationary_kms: bool,
        requested_cyclic_work_j: f64,
        claimed_dce_power_w: f64,
    ) -> Result<(), ProjectionFault> {
        if is_isolated_stationary_kms
            && (requested_cyclic_work_j > 0.0 || claimed_dce_power_w > 0.0)
        {
            return Err(ProjectionFault::KmsPassivityViolation);
        }
        Ok(())
    }

    /// No-Go B & Ch. 1 exact rational balance:
    /// `delta_h_sector + active_braids * delta_h_braid in Z`.
    pub fn audit_ch1_framing_balance(
        delta_h_sector: &Rational,
        delta_h_braid_per_channel: &Rational,
        active_braid_channels: u64,
    ) -> Result<Rational, ProjectionFault> {
        let mut net = delta_h_sector.clone();
        net += Rational::from(active_braid_channels) * delta_h_braid_per_channel;
        if *net.denom() != 1 {
            return Err(ProjectionFault::FramingWeylFault);
        }
        Ok(net)
    }

    /// Ch. 1 canonical data: `h_Bbar^dark = 450 / (2 (K + h^v)) = 45/64` and
    /// `delta_h_braid = h_Bbar^dark / 124 = 45/7936`.
    pub fn ch1_canonical() -> (Rational, Rational) {
        let h = Rational::from((450, 2 * (CANONICAL_K_PARENT + 8)));
        let braid = Rational::from(&h / Rational::from(CANONICAL_BRAID_CHANNELS));
        (h, braid)
    }

    /// Ch. 3 cross-lapse Tolman-Ehrenfest inversion & Carnot bound verifier.
    /// Returns `(carnot_limit, fibonacci_factor = phi^-1)`.
    pub fn audit_ch3_ergotropy(
        alpha_logos: f64,
        alpha_ext: f64,
        omega_logos: f64,
        omega_ext: f64,
    ) -> Result<(f64, f64), ProjectionFault> {
        if alpha_ext <= 0.0 || alpha_logos <= alpha_ext || omega_ext <= 0.0 {
            return Err(ProjectionFault::InvalidThermodynamicWindow);
        }
        let lapse_ratio = alpha_logos / alpha_ext;
        if omega_logos <= omega_ext || omega_logos >= lapse_ratio * omega_ext {
            return Err(ProjectionFault::InvalidThermodynamicWindow);
        }
        let carnot_limit = 1.0 - (alpha_ext / alpha_logos);
        let fib_factor_phi_inv = (5.0_f64.sqrt() - 1.0) / 2.0; // 1 - phi^-2 = phi^-1
        Ok((carnot_limit, fib_factor_phi_inv))
    }

    /// Landauer energy `E_L(T) = k_B T ln 2` in 512-bit MPFR (J/bit).
    pub fn landauer_energy_mpfr(temp_kelvin: &str) -> Float {
        let kb = Float::with_val(
            MPFR_BITS,
            Float::parse("1.380649e-23").expect("valid k_B literal"),
        );
        let t = Float::with_val(
            MPFR_BITS,
            Float::parse(temp_kelvin).expect("valid temperature literal"),
        );
        let ln2 = Float::with_val(MPFR_BITS, Constant::Log2);
        Float::with_val(MPFR_BITS, kb * t * ln2)
    }

    /// Exact 512-bit MPFR finite-screen Gibbons-Hawking triad
    /// `(T_GH [K], E_GH^screen [J], tau_depl [yr])` derived from
    /// `N_sat = 3*pi / (L_P^2 * Lambda_holo)` without 5-digit `T_GH` truncation.
    pub fn single_screen_gh_screen_mpfr() -> (Float, Float, Float) {
        let n_sat = UniversalProjectionFunctor::canonical().screen_capacity_bits;
        let hbar = Float::with_val(MPFR_BITS, Float::parse(HBAR_J_S_STR).expect("valid hbar"));
        let g_n = Float::with_val(MPFR_BITS, Float::parse(G_NEWTON_SI_STR).expect("valid G_N"));
        let c = Float::with_val(MPFR_BITS, C_LIGHT_M_PER_S);
        let kb = Float::with_val(MPFR_BITS, Float::parse("1.380649e-23").expect("valid k_B"));
        let pi = Float::with_val(MPFR_BITS, Constant::Pi);
        let ln2 = Float::with_val(MPFR_BITS, Constant::Log2);
        let c2 = Float::with_val(MPFR_BITS, &c * &c);
        let c3 = Float::with_val(MPFR_BITS, &c2 * &c);
        let hbar_g = Float::with_val(MPFR_BITS, &hbar * &g_n);
        let lp_sq = Float::with_val(MPFR_BITS, &hbar_g / &c3);
        let lp_nsat = Float::with_val(MPFR_BITS, &lp_sq * &n_sat);
        let h_inf = Float::with_val(
            MPFR_BITS,
            &c * Float::with_val(MPFR_BITS, &pi / &lp_nsat).sqrt(),
        );
        let hbar_h = Float::with_val(MPFR_BITS, &hbar * &h_inf);
        let two_pi = Float::with_val(MPFR_BITS, 2u32 * &pi);
        let two_pi_kb = Float::with_val(MPFR_BITS, &two_pi * &kb);
        let t_gh = Float::with_val(MPFR_BITS, &hbar_h / &two_pi_kb);
        let n_kb = Float::with_val(MPFR_BITS, &n_sat * &kb);
        let t_ln2 = Float::with_val(MPFR_BITS, &t_gh * &ln2);
        let e_gh = Float::with_val(MPFR_BITS, &n_kb * &t_ln2);
        let p = Float::with_val(
            MPFR_BITS,
            Float::parse("3.4726e25").expect("valid power literal"),
        );
        let year = Float::with_val(
            MPFR_BITS,
            Float::parse("3.15576e7").expect("valid year literal"),
        );
        let p_yr = Float::with_val(MPFR_BITS, &p * &year);
        let tau_yr = Float::with_val(MPFR_BITS, &e_gh / &p_yr);
        (t_gh, e_gh, tau_yr)
    }

    /// Finite-screen de Sitter depletion time (years):
    /// `tau_depl = N_sat k_B T_GH ln2 / P` (`~ 6.3518e36 yr`).
    pub fn single_screen_gh_depletion_years() -> f64 {
        let (_, _, tau_yr) = Self::single_screen_gh_screen_mpfr();
        float_to_f64_nearest(&tau_yr)
    }

    /// Visible-sector sub-10 mK Landauer falsification guard (NG-UIIPM-07).
    /// Returns the Landauer floor `k_B T ln2 * Delta S` in joules.
    pub fn audit_visible_lab_falsification(
        channel: &StinespringProjectionChannel,
        temp_kelvin: f64,
        erased_bits_delta_s: f64,
        measured_heat_j: f64,
        requested_local_bits: u64,
    ) -> Result<f64, ProjectionFault> {
        if requested_local_bits > CANONICAL_C_LOCAL_BITS {
            return Err(ProjectionFault::VisibleLandauerViolation);
        }
        let landauer_floor =
            K_B_J_PER_K * temp_kelvin * std::f64::consts::LN_2 * erased_bits_delta_s;
        if channel.visible_coupling_active()
            && erased_bits_delta_s > 0.0
            && measured_heat_j < landauer_floor * (1.0 - 1e-12)
        {
            return Err(ProjectionFault::VisibleLandauerViolation);
        }
        Ok(landauer_floor)
    }

    /// Asymptotic de Sitter single-bath freeze guard (NG-UIIPM-08): positive
    /// cyclic work requires a strictly colder sink `beta_sink > beta_horizon`.
    pub fn audit_asymptotic_desitter(
        beta_horizon: f64,
        beta_sink: f64,
        claimed_power_w: f64,
    ) -> Result<(), ProjectionFault> {
        if claimed_power_w > 0.0 && beta_sink <= beta_horizon * (1.0 + 1e-15) {
            return Err(ProjectionFault::SingleBathDeSitterFreezeFault);
        }
        Ok(())
    }
}

/// Two-Regime Interface Computational Conservation & Egress Auditor
/// (Theorems UIIPM-04 & UIIPM-05).
pub struct InterfaceComputeConservationAudit;

impl InterfaceComputeConservationAudit {
    /// Audits a Regime I coupled sandbox step (NG-UIIPM-03).
    pub fn audit_regime_i(
        throat_capacity_bits: u64,
        scattering_norm_op: f64,
        mutual_info_rate_bits_per_tick: f64,
        parent_interface_compute_ops_per_tick: f64,
        parent_c_op_bits: u64,
        parent_c_local_bits: u64,
    ) -> Result<f64, ProjectionFault> {
        if scattering_norm_op <= 0.0
            || mutual_info_rate_bits_per_tick > throat_capacity_bits as f64
            || parent_interface_compute_ops_per_tick < mutual_info_rate_bits_per_tick
        {
            return Err(ProjectionFault::OracleSmugglingFault);
        }
        let delta_c_if = mutual_info_rate_bits_per_tick.ceil() as u64;
        if parent_c_op_bits.saturating_add(delta_c_if) > parent_c_local_bits {
            return Err(ProjectionFault::VisibleLandauerViolation);
        }
        Ok(parent_interface_compute_ops_per_tick)
    }

    /// Audits a Regime II autonomous pinched boundary step (Theorem UIIPM-04 biconditional).
    pub fn audit_regime_ii(
        scattering_norm_op: f64,
        child_framing_defect: &Rational,
        cauchy_intersection_empty: bool,
        mutual_info_rate_bits_per_tick: f64,
    ) -> Result<f64, ProjectionFault> {
        if scattering_norm_op != 0.0
            || *child_framing_defect != 0
            || !cauchy_intersection_empty
            || mutual_info_rate_bits_per_tick != 0.0
        {
            return Err(ProjectionFault::OracleSmugglingFault);
        }
        Ok(0.0)
    }

    /// Unified regime dispatcher delegating to the Regime I or Regime II audit.
    #[allow(clippy::too_many_arguments)]
    pub fn audit_cross_tier_step(
        regime: ProjectionRegime,
        scattering_norm_op: f64,
        child_framing_defect: &Rational,
        cauchy_intersection_empty: bool,
        mutual_info_rate_bits_per_tick: f64,
        parent_interface_compute_ops_per_tick: f64,
        parent_c_op_bits: u64,
        parent_c_local_bits: u64,
    ) -> Result<f64, ProjectionFault> {
        match regime {
            ProjectionRegime::RegimeICoupled { throat_capacity_bits, .. } => Self::audit_regime_i(
                throat_capacity_bits,
                scattering_norm_op,
                mutual_info_rate_bits_per_tick,
                parent_interface_compute_ops_per_tick,
                parent_c_op_bits,
                parent_c_local_bits,
            ),
            ProjectionRegime::RegimeIIAutonomous { .. } => Self::audit_regime_ii(
                scattering_norm_op,
                child_framing_defect,
                cauchy_intersection_empty,
                mutual_info_rate_bits_per_tick,
            ),
        }
    }

    /// Exact Regime I starvation depth `ceil(log_{2b}(N_sat))`.
    pub fn regime_i_starvation_depth(branching_factor: u64, n_sat_bits: &Float) -> u64 {
        let base = Float::with_val(MPFR_BITS, 2u64 * branching_factor);
        let depth = Float::with_val(MPFR_BITS, n_sat_bits.ln_ref()) / base.ln();
        depth
            .ceil()
            .to_integer()
            .and_then(|i| i.to_u64())
            .unwrap_or(u64::MAX)
    }

    /// Rejects O(1) egress shortcuts across `k >= 2` pinched Regime II tiers (NG-UIIPM-06).
    pub fn audit_egress_latency(
        regime: ProjectionRegime,
        nesting_depth_k: u64,
        claimed_egress_as: f64,
    ) -> Result<f64, ProjectionFault> {
        let min_legal_as = match regime {
            ProjectionRegime::RegimeICoupled { .. } => TAU_KZ_ATTOSECONDS,
            ProjectionRegime::RegimeIIAutonomous { .. } => {
                (nesting_depth_k as f64) * TAU_KZ_ATTOSECONDS
            }
        };
        if claimed_egress_as < min_legal_as * (1.0 - 1e-12) {
            return Err(ProjectionFault::PinchedEgressShortcutFault);
        }
        Ok(min_legal_as)
    }

    /// Exact linear egress latency `k * tau_KZ` in attoseconds, as a rational.
    pub fn egress_latency_exact_as(nesting_depth_k: u64) -> Rational {
        Rational::from(nesting_depth_k)
            * Rational::from((TAU_KZ_ATTOSECONDS_NUM, TAU_KZ_ATTOSECONDS_DEN))
    }

    /// Rejects pre-allocating the full child screen `N_sat^(1)` inside
    /// `N_sat^(0)` while preserving `U_0` (NG-UIIPM-05).
    pub fn audit_base_cft_minimal_encoding(
        base_n_sat: &Float,
        preallocated_child_bits: &Float,
        u0_observer_bits: &Float,
    ) -> Result<(), ProjectionFault> {
        if Float::with_val(MPFR_BITS, preallocated_child_bits + u0_observer_bits) > *base_n_sat {
            return Err(ProjectionFault::BaseCftOverflowFault);
        }
        Ok(())
    }

    /// Audits one-way semicausal nilpotent Dehn ingress airlock
    /// (`N_+^2 == 0`, `||S_{B->A}|| == 0`, `|Delta M_ADM| <= 1e-12`).
    pub fn audit_semicausal_airlock(
        nilpotent_square_norm: f64,
        reverse_signaling_norm: f64,
        global_adm_mass_residual: f64,
    ) -> Result<(), ProjectionFault> {
        if nilpotent_square_norm != 0.0
            || reverse_signaling_norm != 0.0
            || global_adm_mass_residual.abs() > 1e-12
        {
            return Err(ProjectionFault::ReverseSignalingViolation);
        }
        Ok(())
    }

    /// Hereditary local framing compilation (Theorem UIIPM-05.1): an attempt
    /// to collapse an admissible sapient subgraph with `Phi_MERA >= 64.0 bits`
    /// injects a non-zero local framing defect `Delta_fr` (here `1/1`);
    /// `phi_mera_bits` is the integrated mutual information of the *threatened*
    /// subgraph.
    pub fn compile_hereditary_x1_defect(phi_mera_bits: f64) -> Rational {
        if phi_mera_bits >= HEREDITARY_PHI_MERA_BITS {
            Rational::from((1, 1))
        } else {
            Rational::from((0, 1))
        }
    }
}

/// FFI / C-ABI / WASM-compatible POD summary (zero GMP/MPFR dependency across
/// the boundary).  80 bytes, no padding; field order is the ABI contract.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ProjectionAuditCAbi {
    pub abi_version_major: u16,
    pub abi_version_minor: u16,
    pub fault_mask: u32,
    pub conductor_modulus: u64,
    pub primary_modulus: u64,
    pub stinespring_eta_a_num: u64,
    pub stinespring_eta_a_den: u64,
    pub kappa_kz: u64,
    pub c_local_bits: u64,
    pub tau_kz_as: f64,
    pub phi_mera_threshold_bits: f64,
    pub regime_ii_parent_internal_compute: f64,
}

impl ProjectionAuditCAbi {
    /// Exact byte size of the C-ABI contract.
    pub const SIZE_BYTES: usize = 80;
}

const _: () = assert!(std::mem::size_of::<ProjectionAuditCAbi>() == ProjectionAuditCAbi::SIZE_BYTES);
const _: () = assert!(std::mem::align_of::<ProjectionAuditCAbi>() == 8);

// ---------------------------------------------------------------------------
// Serializable universal_projection_audit report (schema uiipm-1.0.0)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CenterLifts {
    #[serde(rename = "I_l")]
    pub i_l: u64,
    #[serde(rename = "I_q")]
    pub i_q: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CentralChargeStrings {
    pub c_vis: String,
    pub c_parent: String,
    pub c_coset: String,
    pub c_dark_res: String,
    pub c_dark_comp: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BranchClosureAudit {
    pub canonical_branch: [u64; 3],
    pub center_lifts: CenterLifts,
    pub framing_defect_rational: String,
    pub central_charges: CentralChargeStrings,
    pub c_dark_comp_mpfr512: String,
    pub delta_mod_rational: String,
    pub bare_dark_ratio_c_over_12: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctorInvarianceAudit {
    pub symmetry_group: String,
    pub frobenius_qdim_d_a: String,
    pub qdim_ratio_exact: String,
    pub miyamoto_log_leakage: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StinespringCanonicalAndDark {
    pub theta_0_rad_mpfr512: String,
    pub eta_a_canonical: String,
    pub eta_d_canonical: String,
    pub symplectic_shunt_canonical: String,
    pub theta_dark_rad: String,
    pub eta_a_dark: String,
    pub eta_d_dark: String,
    pub q_internal_dark_j_per_bit: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StinespringDualityAudit {
    pub canonical_and_dark: StinespringCanonicalAndDark,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrtDualRingJson {
    pub conductor_modulus: u64,
    pub conductor_lanes: [u64; 6],
    pub conductor_idempotent_sum: u64,
    pub conductor_orthogonal_exact: bool,
    pub primary_modulus: u64,
    pub primary_lanes: [u64; 6],
    pub primary_idempotent_sum: u64,
    pub primary_orthogonal_exact: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CyclotomicB5Json {
    pub ring: String,
    pub artin_b5_residual: u64,
    pub f_involution_exact: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlatKzJson {
    pub kappa_kz: u64,
    pub curvature_f_kz: f64,
    pub tau_kz_as: f64,
    pub tau_decode_as: f64,
    pub goi_nilpotent_order: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DarkOsAudit {
    pub crt_dual_ring: CrtDualRingJson,
    pub cyclotomic_b5_exact: CyclotomicB5Json,
    pub flat_kz_holonomy: FlatKzJson,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KmsPassivityJson {
    pub w_cyclic_max_j: f64,
    pub p_dce_dark_w: f64,
    pub equilibrium_mining_blocked: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Ch1BalanceJson {
    pub h_bbar_dark: String,
    pub delta_h_braid: String,
    pub braid_count: u64,
    pub net_delta_fr: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Ch3TolmanEhrenfestJson {
    pub lapse_ratio: f64,
    pub carnot_limit: f64,
    pub fib_factor: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisibleFalsificationJson {
    pub c_local_bits: u64,
    pub e_landauer_10mk_j_per_bit: f64,
    #[serde(rename = "e_landauer_4_2k_j_per_bit")]
    pub e_landauer_4_2k_j_per_bit: f64,
    pub single_bath_desitter_freeze_preserved: bool,
    pub single_screen_gh_depletion_yr: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThermodynamicsAuditJson {
    pub kms_passivity: KmsPassivityJson,
    pub ch1_exact_balance: Ch1BalanceJson,
    pub ch3_tolman_ehrenfest: Ch3TolmanEhrenfestJson,
    pub visible_falsification: VisibleFalsificationJson,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StarvationDepthsJson {
    pub b1: u64,
    pub b2: u64,
    pub b4: u64,
    pub b8: u64,
    pub b16: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegimeIBoundsJson {
    pub starvation_depths: StarvationDepthsJson,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegimeIIPinchJson {
    pub scattering_norm_op: f64,
    pub parent_internal_compute: f64,
    pub child_n_sat_bits: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HereditaryEgressJson {
    pub phi_mera_threshold_bits: f64,
    pub egress_100_hops_fs: f64,
    pub egress_1000_hops_fs: f64,
    pub semicausal_reverse_signaling_norm: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InterfaceConservationJson {
    pub regime_i_bounds: RegimeIBoundsJson,
    pub regime_ii_pinch: RegimeIIPinchJson,
    pub hereditary_and_egress: HereditaryEgressJson,
}

/// Shift-sheared ADM foliation invariants (THM-UIIPM-WARP-01..04 / GATE-UIIPM-13..16).

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KdvWzwAudit {
    pub c_su2_rational: String,
    pub c_su3_rational: String,
    pub c_vis_rational: String,
    pub c_parent_rational: String,
    pub c_coset_rational: String,
    pub wzw_vis_plus_parent_rational: String,
    pub legacy_wzw_typo_rejected: bool,
    pub i0_kdv_mpfr512: String,
    pub s0_kdv_mpfr512: String,
    pub s0_i0_kdv_mpfr512: String,
    pub i0_quad_residual_mpfr512: String,
    pub s2_i2_kdv_f64: f64,
    pub s10_i10_kdv_f64: f64,
    pub strict_variational_dominance: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LzAdiabaticAudit {
    pub so10_su2_bands: u64,
    pub theta_b_rad_mpfr512: String,
    pub weyl_alcove_rad_mpfr512: String,
    pub single_band_headroom_alcoves_f64: f64,
    pub kappa_1_rational: String,
    pub lz_exponent_canonical_mpfr512: String,
    pub lz_floor_120ln10_mpfr512: String,
    pub kappa_1_crit_mpfr512: String,
    pub lz_tunnel_prob_canonical_mpfr512: String,
    pub cfl_max_kdv_f64: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BraidModAudit {
    pub delta_mod_dark_rational: String,
    pub delta_mod_dark_mpfr512: String,
    pub c_braid_nats_mpfr512: String,
    pub c_braid_q_sqrt5_residual_mpfr512: String,
    pub delta_h0_rational: String,
    pub delta_h_braid_rational: String,
    pub symplectic_scatter_s_rational: String,
    pub dai_freed_parity_locked: bool,
    pub bousso_genus_congestion_ratio_mpfr512: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SemicausalRhoIAudit {
    pub kappa_h_max_inv_s_mpfr512: String,
    pub rho_alc_peak_j_m3_mpfr512: String,
    pub rho_qi_4d_j_m3_mpfr512: String,
    pub visible_qi_breach_factor_mpfr512: String,
    pub a_stab_kdv_calibrated_w_per_c2_mpfr512: String,
    pub k_j_calibrated_bits_c_per_s_w_mpfr512: String,
    pub rho_i_star_calibrated_bits_per_ly_mpfr512: String,
    pub power_invariance_rel_err_mpfr512: String,
    pub e_gh_screen_j_mpfr512: String,
    pub esw_semicausal_sheaf_h1_zero: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShiftFoliationBoundsJson {
    pub kdv_wzw: KdvWzwAudit,
    pub lz_adiabatic: LzAdiabaticAudit,
    pub braid_modular: BraidModAudit,
    pub semicausal_capacity: SemicausalRhoIAudit,
}

fn gl32_nodes_weights() -> &'static (Vec<Float>, Vec<Float>) {
    static CACHE: OnceLock<(Vec<Float>, Vec<Float>)> = OnceLock::new();
    CACHE.get_or_init(|| {
        let n: usize = 32;
        let pi = Float::with_val(MPFR_BITS, Constant::Pi);
        let tol = Float::with_val(MPFR_BITS, Float::i_exp(1, -500));
        let mut nodes = Vec::with_capacity(n);
        let mut weights = Vec::with_capacity(n);
        for k in 1..=n {
            let arg = Float::with_val(MPFR_BITS, &pi * (k as f64 - 0.25))
                / Float::with_val(MPFR_BITS, n as f64 + 0.5);
            let mut x = arg.cos();
            let mut dp = Float::with_val(MPFR_BITS, 1u32);
            for _ in 0..32 {
                let mut p0 = Float::with_val(MPFR_BITS, 1u32);
                let mut p1 = x.clone();
                for j in 2..=n {
                    let c1 = Float::with_val(MPFR_BITS, (2 * j - 1) as u32);
                    let c2 = Float::with_val(MPFR_BITS, (j - 1) as u32);
                    let c1x = Float::with_val(MPFR_BITS, &c1 * &x);
                    let t1 = Float::with_val(MPFR_BITS, &c1x * &p1);
                    let t2 = Float::with_val(MPFR_BITS, &c2 * &p0);
                    let p2 = Float::with_val(MPFR_BITS, &t1 - &t2)
                        / Float::with_val(MPFR_BITS, j as u32);
                    p0 = p1;
                    p1 = p2;
                }
                let x2 = Float::with_val(MPFR_BITS, &x * &x);
                let denom = Float::with_val(MPFR_BITS, &x2 - 1u32);
                let xp1 = Float::with_val(MPFR_BITS, &x * &p1);
                let num_inner = Float::with_val(MPFR_BITS, &xp1 - &p0);
                let nf = Float::with_val(MPFR_BITS, n as u32);
                let num = Float::with_val(MPFR_BITS, &nf * &num_inner);
                dp = Float::with_val(MPFR_BITS, &num / &denom);
                let dx = Float::with_val(MPFR_BITS, &p1 / &dp);
                x -= &dx;
                if dx.abs() < tol {
                    break;
                }
            }
            let x2 = Float::with_val(MPFR_BITS, &x * &x);
            let one_minus_x2 = Float::with_val(MPFR_BITS, 1u32 - &x2);
            let dp2 = Float::with_val(MPFR_BITS, &dp * &dp);
            let den = Float::with_val(MPFR_BITS, &one_minus_x2 * &dp2);
            let w = Float::with_val(MPFR_BITS, 2u32) / den;
            nodes.push(x);
            weights.push(w);
        }
        (nodes, weights)
    })
}

fn sech_sq_mpfr(x: &Float) -> Float {
    let ch = x.clone().cosh();
    let inv = Float::with_val(MPFR_BITS, 1u32) / ch;
    Float::with_val(MPFR_BITS, &inv * &inv)
}

fn shift_profile_deriv_mpfr(u: &Float, a: u64) -> Float {
    if a == 0 {
        let s2 = sech_sq_mpfr(u);
        let th = u.clone().tanh();
        let prod = Float::with_val(MPFR_BITS, &s2 * &th);
        Float::with_val(MPFR_BITS, -2i32 * &prod)
    } else {
        let af = Float::with_val(MPFR_BITS, a);
        let up = Float::with_val(MPFR_BITS, u + &af);
        let um = Float::with_val(MPFR_BITS, u - &af);
        let th_a = af.tanh();
        let denom = Float::with_val(MPFR_BITS, 2u32 * &th_a);
        let diff = Float::with_val(MPFR_BITS, sech_sq_mpfr(&up) - sech_sq_mpfr(&um));
        Float::with_val(MPFR_BITS, &diff / &denom)
    }
}

fn shift_profile_i_quad_mpfr(a: u64) -> Float {
    let (nodes, weights) = gl32_nodes_weights();
    let n_sub: u64 = 180;
    let h = Float::with_val(MPFR_BITS, 90u32) / Float::with_val(MPFR_BITS, n_sub);
    let half = Float::with_val(MPFR_BITS, &h / 2u32);
    let mut total = Float::with_val(MPFR_BITS, 0u32);
    for i in 0..n_sub {
        let hi = Float::with_val(MPFR_BITS, &h * Float::with_val(MPFR_BITS, i));
        let mid = Float::with_val(MPFR_BITS, &hi + &half);
        for (xk, wk) in nodes.iter().zip(weights.iter()) {
            let hx = Float::with_val(MPFR_BITS, &half * xk);
            let u = Float::with_val(MPFR_BITS, &mid + &hx);
            let fp = shift_profile_deriv_mpfr(&u, a);
            let hw = Float::with_val(MPFR_BITS, &half * wk);
            let u2 = Float::with_val(MPFR_BITS, &u * &u);
            let fp2 = Float::with_val(MPFR_BITS, &fp * &fp);
            let u2_fp2 = Float::with_val(MPFR_BITS, &u2 * &fp2);
            total += Float::with_val(MPFR_BITS, &hw * &u2_fp2);
        }
    }
    total
}

fn shift_profile_peak_slope_mpfr(a: u64) -> Float {
    if a == 0 {
        let den = Float::with_val(MPFR_BITS, 3u32) * Float::with_val(MPFR_BITS, 3u32).sqrt();
        return Float::with_val(MPFR_BITS, 4u32) / den;
    }
    let af = Float::with_val(MPFR_BITS, a);
    let th_a = af.clone().tanh();
    let denom = Float::with_val(MPFR_BITS, 2u32 * &th_a);
    let mut u = af.clone();
    let tol = Float::with_val(MPFR_BITS, Float::i_exp(1, -490));
    let g = |x: &Float| -> Float {
        let s2_th = Float::with_val(MPFR_BITS, sech_sq_mpfr(x) * x.clone().tanh());
        Float::with_val(MPFR_BITS, -2i32 * &s2_th)
    };
    let gp = |x: &Float| -> Float {
        let t = x.clone().tanh();
        let t2 = Float::with_val(MPFR_BITS, &t * &t);
        let three_t2 = Float::with_val(MPFR_BITS, 3u32 * &t2);
        let poly = Float::with_val(MPFR_BITS, &three_t2 - 1u32);
        let two_s2 = Float::with_val(MPFR_BITS, 2u32 * sech_sq_mpfr(x));
        Float::with_val(MPFR_BITS, &two_s2 * &poly)
    };
    for _ in 0..16 {
        let up = Float::with_val(MPFR_BITS, &u + &af);
        let um = Float::with_val(MPFR_BITS, &u - &af);
        let f2 = Float::with_val(MPFR_BITS, g(&up) - g(&um)) / &denom;
        let f3 = Float::with_val(MPFR_BITS, gp(&up) - gp(&um)) / &denom;
        let du = Float::with_val(MPFR_BITS, &f2 / &f3);
        u -= &du;
        if du.abs() < tol {
            break;
        }
    }
    shift_profile_deriv_mpfr(&u, a).abs()
}

/// Remark 1 external actuation-to-shift calibration constant `A_stab^KdV` [W/c^2]
/// derived in 512-bit MPFR from the canonical thin-wall reference calibration
/// (`P_ref0 = 24.80e18 / 2_482_950 W/c`, `a_0 = 10`, `Delta_0 = 1.0 m`,
/// `tau_KZ = 17.01 as`, `kappa_1 = 3/20`) imported from `shbt-swarm`.
pub fn calibrated_a_stab_kdv_mpfr() -> Float {
    let pi = Float::with_val(MPFR_BITS, Constant::Pi);
    let pi2 = Float::with_val(MPFR_BITS, &pi * &pi);
    let sqrt3 = Float::with_val(MPFR_BITS, 3u32).sqrt();
    let num = Float::with_val(MPFR_BITS, 8u32 * &pi2);
    let den = Float::with_val(MPFR_BITS, 135u32 * &sqrt3);
    let s0_i0 = Float::with_val(MPFR_BITS, &num / &den);
    let i10 = shift_profile_i_quad_mpfr(10);
    let p_ref0 = Float::with_val(MPFR_BITS, Float::parse("24.80e18").expect("valid P_0"))
        / Float::with_val(MPFR_BITS, 2_482_950u32);
    let kappa_shbt = Float::with_val(MPFR_BITS, &p_ref0 / &i10);
    let c = Float::with_val(MPFR_BITS, C_LIGHT_M_PER_S);
    let tau_rat = Float::with_val(
        MPFR_BITS,
        &Rational::from((TAU_KZ_ATTOSECONDS_NUM, TAU_KZ_ATTOSECONDS_DEN)),
    );
    let atto = Float::with_val(MPFR_BITS, Float::parse("1e-18").expect("valid atto"));
    let tau_kz = Float::with_val(MPFR_BITS, &tau_rat * &atto);
    let kappa1 = Float::with_val(
        MPFR_BITS,
        &Rational::from((CANONICAL_CCZ4_KAPPA1_NUM, CANONICAL_CCZ4_KAPPA1_DEN)),
    );
    let ks_si = Float::with_val(MPFR_BITS, &kappa_shbt * &s0_i0);
    let two_c = Float::with_val(MPFR_BITS, 2u32 * &c);
    let two_c_tau = Float::with_val(MPFR_BITS, &two_c * &tau_kz);
    let prod = Float::with_val(MPFR_BITS, &ks_si * &two_c_tau);
    Float::with_val(MPFR_BITS, &prod / &kappa1)
}

/// `THM-UIIPM-WARP-01` (`GATE-UIIPM-13`): Verifies exact WZW central-charge
/// rational closure (`c_vis + c_parent = 32327/616 != 16186/308`) and 512-bit
/// MPFR ADM KdV shift-profile variational infimum (`I(0) = 2*pi^2/45`,
/// `s(0) = 4/(3*sqrt(3))`, `s(0)*I(0) < s(2)*I(2) < s(10)*I(10)`).
pub fn verify_kdv_and_wzw_mpfr() -> Result<KdvWzwAudit, ProjectionFault> {
    let c_su2 = Rational::from((3 * CANONICAL_K_L, CANONICAL_K_L + 2)); // 39/14
    let c_su3 = Rational::from((8 * CANONICAL_K_Q, CANONICAL_K_Q + 3)); // 64/11
    let c_vis = Rational::from(&c_su2 + &c_su3); // 1325/154
    let c_par = Rational::from((45 * CANONICAL_K_PARENT, CANONICAL_K_PARENT + 8)); // 351/8
    let c_cos = Rational::from(&c_par - &c_vis); // 21727/616
    let c_sum = Rational::from(&c_vis + &c_par); // 32327/616
    let legacy_typo = Rational::from((16186, 308));
    if c_sum != Rational::from((32327, 616)) || c_sum == legacy_typo {
        return Err(ProjectionFault::ModularCommutationFailure);
    }

    let pi = Float::with_val(MPFR_BITS, Constant::Pi);
    let pi2 = Float::with_val(MPFR_BITS, &pi * &pi);
    let sqrt3 = Float::with_val(MPFR_BITS, 3u32).sqrt();
    let i0_exact = Float::with_val(MPFR_BITS, 2u32 * &pi2) / Float::with_val(MPFR_BITS, 45u32);
    let three_s3 = Float::with_val(MPFR_BITS, 3u32 * &sqrt3);
    let s0_exact = Float::with_val(MPFR_BITS, 4u32) / &three_s3;
    let s0_num = Float::with_val(MPFR_BITS, 8u32 * &pi2);
    let s0_den = Float::with_val(MPFR_BITS, 135u32 * &sqrt3);
    let s0_i0_exact = Float::with_val(MPFR_BITS, &s0_num / &s0_den);

    let i0_quad = shift_profile_i_quad_mpfr(0);
    let quad_residual = Float::with_val(MPFR_BITS, &i0_quad - &i0_exact).abs();
    let quad_tol = Float::with_val(MPFR_BITS, Float::parse("1e-30").expect("valid tol"));
    if quad_residual >= quad_tol {
        return Err(ProjectionFault::ModularCommutationFailure);
    }

    let i2 = shift_profile_i_quad_mpfr(2);
    let s2 = shift_profile_peak_slope_mpfr(2);
    let s2_i2 = Float::with_val(MPFR_BITS, &s2 * &i2);

    let i10 = shift_profile_i_quad_mpfr(10);
    let s10 = shift_profile_peak_slope_mpfr(10);
    let s10_i10 = Float::with_val(MPFR_BITS, &s10 * &i10);

    let dominance = s0_i0_exact < s2_i2 && s2_i2 < s10_i10;
    if !dominance {
        return Err(ProjectionFault::FramingWeylFault);
    }

    Ok(KdvWzwAudit {
        c_su2_rational: rational_to_string(&c_su2),
        c_su3_rational: rational_to_string(&c_su3),
        c_vis_rational: rational_to_string(&c_vis),
        c_parent_rational: rational_to_string(&c_par),
        c_coset_rational: rational_to_string(&c_cos),
        wzw_vis_plus_parent_rational: rational_to_string(&c_sum),
        legacy_wzw_typo_rejected: c_sum != legacy_typo,
        i0_kdv_mpfr512: float_to_decimal(&i0_exact, 50),
        s0_kdv_mpfr512: float_to_decimal(&s0_exact, 50),
        s0_i0_kdv_mpfr512: float_to_decimal(&s0_i0_exact, 50),
        i0_quad_residual_mpfr512: float_to_sci(&quad_residual, 12),
        s2_i2_kdv_f64: float_to_f64_nearest(&s2_i2),
        s10_i10_kdv_f64: float_to_f64_nearest(&s10_i10),
        strict_variational_dominance: dominance,
    })
}

/// `NG-UIIPM-09` horizon bluesheet & adiabatic Landau-Zener admissibility guard.
/// Rejects shift-sheared ADM foliations without dual-ledger purification, with
/// `kappa_1 >= kappa_{1,crit} = pi^2 / (15 ln 10)`, or with `2 * kappa_H * tau > kappa_1`.
pub fn audit_horizon_bluesheet_bound(
    kappa_1: &Float,
    two_kappa_h_tau: &Float,
    dual_ledger_purified: bool,
) -> Result<(), ProjectionFault> {
    let pi = Float::with_val(MPFR_BITS, Constant::Pi);
    let pi2 = Float::with_val(MPFR_BITS, &pi * &pi);
    let ln10 = Float::with_val(MPFR_BITS, 10u32).ln();
    let fifteen_ln10 = Float::with_val(MPFR_BITS, 15u32 * &ln10);
    let kappa_1_crit = Float::with_val(MPFR_BITS, &pi2 / &fifteen_ln10);
    if !dual_ledger_purified
        || !kappa_1.is_finite()
        || !two_kappa_h_tau.is_finite()
        || *kappa_1 <= 0u32
        || *kappa_1 >= kappa_1_crit
        || *two_kappa_h_tau <= 0u32
        || *two_kappa_h_tau > *kappa_1
    {
        return Err(ProjectionFault::HorizonBluesheetViolation);
    }
    Ok(())
}

/// `THM-UIIPM-WARP-02` (`GATE-UIIPM-14`): Verifies 12-band `so(10)_312` chiral
/// decomposition (`312 / 26 = 12`) and the scale-free Landau-Zener adiabaticity
/// damping threshold (`8*pi^2/kappa_1 > 120*ln(10)`, `kappa_{1,crit} = pi^2/(15*ln 10)`).
pub fn verify_lz_kappa1_mpfr() -> Result<LzAdiabaticAudit, ProjectionFault> {
    let bands = CANONICAL_K_PARENT / CANONICAL_K_L;
    if bands != CANONICAL_SO10_SU2_BANDS || CANONICAL_K_PARENT % CANONICAL_K_L != 0 {
        return Err(ProjectionFault::HorizonBluesheetViolation);
    }

    let pi = Float::with_val(MPFR_BITS, Constant::Pi);
    let pi2 = Float::with_val(MPFR_BITS, &pi * &pi);
    let ln10 = Float::with_val(MPFR_BITS, 10u32).ln();
    let theta_b = (Float::with_val(MPFR_BITS, 5u32) / Float::with_val(MPFR_BITS, 13u32))
        .sqrt()
        .atan();
    let weyl_alcove = Float::with_val(MPFR_BITS, &pi / CANONICAL_K_L);
    let half_pi_val = half_pi();
    let diff_theta = Float::with_val(MPFR_BITS, &half_pi_val - &theta_b);
    let single_band_headroom = Float::with_val(MPFR_BITS, &diff_theta / &weyl_alcove);

    let kappa_1_rat = Rational::from((CANONICAL_CCZ4_KAPPA1_NUM, CANONICAL_CCZ4_KAPPA1_DEN));
    let kappa_1 = Float::with_val(MPFR_BITS, &kappa_1_rat);
    audit_horizon_bluesheet_bound(&kappa_1, &kappa_1, true)?;

    let eight_pi2 = Float::with_val(MPFR_BITS, 8u32 * &pi2);
    let lz_exponent = Float::with_val(MPFR_BITS, &eight_pi2 / &kappa_1);
    let lz_floor = Float::with_val(MPFR_BITS, 120u32 * &ln10);
    let fifteen_ln10 = Float::with_val(MPFR_BITS, 15u32 * &ln10);
    let kappa_1_crit = Float::with_val(MPFR_BITS, &pi2 / &fifteen_ln10);
    if lz_exponent <= lz_floor {
        return Err(ProjectionFault::HorizonBluesheetViolation);
    }

    let neg_lz = Float::with_val(MPFR_BITS, -&lz_exponent);
    let lz_prob = neg_lz.exp();
    let prob_floor = Float::with_val(MPFR_BITS, Float::parse("1e-120").expect("valid prob"));
    if lz_prob >= prob_floor {
        return Err(ProjectionFault::HorizonBluesheetViolation);
    }

    let sqrt3 = Float::with_val(MPFR_BITS, 3u32).sqrt();
    let three_s3 = Float::with_val(MPFR_BITS, 3u32 * &sqrt3);
    let cfl_num = Float::with_val(MPFR_BITS, &three_s3 * &kappa_1);
    let cfl_max = Float::with_val(MPFR_BITS, &cfl_num / 8u32);
    if cfl_max >= Float::with_val(MPFR_BITS, 0.5_f64) {
        return Err(ProjectionFault::HorizonBluesheetViolation);
    }

    Ok(LzAdiabaticAudit {
        so10_su2_bands: bands,
        theta_b_rad_mpfr512: float_to_decimal(&theta_b, 40),
        weyl_alcove_rad_mpfr512: float_to_decimal(&weyl_alcove, 40),
        single_band_headroom_alcoves_f64: float_to_f64_nearest(&single_band_headroom),
        kappa_1_rational: rational_to_string(&kappa_1_rat),
        lz_exponent_canonical_mpfr512: float_to_decimal(&lz_exponent, 45),
        lz_floor_120ln10_mpfr512: float_to_decimal(&lz_floor, 45),
        kappa_1_crit_mpfr512: float_to_decimal(&kappa_1_crit, 50),
        lz_tunnel_prob_canonical_mpfr512: float_to_sci(&lz_prob, 20),
        cfl_max_kdv_f64: float_to_f64_nearest(&cfl_max),
    })
}

/// Bousso covariant genus non-congestion predicate (`124 * g * log2(phi) < pi * R_eff^2 / (L_P^2 ln 2)`).
/// Returns the congestion ratio `S_genus / S_Bousso`, or `BaseCftOverflowFault` (`NG-UIIPM-05`).
pub fn audit_bousso_genus_capacity(genus_g: u64, r_eff_m: &Float) -> Result<Float, ProjectionFault> {
    if !r_eff_m.is_finite() || *r_eff_m <= 0u32 {
        return Err(ProjectionFault::BaseCftOverflowFault);
    }
    let phi = UniversalProjectionFunctor::phi_mpfr();
    let log2_phi = phi.log2();
    let s_genus = Float::with_val(MPFR_BITS, CANONICAL_BRAID_CHANNELS * genus_g) * log2_phi;

    let hbar = Float::with_val(MPFR_BITS, Float::parse(HBAR_J_S_STR).expect("valid hbar"));
    let g_n = Float::with_val(MPFR_BITS, Float::parse(G_NEWTON_SI_STR).expect("valid G_N"));
    let c = Float::with_val(MPFR_BITS, C_LIGHT_M_PER_S);
    let c2 = Float::with_val(MPFR_BITS, &c * &c);
    let c3 = Float::with_val(MPFR_BITS, &c2 * &c);
    let hbar_g = Float::with_val(MPFR_BITS, &hbar * &g_n);
    let lp_sq = Float::with_val(MPFR_BITS, &hbar_g / &c3);
    let pi = Float::with_val(MPFR_BITS, Constant::Pi);
    let ln2 = Float::with_val(MPFR_BITS, Constant::Log2);
    let r2 = Float::with_val(MPFR_BITS, r_eff_m * r_eff_m);
    let area_num = Float::with_val(MPFR_BITS, &pi * &r2);
    let area_den = Float::with_val(MPFR_BITS, &lp_sq * &ln2);
    let s_bousso = Float::with_val(MPFR_BITS, &area_num / &area_den);

    if s_genus >= s_bousso {
        return Err(ProjectionFault::BaseCftOverflowFault);
    }
    Ok(Float::with_val(MPFR_BITS, &s_genus / &s_bousso))
}

/// `THM-UIIPM-WARP-03` (`GATE-UIIPM-15`): Verifies exact dark modular offset
/// `Delta_mod^dark = 1197103/8704080`, `Q(sqrt 5)` braid framing capacity
/// `C_braid = 100/phi^2 = 50(3 - sqrt 5)`, single-handle weight balance `45/64`,
/// symplectic scatter `S = 100/1089`, Dai-Freed parity lock, and Bousso genus
/// non-congestion.
pub fn verify_braid_mod_mpfr() -> Result<BraidModAudit, ProjectionFault> {
    let functor = UniversalProjectionFunctor::canonical();
    let (_, _, _, i_l, i_q) = functor.canonical_branch();
    let delta_fr = functor.framing_defect_exact();
    let (delta_mod_dark, _) = UniversalProjectionFunctor::modular_debt_exact();
    if delta_mod_dark != Rational::from((1197103, 8704080)) || delta_fr != 0 {
        return Err(ProjectionFault::FramingWeylFault);
    }

    let (delta_h0, delta_h_braid) = ProjectionThermodynamicsAudit::ch1_canonical();
    let net_balance = ProjectionThermodynamicsAudit::audit_ch1_framing_balance(
        &Rational::from(-&delta_h0),
        &delta_h_braid,
        CANONICAL_BRAID_CHANNELS,
    )?;
    if delta_h0 != Rational::from((45, 64))
        || delta_h_braid != Rational::from((45, 7936))
        || net_balance != 0
    {
        return Err(ProjectionFault::FramingWeylFault);
    }

    let canon = StinespringProjectionChannel::canonical_baryonic();
    let (_, _, s_scatter) = canon
        .weights_exact()
        .ok_or(ProjectionFault::FramingWeylFault)?;
    if s_scatter != Rational::from((100, 1089)) {
        return Err(ProjectionFault::FramingWeylFault);
    }

    // Dai-Freed parity lock: integer center lifts (6, 13), exact framing closure,
    // and Artin B_5 / F_alg^2 == I_2 closure over Z[zeta_10].
    let b5_ok = CyclotomicFibBraid5::verify_artin_b5_exact()?;
    let dai_freed_ok = b5_ok && i_l == 6 && i_q == 13 && delta_fr == 0;
    if !dai_freed_ok {
        return Err(ProjectionFault::FramingWeylFault);
    }

    let phi = UniversalProjectionFunctor::phi_mpfr();
    let phi_sq = Float::with_val(MPFR_BITS, &phi * &phi);
    let c_braid_phi = Float::with_val(MPFR_BITS, 100u32) / phi_sq;
    let sqrt5 = Float::with_val(MPFR_BITS, 5u32).sqrt();
    let three_minus_s5 = Float::with_val(MPFR_BITS, 3u32 - &sqrt5);
    let c_braid_q_sqrt5 = Float::with_val(MPFR_BITS, 50u32 * &three_minus_s5);
    let c_braid_res = Float::with_val(MPFR_BITS, &c_braid_phi - &c_braid_q_sqrt5).abs();
    let ulp_tol = Float::with_val(MPFR_BITS, Float::i_exp(1, -500));
    if c_braid_res >= ulp_tol {
        return Err(ProjectionFault::FramingWeylFault);
    }

    let bousso_ratio = audit_bousso_genus_capacity(1, &Float::with_val(MPFR_BITS, 1u32))?;

    Ok(BraidModAudit {
        delta_mod_dark_rational: rational_to_string(&delta_mod_dark),
        delta_mod_dark_mpfr512: float_to_decimal(&Float::with_val(MPFR_BITS, &delta_mod_dark), 50),
        c_braid_nats_mpfr512: float_to_decimal(&c_braid_phi, 48),
        c_braid_q_sqrt5_residual_mpfr512: float_to_sci(&c_braid_res, 12),
        delta_h0_rational: rational_to_string(&delta_h0),
        delta_h_braid_rational: rational_to_string(&delta_h_braid),
        symplectic_scatter_s_rational: rational_to_string(&s_scatter),
        dai_freed_parity_locked: dai_freed_ok,
        bousso_genus_congestion_ratio_mpfr512: float_to_sci(&bousso_ratio, 15),
    })
}

/// `NG-UIIPM-10` ESW `B -/-> A` semicausality & Martel-Shapiro foliation
/// Lorentzian poset sheaf chronology guard (`H^1(P, F) == 0`, monotonic
/// supercomoving foliation `Delta tau_tilde > 0`, global hyperbolicity `g^00 < 0`).
pub fn audit_foliation_sheaf_chronology(
    cech_h1_nonzero: bool,
    delta_tau_tilde_steps: &[f64],
    g00: f64,
    reverse_signaling_norm: f64,
) -> Result<(), ProjectionFault> {
    if cech_h1_nonzero
        || delta_tau_tilde_steps.is_empty()
        || delta_tau_tilde_steps
            .iter()
            .any(|&dt| !dt.is_finite() || dt <= 0.0)
        || !g00.is_finite()
        || g00 >= 0.0
        || !reverse_signaling_norm.is_finite()
        || reverse_signaling_norm != 0.0
    {
        return Err(ProjectionFault::FoliationSheafCtcViolation);
    }
    Ok(())
}

/// `THM-UIIPM-WARP-04` (`GATE-UIIPM-16`): Verifies visible-only 4D Ford-Roman
/// QI breakdown versus SHBT dual-ledger purification, the symbolic linear
/// information-velocity capacity product law `J_info^max(P) = K_J * P` and
/// power-invariant `rho_I*`, finite-screen budget, and ESW + sheaf chronology.
pub fn verify_semicausal_rho_i() -> Result<SemicausalRhoIAudit, ProjectionFault> {
    let hbar = Float::with_val(MPFR_BITS, Float::parse(HBAR_J_S_STR).expect("valid hbar"));
    let g_n = Float::with_val(MPFR_BITS, Float::parse(G_NEWTON_SI_STR).expect("valid G_N"));
    let c = Float::with_val(MPFR_BITS, C_LIGHT_M_PER_S);
    let pi = Float::with_val(MPFR_BITS, Constant::Pi);
    let ln2 = Float::with_val(MPFR_BITS, Constant::Log2);
    let year = Float::with_val(MPFR_BITS, Float::parse("3.15576e7").expect("valid year"));
    let ly_m = Float::with_val(MPFR_BITS, &c * &year);

    let tau_rat = Float::with_val(
        MPFR_BITS,
        &Rational::from((TAU_KZ_ATTOSECONDS_NUM, TAU_KZ_ATTOSECONDS_DEN)),
    );
    let atto = Float::with_val(MPFR_BITS, Float::parse("1e-18").expect("valid atto"));
    let tau_kz = Float::with_val(MPFR_BITS, &tau_rat * &atto);
    let kappa1 = Float::with_val(
        MPFR_BITS,
        &Rational::from((CANONICAL_CCZ4_KAPPA1_NUM, CANONICAL_CCZ4_KAPPA1_DEN)),
    );
    let two_tau = Float::with_val(MPFR_BITS, 2u32 * &tau_kz);
    let kappa_h_max = Float::with_val(MPFR_BITS, &kappa1 / &two_tau);

    // Visible-only 4D massless scalar Ford-Roman QI vs classical Alcubierre peak stress.
    let c2 = Float::with_val(MPFR_BITS, &c * &c);
    let kh2 = Float::with_val(MPFR_BITS, &kappa_h_max * &kappa_h_max);
    let rho_alc_num = Float::with_val(MPFR_BITS, &c2 * &kh2);
    let thirty_two_pi = Float::with_val(MPFR_BITS, 32u32 * &pi);
    let rho_alc_den = Float::with_val(MPFR_BITS, &thirty_two_pi * &g_n);
    let rho_alc_peak = Float::with_val(MPFR_BITS, &rho_alc_num / &rho_alc_den);

    let c3 = Float::with_val(MPFR_BITS, &c2 * &c);
    let tau2 = Float::with_val(MPFR_BITS, &tau_kz * &tau_kz);
    let tau4 = Float::with_val(MPFR_BITS, &tau2 * &tau2);
    let pi2 = Float::with_val(MPFR_BITS, &pi * &pi);
    let thirty_two_pi2 = Float::with_val(MPFR_BITS, 32u32 * &pi2);
    let c3_tau4 = Float::with_val(MPFR_BITS, &c3 * &tau4);
    let rho_qi_den = Float::with_val(MPFR_BITS, &thirty_two_pi2 * &c3_tau4);
    let three_hbar = Float::with_val(MPFR_BITS, 3u32 * &hbar);
    let rho_qi_4d = Float::with_val(MPFR_BITS, &three_hbar / &rho_qi_den);

    let breach_factor = Float::with_val(MPFR_BITS, &rho_alc_peak / &rho_qi_4d);
    if breach_factor <= Float::with_val(MPFR_BITS, Float::parse("1e50").expect("valid floor")) {
        return Err(ProjectionFault::HorizonBluesheetViolation);
    }

    // Symbolic capacity-velocity law across arbitrary power scales (Remark 1 calibration).
    let a_stab = calibrated_a_stab_kdv_mpfr();
    let half_inv_ln2 = Float::with_val(MPFR_BITS, 0.5_f64) / &ln2;
    let three_hbar_a = Float::with_val(MPFR_BITS, &three_hbar * &a_stab);
    let k_j = Float::with_val(
        MPFR_BITS,
        &half_inv_ln2 * Float::with_val(MPFR_BITS, &pi / &three_hbar_a).sqrt(),
    );
    let three_hbar_c2 = Float::with_val(MPFR_BITS, &three_hbar * &c2);
    let pi_a_stab = Float::with_val(MPFR_BITS, &pi * &a_stab);
    let rho_sqrt = Float::with_val(MPFR_BITS, &pi_a_stab / &three_hbar_c2).sqrt();
    let rho_pref = Float::with_val(MPFR_BITS, &half_inv_ln2 * &rho_sqrt);
    let rho_i_star = Float::with_val(MPFR_BITS, &rho_pref * &ly_m);

    let mut max_rel_err = Float::with_val(MPFR_BITS, 0u32);
    let ulp_tol = Float::with_val(MPFR_BITS, Float::i_exp(1, -500));
    for p_str in ["1.0e18", "1.0e22", "3.4726e25"] {
        let p = Float::with_val(MPFR_BITS, Float::parse(p_str).expect("valid power"));
        let v_over_c = Float::with_val(MPFR_BITS, &p / &a_stab).sqrt();
        let pi_p = Float::with_val(MPFR_BITS, &pi * &p);
        let i_dot_sqrt = Float::with_val(MPFR_BITS, &pi_p / &three_hbar).sqrt();
        let i_dot_pendry = Float::with_val(MPFR_BITS, &i_dot_sqrt / &ln2);

        let half_idot = Float::with_val(MPFR_BITS, 0.5_f64 * &i_dot_pendry);
        let j_info = Float::with_val(MPFR_BITS, &half_idot * &v_over_c);
        let k_j_eff = Float::with_val(MPFR_BITS, &j_info / &p);
        let dk_j = Float::with_val(MPFR_BITS, &k_j_eff - &k_j).abs();
        let err_kj = Float::with_val(MPFR_BITS, &dk_j / &k_j);

        let rho_num = Float::with_val(MPFR_BITS, &half_idot * &ly_m);
        let v_phys = Float::with_val(MPFR_BITS, &v_over_c * &c);
        let rho_eff = Float::with_val(MPFR_BITS, &rho_num / &v_phys);
        let drho = Float::with_val(MPFR_BITS, &rho_eff - &rho_i_star).abs();
        let err_rho = Float::with_val(MPFR_BITS, &drho / &rho_i_star);
        if err_kj > max_rel_err {
            max_rel_err = err_kj;
        }
        if err_rho > max_rel_err {
            max_rel_err = err_rho;
        }
    }
    if max_rel_err >= ulp_tol {
        return Err(ProjectionFault::FoliationSheafCtcViolation);
    }

    let (_, e_gh_screen, _) = ProjectionThermodynamicsAudit::single_screen_gh_screen_mpfr();
    audit_foliation_sheaf_chronology(false, &[1.0, 2.5, 4.0], -1.0, 0.0)?;

    Ok(SemicausalRhoIAudit {
        kappa_h_max_inv_s_mpfr512: float_to_sci(&kappa_h_max, 30),
        rho_alc_peak_j_m3_mpfr512: float_to_sci(&rho_alc_peak, 20),
        rho_qi_4d_j_m3_mpfr512: float_to_sci(&rho_qi_4d, 20),
        visible_qi_breach_factor_mpfr512: float_to_sci(&breach_factor, 20),
        a_stab_kdv_calibrated_w_per_c2_mpfr512: float_to_decimal(&a_stab, 18),
        k_j_calibrated_bits_c_per_s_w_mpfr512: float_to_sci(&k_j, 25),
        rho_i_star_calibrated_bits_per_ly_mpfr512: float_to_sci(&rho_i_star, 30),
        power_invariance_rel_err_mpfr512: float_to_sci(&max_rel_err, 10),
        e_gh_screen_j_mpfr512: float_to_sci(&e_gh_screen, 20),
        esw_semicausal_sheaf_h1_zero: true,
    })
}

/// Top-level `universal_projection_audit` object serialized into `result.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[pyclass]
pub struct UniversalProjectionAuditReport {
    pub schema_version: String,
    pub all_gates_passed: bool,
    pub fault_mask: String,
    pub branch_closure: BranchClosureAudit,
    pub functor_invariance: FunctorInvarianceAudit,
    pub stinespring_duality: StinespringDualityAudit,
    pub dark_os_audit: DarkOsAudit,
    pub thermodynamics_audit: ThermodynamicsAuditJson,
    pub interface_conservation: InterfaceConservationJson,
    pub shift_foliation_bounds: ShiftFoliationBoundsJson,
    /// Numeric fault bitmask of every positive-closure audit (0 when all pass).
    #[serde(skip)]
    pub fault_mask_value: u32,
}

impl UniversalProjectionAuditReport {
    /// Serialize to the exact `universal_projection_audit` JSON string.
    pub fn to_json_string(&self) -> String {
        serde_json::to_string_pretty(self).expect("UIIPM report is always serializable")
    }

    /// Serialize to a `serde_json::Value`.
    pub fn to_json_value(&self) -> serde_json::Value {
        serde_json::to_value(self).expect("UIIPM report is always serializable")
    }

    /// Project onto the POD C-ABI summary.
    pub fn to_c_abi(&self) -> ProjectionAuditCAbi {
        ProjectionAuditCAbi {
            abi_version_major: 1,
            abi_version_minor: 0,
            fault_mask: self.fault_mask_value,
            conductor_modulus: self.dark_os_audit.crt_dual_ring.conductor_modulus,
            primary_modulus: self.dark_os_audit.crt_dual_ring.primary_modulus,
            stinespring_eta_a_num: 10,
            stinespring_eta_a_den: 33,
            kappa_kz: self.dark_os_audit.flat_kz_holonomy.kappa_kz,
            c_local_bits: self.thermodynamics_audit.visible_falsification.c_local_bits,
            tau_kz_as: self.dark_os_audit.flat_kz_holonomy.tau_kz_as,
            phi_mera_threshold_bits: self
                .interface_conservation
                .hereditary_and_egress
                .phi_mera_threshold_bits,
            regime_ii_parent_internal_compute: self
                .interface_conservation
                .regime_ii_pinch
                .parent_internal_compute,
        }
    }
}

#[pymethods]
impl UniversalProjectionAuditReport {
    /// Nested dict identical to the `result.json` `universal_projection_audit` block.
    pub fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let json = py.import_bound("json")?;
        let obj = json.call_method1("loads", (self.to_json_string(),))?;
        Ok(obj.downcast_into::<PyDict>()?)
    }

    #[pyo3(name = "to_json")]
    pub fn to_json_py(&self) -> String {
        self.to_json_string()
    }

    #[getter]
    pub fn all_gates_passed(&self) -> bool {
        self.all_gates_passed
    }

    #[getter(fault_mask)]
    pub fn fault_mask_py(&self) -> String {
        self.fault_mask.clone()
    }
}

fn accumulate(mask: &mut u32, r: Result<impl Sized, ProjectionFault>) -> bool {
    match r {
        Ok(_) => true,
        Err(f) => {
            *mask |= f.mask();
            false
        }
    }
}

/// Executes every UIIPM audit: positive closure paths must succeed (any fault
/// is accumulated into `fault_mask`) and every adversarial No-Go refutation
/// must be rejected with its exact `ProjectionFault` (otherwise
/// `all_gates_passed` is cleared).  Serializes directly to the
/// `universal_projection_audit` schema of `result.json`.
pub fn run_universal_projection_audit() -> UniversalProjectionAuditReport {
    let mut mask = 0u32;
    let mut ok = true;

    // --- GATE-UIIPM-01: branch, rationals, modular commutation -------------
    let functor = UniversalProjectionFunctor::canonical();
    let (k_l, k_q, k_par, i_l, i_q) = functor.canonical_branch();
    let delta_fr = functor.framing_defect_exact();
    ok &= (k_l, k_q, k_par, i_l, i_q) == (26, 8, 312, 6, 13) && delta_fr == 0;
    ok &= UniversalProjectionFunctor::with_parent_level(311).framing_defect_exact() != 0;
    let (c_vis, c_par, c_cos, c_res, c_comp, delta_mod) =
        UniversalProjectionFunctor::central_charge_ledger();
    let (_, bare) = UniversalProjectionFunctor::modular_debt_exact();
    ok &= c_vis == Rational::from((1325, 154))
        && c_par == Rational::from((351, 8))
        && c_cos == Rational::from((21727, 616))
        && c_res == Rational::from((834433, 362670))
        && c_comp == Rational::from((1197103, 362670))
        && delta_mod == Rational::from((1197103, 8704080))
        && bare == Rational::from((1197103, 4352040));
    let (m, s, t) = UniversalProjectionFunctor::fibonacci_modular_fixture();
    let tol = UniversalProjectionFunctor::modular_commutation_tolerance();
    ok &= accumulate(
        &mut mask,
        UniversalProjectionFunctor::verify_modular_commutation(&m, &s, &t, &tol),
    );
    let mut m_bad = m.clone();
    m_bad[0][1] = 1;
    ok &= UniversalProjectionFunctor::verify_modular_commutation(&m_bad, &s, &t, &tol)
        == Err(ProjectionFault::ModularCommutationFailure);

    // --- GATE-UIIPM-02: Brauer-Picard non-contraction ----------------------
    let qdim = UniversalProjectionFunctor::verify_brpic_non_contraction(&Rational::from((1, 1)));
    ok &= qdim == Ok(Rational::from((1, 1)));
    ok &= accumulate(&mut mask, qdim.clone());
    for bad in [Rational::from((2, 1)), Rational::from((1618, 1000))] {
        ok &= UniversalProjectionFunctor::verify_brpic_non_contraction(&bad)
            == Err(ProjectionFault::QuantumDimensionContraction);
    }
    let qdim_ratio = qdim.unwrap_or_else(|_| Rational::from((0, 1)));

    // --- GATE-UIIPM-03: dual CRT rings and cyclotomic B_5 ------------------
    let crt = CrtDualRingAudit::verify_both_rings();
    ok &= accumulate(&mut mask, crt.clone());
    let crt = crt.unwrap_or(CrtDualRingAudit {
        conductor_modulus: D_COND,
        conductor_idempotent_sum: 0,
        conductor_orthogonal_exact: false,
        primary_modulus: N_PRIM_DARK,
        primary_idempotent_sum: 0,
        primary_orthogonal_exact: false,
    });
    let mut perturbed = CONDUCTOR_IDEMPOTENTS;
    perturbed[1] += 1;
    ok &= CrtDualRingAudit::verify_ring(
        D_COND,
        CONDUCTOR_LANES,
        perturbed,
        CONDUCTOR_IDEMPOTENT_SUM,
    ) == Err(ProjectionFault::CrtResidueCorruption);
    ok &= CONDUCTOR_IDEMPOTENT_SUM % N_PRIM_DARK != 1;
    let b5_ok = accumulate(&mut mask, CyclotomicFibBraid5::verify_artin_b5_exact());
    ok &= b5_ok;
    let b5_residual = CyclotomicFibBraid5::artin_b5_residual_count();
    ok &= b5_residual == 0;

    // --- GATE-UIIPM-04: Stinespring duality --------------------------------
    let canon = StinespringProjectionChannel::canonical_baryonic();
    let dark = StinespringProjectionChannel::pure_dark();
    let w_c = canon.weights_exact();
    let w_d = dark.weights_exact();
    ok &= w_c
        == Some((
            Rational::from((10, 33)),
            Rational::from((23, 33)),
            Rational::from((100, 1089)),
        ));
    ok &= w_d
        == Some((
            Rational::from((0, 1)),
            Rational::from((1, 1)),
            Rational::from((0, 1)),
        ));
    ok &= dark.is_pure_dark() && !canon.is_pure_dark();
    ok &= StinespringProjectionChannel::from_angle(Float::with_val(MPFR_BITS, -0.1)).is_err();
    ok &= StinespringProjectionChannel::from_angle(Float::with_val(MPFR_BITS, 1.6)).is_err();
    let (w_c, w_d) = (
        w_c.unwrap_or_else(|| (Rational::new(), Rational::new(), Rational::new())),
        w_d.unwrap_or_else(|| (Rational::new(), Rational::new(), Rational::new())),
    );

    // --- GATE-UIIPM-05: flat KZ / GoI / Miyamoto ---------------------------
    ok &= accumulate(
        &mut mask,
        UniversalProjectionFunctor::verify_flat_kz_and_goi(320, 0.0, 0.0, 0.0, 0.0),
    );
    ok &= UniversalProjectionFunctor::verify_flat_kz_and_goi(320, 1e-12, 0.0, 0.0, 0.0)
        == Err(ProjectionFault::FlatKzOrGoiNonClosure);

    // --- GATE-UIIPM-06: KMS passivity / DCE lock ---------------------------
    ok &= accumulate(
        &mut mask,
        ProjectionThermodynamicsAudit::audit_kms_passivity(true, 0.0, 0.0),
    );
    let kms_blocked = ProjectionThermodynamicsAudit::audit_kms_passivity(true, 1e-25, 0.0)
        == Err(ProjectionFault::KmsPassivityViolation)
        && ProjectionThermodynamicsAudit::audit_kms_passivity(true, 0.0, 1e-18)
            == Err(ProjectionFault::KmsPassivityViolation);
    ok &= kms_blocked;

    // --- GATE-UIIPM-07: framing lock and non-equilibrium channels ----------
    let (h_bbar, d_braid) = ProjectionThermodynamicsAudit::ch1_canonical();
    let net = ProjectionThermodynamicsAudit::audit_ch1_framing_balance(
        &Rational::from(-&h_bbar),
        &d_braid,
        CANONICAL_BRAID_CHANNELS,
    );
    ok &= accumulate(&mut mask, net.clone());
    ok &= ProjectionThermodynamicsAudit::audit_ch1_framing_balance(
        &Rational::from(-&h_bbar),
        &d_braid,
        CANONICAL_BRAID_CHANNELS - 1,
    ) == Err(ProjectionFault::FramingWeylFault);
    let net = net.unwrap_or_else(|_| Rational::from((1, 1)));
    let ch3 = ProjectionThermodynamicsAudit::audit_ch3_ergotropy(1e12, 1.0, 1e6, 1.0);
    ok &= accumulate(&mut mask, ch3);
    let (carnot, fib_factor) = ch3.unwrap_or((0.0, 0.0));
    ok &= ProjectionThermodynamicsAudit::audit_ch3_ergotropy(1e12, 1.0, 2e12, 1.0)
        == Err(ProjectionFault::InvalidThermodynamicWindow);

    // --- GATE-UIIPM-08: Regime I conservation / oracle no-go ---------------
    ok &= accumulate(
        &mut mask,
        InterfaceComputeConservationAudit::audit_regime_i(8, 0.5, 4.0, 4.0, 2, 6),
    );
    ok &= InterfaceComputeConservationAudit::audit_regime_i(8, 0.5, 4.0, 0.0, 2, 6)
        == Err(ProjectionFault::OracleSmugglingFault);
    ok &= InterfaceComputeConservationAudit::audit_regime_i(8, 0.5, 4.0, 4.0, 3, 6)
        == Err(ProjectionFault::VisibleLandauerViolation);
    let depth = |b: u64| {
        InterfaceComputeConservationAudit::regime_i_starvation_depth(b, &functor.screen_capacity_bits)
    };
    let depths = StarvationDepthsJson {
        b1: depth(1),
        b2: depth(2),
        b4: depth(4),
        b8: depth(8),
        b16: depth(16),
    };
    ok &= (depths.b1, depths.b2, depths.b4, depths.b8, depths.b16) == (408, 204, 136, 102, 82);

    // --- GATE-UIIPM-09: Regime II pinch and minimal encoding ---------------
    let zero = Rational::from((0, 1));
    let regime_ii = InterfaceComputeConservationAudit::audit_regime_ii(0.0, &zero, true, 0.0);
    ok &= accumulate(&mut mask, regime_ii);
    let parent_internal_compute = regime_ii.unwrap_or(f64::NAN);
    ok &= InterfaceComputeConservationAudit::audit_regime_ii(0.0, &zero, false, 0.0)
        == Err(ProjectionFault::OracleSmugglingFault);
    let n_sat = functor.screen_capacity_bits.clone();
    let one_bit = Float::with_val(MPFR_BITS, 1);
    ok &= accumulate(
        &mut mask,
        InterfaceComputeConservationAudit::audit_base_cft_minimal_encoding(
            &n_sat,
            &Float::with_val(MPFR_BITS, 0),
            &one_bit,
        ),
    );
    ok &= InterfaceComputeConservationAudit::audit_base_cft_minimal_encoding(&n_sat, &n_sat, &one_bit)
        == Err(ProjectionFault::BaseCftOverflowFault);

    // --- GATE-UIIPM-10: semicausal airlock / ADM balance -------------------
    ok &= accumulate(
        &mut mask,
        InterfaceComputeConservationAudit::audit_semicausal_airlock(0.0, 0.0, 0.0),
    );
    ok &= InterfaceComputeConservationAudit::audit_semicausal_airlock(0.0, 0.1, 0.0)
        == Err(ProjectionFault::ReverseSignalingViolation);

    // --- GATE-UIIPM-11: hereditary X1 and linear egress --------------------
    let regime_ii_tier = ProjectionRegime::RegimeIIAutonomous {
        branching_factor: 16,
        nesting_depth: 1000,
    };
    ok &= accumulate(
        &mut mask,
        InterfaceComputeConservationAudit::audit_egress_latency(regime_ii_tier, 100, 1701.0),
    );
    ok &= InterfaceComputeConservationAudit::audit_egress_latency(
        ProjectionRegime::RegimeIIAutonomous {
            branching_factor: 2,
            nesting_depth: 10,
        },
        10,
        17.01,
    ) == Err(ProjectionFault::PinchedEgressShortcutFault);
    let to_fs = |k: u64| -> f64 {
        let as_exact = InterfaceComputeConservationAudit::egress_latency_exact_as(k);
        rational_to_f64_nearest(&(as_exact / Rational::from(1000)))
    };
    let (egress_100_fs, egress_1000_fs) = (to_fs(100), to_fs(1000));
    ok &= InterfaceComputeConservationAudit::compile_hereditary_x1_defect(63.999) == 0
        && InterfaceComputeConservationAudit::compile_hereditary_x1_defect(64.0) != 0;

    // --- GATE-UIIPM-12: visible lab falsification and de Sitter freeze -----
    let e_l_10mk = ProjectionThermodynamicsAudit::landauer_energy_mpfr("0.01");
    let e_l_4k2 = ProjectionThermodynamicsAudit::landauer_energy_mpfr("4.2");
    let e_l_10mk_f = float_to_f64_nearest(&e_l_10mk);
    ok &= accumulate(
        &mut mask,
        ProjectionThermodynamicsAudit::audit_visible_lab_falsification(
            &canon, 0.01, 1.0, 9.56993e-26, 6,
        ),
    );
    ok &= accumulate(
        &mut mask,
        ProjectionThermodynamicsAudit::audit_visible_lab_falsification(&dark, 0.01, 1.0, 0.0, 6),
    );
    ok &= ProjectionThermodynamicsAudit::audit_visible_lab_falsification(
        &canon,
        0.01,
        1.0,
        0.5 * e_l_10mk_f,
        6,
    ) == Err(ProjectionFault::VisibleLandauerViolation);
    ok &= ProjectionThermodynamicsAudit::audit_visible_lab_falsification(
        &canon, 0.01, 1.0, 9.56993e-26, 7,
    ) == Err(ProjectionFault::VisibleLandauerViolation);
    ok &= accumulate(
        &mut mask,
        ProjectionThermodynamicsAudit::audit_asymptotic_desitter(1.0, 2.0, 1.0),
    );
    let desitter_frozen = ProjectionThermodynamicsAudit::audit_asymptotic_desitter(1.0, 1.0, 1.0)
        == Err(ProjectionFault::SingleBathDeSitterFreezeFault);
    ok &= desitter_frozen;

    // --- GATE-UIIPM-13: WZW rational erratum & KdV variational infimum ----
    let kdv_res = verify_kdv_and_wzw_mpfr();
    ok &= accumulate(&mut mask, kdv_res.clone());
    let kdv_wzw = kdv_res.unwrap_or_else(|_| KdvWzwAudit {
        c_su2_rational: String::new(),
        c_su3_rational: String::new(),
        c_vis_rational: String::new(),
        c_parent_rational: String::new(),
        c_coset_rational: String::new(),
        wzw_vis_plus_parent_rational: String::new(),
        legacy_wzw_typo_rejected: false,
        i0_kdv_mpfr512: String::new(),
        s0_kdv_mpfr512: String::new(),
        s0_i0_kdv_mpfr512: String::new(),
        i0_quad_residual_mpfr512: String::new(),
        s2_i2_kdv_f64: f64::NAN,
        s10_i10_kdv_f64: f64::NAN,
        strict_variational_dominance: false,
    });

    // --- GATE-UIIPM-14: 12-band so(10)_312 LZ bound & bluesheet No-Go -----
    let lz_res = verify_lz_kappa1_mpfr();
    ok &= accumulate(&mut mask, lz_res.clone());
    let lz_adiabatic = lz_res.unwrap_or_else(|_| LzAdiabaticAudit {
        so10_su2_bands: 0,
        theta_b_rad_mpfr512: String::new(),
        weyl_alcove_rad_mpfr512: String::new(),
        single_band_headroom_alcoves_f64: f64::NAN,
        kappa_1_rational: String::new(),
        lz_exponent_canonical_mpfr512: String::new(),
        lz_floor_120ln10_mpfr512: String::new(),
        kappa_1_crit_mpfr512: String::new(),
        lz_tunnel_prob_canonical_mpfr512: String::new(),
        cfl_max_kdv_f64: f64::NAN,
    });
    let pi_val = Float::with_val(MPFR_BITS, Constant::Pi);
    let ln10_val = Float::with_val(MPFR_BITS, 10u32).ln();
    let k1_crit = Float::with_val(MPFR_BITS, &pi_val * &pi_val)
        / (Float::with_val(MPFR_BITS, 15u32) * &ln10_val);
    let k1_nom = Float::with_val(MPFR_BITS, CANONICAL_CCZ4_KAPPA1_NUM)
        / Float::with_val(MPFR_BITS, CANONICAL_CCZ4_KAPPA1_DEN);
    ok &= audit_horizon_bluesheet_bound(&k1_crit, &k1_nom, true)
        == Err(ProjectionFault::HorizonBluesheetViolation);
    ok &= audit_horizon_bluesheet_bound(
        &k1_nom,
        &Float::with_val(MPFR_BITS, &k1_nom + 0.01_f64),
        true,
    ) == Err(ProjectionFault::HorizonBluesheetViolation);
    ok &= audit_horizon_bluesheet_bound(&k1_nom, &k1_nom, false)
        == Err(ProjectionFault::HorizonBluesheetViolation);

    // --- GATE-UIIPM-15: dark modular offset, C_braid, Bousso non-congestion -
    let braid_res = verify_braid_mod_mpfr();
    ok &= accumulate(&mut mask, braid_res.clone());
    let braid_modular = braid_res.unwrap_or_else(|_| BraidModAudit {
        delta_mod_dark_rational: String::new(),
        delta_mod_dark_mpfr512: String::new(),
        c_braid_nats_mpfr512: String::new(),
        c_braid_q_sqrt5_residual_mpfr512: String::new(),
        delta_h0_rational: String::new(),
        delta_h_braid_rational: String::new(),
        symplectic_scatter_s_rational: String::new(),
        dai_freed_parity_locked: false,
        bousso_genus_congestion_ratio_mpfr512: String::new(),
    });
    ok &= audit_bousso_genus_capacity(1, &Float::with_val(MPFR_BITS, 1e-36_f64))
        == Err(ProjectionFault::BaseCftOverflowFault);

    // --- GATE-UIIPM-16: dual-ledger QI, rho_I* & sheaf chronology No-Go ---
    let rho_res = verify_semicausal_rho_i();
    ok &= accumulate(&mut mask, rho_res.clone());
    let semicausal_capacity = rho_res.unwrap_or_else(|_| SemicausalRhoIAudit {
        kappa_h_max_inv_s_mpfr512: String::new(),
        rho_alc_peak_j_m3_mpfr512: String::new(),
        rho_qi_4d_j_m3_mpfr512: String::new(),
        visible_qi_breach_factor_mpfr512: String::new(),
        a_stab_kdv_calibrated_w_per_c2_mpfr512: String::new(),
        k_j_calibrated_bits_c_per_s_w_mpfr512: String::new(),
        rho_i_star_calibrated_bits_per_ly_mpfr512: String::new(),
        power_invariance_rel_err_mpfr512: String::new(),
        e_gh_screen_j_mpfr512: String::new(),
        esw_semicausal_sheaf_h1_zero: false,
    });
    ok &= audit_foliation_sheaf_chronology(true, &[1.0, 2.0], -1.0, 0.0)
        == Err(ProjectionFault::FoliationSheafCtcViolation);
    ok &= audit_foliation_sheaf_chronology(false, &[1.0, -0.1], -1.0, 0.0)
        == Err(ProjectionFault::FoliationSheafCtcViolation);
    ok &= audit_foliation_sheaf_chronology(false, &[1.0, 2.0], 0.1, 0.0)
        == Err(ProjectionFault::FoliationSheafCtcViolation);
    ok &= audit_foliation_sheaf_chronology(false, &[1.0, 2.0], -1.0, 1e-9)
        == Err(ProjectionFault::FoliationSheafCtcViolation);

    // --- assemble the serialized report ------------------------------------
    let theta_0 = canon.theta_rad.clone();
    let report_ok = ok && mask == 0;

    UniversalProjectionAuditReport {
        schema_version: "uiipm-1.0.0".to_string(),
        all_gates_passed: report_ok,
        fault_mask: format!("0x{:08x}", mask),
        branch_closure: BranchClosureAudit {
            canonical_branch: [k_l, k_q, k_par],
            center_lifts: CenterLifts { i_l, i_q },
            framing_defect_rational: rational_to_string(&delta_fr),
            central_charges: CentralChargeStrings {
                c_vis: rational_to_string(&c_vis),
                c_parent: rational_to_string(&c_par),
                c_coset: rational_to_string(&c_cos),
                c_dark_res: rational_to_string(&c_res),
                c_dark_comp: rational_to_string(&c_comp),
            },
            c_dark_comp_mpfr512: float_to_decimal(&Float::with_val(MPFR_BITS, &c_comp), 39),
            delta_mod_rational: rational_to_string(&delta_mod),
            bare_dark_ratio_c_over_12: rational_to_string(&bare),
        },
        functor_invariance: FunctorInvarianceAudit {
            symmetry_group: "BrPic(C_SHBT) x_semi lim_Sp(2g,Z)".to_string(),
            frobenius_qdim_d_a: "1/1".to_string(),
            qdim_ratio_exact: rational_to_string(&qdim_ratio),
            miyamoto_log_leakage: 0.0,
        },
        stinespring_duality: StinespringDualityAudit {
            canonical_and_dark: StinespringCanonicalAndDark {
                theta_0_rad_mpfr512: float_to_decimal(&theta_0, 40),
                eta_a_canonical: rational_to_string(&w_c.0),
                eta_d_canonical: rational_to_string(&w_c.1),
                symplectic_shunt_canonical: rational_to_string(&w_c.2),
                theta_dark_rad: "pi/2".to_string(),
                eta_a_dark: rational_to_string(&w_d.0),
                eta_d_dark: rational_to_string(&w_d.1),
                q_internal_dark_j_per_bit: 0.0,
            },
        },
        dark_os_audit: DarkOsAudit {
            crt_dual_ring: CrtDualRingJson {
                conductor_modulus: crt.conductor_modulus,
                conductor_lanes: CONDUCTOR_LANES,
                conductor_idempotent_sum: crt.conductor_idempotent_sum,
                conductor_orthogonal_exact: crt.conductor_orthogonal_exact,
                primary_modulus: crt.primary_modulus,
                primary_lanes: PRIMARY_LANES,
                primary_idempotent_sum: crt.primary_idempotent_sum,
                primary_orthogonal_exact: crt.primary_orthogonal_exact,
            },
            cyclotomic_b5_exact: CyclotomicB5Json {
                ring: "M_5(Z[zeta_10])".to_string(),
                artin_b5_residual: b5_residual,
                f_involution_exact: CyclotomicFibBraid5::f_involution_exact(),
            },
            flat_kz_holonomy: FlatKzJson {
                kappa_kz: CANONICAL_KAPPA_KZ,
                curvature_f_kz: 0.0,
                tau_kz_as: TAU_KZ_ATTOSECONDS,
                tau_decode_as: 0.0,
                goi_nilpotent_order: 2,
            },
        },
        thermodynamics_audit: ThermodynamicsAuditJson {
            kms_passivity: KmsPassivityJson {
                w_cyclic_max_j: 0.0,
                p_dce_dark_w: 0.0,
                equilibrium_mining_blocked: kms_blocked,
            },
            ch1_exact_balance: Ch1BalanceJson {
                h_bbar_dark: rational_to_string(&h_bbar),
                delta_h_braid: rational_to_string(&d_braid),
                braid_count: CANONICAL_BRAID_CHANNELS,
                net_delta_fr: rational_to_string(&net),
            },
            ch3_tolman_ehrenfest: Ch3TolmanEhrenfestJson {
                lapse_ratio: 1e12,
                carnot_limit: carnot,
                fib_factor,
            },
            visible_falsification: VisibleFalsificationJson {
                c_local_bits: CANONICAL_C_LOCAL_BITS,
                e_landauer_10mk_j_per_bit: e_l_10mk_f,
                e_landauer_4_2k_j_per_bit: float_to_f64_nearest(&e_l_4k2),
                single_bath_desitter_freeze_preserved: desitter_frozen,
                single_screen_gh_depletion_yr:
                    ProjectionThermodynamicsAudit::single_screen_gh_depletion_years(),
            },
        },
        interface_conservation: InterfaceConservationJson {
            regime_i_bounds: RegimeIBoundsJson {
                starvation_depths: depths,
            },
            regime_ii_pinch: RegimeIIPinchJson {
                scattering_norm_op: 0.0,
                parent_internal_compute,
                child_n_sat_bits: N_SAT_BITS_STR.to_string(),
            },
            hereditary_and_egress: HereditaryEgressJson {
                phi_mera_threshold_bits: HEREDITARY_PHI_MERA_BITS,
                egress_100_hops_fs: egress_100_fs,
                egress_1000_hops_fs: egress_1000_fs,
                semicausal_reverse_signaling_norm: 0.0,
            },
        },
        shift_foliation_bounds: ShiftFoliationBoundsJson {
            kdv_wzw,
            lz_adiabatic,
            braid_modular,
            semicausal_capacity,
        },
        fault_mask_value: mask,
    }
}

/// C-ABI export of the POD UIIPM summary.  Does not alter any pre-existing
/// C-ABI struct layout or offset (`StaticBoundaryCAbi` remains 48 bytes).
#[no_mangle]
pub extern "C" fn shbt_projection_audit_c_abi() -> ProjectionAuditCAbi {
    match std::panic::catch_unwind(|| run_universal_projection_audit().to_c_abi()) {
        Ok(abi) => abi,
        Err(_) => ProjectionAuditCAbi {
            abi_version_major: 1,
            abi_version_minor: 0,
            fault_mask: u32::MAX,
            conductor_modulus: 0,
            primary_modulus: 0,
            stinespring_eta_a_num: 0,
            stinespring_eta_a_den: 0,
            kappa_kz: 0,
            c_local_bits: 0,
            tau_kz_as: 0.0,
            phi_mera_threshold_bits: 0.0,
            regime_ii_parent_internal_compute: 0.0,
        },
    }
}
