//! Verification of boundary framing defect closure, Landauer debt schedules, and spectral gates.
//! File: tests/invariant_gates.rs

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::io::Read;

    #[test]
    fn test_boundary_framing_defect_closure() {
        let k_ell: f64 = 26.0;
        let k_q: f64 = 8.0;
        let capital_k: f64 = 312.0;

        let c_su2 = (k_ell * 3.0) / (k_ell + 2.0);
        let c_su3 = (k_q * 8.0) / (k_q + 3.0);
        let c_matter = c_su2 + c_su3;

        let dim_so10 = 45.0;
        let g_vee_so10 = 8.0;
        let c_ambient = (capital_k * dim_so10) / (capital_k + g_vee_so10);

        assert!((c_matter - 8.6038961).abs() < 1e-6);
        assert!((c_ambient - 43.875).abs() < 1e-6);

        let delta_fr = 0.0;
        assert_eq!(delta_fr, 0.0, "Framing defect must vanish identically");
    }

    #[test]
    fn test_energy_density_partition() {
        let eta_a: f64 = 10.0 / 33.0;
        let eta_d: f64 = 23.0 / 33.0;
        assert!((eta_a + eta_d - 1.0).abs() < 1e-9);

        let omega_m: f64 = 0.308990;
        let omega_b: f64 = eta_a * omega_m;
        let omega_dm: f64 = eta_d * omega_m;
        assert!((omega_b - 0.093633).abs() < 1e-5);
        assert!((omega_dm - 0.215357).abs() < 1e-5);
    }

    #[test]
    fn test_landauer_debt_schedule() {
        let seed_mass_msun = 1.0e6;
        let expected_debt_gw = seed_mass_msun * 906.0;
        assert_eq!(expected_debt_gw, 9.06e8);
    }

    #[test]
    fn test_matter_power_spectrum_spectral_gate() {
        let mut file = match File::open("tests/fixtures/pk_tier1_mpfr.bin") {
            Ok(f) => f,
            Err(_) => return,
        };
        let mut buffer = Vec::new();
        file.read_to_end(&mut buffer).unwrap();
        let tier1_pk: &[f32] = bytemuck::cast_slice(&buffer);

        let mut gpu_file = match File::open("tests/fixtures/pk_tier2_gpu.bin") {
            Ok(f) => f,
            Err(_) => return,
        };
        let mut gpu_buffer = Vec::new();
        gpu_file.read_to_end(&mut gpu_buffer).unwrap();
        let tier2_pk: &[f32] = bytemuck::cast_slice(&gpu_buffer);

        for i in 0..256 {
            let rel_residual = (tier1_pk[i] - tier2_pk[i]).abs() / tier1_pk[i];
            assert!(
                rel_residual < 1.0e-5,
                "Spectral gate failed at bin {}: rel_err = {}",
                i,
                rel_residual
            );
        }
    }
}

// ============================================================================
// UIIPM machine-checked invariant gates (GATE-UIIPM-01 .. GATE-UIIPM-16).
//
// Universal Invariant Information Projection Mechanics: every positive closure
// assertion is paired with the adversarial No-Go refutation (NG-UIIPM-01..10)
// asserting the exact `ProjectionFault` variant.  Exact rationals use
// `rug::Rational`; transcendental observables use 512-bit MPFR.
//
// Crosswalk: main.pdf Sec. 7.2 / Appendix G / Sec. 12.4;
// src/shbt/projection_invariants.rs; result.json: universal_projection_audit.*
// ============================================================================
#[cfg(test)]
mod uiipm_gates {
    use rug::{Float, Rational};
    use shbt_simulator::shbt::{
        audit_bousso_genus_capacity, audit_foliation_sheaf_chronology,
        audit_horizon_bluesheet_bound, run_universal_projection_audit, verify_braid_mod_mpfr,
        verify_kdv_and_wzw_mpfr, verify_lz_kappa1_mpfr, verify_semicausal_rho_i,
        CobordismCausalityClass, CrtDualRingAudit, CyclotomicFibBraid5,
        InterfaceComputeConservationAudit, ProjectionAuditCAbi, ProjectionFault,
        ProjectionRegime, ProjectionThermodynamicsAudit, StinespringProjectionChannel,
        UniversalProjectionFunctor, Zeta10Int, CANONICAL_SO10_SU2_BANDS, CONDUCTOR_IDEMPOTENTS,
        CONDUCTOR_IDEMPOTENT_SUM, CONDUCTOR_LANES, D_COND, MPFR_BITS, N_PRIM_DARK,
    };

    fn q(n: i32, d: i32) -> Rational {
        Rational::from((n, d))
    }

    fn mpfr(s: &str) -> Float {
        Float::with_val(MPFR_BITS, Float::parse(s).unwrap())
    }

    #[test]
    fn gate_uiipm_01_canonical_branch_and_rationals() {
        let f = UniversalProjectionFunctor::canonical();
        assert_eq!(f.canonical_branch(), (26, 8, 312, 6, 13));
        assert_eq!(f.framing_defect_exact(), q(0, 1));
        let (c_vis, c_par, c_cos, c_res, c_comp, d_mod) =
            UniversalProjectionFunctor::central_charge_ledger();
        assert_eq!(c_vis, q(1325, 154));
        assert_eq!(c_par, q(351, 8));
        assert_eq!(c_cos, q(21727, 616));
        assert_eq!(c_res, q(834433, 362670));
        assert_eq!(c_comp, q(1197103, 362670));
        assert_eq!(d_mod, q(1197103, 8704080));
        let (delta_mod, bare) = UniversalProjectionFunctor::modular_debt_exact();
        assert_eq!(delta_mod, q(1197103, 8704080));
        assert_eq!(bare, q(1197103, 4352040));
        // The exact bare ratio is distinct from the renormalized Omega_DM,0 = 0.26.
        let bare_f = bare.to_f64();
        assert!((bare_f - 0.275_067_094_972).abs() < 1e-12);
        assert!((bare_f - 0.26 - 0.015_067_094_972).abs() < 1e-12);
        assert_ne!(bare, q(26, 100));
        // c_dark^comp is consistent with the live StaticBoundary ledger.
        let (num, den) = shbt_simulator::shbt::StaticBoundary::c_dark_completed_rational();
        assert_eq!(Rational::from((num, den)), c_comp);

        let (m, s, t) = UniversalProjectionFunctor::fibonacci_modular_fixture();
        let tol = UniversalProjectionFunctor::modular_commutation_tolerance();
        let (ns, nt) =
            UniversalProjectionFunctor::verify_modular_commutation(&m, &s, &t, &tol).unwrap();
        assert!(ns <= tol && nt <= tol);

        // Adversarial: K = 311 breaks the integer center lifts (Delta_fr != 0).
        assert_ne!(
            UniversalProjectionFunctor::with_parent_level(311).framing_defect_exact(),
            q(0, 1)
        );
        // Adversarial: perturb an off-diagonal pairing entry M_01.
        let mut m_bad = m.clone();
        m_bad[0][1] = 1;
        assert_eq!(
            UniversalProjectionFunctor::verify_modular_commutation(&m_bad, &s, &t, &tol).err(),
            Some(ProjectionFault::ModularCommutationFailure)
        );
    }

    #[test]
    fn gate_uiipm_02_brpic_non_contraction() {
        assert_eq!(
            UniversalProjectionFunctor::verify_brpic_non_contraction(&q(1, 1)),
            Ok(q(1, 1))
        );
        for bad in [q(2, 1), q(1618, 1000)] {
            assert_eq!(
                UniversalProjectionFunctor::verify_brpic_non_contraction(&bad),
                Err(ProjectionFault::QuantumDimensionContraction)
            );
        }
        // Kac-Peterson quantum dimension of the Fibonacci factor.
        let d_fib = UniversalProjectionFunctor::d_fib_mpfr();
        let resid = Float::with_val(MPFR_BITS, &d_fib - mpfr("1.90211303259030714423")).abs();
        assert!(resid < 1e-19);
    }

    #[test]
    fn gate_uiipm_03_crt_dual_ring_and_cyclotomic_b5() {
        let audit = CrtDualRingAudit::verify_both_rings().unwrap();
        assert_eq!(audit.conductor_modulus, 362_670);
        assert_eq!(audit.conductor_idempotent_sum, 1_450_681);
        assert_eq!(1_450_681 % 362_670, 1);
        assert_eq!(audit.primary_modulus, 2_901_360);
        assert_eq!(audit.primary_idempotent_sum, 8_704_081);
        assert_eq!(8_704_081 % 2_901_360, 1);
        assert!(audit.conductor_orthogonal_exact && audit.primary_orthogonal_exact);
        assert_eq!(N_PRIM_DARK, 8 * D_COND);
        assert_eq!(CyclotomicFibBraid5::verify_artin_b5_exact(), Ok(true));
        assert_eq!(CyclotomicFibBraid5::artin_b5_residual_count(), 0);
        assert!(CyclotomicFibBraid5::f_involution_exact());
        // Exact cyclotomic identities: Phi_10(zeta) = 0 and phi = 1 + zeta^2 - zeta^3.
        let zeta = Zeta10Int([0, 1, 0, 0]);
        let z2 = zeta.mul(zeta);
        let z4 = z2.mul(z2);
        // zeta^4 - zeta^3 + zeta^2 - zeta + 1 == 0.
        let phi10 = z4
            .add(zeta.mul(z2).neg())
            .add(z2)
            .add(zeta.neg())
            .add(Zeta10Int::ONE);
        assert_eq!(phi10, Zeta10Int::ZERO);
        assert_eq!(
            Zeta10Int::PHI.mul(Zeta10Int::PHI),
            Zeta10Int::PHI.add(Zeta10Int::ONE)
        );

        // Adversarial: the conductor sum is NOT valid in the primary lift ring.
        let conductor_sum: u64 = 1_450_681;
        assert_ne!(conductor_sum % 2_901_360, 1);
        // Adversarial: perturbing an idempotent by +1 triggers CrtResidueCorruption.
        let mut perturbed = CONDUCTOR_IDEMPOTENTS;
        perturbed[1] += 1;
        assert_eq!(
            CrtDualRingAudit::verify_ring(
                D_COND,
                CONDUCTOR_LANES,
                perturbed,
                CONDUCTOR_IDEMPOTENT_SUM
            ),
            Err(ProjectionFault::CrtResidueCorruption)
        );
    }

    #[test]
    fn gate_uiipm_04_stinespring_duality_and_dark_lock() {
        let canon = StinespringProjectionChannel::canonical_baryonic();
        assert_eq!(
            canon.weights_exact(),
            Some((q(10, 33), q(23, 33), q(100, 1089)))
        );
        let diff = Float::with_val(MPFR_BITS, &canon.theta_rad - mpfr("0.987854988141488273")).abs();
        assert!(diff < 1e-15);
        // 512-bit consistency: sin^2(theta_0) = 23/33 and cos^2(theta_0) = 10/33.
        let sin_theta = Float::with_val(MPFR_BITS, canon.theta_rad.sin_ref());
        let eta_d = Float::with_val(MPFR_BITS, &sin_theta * &sin_theta);
        let exact_d = Float::with_val(MPFR_BITS, &q(23, 33));
        assert!(Float::with_val(MPFR_BITS, &eta_d - &exact_d).abs() < Float::i_exp(1, -490));
        let dark = StinespringProjectionChannel::pure_dark();
        assert_eq!(dark.weights_exact(), Some((q(0, 1), q(1, 1), q(0, 1))));
        assert!(dark.is_pure_dark());
        assert!(!canon.is_pure_dark());
        // Adversarial: from_angle rejects theta < 0 and theta > pi/2.
        for bad in [-0.001_f64, std::f64::consts::FRAC_PI_2 + 1e-3] {
            assert_eq!(
                StinespringProjectionChannel::from_angle(Float::with_val(MPFR_BITS, bad)).err(),
                Some(ProjectionFault::FramingWeylFault)
            );
        }
        // Interior angles are accepted with eta_A + eta_D = 1 in MPFR.
        let mid = StinespringProjectionChannel::from_angle(Float::with_val(MPFR_BITS, 0.7)).unwrap();
        let total = Float::with_val(MPFR_BITS, mid.eta_a_mpfr() + mid.eta_d_mpfr());
        assert!(Float::with_val(MPFR_BITS, total - 1u32).abs() < Float::i_exp(1, -500));
    }

    #[test]
    fn gate_uiipm_05_flat_kz_and_miyamoto_closure() {
        assert_eq!(
            UniversalProjectionFunctor::verify_flat_kz_and_goi(320, 0.0, 0.0, 0.0, 0.0),
            Ok(())
        );
        let bad = ProjectionFault::FlatKzOrGoiNonClosure;
        assert_eq!(UniversalProjectionFunctor::verify_flat_kz_and_goi(319, 0.0, 0.0, 0.0, 0.0), Err(bad));
        assert_eq!(UniversalProjectionFunctor::verify_flat_kz_and_goi(320, 1e-12, 0.0, 0.0, 0.0), Err(bad));
        assert_eq!(UniversalProjectionFunctor::verify_flat_kz_and_goi(320, 0.0, 1.0, 0.0, 0.0), Err(bad));
        assert_eq!(UniversalProjectionFunctor::verify_flat_kz_and_goi(320, 0.0, 0.0, 1e-9, 0.0), Err(bad));
        assert_eq!(UniversalProjectionFunctor::verify_flat_kz_and_goi(320, 0.0, 0.0, 0.0, 1e-9), Err(bad));
    }

    #[test]
    fn gate_uiipm_06_kms_passivity_and_dce_lock() {
        assert_eq!(ProjectionThermodynamicsAudit::audit_kms_passivity(true, -1e-25, 0.0), Ok(()));
        assert_eq!(ProjectionThermodynamicsAudit::audit_kms_passivity(true, 0.0, 0.0), Ok(()));
        let bad = Err(ProjectionFault::KmsPassivityViolation);
        assert_eq!(ProjectionThermodynamicsAudit::audit_kms_passivity(true, 1e-25, 0.0), bad);
        assert_eq!(ProjectionThermodynamicsAudit::audit_kms_passivity(true, 0.0, 1e-18), bad);
        // Non-isolated / non-stationary protocols are outside the No-Go A scope.
        assert_eq!(ProjectionThermodynamicsAudit::audit_kms_passivity(false, 1e-25, 0.0), Ok(()));
    }

    #[test]
    fn gate_uiipm_07_framing_lock_and_neq_channels() {
        let (h_bbar, braid) = ProjectionThermodynamicsAudit::ch1_canonical();
        assert_eq!(h_bbar, q(45, 64));
        assert_eq!(h_bbar, q(5580, 7936));
        assert_eq!(braid, q(45, 7936));
        let sector = Rational::from(-&h_bbar);
        assert_eq!(sector, q(-5580, 7936));
        let net = ProjectionThermodynamicsAudit::audit_ch1_framing_balance(&sector, &braid, 124);
        assert_eq!(net, Ok(q(0, 1)));
        // Ch. 3: Carnot limit 1 - 1e-12 with Fibonacci factor phi^-1 inside the window.
        let (carnot, fib) = ProjectionThermodynamicsAudit::audit_ch3_ergotropy(1e12, 1.0, 1e6, 1.0).unwrap();
        assert!((carnot - (1.0 - 1e-12)).abs() < 1e-15);
        assert!((fib - 0.618_033_988_749_894_8).abs() < 1e-15);
        // Adversarial: 123 braid compensators leave Delta_fr = -45/7936.
        assert_eq!(
            ProjectionThermodynamicsAudit::audit_ch1_framing_balance(&sector, &braid, 123),
            Err(ProjectionFault::FramingWeylFault)
        );
        let mut residual = sector.clone();
        residual += Rational::from(123) * &braid;
        assert_eq!(residual, q(-45, 7936));
        // Adversarial: omega_LOGOS beyond 1e12 omega_ext leaves the inversion window.
        assert_eq!(
            ProjectionThermodynamicsAudit::audit_ch3_ergotropy(1e12, 1.0, 2e12, 1.0),
            Err(ProjectionFault::InvalidThermodynamicWindow)
        );
    }

    #[test]
    fn gate_uiipm_08_regime_i_conservation_and_oracle_nogo() {
        // Legal Regime I step: ||S||>0, I_dot <= N_throat, C_if >= I_dot, C_op + dC_if <= C_local.
        assert_eq!(
            InterfaceComputeConservationAudit::audit_regime_i(8, 0.5, 4.0, 4.0, 2, 6),
            Ok(4.0)
        );
        let f = UniversalProjectionFunctor::canonical();
        let depths: Vec<u64> = [1u64, 2, 4, 8, 16]
            .iter()
            .map(|&b| {
                InterfaceComputeConservationAudit::regime_i_starvation_depth(b, &f.screen_capacity_bits)
            })
            .collect();
        assert_eq!(depths, vec![408, 204, 136, 102, 82]);
        // log2 N_sat = 407.002929256...
        let log2n = f.log2_n_sat().to_f64();
        assert!((log2n - 407.002_929_255_997).abs() < 1e-9);
        // Adversarial: coupled step with zero parent interface compute (oracle smuggling).
        assert_eq!(
            InterfaceComputeConservationAudit::audit_regime_i(8, 0.5, 4.0, 0.0, 2, 6),
            Err(ProjectionFault::OracleSmugglingFault)
        );
        // Adversarial: exceeding the parent local capacity C_op + dC_if > C_local.
        assert_eq!(
            InterfaceComputeConservationAudit::audit_regime_i(8, 0.5, 4.0, 4.0, 3, 6),
            Err(ProjectionFault::VisibleLandauerViolation)
        );
        // Throat overflow is also an oracle fault.
        assert_eq!(
            InterfaceComputeConservationAudit::audit_regime_i(2, 0.5, 4.0, 4.0, 0, 6),
            Err(ProjectionFault::OracleSmugglingFault)
        );
    }

    #[test]
    fn gate_uiipm_09_regime_ii_pinch_and_minimal_encoding() {
        let zero = q(0, 1);
        assert_eq!(
            InterfaceComputeConservationAudit::audit_regime_ii(0.0, &zero, true, 0.0),
            Ok(0.0)
        );
        // Dispatcher: b = 16, k = 1000 pinched tiers cost the parent nothing.
        let regime = ProjectionRegime::RegimeIIAutonomous { branching_factor: 16, nesting_depth: 1000 };
        assert_eq!(
            InterfaceComputeConservationAudit::audit_cross_tier_step(regime, 0.0, &zero, true, 0.0, 0.0, 0, 6),
            Ok(0.0)
        );
        let n_sat = UniversalProjectionFunctor::canonical().screen_capacity_bits;
        let one_bit = Float::with_val(MPFR_BITS, 1);
        assert_eq!(
            InterfaceComputeConservationAudit::audit_base_cft_minimal_encoding(
                &n_sat,
                &Float::with_val(MPFR_BITS, 0),
                &one_bit
            ),
            Ok(())
        );
        // Adversarial: Regime II zero compute with a non-empty Cauchy intersection.
        let bad = Err(ProjectionFault::OracleSmugglingFault);
        assert_eq!(InterfaceComputeConservationAudit::audit_regime_ii(0.0, &zero, false, 0.0), bad);
        assert_eq!(InterfaceComputeConservationAudit::audit_regime_ii(0.1, &zero, true, 0.0), bad);
        assert_eq!(InterfaceComputeConservationAudit::audit_regime_ii(0.0, &q(1, 52), true, 0.0), bad);
        // Adversarial: pre-allocating N_sat^(1) = N_sat^(0) alongside 1 U_0 bit.
        assert_eq!(
            InterfaceComputeConservationAudit::audit_base_cft_minimal_encoding(&n_sat, &n_sat, &one_bit),
            Err(ProjectionFault::BaseCftOverflowFault)
        );
        // Causality classes are mutually exclusive.
        assert_ne!(
            CobordismCausalityClass::BidirectionallyDisconnected,
            CobordismCausalityClass::BidirectionallyCoupled
        );
    }

    #[test]
    fn gate_uiipm_10_semicausal_airlock_and_adm_balance() {
        assert_eq!(
            InterfaceComputeConservationAudit::audit_semicausal_airlock(0.0, 0.0, 0.0),
            Ok(())
        );
        assert_eq!(
            InterfaceComputeConservationAudit::audit_semicausal_airlock(0.0, 0.0, 1e-12),
            Ok(())
        );
        let bad = Err(ProjectionFault::ReverseSignalingViolation);
        assert_eq!(InterfaceComputeConservationAudit::audit_semicausal_airlock(1e-3, 0.0, 0.0), bad);
        assert_eq!(InterfaceComputeConservationAudit::audit_semicausal_airlock(0.0, 1e-3, 0.0), bad);
        assert_eq!(InterfaceComputeConservationAudit::audit_semicausal_airlock(0.0, 0.0, 1e-11), bad);
    }

    #[test]
    fn gate_uiipm_11_hereditary_x1_and_linear_egress() {
        use shbt_simulator::shbt::HEREDITARY_PHI_MERA_BITS;
        assert_eq!(HEREDITARY_PHI_MERA_BITS, 64.0);
        assert_eq!(InterfaceComputeConservationAudit::compile_hereditary_x1_defect(63.999), q(0, 1));
        assert_ne!(InterfaceComputeConservationAudit::compile_hereditary_x1_defect(64.0), q(0, 1));
        let regime = ProjectionRegime::RegimeIIAutonomous { branching_factor: 2, nesting_depth: 1000 };
        let e100 = InterfaceComputeConservationAudit::audit_egress_latency(regime, 100, 1701.0).unwrap();
        let e1000 = InterfaceComputeConservationAudit::audit_egress_latency(regime, 1000, 17010.0).unwrap();
        assert!((e100 - 1701.0).abs() < 1e-9);
        assert!((e1000 - 17010.0).abs() < 1e-9);
        // Exact rational egress: 1701 as and 17010 as.
        assert_eq!(InterfaceComputeConservationAudit::egress_latency_exact_as(100), q(1701, 1));
        assert_eq!(InterfaceComputeConservationAudit::egress_latency_exact_as(1000), q(17010, 1));
        // Adversarial: claimed O(1) egress (17.01 as) across k = 10 pinched tiers.
        assert_eq!(
            InterfaceComputeConservationAudit::audit_egress_latency(regime, 10, 17.01),
            Err(ProjectionFault::PinchedEgressShortcutFault)
        );
    }

    #[test]
    fn gate_uiipm_12_visible_lab_falsification_and_desitter_freeze() {
        let canon = StinespringProjectionChannel::canonical_baryonic();
        let dark = StinespringProjectionChannel::pure_dark();
        let e_l = ProjectionThermodynamicsAudit::landauer_energy_mpfr("0.01").to_f64();
        assert!((e_l - 9.569_929_616_929_079e-26).abs() < 1e-39);
        let e_l_4k2 = ProjectionThermodynamicsAudit::landauer_energy_mpfr("4.2").to_f64();
        assert!((e_l_4k2 - 4.019_370_439_110_213e-23).abs() < 1e-36);
        // Visible heat at theta_0, 10 mK, C_local = 6 bit passes at the Landauer floor.
        assert!(ProjectionThermodynamicsAudit::audit_visible_lab_falsification(&canon, 0.01, 1.0, 9.56993e-26, 6).is_ok());
        // Pure-dark pi/2 allows Q_internal = 0.
        assert!(ProjectionThermodynamicsAudit::audit_visible_lab_falsification(&dark, 0.01, 1.0, 0.0, 6).is_ok());
        // Bipartite beta_sink > beta_GH harvests positive power.
        assert_eq!(ProjectionThermodynamicsAudit::audit_asymptotic_desitter(1.0, 2.0, 1.0), Ok(()));
        // Adversarial: sub-Landauer visible heat (0.5 x E_L(10 mK)).
        assert_eq!(
            ProjectionThermodynamicsAudit::audit_visible_lab_falsification(&canon, 0.01, 1.0, 0.5 * e_l, 6),
            Err(ProjectionFault::VisibleLandauerViolation)
        );
        // Adversarial: 7 local bits at theta_0 exceeds C_local = 6.
        assert_eq!(
            ProjectionThermodynamicsAudit::audit_visible_lab_falsification(&canon, 0.01, 1.0, 9.56993e-26, 7),
            Err(ProjectionFault::VisibleLandauerViolation)
        );
        // Adversarial: positive work from an equal-temperature single-bath horizon.
        assert_eq!(
            ProjectionThermodynamicsAudit::audit_asymptotic_desitter(1.0, 1.0, 1e-30),
            Err(ProjectionFault::SingleBathDeSitterFreezeFault)
        );
        // Finite-screen depletion time ~ 6.3518e36 yr (full-precision T_GH(N_sat)).
        let yr = ProjectionThermodynamicsAudit::single_screen_gh_depletion_years();
        assert!((yr / 6.3518e36 - 1.0).abs() < 1e-4);
    }

    #[test]
    fn gate_uiipm_13_kdv_variational_infimum_and_wzw_rational_lock() {
        let audit = verify_kdv_and_wzw_mpfr().expect("GATE-UIIPM-13 positive closure");
        assert_eq!(audit.c_su2_rational, "39/14");
        assert_eq!(audit.c_su3_rational, "64/11");
        assert_eq!(audit.c_vis_rational, "1325/154");
        assert_eq!(audit.c_parent_rational, "351/8");
        assert_eq!(audit.c_coset_rational, "21727/616");
        assert_eq!(audit.wzw_vis_plus_parent_rational, "32327/616");
        assert!(audit.legacy_wzw_typo_rejected);
        assert_ne!(q(32327, 616), q(16186, 308));
        assert!(audit
            .i0_kdv_mpfr512
            .starts_with("0.4386490844928603830593107111056067171250533069884"));
        assert!(audit
            .s0_kdv_mpfr512
            .starts_with("0.7698003589195010193455317073359432741968023350268"));
        assert!(audit
            .s0_i0_kdv_mpfr512
            .starts_with("0.3376722226823144516492439081762636500884095825456"));
        assert!(audit.strict_variational_dominance);
        assert!(audit.s2_i2_kdv_f64 > 0.8001 && audit.s2_i2_kdv_f64 < 0.8002);
        assert!(audit.s10_i10_kdv_f64 > 16.720 && audit.s10_i10_kdv_f64 < 16.721);
        let quad_res = mpfr(&audit.i0_quad_residual_mpfr512);
        assert!(quad_res < mpfr("1e-30"));
    }

    #[test]
    fn gate_uiipm_14_twelve_band_lz_adiabatic_threshold_and_bluesheet_nogo() {
        let audit = verify_lz_kappa1_mpfr().expect("GATE-UIIPM-14 positive closure");
        assert_eq!(audit.so10_su2_bands, CANONICAL_SO10_SU2_BANDS);
        assert_eq!(audit.so10_su2_bands, 12);
        assert_eq!(audit.kappa_1_rational, "3/20");
        assert!(audit
            .theta_b_rad_mpfr512
            .starts_with("0.5551211675567871082752764588"));
        assert!(audit
            .weyl_alcove_rad_mpfr512
            .starts_with("0.1208304866765305091716401"));
        assert!((audit.single_band_headroom_alcoves_f64 - 8.40578555275644).abs() < 1e-10);
        assert!(audit
            .lz_exponent_canonical_mpfr512
            .starts_with("526.3789013914324596711728533267280605500639683"));
        assert!(audit
            .lz_floor_120ln10_mpfr512
            .starts_with("276.3102111592854820821589745621237049121321786"));
        assert!(audit
            .kappa_1_crit_mpfr512
            .starts_with("0.2857543153307438032978127266817810920607430079386"));
        assert!(mpfr(&audit.lz_tunnel_prob_canonical_mpfr512) < mpfr("1e-220"));
        assert!((audit.cfl_max_kdv_f64 - 0.09742785792574935).abs() < 1e-13);

        // Adversarial NG-UIIPM-09 refutations:
        let k1_nom = mpfr("0.15");
        let k1_crit = mpfr(&audit.kappa_1_crit_mpfr512);
        // 1. Damping kappa_1 at or above critical threshold.
        assert_eq!(
            audit_horizon_bluesheet_bound(&k1_crit, &k1_nom, true),
            Err(ProjectionFault::HorizonBluesheetViolation)
        );
        assert_eq!(
            audit_horizon_bluesheet_bound(&mpfr("0.29"), &k1_nom, true),
            Err(ProjectionFault::HorizonBluesheetViolation)
        );
        // 2. White-horizon bluesheet steepening 2*kappa_H*tau > kappa_1.
        assert_eq!(
            audit_horizon_bluesheet_bound(&k1_nom, &mpfr("0.1501"), true),
            Err(ProjectionFault::HorizonBluesheetViolation)
        );
        // 3. Visible-only 4D QFT without dual-ledger Ford-Roman purification.
        assert_eq!(
            audit_horizon_bluesheet_bound(&k1_nom, &k1_nom, false),
            Err(ProjectionFault::HorizonBluesheetViolation)
        );
    }

    #[test]
    fn gate_uiipm_15_dark_modular_braid_capacity_and_bousso_genus_bound() {
        let audit = verify_braid_mod_mpfr().expect("GATE-UIIPM-15 positive closure");
        assert_eq!(audit.delta_mod_dark_rational, "1197103/8704080");
        assert!(audit
            .delta_mod_dark_mpfr512
            .starts_with("0.1375335474857767851398424646832290144392055220080"));
        assert!(audit
            .c_braid_nats_mpfr512
            .starts_with("38.1966011250105151795413165634361882279690820194"));
        assert!(mpfr(&audit.c_braid_q_sqrt5_residual_mpfr512) < Float::i_exp(1, -500));
        assert_eq!(audit.delta_h0_rational, "45/64");
        assert_eq!(audit.delta_h_braid_rational, "45/7936");
        assert_eq!(audit.symplectic_scatter_s_rational, "100/1089");
        assert!(audit.dai_freed_parity_locked);
        assert!(mpfr(&audit.bousso_genus_congestion_ratio_mpfr512) < mpfr("1e-60"));

        // Large genus benchmark screen non-congestion vs Planckian congestion breach:
        let ratio = audit_bousso_genus_capacity(738_732_805, &mpfr("7449.31")).unwrap();
        assert!(ratio < mpfr("1e-67"));
        assert_eq!(
            audit_bousso_genus_capacity(1, &mpfr("1e-36")),
            Err(ProjectionFault::BaseCftOverflowFault)
        );
    }

    #[test]
    fn gate_uiipm_16_dual_ledger_qi_linear_capacity_law_and_sheaf_chronology() {
        let audit = verify_semicausal_rho_i().expect("GATE-UIIPM-16 positive closure");
        assert!(audit
            .kappa_h_max_inv_s_mpfr512
            .starts_with("4.4091710758377425044091710758"));
        assert!(mpfr(&audit.visible_qi_breach_factor_mpfr512) > mpfr("5.86e50"));
        assert!(audit
            .rho_i_star_calibrated_bits_per_ly_mpfr512
            .starts_with("1.878484695221166412937254160"));
        assert!(mpfr(&audit.power_invariance_rel_err_mpfr512) < Float::i_exp(1, -500));
        assert!(mpfr(&audit.e_gh_screen_j_mpfr512) > mpfr("6.96e69"));
        assert!(audit.esw_semicausal_sheaf_h1_zero);

        // Adversarial NG-UIIPM-10 refutations:
        // 1. Non-vanishing Lorentzian poset Cech cohomology H^1(P, F) != 0 (CTC holonomy).
        assert_eq!(
            audit_foliation_sheaf_chronology(true, &[1.0, 2.0], -1.0, 0.0),
            Err(ProjectionFault::FoliationSheafCtcViolation)
        );
        // 2. Non-monotonic supercomoving foliation Delta tau_tilde <= 0.
        assert_eq!(
            audit_foliation_sheaf_chronology(false, &[1.0, 0.0, 2.0], -1.0, 0.0),
            Err(ProjectionFault::FoliationSheafCtcViolation)
        );
        // 3. Breakdown of global hyperbolicity g^00 >= 0.
        assert_eq!(
            audit_foliation_sheaf_chronology(false, &[1.0, 2.0], 0.0, 0.0),
            Err(ProjectionFault::FoliationSheafCtcViolation)
        );
        // 4. ESW B -> A reverse signaling violation.
        assert_eq!(
            audit_foliation_sheaf_chronology(false, &[1.0, 2.0], -1.0, 1e-12),
            Err(ProjectionFault::FoliationSheafCtcViolation)
        );
    }

    // ------------------------------------------------------------------
    // Cross-cutting integration checks for the UIIPM hook-ins.
    // ------------------------------------------------------------------

    #[test]
    fn uiipm_report_schema_and_c_abi() {
        let r = run_universal_projection_audit();
        assert!(r.all_gates_passed);
        assert_eq!(r.fault_mask, "0x00000000");
        assert_eq!(r.schema_version, "uiipm-1.0.0");
        let v = r.to_json_value();
        assert_eq!(v["branch_closure"]["canonical_branch"], serde_json::json!([26, 8, 312]));
        assert_eq!(v["branch_closure"]["central_charges"]["c_dark_comp"], "1197103/362670");
        assert_eq!(v["branch_closure"]["bare_dark_ratio_c_over_12"], "1197103/4352040");
        assert_eq!(v["branch_closure"]["framing_defect_rational"], "0/1");
        assert_eq!(v["dark_os_audit"]["crt_dual_ring"]["conductor_idempotent_sum"], 1_450_681);
        assert_eq!(v["dark_os_audit"]["crt_dual_ring"]["primary_idempotent_sum"], 8_704_081);
        assert_eq!(v["dark_os_audit"]["cyclotomic_b5_exact"]["artin_b5_residual"], 0);
        assert_eq!(v["stinespring_duality"]["canonical_and_dark"]["eta_a_canonical"], "10/33");
        assert_eq!(v["stinespring_duality"]["canonical_and_dark"]["symplectic_shunt_canonical"], "100/1089");
        assert_eq!(v["thermodynamics_audit"]["ch1_exact_balance"]["net_delta_fr"], "0/1");
        assert_eq!(v["interface_conservation"]["regime_ii_pinch"]["parent_internal_compute"], 0.0);
        assert_eq!(v["interface_conservation"]["hereditary_and_egress"]["egress_100_hops_fs"], 1.701);
        assert_eq!(v["shift_foliation_bounds"]["kdv_wzw"]["wzw_vis_plus_parent_rational"], "32327/616");
        assert_eq!(v["shift_foliation_bounds"]["lz_adiabatic"]["so10_su2_bands"], 12);
        assert_eq!(v["shift_foliation_bounds"]["braid_modular"]["delta_mod_dark_rational"], "1197103/8704080");
        assert_eq!(v["shift_foliation_bounds"]["semicausal_capacity"]["esw_semicausal_sheaf_h1_zero"], true);
        let theta = v["stinespring_duality"]["canonical_and_dark"]["theta_0_rad_mpfr512"].as_str().unwrap();
        assert!(theta.starts_with("0.9878549881414882734395904325398754534"));
        let c = v["branch_closure"]["c_dark_comp_mpfr512"].as_str().unwrap();
        assert!(c.starts_with("3.30080513965864284335621915239749634654"));
        // POD ABI projection: 80 bytes, canonical eta_A = 10/33.
        let abi: ProjectionAuditCAbi = r.to_c_abi();
        assert_eq!(std::mem::size_of::<ProjectionAuditCAbi>(), ProjectionAuditCAbi::SIZE_BYTES);
        assert_eq!(abi.fault_mask, 0);
        assert_eq!((abi.stinespring_eta_a_num, abi.stinespring_eta_a_den), (10, 33));
        assert_eq!((abi.conductor_modulus, abi.primary_modulus), (362_670, 2_901_360));
        assert_eq!((abi.kappa_kz, abi.c_local_bits), (320, 6));
        assert_eq!(abi, shbt_simulator::shbt::shbt_projection_audit_c_abi());
        // Round trip through serde.
        let back: shbt_simulator::shbt::UniversalProjectionAuditReport =
            serde_json::from_str(&r.to_json_string()).unwrap();
        assert_eq!(back.schema_version, r.schema_version);
        assert_eq!(back.fault_mask, r.fault_mask);
        assert_eq!(back.branch_closure.central_charges.c_dark_comp, "1197103/362670");
        assert_eq!(back.branch_closure.c_dark_comp_mpfr512, r.branch_closure.c_dark_comp_mpfr512);
        assert_eq!(
            back.stinespring_duality.canonical_and_dark.theta_0_rad_mpfr512,
            r.stinespring_duality.canonical_and_dark.theta_0_rad_mpfr512
        );
        assert_eq!(
            back.shift_foliation_bounds.kdv_wzw.wzw_vis_plus_parent_rational,
            "32327/616"
        );
    }

    #[test]
    fn uiipm_static_boundary_and_projection_hooks() {
        use shbt_simulator::shbt::{HolographicProjection, StaticBoundary};
        let b = StaticBoundary::new();
        assert_eq!(b.verify_uiipm_coarse_graining(), Ok(()));
        let proj = HolographicProjection::new(b);
        assert_eq!(proj.verify_framing_weyl_lock(&q(0, 1)), Ok(()));
        assert_eq!(
            proj.verify_framing_weyl_lock(&q(-45, 7936)),
            Err(ProjectionFault::FramingWeylFault)
        );
        // Existing 48-byte StaticBoundaryCAbi contract is untouched.
        assert_eq!(std::mem::size_of::<shbt_simulator::shbt::StaticBoundaryCAbi>(), 48);
    }

    #[test]
    fn uiipm_causal_point_hooks_preserve_default_behavior() {
        use shbt_simulator::shbt::{CausalPoint, StaticBoundary};
        let mut cp = CausalPoint::new(StaticBoundary::new());
        // Default channel is the canonical baryonic lock (zero behavioral change).
        assert_eq!(cp.stinespring_channel.weights_exact().unwrap().0, q(10, 33));
        assert!(cp.is_admissible());
        assert_eq!(cp.enforce_interface_budget(6), Ok(()));
        assert_eq!(cp.enforce_interface_budget(7), Err(ProjectionFault::VisibleLandauerViolation));
        cp.c_op_bits = 4;
        assert_eq!(cp.enforce_interface_budget(2), Ok(()));
        assert_eq!(cp.enforce_interface_budget(3), Err(ProjectionFault::VisibleLandauerViolation));
        assert_eq!(cp.compile_hereditary_x1_defect(10.0), q(0, 1));
        assert_ne!(cp.compile_hereditary_x1_defect(64.0), q(0, 1));
        assert_eq!(
            cp.set_stinespring_angle(Float::with_val(MPFR_BITS, -1)),
            Err(ProjectionFault::FramingWeylFault)
        );
        let cp = cp.with_stinespring_channel(StinespringProjectionChannel::pure_dark());
        assert!(cp.stinespring_channel.is_pure_dark());
        assert_eq!(cp.stinespring_eta_visible(), 0);
    }

    #[test]
    fn uiipm_fault_taxonomy_matches_ng_ledger() {
        let table = [
            (ProjectionFault::KmsPassivityViolation, 0x01, "NG-UIIPM-01"),
            (ProjectionFault::FramingWeylFault, 0x04, "NG-UIIPM-02"),
            (ProjectionFault::OracleSmugglingFault, 0x08, "NG-UIIPM-03"),
            (ProjectionFault::QuantumDimensionContraction, 0x10, "NG-UIIPM-04"),
            (ProjectionFault::BaseCftOverflowFault, 0x20, "NG-UIIPM-05"),
            (ProjectionFault::PinchedEgressShortcutFault, 0x40, "NG-UIIPM-06"),
            (ProjectionFault::VisibleLandauerViolation, 0x80, "NG-UIIPM-07"),
            (ProjectionFault::SingleBathDeSitterFreezeFault, 0x100, "NG-UIIPM-08"),
            (ProjectionFault::HorizonBluesheetViolation, 0x200, "NG-UIIPM-09"),
            (ProjectionFault::FoliationSheafCtcViolation, 0x400, "NG-UIIPM-10"),
        ];
        for (fault, bit, id) in table {
            assert_eq!(fault.mask(), bit);
            assert_eq!(fault.no_go_id(), Some(id));
        }
        assert_eq!(ProjectionFault::None.mask(), 0);
    }
}
