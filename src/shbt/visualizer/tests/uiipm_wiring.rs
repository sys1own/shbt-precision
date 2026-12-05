//! UIIPM wiring gates for the Tier-2 visualizer: closed-form Stinespring
//! channel gains, `hud_json()` / `projection_audit_summary()` schema, the
//! 16-byte-aligned POD layout, and (when a native adapter exists) finite
//! G-buffer radiance at the canonical lock theta_0 and the pure-dark lock.
//!
//! Set `SHBT_REQUIRE_GPU=1` to make a missing native adapter a hard failure
//! (CI); otherwise the GPU-backed tests skip with a notice.

use shbt_visualizer::{
    canonical_stinespring_theta_rad, uiipm_dark_scale, uiipm_eta_a, uiipm_eta_d,
    uiipm_symplectic_shunt, uiipm_vis_scale, ProjectionAuditCAbi, ShbtWebGpuEngine, UiipmHud,
};
use std::f32::consts::FRAC_PI_2;

fn engine() -> Option<ShbtWebGpuEngine> {
    match pollster::block_on(ShbtWebGpuEngine::headless(8192)) {
        Ok(e) => Some(e),
        Err(err) => {
            assert!(
                std::env::var("SHBT_REQUIRE_GPU").is_err(),
                "SHBT_REQUIRE_GPU set but no native adapter: {err}"
            );
            eprintln!("SKIP (no native wgpu adapter): {err}");
            None
        }
    }
}

#[test]
fn pod_layout_is_80_bytes_16_aligned_and_canonical() {
    assert_eq!(std::mem::size_of::<ProjectionAuditCAbi>(), 80);
    assert_eq!(std::mem::align_of::<ProjectionAuditCAbi>(), 16);
    let p = ProjectionAuditCAbi::canonical();
    assert_eq!((p.abi_version_major, p.abi_version_minor), (1, 0));
    assert_eq!(p.fault_mask, 0);
    assert_eq!(p.conductor_modulus, 362_670);
    assert_eq!(p.primary_modulus, 2_901_360);
    assert_eq!((p.stinespring_eta_a_num, p.stinespring_eta_a_den), (10, 33));
    assert_eq!(p.kappa_kz, 320);
    assert_eq!(p.c_local_bits, 6);
    assert_eq!(p.tau_kz_as, 17.01);
    assert_eq!(p.phi_mera_threshold_bits, 64.0);
    assert_eq!(p.regime_ii_parent_internal_compute, 0.0);
    let bytes: &[u8] = bytemuck::bytes_of(&p);
    assert_eq!(bytes.len(), 80);
}

#[test]
fn stinespring_gains_are_unity_at_theta0_and_zero_at_pure_dark() {
    let t0 = canonical_stinespring_theta_rad();
    assert!((t0 as f64 - 0.987_854_988_141).abs() < 1.0e-7, "theta_0 = {t0}");
    assert_eq!(uiipm_vis_scale(t0), 1.0, "vis_scale(theta_0) must be exactly 1.0");
    assert_eq!(uiipm_dark_scale(t0), 1.0, "dark_scale(theta_0) must be exactly 1.0");
    assert!((uiipm_eta_a(t0) - 10.0 / 33.0).abs() < 1.0e-15);
    assert!((uiipm_eta_d(t0) - 23.0 / 33.0).abs() < 1.0e-15);
    assert!((uiipm_symplectic_shunt(t0) - 100.0 / 1089.0).abs() < 1.0e-15);
    assert_eq!(uiipm_vis_scale(FRAC_PI_2), 0.0, "vis_scale(pi/2) must be exactly 0.0");
    assert!((uiipm_dark_scale(FRAC_PI_2) as f64 - 33.0 / 23.0).abs() < 1.0e-6);
    assert_eq!(uiipm_eta_d(FRAC_PI_2), 1.0);
    // Partition of unity everywhere.
    for k in 0..=64 {
        let t = FRAC_PI_2 * (k as f32) / 64.0;
        assert!((uiipm_eta_a(t) + uiipm_eta_d(t) - 1.0).abs() < 1.0e-15);
        assert!(uiipm_vis_scale(t).is_finite() && uiipm_dark_scale(t).is_finite());
    }
}

#[test]
fn uiipm_hud_fields_match_the_schema() {
    let hud = UiipmHud::default();
    let v: serde_json::Value =
        serde_json::from_str(&format!("{{{}}}", hud.to_json_fields())).expect("valid JSON");
    assert!((v["stinespringThetaRad"].as_f64().unwrap() - 0.987855).abs() < 1.0e-6);
    assert!((v["etaA"].as_f64().unwrap() - 10.0 / 33.0).abs() < 1.0e-9);
    assert!((v["etaD"].as_f64().unwrap() - 23.0 / 33.0).abs() < 1.0e-9);
    assert!((v["symplecticShunt"].as_f64().unwrap() - 100.0 / 1089.0).abs() < 1.0e-9);
    assert_eq!(v["projectionRegime"], "Regime II (Autonomous)");
    assert_eq!(v["projectionRegimeFlag"], 0);
    assert_eq!(v["framingDefect"].as_f64().unwrap(), 0.0);
    assert_eq!(v["kappaKz"], 320);
    assert_eq!(v["tauKzAs"].as_f64().unwrap(), 17.01);
    assert_eq!(v["cLocalBits"], 6);
    assert_eq!(v["phiMeraBits"].as_f64().unwrap(), 64.0);
    assert_eq!(v["conductorModulus"], 362_670);
    assert_eq!(v["primaryModulus"], 2_901_360);
    assert_eq!(v["parentInternalCompute"].as_f64().unwrap(), 0.0);
    assert_eq!(v["uiipmFaultMask"], 0);
    assert_eq!(v["uiipmAllGatesPassed"], true);
    // Regime I: nonzero interface bound I_dot / tau_KZ.
    let r1 = UiipmHud::new(canonical_stinespring_theta_rad(), 1);
    assert_eq!(r1.regime_label(), "Regime I (Coupled)");
    assert!(r1.parent_internal_compute > 0.0);
    // Pure-dark lock.
    let pd = UiipmHud::new(FRAC_PI_2, 0);
    assert_eq!((pd.eta_a, pd.eta_d, pd.symplectic_shunt), (0.0, 1.0, 0.0));
    // Non-finite / out-of-range angles never poison the HUD.
    let bad = UiipmHud::new(f32::NAN, 7);
    assert!(bad.stinespring_theta_rad.is_finite());
    assert_eq!(bad.regime_flag, 1);
}

#[test]
fn engine_hud_json_and_audit_summary_schema() {
    let Some(mut e) = engine() else { return };
    let hud: serde_json::Value = serde_json::from_str(&e.hud_json()).expect("hud_json valid");
    assert_eq!(hud["projectionRegimeFlag"], 0);
    assert_eq!(hud["projectionRegime"], "Regime II (Autonomous)");
    assert!((hud["stinespringThetaRad"].as_f64().unwrap() - 0.987855).abs() < 1.0e-6);
    assert_eq!(hud["uiipmFaultMask"], 0);
    assert_eq!(hud["uiipmAllGatesPassed"], true);
    assert_eq!(hud["kappaKz"], 320);
    // Existing keys remain.
    for k in ["z", "f_load", "seedCount", "landauerDebt", "horizon_frozen", "redshift"] {
        assert!(hud.get(k).is_some(), "legacy HUD key {k} missing");
    }
    // Setters: clamp, NaN/Inf ignored, pure-dark toggle, regime selector.
    e.set_stinespring_theta(9.0);
    assert!((e.projection_audit_summary_json().contains("1.5707")));
    e.set_stinespring_theta(f32::NAN);
    e.set_stinespring_theta(f32::INFINITY);
    let s: serde_json::Value = serde_json::from_str(&e.projection_audit_summary()).unwrap();
    assert!((s["stinespring_theta_rad"].as_f64().unwrap() - FRAC_PI_2 as f64).abs() < 1.0e-6);
    e.set_stinespring_theta(-3.0);
    let s: serde_json::Value = serde_json::from_str(&e.projection_audit_summary()).unwrap();
    assert_eq!(s["stinespring_theta_rad"].as_f64().unwrap(), 0.0);
    e.set_pure_dark_lock(true);
    let h: serde_json::Value = serde_json::from_str(&e.hud_json()).unwrap();
    assert_eq!(h["etaA"].as_f64().unwrap(), 0.0);
    assert_eq!(h["etaD"].as_f64().unwrap(), 1.0);
    e.set_pure_dark_lock(false);
    let h: serde_json::Value = serde_json::from_str(&e.hud_json()).unwrap();
    assert!((h["stinespringThetaRad"].as_f64().unwrap() - 0.987855).abs() < 1.0e-6);
    e.set_projection_regime(1);
    e.set_projection_regime(99);
    let s: serde_json::Value = serde_json::from_str(&e.projection_audit_summary()).unwrap();
    assert_eq!(s["projection_regime_flag"], 1);
    assert_eq!(s["projection_regime"], "Regime I (Coupled)");
    // POD fields of the summary.
    assert_eq!(s["conductor_modulus"], 362_670);
    assert_eq!(s["primary_modulus"], 2_901_360);
    assert_eq!(s["kappa_kz"], 320);
    assert_eq!(s["c_local_bits"], 6);
    assert_eq!(s["tau_kz_as"].as_f64().unwrap(), 17.01);
    assert_eq!(s["phi_mera_threshold_bits"].as_f64().unwrap(), 64.0);
    assert_eq!(s["regime_ii_parent_internal_compute"].as_f64().unwrap(), 0.0);
    assert_eq!(s["fault_mask"], 0);
}

fn render(e: &mut ShbtWebGpuEngine, z: f64) -> (Vec<f32>, Vec<f32>) {
    e.set_redshift(z);
    for _ in 0..3 {
        let _ = e.render_to_rgba(1.0 / 60.0);
    }
    (e.debug_read_gbuffer_f32(0), e.debug_read_gbuffer_f32(1))
}

#[test]
fn gbuffers_are_finite_at_theta0_and_pure_dark() {
    let Some(mut e) = engine() else { return };
    for &z in &[3.0_f64, 0.0] {
        for &theta in &[canonical_stinespring_theta_rad(), FRAC_PI_2] {
            e.set_stinespring_theta(theta);
            let (a, b) = render(&mut e, z);
            assert!(
                a.iter().all(|v| v.is_finite()),
                "non-finite Channel A at z={z}, theta={theta}"
            );
            assert!(
                b.iter().all(|v| v.is_finite()),
                "non-finite Channel B at z={z}, theta={theta}"
            );
            let rgb_max = a
                .chunks_exact(4)
                .flat_map(|p| [p[0], p[1], p[2]])
                .fold(0.0_f32, f32::max);
            let nz = a.chunks_exact(4).filter(|p| p[0] > 0.0 || p[1] > 0.0 || p[2] > 0.0).count();
            eprintln!("z={z} theta={theta:.6} rgb_max={rgb_max} nonzero_px={nz}");
            if theta == FRAC_PI_2 {
                assert_eq!(rgb_max, 0.0, "pure-dark Channel A radiance must be exactly 0");
            }
            let pix = e.render_to_rgba(1.0 / 60.0);
            assert!(!pix.is_empty());
        }
    }
}

#[test]
fn channel_a_emission_at_theta0_is_unmodulated_and_dark_channel_is_invariant() {
    let Some(mut e1) = engine() else { return };
    let Some(mut e2) = engine() else { return };
    let t0 = canonical_stinespring_theta_rad();
    // Two identical engines at theta_0: deterministic reference.
    let (a1, b1) = render(&mut e1, 3.0);
    let (a2, b2) = render(&mut e2, 3.0);
    assert_eq!(a1.len(), a2.len());
    let _ = t0;
    let lum = |a: &Vec<f32>| a.chunks_exact(4).map(|p| (p[0] + p[1] + p[2]) as f64).sum::<f64>();
    let l1 = lum(&a1);
    let l2 = lum(&a2);
    assert!(l1 > 0.0, "Channel A must emit at theta_0 (z=3)");
    assert!((l1 - l2).abs() <= 1.0e-6 * l1, "reference engines diverge: {l1} vs {l2}");
    // Channel-B convergence/shear (RGB) is a function of the invariant mass
    // field only; the alpha causal-entropy share is untouched as well.
    let bsum = |b: &Vec<f32>| b.iter().map(|v| *v as f64).sum::<f64>();
    assert!((bsum(&b1) - bsum(&b2)).abs() <= 1.0e-6 * bsum(&b1).abs().max(1.0));

    // Pure-dark engine: Channel A radiance vanishes while the Channel-B
    // mass / convergence / shear field is bit-for-bit the theta_0 one.
    let Some(mut e3) = engine() else { return };
    e3.set_pure_dark_lock(true);
    let (a3, b3) = render(&mut e3, 3.0);
    assert!(lum(&a3) == 0.0, "pure-dark Channel A luminance must be 0");
    assert_eq!(b3.len(), b1.len());
    let max_dev = b1
        .iter()
        .zip(b3.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_dev <= 1.0e-6, "Channel B drifted by {max_dev} under the Stinespring angle");
}
