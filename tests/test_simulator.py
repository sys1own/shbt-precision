"""Python unit tests for the SHBT simulator CLI/API, config parsing, and exports.

These tests require the compiled `shbt_simulator` Rust extension to be available
at `target/release/shbt_simulator.so` (or `target/release/libshbt_simulator.so`).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TARGET_RELEASE = REPO_ROOT / "target" / "release"
SO_NAME = TARGET_RELEASE / "shbt_simulator.so"
LIBSO_NAME = TARGET_RELEASE / "libshbt_simulator.so"
PYD_NAME = TARGET_RELEASE / "shbt_simulator.pyd"
DLL_NAME = TARGET_RELEASE / "shbt_simulator.dll"
LIBDLL_NAME = TARGET_RELEASE / "libshbt_simulator.dll"


def _ensure_extension() -> None:
    """Copy the compiled extension to the import name if needed and add to path."""
    try:
        import shbt_simulator
        return
    except ImportError:
        pass
    if not SO_NAME.exists() and LIBSO_NAME.exists():
        shutil.copy(LIBSO_NAME, SO_NAME)
    if not PYD_NAME.exists():
        if DLL_NAME.exists():
            shutil.copy(DLL_NAME, PYD_NAME)
        elif LIBDLL_NAME.exists():
            shutil.copy(LIBDLL_NAME, PYD_NAME)
    if not SO_NAME.exists() and not PYD_NAME.exists():
        pytest.skip("compiled shbt_simulator extension not found; run `cargo build --release`")
    if str(TARGET_RELEASE) not in sys.path:
        sys.path.insert(0, str(TARGET_RELEASE))


@pytest.fixture(scope="module", autouse=True)
def _rust_extension() -> None:
    _ensure_extension()


def _import_simulate():
    repo = str(REPO_ROOT)
    if repo not in sys.path:
        sys.path.insert(0, repo)
    import shbt_simulate
    return shbt_simulate


def _run_cli(args: list[str]) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    parts = [str(REPO_ROOT), str(TARGET_RELEASE)]
    if existing_pp:
        parts.append(existing_pp)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return subprocess.run(
        [sys.executable, "shbt_simulate.py", *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )


# ---------------------------------------------------------------------------
# API tests
# ---------------------------------------------------------------------------


def test_simulate_default_audit() -> None:
    shbt_simulate = _import_simulate()
    result = shbt_simulate.simulate({"mode": "audit"})
    assert result["config"]["branch"] == (26, 8, 312)
    assert result["config"]["seed"] == 0
    assert "metadata" in result
    assert result["metadata"]["version"] == shbt_simulate.__version__
    audit = result["audit"]
    assert audit["boundary_report"]["framing_defect"] == 0.0
    assert audit["boundary_report"]["modular_invariant"] is True
    assert audit["boundary_report"]["zero_energy_locked"] is True
    assert audit["boundary_report"]["projection_dimension_26_to_4"] is True
    assert audit["stress_energy_preserved"] is True
    assert len(audit["metric_slices"]) == 9
    assert len(audit["history_entries"]) == 9


def test_simulate_cosmology_mode() -> None:
    shbt_simulate = _import_simulate()
    result = shbt_simulate.simulate({"mode": "cosmology", "redshift_samples": 5})
    assert result["config"]["mode"] == "cosmology"
    assert "cosmology" in result
    assert len(result["cosmology"]) == 5
    assert all("tau" in s for s in result["cosmology"])


def test_simulate_baryogenesis_mode() -> None:
    shbt_simulate = _import_simulate()
    result = shbt_simulate.simulate({"mode": "baryogenesis", "particles": 256})
    assert result["config"]["mode"] == "baryogenesis"
    assert result["config"]["particles"] == 256
    # Canonical top-level keys
    assert "baryogenesis_identity" in result
    assert "benchmark_delta" in result
    assert isinstance(result["eta_b"], float)
    assert abs(result["eta_b"] - 6.449923359416e-10) < 1e-20
    assert abs(result["baryogenesis_identity"]["eta_b"] - 6.449923359416e-10) < 1e-20
    assert result["benchmark_delta"]["stress_energy_preserved"] is True
    # Backward-compatible nested alias
    assert result["baryogenesis"]["identity"]["eta_b"] == result["baryogenesis_identity"]["eta_b"]


def test_simulate_history_seed_reproducibility() -> None:
    shbt_simulate = _import_simulate()
    r1 = shbt_simulate.simulate({"mode": "history", "seed": 123, "redshift_samples": 5})
    r2 = shbt_simulate.simulate({"mode": "history", "seed": 123, "redshift_samples": 5})
    c1 = [e["selected_coordinate"] for e in r1["history"]]
    c2 = [e["selected_coordinate"] for e in r2["history"]]
    assert c1 == c2


def test_simulate_history_seed_changes_output() -> None:
    shbt_simulate = _import_simulate()
    r1 = shbt_simulate.simulate({"mode": "history", "seed": 0, "redshift_samples": 5})
    r2 = shbt_simulate.simulate({"mode": "history", "seed": 1, "redshift_samples": 5})
    c1 = [e["selected_coordinate"] for e in r1["history"]]
    c2 = [e["selected_coordinate"] for e in r2["history"]]
    assert c1 != c2


def test_simulate_history_succession_lifecycle() -> None:
    shbt_simulate = _import_simulate()
    result = shbt_simulate.simulate(
        {"mode": "history", "enable_succession": True, "succession_cycles": 3, "seed": 7}
    )
    assert "history" not in result
    succession = result["succession"]
    assert succession["cycles"] == 3
    assert succession["kernel_normalized"] is True
    assert len(succession["records"]) == 3
    for record in succession["records"]:
        assert record["phase"] == "re_rendered"
        assert len(record["kernel_probabilities"]) == 9
        assert abs(sum(record["kernel_probabilities"]) - 1.0) < 1e-9
        assert all(p >= 0.0 for p in record["kernel_probabilities"])
        assert abs(record["eta_dark"] - 23.0 / 33.0) < 1e-15
        assert record["admissible_candidates"] > 0


def test_simulate_history_succession_deterministic() -> None:
    shbt_simulate = _import_simulate()
    cfg = {"mode": "history", "enable_succession": True, "succession_cycles": 2, "seed": 11}
    r1 = shbt_simulate.simulate(dict(cfg))
    r2 = shbt_simulate.simulate(dict(cfg))
    t1 = [r["to_coordinate"] for r in r1["succession"]["records"]]
    t2 = [r["to_coordinate"] for r in r2["succession"]["records"]]
    assert t1 == t2


def test_simulator_derender_and_kernel_bindings() -> None:
    _ensure_extension()
    import shbt_simulator as rs

    sim = rs.ShbtSimulator()
    assert sim.is_observer_admissible() is True
    candidates, rho_b, rho_e = sim.build_succession_candidates()
    assert len(candidates) == 9 and len(rho_b) == 9 and len(rho_e) == 9
    kernel = sim.evaluate_succession_kernel(candidates, rho_b, rho_e)
    assert abs(sum(kernel) - 1.0) < 1e-12
    record = sim.terminate_and_derender().to_dict()
    assert abs(record["eta_dark"] - 23.0 / 33.0) < 1e-15
    assert abs(record["eta_visible"] - 10.0 / 33.0) < 1e-15
    assert record["topological_entropy"] == 0.0
    assert record["trace_norm"] == 1.0
    assert record["pointer_wavefunction"][2] == 1.0


def test_invalid_branch_raises() -> None:
    shbt_simulate = _import_simulate()
    with pytest.raises(ValueError):
        shbt_simulate.simulate({"branch": [1, 2]})


def test_invalid_mode_raises() -> None:
    shbt_simulate = _import_simulate()
    with pytest.raises(ValueError):
        shbt_simulate.simulate({"mode": "unknown"})


# ---------------------------------------------------------------------------
# Config parsing tests
# ---------------------------------------------------------------------------


def test_load_config_file_yaml(tmp_path: Path) -> None:
    shbt_simulate = _import_simulate()
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text("mode: audit\nseed: 7\nparticles: 256\n")
    cfg = shbt_simulate._load_config_file(cfg_path)
    assert cfg["mode"] == "audit"
    assert cfg["seed"] == 7
    assert cfg["particles"] == 256


def test_load_config_file_json(tmp_path: Path) -> None:
    shbt_simulate = _import_simulate()
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text('{"mode": "cosmology", "redshift_samples": 11}')
    cfg = shbt_simulate._load_config_file(cfg_path)
    assert cfg["mode"] == "cosmology"
    assert cfg["redshift_samples"] == 11


def test_cli_overrides_config_file(tmp_path: Path) -> None:
    shbt_simulate = _import_simulate()
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text("mode: audit\nseed: 7\n")
    parser = shbt_simulate._build_arg_parser()
    args = parser.parse_args(["--config", str(cfg_path), "--mode", "baryogenesis"])
    config = shbt_simulate._merge_with_cli(args)
    assert config["mode"] == "baryogenesis"
    assert config["seed"] == 7


def test_invalid_config_file_raises(tmp_path: Path) -> None:
    shbt_simulate = _import_simulate()
    cfg_path = tmp_path / "bad.yaml"
    cfg_path.write_text("mode: notamode\n")
    parser = shbt_simulate._build_arg_parser()
    args = parser.parse_args(["--config", str(cfg_path)])
    with pytest.raises((ValueError, Exception)):
        shbt_simulate._merge_with_cli(args)


# ---------------------------------------------------------------------------
# Export tests
# ---------------------------------------------------------------------------


def test_export_json(tmp_path: Path) -> None:
    shbt_simulate = _import_simulate()
    result = shbt_simulate.simulate({"mode": "cosmology", "redshift_samples": 3})
    out = tmp_path / "out.json"
    paths = shbt_simulate.export_result(result, out, fmt="json")
    assert paths == [out]
    data = json.loads(out.read_text())
    assert "cosmology" in data
    assert len(data["cosmology"]) == 3


def test_export_csv(tmp_path: Path) -> None:
    shbt_simulate = _import_simulate()
    result = shbt_simulate.simulate({"mode": "cosmology", "redshift_samples": 3})
    base = tmp_path / "slices"
    paths = shbt_simulate.export_result(result, base, fmt="csv")
    assert any(p.name.endswith("_metric_slices.csv") for p in paths)
    csv_path = next(p for p in paths if "metric_slices" in p.name)
    text = csv_path.read_text()
    lines = text.strip().splitlines()
    assert len(lines) == 4  # header + 3 slices
    assert "tau" in lines[0] or "eigenvalues" in lines[0]


def _normalize(obj: Any) -> Any:
    if isinstance(obj, tuple):
        return list(obj)
    if isinstance(obj, list):
        return [_normalize(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _normalize(v) for k, v in obj.items()}
    return obj


def test_export_roundtrip_json(tmp_path: Path) -> None:
    shbt_simulate = _import_simulate()
    result = shbt_simulate.simulate({"mode": "baryogenesis"})
    out = tmp_path / "rt.json"
    shbt_simulate.export_result(result, out, fmt="json")
    loaded = json.loads(out.read_text())
    assert _normalize(result["config"]) == loaded["config"]
    assert loaded["baryogenesis"]["identity"]["eta_b"] == pytest.approx(6.449923359416e-10, rel=1e-12)


# ---------------------------------------------------------------------------
# CLI tests
# ---------------------------------------------------------------------------


def test_cli_default_audit(tmp_path: Path) -> None:
    out = tmp_path / "audit.json"
    proc = _run_cli(["--mode", "audit", "--output", str(out)])
    assert proc.returncode == 0, proc.stderr
    assert out.exists()
    data = json.loads(out.read_text())
    assert data["config"]["mode"] == "audit"
    assert data["audit"]["stress_energy_preserved"] is True


def test_cli_cosmology_csv(tmp_path: Path) -> None:
    base = tmp_path / "cosmo"
    proc = _run_cli(["--mode", "cosmology", "--format", "csv", "--output", str(base)])
    assert proc.returncode == 0, proc.stderr
    csv_path = tmp_path / "cosmo_metric_slices.csv"
    assert csv_path.exists()
    text = csv_path.read_text()
    assert text.strip()


def test_cli_baryogenesis(tmp_path: Path) -> None:
    out = tmp_path / "baryo.json"
    proc = _run_cli(["--mode", "baryogenesis", "--particles", "128", "--output", str(out)])
    assert proc.returncode == 0, proc.stderr
    data = json.loads(out.read_text())
    assert data["config"]["particles"] == 128
    assert abs(data["baryogenesis"]["identity"]["eta_b"] - 6.449923359416e-10) < 1e-20


def test_cli_config_file(tmp_path: Path) -> None:
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("mode: audit\nseed: 99\n")
    outdir = tmp_path / "out"
    proc = _run_cli(["--config", str(cfg), "--output-dir", str(outdir)])
    assert proc.returncode == 0, proc.stderr
    dirs = [d for d in outdir.iterdir() if d.is_dir()]
    assert len(dirs) == 1
    assert (dirs[0] / "result.json").exists()
    assert (dirs[0] / "result.log").exists()
    assert (dirs[0] / "result_run_info.json").exists()


def test_cli_seed_reproducibility(tmp_path: Path) -> None:
    out1 = tmp_path / "seed1.json"
    out2 = tmp_path / "seed2.json"
    proc1 = _run_cli(["--mode", "history", "--seed", "123", "--redshift-samples", "5", "--output", str(out1)])
    proc2 = _run_cli(["--mode", "history", "--seed", "123", "--redshift-samples", "5", "--output", str(out2)])
    assert proc1.returncode == 0 and proc2.returncode == 0
    c1 = [e["selected_coordinate"] for e in json.loads(out1.read_text())["history"]]
    c2 = [e["selected_coordinate"] for e in json.loads(out2.read_text())["history"]]
    assert c1 == c2


def test_cli_invalid_branch() -> None:
    proc = _run_cli(["--branch", "1", "2"])
    assert proc.returncode != 0


def test_cli_summary_printed(tmp_path: Path) -> None:
    out = tmp_path / "audit.json"
    proc = _run_cli(["--mode", "audit", "--output", str(out)])
    assert proc.returncode == 0, proc.stderr
    assert "SHBT Audit Summary" in proc.stdout
    assert "eta_b" in proc.stdout


def test_cli_json_logging(tmp_path: Path) -> None:
    out = tmp_path / "audit.json"
    proc = _run_cli(["--mode", "audit", "--log-format", "json", "--output", str(out)])
    assert proc.returncode == 0, proc.stderr
    assert '"event": "audit_complete"' in proc.stdout


def test_cli_quiet(tmp_path: Path) -> None:
    out = tmp_path / "audit.json"
    proc = _run_cli(["--mode", "audit", "--quiet", "--output", str(out)])
    assert proc.returncode == 0, proc.stderr
    assert "Wrote SHBT output" not in proc.stdout
    assert "SHBT Audit Summary" in proc.stdout


# ---------------------------------------------------------------------------
# Supplementary material verification tests
# ---------------------------------------------------------------------------


def _import_shbt_simulator():
    if str(TARGET_RELEASE) not in sys.path:
        sys.path.insert(0, str(TARGET_RELEASE))
    import shbt_simulator
    return shbt_simulator


def test_su2_quantum_dimension_primary() -> None:
    s = _import_shbt_simulator()
    d = s.get_su2_quantum_dimension(1, 26)
    assert d == pytest.approx(1.98742442, abs=1e-7)


def test_su3_quantum_dimension_fundamental() -> None:
    s = _import_shbt_simulator()
    d = s.get_su3_quantum_dimension(1, 0, 8)
    assert d == pytest.approx(2.68250707, abs=1e-7)


def test_su3_quantum_dimension_adjoint() -> None:
    s = _import_shbt_simulator()
    d = s.get_su3_quantum_dimension(1, 1, 8)
    assert d == pytest.approx(6.19584416, abs=1e-7)


def test_exact_central_charge_ledger() -> None:
    s = _import_shbt_simulator()
    ledger = s.get_exact_ledger_dict()
    assert ledger["c_vis"] == {"numerator": 1325, "denominator": 154}
    assert ledger["c_dark_res"] == {"numerator": 834433, "denominator": 362670}
    assert ledger["c_dark_comp"] == {"numerator": 1197103, "denominator": 362670}
    assert ledger["c_tot_res"] == {"numerator": 179764, "denominator": 16485}
    assert ledger["c_tot_comp"] == {"numerator": 196249, "denominator": 16485}


def test_dark_ledger_unit_shift() -> None:
    s = _import_shbt_simulator()
    ledger = s.get_exact_ledger_dict()
    assert (
        ledger["c_dark_comp"]["numerator"] - ledger["c_dark_res"]["numerator"]
        == ledger["c_dark_comp"]["denominator"]
    )
    assert (
        ledger["c_dark_comp"]["denominator"] == ledger["c_dark_res"]["denominator"]
    )


def test_framing_defect_canonical_branch() -> None:
    s = _import_shbt_simulator()
    assert s.get_framing_defect(26, 8, 312) == 0.0


def test_denominator_prime_factorization() -> None:
    s = _import_shbt_simulator()
    result = s.get_denominator_prime_factorization()
    assert result["valid"] is True
    factors_362670 = {int(k): v for k, v in result["362670"].items()}
    assert factors_362670 == {2: 1, 3: 1, 5: 1, 7: 1, 11: 1, 157: 1}
    assert max(factors_362670.keys()) == 157


def test_stability_audit() -> None:
    s = _import_shbt_simulator()
    audit = s.get_stability_audit()
    assert audit["stationarity_passed"] is True
    assert audit["thermal_flux_passed"] is True
    assert audit["Q_dot_W"] == pytest.approx(906e9, rel=1e-12)
    assert audit["P_bench_W"] == pytest.approx(142.08e6, rel=1e-12)
    assert audit["Gamma_bench"] == pytest.approx(6377.0, abs=1.0)


def test_axiomatic_uniqueness_audit() -> None:
    s = _import_shbt_simulator()
    report = s.run_uniqueness_audit().to_dict()
    assert report["all_passed"] is True
    assert report["canonical_branch"] == (26, 8, 312)
    assert report["center_lifts"] == (6, 13)
    assert report["diophantine_uniqueness_verified"] is True
    assert report["conductor"] == 362670
    assert report["conductor_primorial_factored"] is True
    assert report["unit_ledger_verified"] is True


def test_axiomatic_gauge_closure_audit() -> None:
    s = _import_shbt_simulator()
    report = s.run_gauge_closure_audit().to_dict()
    assert report["all_passed"] is True
    assert report["ward_identity_equivalent"] is True
    assert report["su2_max_defect"] < 1e-2
    assert report["su3_max_defect"] < 1e-2
    assert len(report["prime_slices"]) == 5


def test_axiomatic_gauge_couplings_audit() -> None:
    s = _import_shbt_simulator()
    report = s.run_gauge_couplings_audit().to_dict()
    assert report["all_passed"] is True
    assert report["alpha_s_mz"] == pytest.approx(0.1180, abs=1e-3)
    assert report["alpha_em_inv_mz"] == pytest.approx(127.88, abs=1e-1)
    assert report["sin2_theta_w_mz"] == pytest.approx(0.2313, abs=1e-3)
    assert len(report["slices"]) == 9


def test_axiomatic_flavor_audit() -> None:
    s = _import_shbt_simulator()
    report = s.run_flavor_audit().to_dict()
    assert report["all_passed"] is True
    assert report["quark_masses"]["m_t_gev"] == pytest.approx(172.69, abs=0.1)
    assert report["quark_masses"]["m_b_gev"] == pytest.approx(4.18, abs=0.05)
    assert report["ckm"]["v_us"] == pytest.approx(0.2228, abs=0.01)
    assert report["ckm"]["j_cp"] == pytest.approx(1.36e-5, abs=1e-6)


def test_electroweak_symmetry_breaking_audit() -> None:
    s = _import_shbt_simulator()
    report = s.run_higgs_audit().to_dict()
    assert report["all_passed"] is True
    assert report["vev_gev"] == pytest.approx(246.194, abs=0.1)
    assert report["m_h_gev"] == pytest.approx(125.238, abs=0.1)
    assert report["lambda_h"] == pytest.approx(59.0 / 456.0, abs=1e-5)


def test_non_perturbative_qcd_audit() -> None:
    s = _import_shbt_simulator()
    report = s.run_qcd_audit().to_dict()
    assert report["all_passed"] is True
    assert report["lambda_qcd_5_mev"] == pytest.approx(213.4, abs=2.0)
    assert report["lambda_qcd_3_mev"] == pytest.approx(338.2, abs=2.0)
    assert report["pion_mass_mev"] == pytest.approx(139.57, abs=0.2)
    assert report["proton_mass_mev"] == pytest.approx(938.272, abs=0.2)
    assert report["theta_bar_qcd"] == 0.0


def test_primordial_nucleosynthesis_audit() -> None:
    s = _import_shbt_simulator()
    report = s.run_thermal_history_audit().to_dict()
    assert report["all_passed"] is True
    assert report["y_p"] == pytest.approx(0.2452, abs=0.005)
    assert report["d_to_h"] == pytest.approx(2.535e-5, abs=0.5e-5)
    assert report["he3_to_h"] == pytest.approx(1.042e-5, abs=0.3e-5)
    assert report["li7_to_h_post_diffusion"] == pytest.approx(1.61e-10, abs=0.2e-10)


def test_cosmic_shear_and_structure_audit() -> None:
    s = _import_shbt_simulator()
    report = s.run_structure_audit().to_dict()
    assert report["all_passed"] is True
    assert report["s8_primordial"] > 0.80
    assert report["s8_effective"] < 0.78
    assert report["kappa_get_min"] == pytest.approx(1.0 / 23.0, abs=1e-4)


def test_calorimetry_hypothesis_audit() -> None:
    s = _import_shbt_simulator()
    report = s.run_calorimetry_audit().to_dict()
    assert report["all_passed"] is True
    assert report["t_bath_mk"] == 7.0
    assert report["achieves_5_sigma"] is True
    assert report["z_score"] >= 5.0






# ---------------------------------------------------------------------------
# UIIPM: Universal Invariant Information Projection Mechanics
# (Theorems UIIPM-01..05 & UIIPM-WARP-01..04, NG-UIIPM-01..10, GATE-UIIPM-01..16)
# ---------------------------------------------------------------------------

def _assert_uiipm_block(u: dict[str, Any]) -> None:
    """Shared schema + exact-invariant assertions for ``universal_projection_audit``."""
    assert u["schema_version"] == "uiipm-1.0.0"
    assert u["all_gates_passed"] is True
    assert u["fault_mask"] == "0x00000000"

    bc = u["branch_closure"]
    assert bc["canonical_branch"] == [26, 8, 312]
    assert bc["center_lifts"] == {"I_l": 6, "I_q": 13}
    assert bc["framing_defect_rational"] == "0/1"
    assert bc["central_charges"] == {
        "c_vis": "1325/154",
        "c_parent": "351/8",
        "c_coset": "21727/616",
        "c_dark_res": "834433/362670",
        "c_dark_comp": "1197103/362670",
    }
    assert bc["delta_mod_rational"] == "1197103/8704080"
    # Exact bare ratio is distinct from the renormalized Omega_DM,0 = 0.260000.
    assert bc["bare_dark_ratio_c_over_12"] == "1197103/4352040"
    assert 1197103 / 4352040 == pytest.approx(0.275067094972, abs=1e-12)
    assert abs(1197103 / 4352040 - 0.26) > 0.015
    assert bc["c_dark_comp_mpfr512"].startswith("3.30080513965864284335621915239749634654")

    fi = u["functor_invariance"]
    assert fi["frobenius_qdim_d_a"] == "1/1" and fi["qdim_ratio_exact"] == "1/1"
    assert fi["miyamoto_log_leakage"] == 0.0

    sd = u["stinespring_duality"]["canonical_and_dark"]
    assert sd["theta_0_rad_mpfr512"].startswith("0.987854988141488273439590432539875453455")
    assert (sd["eta_a_canonical"], sd["eta_d_canonical"]) == ("10/33", "23/33")
    assert sd["symplectic_shunt_canonical"] == "100/1089"
    assert (sd["eta_a_dark"], sd["eta_d_dark"], sd["theta_dark_rad"]) == ("0/1", "1/1", "pi/2")
    assert sd["q_internal_dark_j_per_bit"] == 0.0

    dos = u["dark_os_audit"]
    crt = dos["crt_dual_ring"]
    assert crt["conductor_modulus"] == 362670 and crt["primary_modulus"] == 2901360
    assert crt["conductor_lanes"] == [2, 3, 5, 7, 11, 157]
    assert crt["primary_lanes"] == [16, 3, 5, 7, 11, 157]
    assert crt["conductor_idempotent_sum"] == 1450681 == 4 * 362670 + 1
    assert crt["primary_idempotent_sum"] == 8704081 == 3 * 2901360 + 1
    assert crt["conductor_orthogonal_exact"] is True and crt["primary_orthogonal_exact"] is True
    assert dos["cyclotomic_b5_exact"]["artin_b5_residual"] == 0
    assert dos["cyclotomic_b5_exact"]["f_involution_exact"] is True
    assert dos["flat_kz_holonomy"]["kappa_kz"] == 320
    assert dos["flat_kz_holonomy"]["tau_decode_as"] == 0.0

    th = u["thermodynamics_audit"]
    assert th["kms_passivity"]["equilibrium_mining_blocked"] is True
    assert th["ch1_exact_balance"] == {
        "h_bbar_dark": "45/64",
        "delta_h_braid": "45/7936",
        "braid_count": 124,
        "net_delta_fr": "0/1",
    }
    assert th["ch3_tolman_ehrenfest"]["carnot_limit"] == pytest.approx(1 - 1e-12, abs=1e-15)
    assert th["ch3_tolman_ehrenfest"]["fib_factor"] == pytest.approx(0.6180339887498949, abs=1e-15)
    vf = th["visible_falsification"]
    assert vf["c_local_bits"] == 6
    assert vf["e_landauer_10mk_j_per_bit"] == pytest.approx(9.569929616929079e-26, rel=1e-14)
    assert vf["e_landauer_4_2k_j_per_bit"] == pytest.approx(4.019370439110213e-23, rel=1e-14)
    assert vf["single_bath_desitter_freeze_preserved"] is True
    assert vf["single_screen_gh_depletion_yr"] == pytest.approx(6.35e36, rel=2e-3)

    ic = u["interface_conservation"]
    assert ic["regime_i_bounds"]["starvation_depths"] == {
        "b1": 408, "b2": 204, "b4": 136, "b8": 102, "b16": 82,
    }
    assert ic["regime_ii_pinch"]["scattering_norm_op"] == 0.0
    assert ic["regime_ii_pinch"]["parent_internal_compute"] == 0.0
    assert ic["regime_ii_pinch"]["child_n_sat_bits"] == "3.311997720142366e122"
    he = ic["hereditary_and_egress"]
    assert he["phi_mera_threshold_bits"] == 64.0
    assert he["egress_100_hops_fs"] == pytest.approx(1.701, rel=1e-12)
    assert he["egress_1000_hops_fs"] == pytest.approx(17.01, rel=1e-12)
    assert he["semicausal_reverse_signaling_norm"] == 0.0

    sf = u["shift_foliation_bounds"]
    kw = sf["kdv_wzw"]
    assert kw["c_vis_rational"] == "1325/154"
    assert kw["c_parent_rational"] == "351/8"
    assert kw["wzw_vis_plus_parent_rational"] == "32327/616"
    assert kw["legacy_wzw_typo_rejected"] is True
    assert kw["strict_variational_dominance"] is True
    assert kw["i0_kdv_mpfr512"].startswith("0.4386490844928603830593107111056067171250533069884")
    assert kw["s0_kdv_mpfr512"].startswith("0.7698003589195010193455317073359432741968023350268")
    assert kw["s0_i0_kdv_mpfr512"].startswith("0.3376722226823144516492439081762636500884095825456")

    lz = sf["lz_adiabatic"]
    assert lz["so10_su2_bands"] == 12
    assert lz["kappa_1_rational"] == "3/20"
    assert lz["kappa_1_crit_mpfr512"].startswith("0.2857543153307438032978127266817810920607430079386")
    assert lz["cfl_max_kdv_f64"] == pytest.approx(0.09742785792574935, rel=1e-13)

    bm = sf["braid_modular"]
    assert bm["delta_mod_dark_rational"] == "1197103/8704080"
    assert bm["delta_h0_rational"] == "45/64"
    assert bm["symplectic_scatter_s_rational"] == "100/1089"
    assert bm["dai_freed_parity_locked"] is True
    assert bm["c_braid_nats_mpfr512"].startswith("38.1966011250105151795413165634361882279690820194")

    sc = sf["semicausal_capacity"]
    assert sc["esw_semicausal_sheaf_h1_zero"] is True
    assert float(sc["visible_qi_breach_factor_mpfr512"]) > 5.86e50
    assert sc["rho_i_star_calibrated_bits_per_ly_mpfr512"].startswith("1.878484695221166412937254160")
    assert float(sc["power_invariance_rel_err_mpfr512"]) < 2.0**-500


def test_uiipm_pyo3_universal_projection_audit() -> None:
    s = _import_shbt_simulator()
    report = s.ShbtSimulator().run_universal_projection_audit()
    assert report.all_gates_passed is True
    assert report.fault_mask == "0x00000000"
    _assert_uiipm_block(report.to_dict())
    # Module-level function returns the identical block.
    assert s.run_universal_projection_audit().to_dict() == report.to_dict()
    # JSON string round trip is lossless for the exact rational / MPFR strings.
    assert json.loads(report.to_json())["branch_closure"]["central_charges"]["c_dark_comp"] == "1197103/362670"


def test_uiipm_integrates_into_run_full_audit_without_breaking_keys() -> None:
    s = _import_shbt_simulator()
    sim = s.ShbtSimulator()
    full = sim.run_full_audit()
    d = full.to_dict()
    # Pre-existing keys are untouched.
    for key in ("boundary_report", "projection_report", "memory_report", "eta_b",
                "thermal_ladder", "stability_audit", "metric_slices", "history_entries"):
        assert key in d
    _assert_uiipm_block(d["universal_projection_audit"])
    assert full.universal_projection_audit.all_gates_passed is True


def test_uiipm_result_json_block(tmp_path: Path) -> None:
    sim_mod = _import_simulate()
    result = sim_mod.simulate({"mode": "audit"})
    _assert_uiipm_block(result["universal_projection_audit"])
    # Legacy top-level audit keys remain intact alongside the UIIPM block.
    for key in ("audit", "stability_audit", "foundation_audit", "zero_parameter_closure"):
        assert key in result
    out = tmp_path / "result_uiipm.json"
    sim_mod.export_result(result, str(out), fmt="json")
    on_disk = json.loads(out.read_text(encoding="utf-8"))
    _assert_uiipm_block(on_disk["universal_projection_audit"])
    assert on_disk["universal_projection_audit"] == result["universal_projection_audit"]


def test_uiipm_dual_crt_rings_exact_arithmetic() -> None:
    """Independent Python re-derivation of both CRT idempotent rings."""
    def idempotents(modulus: int, lanes: list[int]) -> list[int]:
        out = []
        for p in lanes:
            m = modulus // p
            out.append(m * pow(m, -1, p) % modulus)
        return out

    e = idempotents(362670, [2, 3, 5, 7, 11, 157])
    assert e == [181335, 241780, 290136, 259050, 131880, 346500]
    assert sum(e) == 1450681 and sum(e) % 362670 == 1
    et = idempotents(2901360, [16, 3, 5, 7, 11, 157])
    assert et == [1269345, 967120, 1740816, 2072400, 1582560, 1071840]
    assert sum(et) == 8704081 and sum(et) % 2901360 == 1
    # The conductor sum is NOT valid in the primary lift ring.
    assert sum(e) % 2901360 != 1
    assert sum(e) % 16 == 9
    for ring, mod in ((e, 362670), (et, 2901360)):
        for i, a in enumerate(ring):
            for j, b in enumerate(ring):
                assert a * b % mod == (a if i == j else 0)


def test_uiipm_shift_foliation_wzw_and_kdv_exact() -> None:
    """Independent Python verification of THM-UIIPM-WARP-01..04 rationals & 512-bit bounds."""
    from fractions import Fraction
    import mpmath as mp

    c_su2 = Fraction(3 * 26, 26 + 2)
    c_su3 = Fraction(8 * 8, 8 + 3)
    c_vis = c_su2 + c_su3
    c_par = Fraction(45 * 312, 312 + 8)
    assert c_vis == Fraction(1325, 154)
    assert c_par == Fraction(351, 8)
    assert c_par - c_vis == Fraction(21727, 616)
    assert c_vis + c_par == Fraction(32327, 616)
    assert c_vis + c_par != Fraction(16186, 308)

    with mp.workprec(512):
        i0 = 2 * mp.pi**2 / 45
        s0 = 4 / (3 * mp.sqrt(3))
        kappa1 = mp.mpf(3) / mp.mpf(20)
        kappa1_crit = mp.pi**2 / (15 * mp.log(10))
        phi = (1 + mp.sqrt(5)) / 2
        c_braid = 100 / phi**2
        assert abs(c_braid - 50 * (3 - mp.sqrt(5))) < mp.mpf(2) ** -500

        s = _import_shbt_simulator()
        sf = s.ShbtSimulator().run_universal_projection_audit().to_dict()["shift_foliation_bounds"]
        assert abs(mp.mpf(sf["kdv_wzw"]["i0_kdv_mpfr512"]) - i0) < mp.mpf("1e-49")
        assert abs(mp.mpf(sf["kdv_wzw"]["s0_kdv_mpfr512"]) - s0) < mp.mpf("1e-49")
        assert abs(mp.mpf(sf["lz_adiabatic"]["kappa_1_crit_mpfr512"]) - kappa1_crit) < mp.mpf("1e-49")
        assert kappa1 < kappa1_crit
        assert abs(mp.mpf(sf["braid_modular"]["c_braid_nats_mpfr512"]) - c_braid) < mp.mpf("1e-47")
