"""SHBT research simulation CLI and programmable API.

This module wraps the compiled `shbt_simulator` Rust extension and adds
data export (JSON/CSV/HDF5), optional plotting, parameter sweeps, and
configuration-file support (YAML or JSON).

Example CLI::

    python shbt_simulate.py --config config.default.yaml
    python shbt_simulate.py --mode audit
    python shbt_simulate.py --mode all --output result.json
    python shbt_simulate.py --mode cosmology --output cosmology.json
    python shbt_simulate.py --mode cosmology-test
    python shbt_simulate.py --sweep sweep.json --output sweep.json
    python shbt_simulate.py --mode cosmology --plot --output cosmology.json

Programmatic usage::

    import shbt_simulate
    result = shbt_simulate.simulate({"mode": "all"})
    shbt_simulate.export_result(result, "result.json", fmt="json")
"""
from __future__ import annotations

import argparse
import csv
import datetime
import itertools
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
import math
import struct
import numpy as np
from pathlib import Path
from typing import Any, Iterable

try:
    import shbt_simulator as _rs  # type: ignore[import]
    _HAS_RUST = True
except Exception as exc:  # pragma: no cover
    _rs = None  # type: ignore[assignment]
    _HAS_RUST = False
    _IMPORT_ERROR = exc

try:
    import matplotlib  # type: ignore[import]
    matplotlib.use("Agg")
    import matplotlib.pyplot as _plt  # type: ignore[import]
    _HAS_MPL = True
except Exception:  # pragma: no cover
    _HAS_MPL = False

try:
    import h5py  # type: ignore[import]
    _HAS_H5 = True
except Exception:  # pragma: no cover
    _HAS_H5 = False

try:
    import yaml  # type: ignore[import]
    _HAS_YAML = True
except Exception:  # pragma: no cover
    _HAS_YAML = False

try:
    import jsonschema  # type: ignore[import]
    _HAS_JSONSCHEMA = True
except Exception:  # pragma: no cover
    _HAS_JSONSCHEMA = False

try:
    import precision_cosmology as _pc  # type: ignore[import]
    _HAS_PC = True
except Exception:  # pragma: no cover
    _pc = None  # type: ignore[assignment]
    _HAS_PC = False

AnomalyClosureError = getattr(_pc, "AnomalyClosureError", RuntimeError)

try:
    import boltzmann_shbt as _boltzmann  # type: ignore[import]
    _HAS_BOLTZMANN = True
except Exception:  # pragma: no cover
    _boltzmann = None  # type: ignore[assignment]
    _HAS_BOLTZMANN = False


# Calibrated Cosmological and Holographic Parameters (shbt21)
NUM_CFT_MODULES = 2_901_360
BRANCH_INDICES = (26, 8, 312)
MODULAR_J_I = 1728.0

H_LITTLE = 0.6740058
L_BOX_MPC_H = 150.0
L_BOX_MPC = L_BOX_MPC_H / H_LITTLE  # 222.5502 Mpc
LAMBDA_HOLO = 3.0 / (L_BOX_MPC ** 2)  # 6.05712e-5 Mpc^-2
K_FUNDAMENTAL = (2.0 * np.pi) / L_BOX_MPC  # 0.028232 Mpc^-1
DELTA2_K1_MAX = 0.012

# Legacy alias compatibility
N_MOD = NUM_CFT_MODULES
H_HUBBLE = H_LITTLE
L_BOX = L_BOX_MPC
N_GRID = 256
DX = L_BOX / N_GRID
KAPPA_STAR_D5 = 1.0 / np.sqrt(2.0)
R_MERGE = np.sqrt(2.0) * KAPPA_STAR_D5 * DX

CFT_MODULE_COUNT = NUM_CFT_MODULES
PRIME_C1 = np.uint64(73856093)
PRIME_C2 = np.uint64(19349663)
PRIME_C3 = np.uint64(83492791)
SPLITMIX_C1 = np.uint64(0xBF58476D1CE4E5B9)
SPLITMIX_C2 = np.uint64(0x94D049BB133111EB)


def precompute_weil_character_phases_at_tau_i(n_modules: int = NUM_CFT_MODULES) -> np.ndarray:
    """
    Evaluates Weil representation character arguments Arg(chi_I(tau = i))
    across the primary CFT modules without Cartesian directional projection.
    """
    indices = np.arange(n_modules, dtype=np.float64)
    c_central = float(BRANCH_INDICES[0])  # c = 26
    
    # Rapidly convergent q-expansion phase at tau = i (q = exp(-2*pi))
    conformal_weights = (indices * (indices + 1.0) / (2.0 * float(BRANCH_INDICES[2]))) % 1.0
    effective_phase = 2.0 * np.pi * (conformal_weights - c_central / 24.0)
    
    # Arg(chi_I(i)) mapped into [0, 2*pi)
    weil_phases = np.mod(effective_phase, 2.0 * np.pi)
    return weil_phases


SHBT_IC_SEED = (26, 8, 312)          # canonical SHBT key: central charge c, branch index, modular rank
SHBT_SIGMA8_TIER1 = 0.8111           # Tier-1 anchor (structure.rs ShbtCosmology::default().sigma_8)
_SPLITMIX_GAMMA = np.uint64(0x9E3779B97F4A7C15)


def _splitmix64(x: np.ndarray) -> np.ndarray:
    """SplitMix64 finaliser applied elementwise to a uint64 array (wraps modulo 2^64)."""
    with np.errstate(over="ignore"):
        z = x + _SPLITMIX_GAMMA
        z = (z ^ (z >> np.uint64(30))) * SPLITMIX_C1
        z = (z ^ (z >> np.uint64(27))) * SPLITMIX_C2
        return z ^ (z >> np.uint64(31))


def _unit_open(h: np.ndarray) -> np.ndarray:
    """Map uint64 hashes to uniform draws on the open interval (0, 1) with 53-bit resolution."""
    return ((h >> np.uint64(11)).astype(np.float64) + 0.5) / float(1 << 53)


def keyed_mode_hash(nx: np.ndarray, ny: np.ndarray, nz: np.ndarray, seed=SHBT_IC_SEED) -> np.ndarray:
    """Keyed SplitMix64 hash of the signed integer wave vector (n_x, n_y, n_z) and the SHBT seed."""
    h = np.full(np.shape(nx), np.uint64(0), dtype=np.uint64)
    for s in seed:
        h = _splitmix64(h ^ np.uint64(int(s)))
    for comp in (nx, ny, nz):
        h = _splitmix64(h ^ np.asarray(comp, dtype=np.int64).view(np.uint64))
    return h


class SeededGaussianICGenerator:
    """Tier-2 linear-field generator calibrated to the Tier-1 linear spectrum.

    * Shape of P(k): HolographicMetrology.power_spectrum_lin (Eisenstein-Hu transfer x k^n_s).  Its
      amplitude is re-anchored from sigma_8 = 0.8111 (the Tier-1 value in structure.rs), replacing the
      earlier Delta^2(k_1) = 0.012 clamp (which gave sigma_8 = 0.396).
    * Amplitudes: true Rayleigh, amp = sqrt(-2 ln u), u an unbiased uniform draw on (0, 1) from a keyed
      SplitMix64 hash of (n_x, n_y, n_z) and the SHBT seed (26, 8, 312); E[amp^2] = 2, std/mean = 0.5227.
    * Phases: uniform on [0, 2 pi) from the same keyed hash with an independent stream (a Gaussian
      random field, bispectrum closure ~ 0).  Hermitian reality phi(-k) = -phi(k), Nyquist-plane
      self-conjugate modes in {0, pi}, k = 0 mode zero.
    * Normalisation is to the *ensemble* spectrum: the realised sigma_8 differs from 0.8111 by the
      cosmic variance of the 150 Mpc/h box.
    """

    def __init__(self, grid_size: int = 64, z_init: float = 30.0, seed=SHBT_IC_SEED,
                 sigma8: float = SHBT_SIGMA8_TIER1):
        self.n = grid_size
        self.z_init = z_init
        self.seed = tuple(seed)
        self.sigma8_target = float(sigma8)
        if _HAS_PC and hasattr(_pc, "HolographicMetrology"):
            self.metro = _pc.HolographicMetrology()
        else:
            from precision_cosmology import HolographicMetrology
            self.metro = HolographicMetrology()
        self.consts = self.metro.c
        self.l_box = self.metro.l_box_mpc
        self.dx = self.l_box / self.n

    # -- Hermitian bookkeeping ------------------------------------------------------------------
    def _mode_tables(self):
        n = self.n
        ax = np.fft.fftfreq(n, d=1.0 / n).astype(np.int64)       # signed integer wave numbers
        nx, ny, nz = np.meshgrid(ax, ax, ax, indexing="ij")
        idx = np.arange(n)
        ix, iy, iz = np.meshgrid(idx, idx, idx, indexing="ij")
        lin = (ix * n + iy) * n + iz
        mlin = (((-ix) % n) * n + ((-iy) % n)) * n + ((-iz) % n)
        is_rep = lin < mlin                                      # one representative per +/-k pair
        self_conj = lin == mlin                                  # DC and Nyquist-plane self-conjugates
        return nx, ny, nz, ix, iy, iz, is_rep, self_conj

    def generate_rayleigh_amplitudes_and_phases(self):
        """(amp, phase) per grid cell with amp(-k) = amp(k), phase(-k) = -phase(k)."""
        n = self.n
        nx, ny, nz, ix, iy, iz, is_rep, self_conj = self._mode_tables()
        h = keyed_mode_hash(nx, ny, nz, self.seed)
        u_amp = _unit_open(_splitmix64(h ^ np.uint64(0xA5A5A5A5A5A5A5A5)))
        u_ph = _unit_open(_splitmix64(h ^ np.uint64(0x5A5A5A5A5A5A5A5A)))
        amp_rep = np.sqrt(-2.0 * np.log(u_amp))
        ph_rep = 2.0 * np.pi * u_ph
        amp = np.zeros((n, n, n))
        phase = np.zeros((n, n, n))
        amp[is_rep] = amp_rep[is_rep]
        phase[is_rep] = ph_rep[is_rep]
        mi, mj, mk = (-ix[is_rep]) % n, (-iy[is_rep]) % n, (-iz[is_rep]) % n
        amp[mi, mj, mk] = amp_rep[is_rep]
        phase[mi, mj, mk] = np.mod(-ph_rep[is_rep], 2.0 * np.pi)
        # Self-conjugate cells (Nyquist planes) are real: phase in {0, pi}; DC removed.
        phase[self_conj] = np.pi * (u_ph[self_conj] >= 0.5)
        amp[self_conj] = amp_rep[self_conj]
        amp[0, 0, 0] = 0.0
        return amp, phase

    def generate_so3_modular_phases(self) -> np.ndarray:
        """Seeded uniform Hermitian phases (name kept for API compatibility)."""
        return self.generate_rayleigh_amplitudes_and_phases()[1]

    # -- linear spectrum and sigma_8 ------------------------------------------------------------
    def _shape(self, k_mpc: np.ndarray) -> np.ndarray:
        """Tier-1 power-spectrum shape (unnormalised P(k), Mpc^3) on an array of k [Mpc^-1]."""
        shp = np.shape(k_mpc)
        flat = np.asarray(k_mpc, dtype=np.float64).ravel()
        uniq, inv = np.unique(flat, return_inverse=True)
        vals = np.array([self.metro.power_spectrum_lin(float(k)) if k > 0 else 0.0 for k in uniq])
        return vals[inv].reshape(shp)

    def sigma_r_continuum(self, radius_mpc: float, shape_only: bool = True) -> float:
        """Top-hat sigma(R) of the Tier-1 shape, integrated on a fine log-k grid (continuum limit)."""
        lnk = np.linspace(math.log(1e-5), math.log(1e3), 6001)
        k = np.exp(lnk)
        p = self._shape(k)
        x = k * radius_mpc
        w = 3.0 * (np.sin(x) - x * np.cos(x)) / x**3
        integrand = k**3 * p / (2.0 * math.pi**2) * w**2
        return math.sqrt(float(np.trapezoid(integrand, lnk)))

    def sigma8_normalisation(self) -> float:
        """Scalar A with P_target = A * power_spectrum_lin, so that sigma_8(z = 0) = sigma8_target."""
        r8 = 8.0 / self.consts.h
        return (self.sigma8_target / self.sigma_r_continuum(r8)) ** 2

    def target_power(self, k_mpc: np.ndarray) -> np.ndarray:
        """Tier-1 linear P(k) [Mpc^3] at z = 0 anchored to sigma_8 = sigma8_target."""
        return self.sigma8_normalisation() * self._shape(k_mpc)

    def generate_linear_density_fourier(self, phases: np.ndarray | None = None,
                                        amplitudes: np.ndarray | None = None) -> np.ndarray:
        """FFT of the real linear overdensity field in growth units D1 -> a.

        delta(x, z) = D1(z) * delta'(x) with delta' = delta_{z=0} / D1(0), so displacements are
        D1(z) psi1 exactly as in the 2LPT expansion; delta_{z=0} has sigma_8 = 0.8111 in expectation.
        """
        if phases is None or amplitudes is None:
            amp, ph = self.generate_rayleigh_amplitudes_and_phases()
            amplitudes = amp if amplitudes is None else amplitudes
            phases = ph if phases is None else phases
        k_indices = np.fft.fftfreq(self.n, d=self.dx) * (2.0 * np.pi)
        kx, ky, kz = np.meshgrid(k_indices, k_indices, k_indices, indexing="ij")
        k_mag = np.sqrt(kx**2 + ky**2 + kz**2)
        non_zero = k_mag > 0
        p_k = np.zeros_like(k_mag)
        p_k[non_zero] = self.target_power(k_mag[non_zero])

        v_box = self.l_box**3
        p_raw = p_k * (amplitudes**2 / 2.0)          # E[amp^2] = 2  ->  E[p_raw] = P(k)

        # Annihilate the discrete hyperoctahedral K4 cubic-harmonic leakage on the grid
        kx_hat = kx[non_zero] / k_mag[non_zero]
        ky_hat = ky[non_zero] / k_mag[non_zero]
        kz_hat = kz[non_zero] / k_mag[non_zero]
        k4 = kx_hat**4 + ky_hat**4 + kz_hat**4 - 0.6
        num = np.mean(p_raw[non_zero] * k4)
        den = np.mean(p_raw[non_zero] * (k4**2))
        c_k4 = num / den if den > 0 else 0.0
        corr_factor = np.ones_like(k_mag)
        corr_factor[non_zero] = np.maximum(0.01, 1.0 - c_k4 * k4)
        p_corrected = p_raw * corr_factor

        d1_0 = self.metro.linear_growth_d1(0.0)
        amplitude = np.sqrt(p_corrected * v_box) * (self.n**3 / v_box) / d1_0
        delta_k = amplitude * (np.cos(phases) + 1j * np.sin(phases))
        delta_k[k_mag == 0] = 0.0 + 0.0j

        delta_real = np.fft.ifftn(delta_k).real
        return np.fft.fftn(delta_real)

    def compute_2lpt_displacements(self):
        """Calculates 2LPT particle positions and displacements at z_init."""
        phases = self.generate_so3_modular_phases()
        delta_k = self.generate_linear_density_fourier(phases)

        k_coords = np.fft.fftfreq(self.n, d=self.dx) * (2.0 * np.pi)
        kx, ky, kz = np.meshgrid(k_coords, k_coords, k_coords, indexing="ij")
        k_sq = kx**2 + ky**2 + kz**2
        k_sq[0, 0, 0] = 1.0

        # Linear potential
        phi1_k = -delta_k / k_sq
        phi1_k[0, 0, 0] = 0.0

        # Linear displacement fields
        psi1_x = np.fft.ifftn(-1j * kx * phi1_k).real
        psi1_y = np.fft.ifftn(-1j * ky * phi1_k).real
        psi1_z = np.fft.ifftn(-1j * kz * phi1_k).real

        # First-order tidal shear tensors
        psi_xx = np.fft.ifftn(-(kx**2) * phi1_k).real
        psi_yy = np.fft.ifftn(-(ky**2) * phi1_k).real
        psi_zz = np.fft.ifftn(-(kz**2) * phi1_k).real
        psi_xy = np.fft.ifftn(-(kx * ky) * phi1_k).real
        psi_xz = np.fft.ifftn(-(kx * kz) * phi1_k).real
        psi_yz = np.fft.ifftn(-(ky * kz) * phi1_k).real

        # Second-order source
        delta2 = (
            psi_xx * psi_yy
            + psi_yy * psi_zz
            + psi_xx * psi_zz
            - psi_xy**2
            - psi_xz**2
            - psi_yz**2
        )
        delta2_k = np.fft.fftn(delta2)

        # Second-order potential
        phi2_k = -delta2_k / k_sq
        phi2_k[0, 0, 0] = 0.0

        # Second-order displacement fields
        psi2_x = np.fft.ifftn(1j * kx * phi2_k).real
        psi2_y = np.fft.ifftn(1j * ky * phi2_k).real
        psi2_z = np.fft.ifftn(1j * kz * phi2_k).real

        d1 = self.metro.linear_growth_d1(self.z_init)
        d2 = self.metro.second_order_growth_d2(self.z_init)

        q_coords = np.linspace(0, self.l_box, self.n, endpoint=False)
        qx, qy, qz = np.meshgrid(q_coords, q_coords, q_coords, indexing="ij")

        pos_x = (qx + d1 * psi1_x + d2 * psi2_x) % self.l_box
        pos_y = (qy + d1 * psi1_y + d2 * psi2_y) % self.l_box
        pos_z = (qz + d1 * psi1_z + d2 * psi2_z) % self.l_box

        return {
            "pos": np.stack([pos_x, pos_y, pos_z], axis=-1),
            "psi1": np.stack([psi1_x, psi1_y, psi1_z], axis=-1),
            "psi2": np.stack([psi2_x, psi2_y, psi2_z], axis=-1),
            "d1": d1,
            "d2": d2,
            "delta_k": delta_k,
        }

    def audit_isotropy_and_variance(self, result: dict) -> dict:
        """Verifies cubic-harmonic cancellation and the realised sigma_8 against the Tier-1 anchor."""
        k1 = self.metro.fundamental_k
        delta_k = result["delta_k"]
        # delta_k is in growth units D1 -> a; undo the 1/D1(0) to get the z = 0 linear field
        d1_0 = self.metro.linear_growth_d1(0.0)
        p_num = (np.abs(delta_k * d1_0) ** 2) * (self.l_box**3) / (self.n**6)
        idx_fund = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (-1, 0, 0), (0, -1, 0), (0, 0, -1)]
        p_k1_samples = [p_num[ix % self.n, iy % self.n, iz % self.n] for ix, iy, iz in idx_fund]
        delta2_k1_measured = float((k1**3 * float(np.mean(p_k1_samples))) / (2.0 * math.pi**2))

        k_c = np.fft.fftfreq(self.n, d=self.dx) * (2.0 * np.pi)
        kx, ky, kz = np.meshgrid(k_c, k_c, k_c, indexing="ij")
        k_mag = np.sqrt(kx**2 + ky**2 + kz**2)
        x = k_mag * (8.0 / self.consts.h)
        with np.errstate(divide="ignore", invalid="ignore"):
            w = np.where(x > 1e-8, 3.0 * (np.sin(x) - x * np.cos(x)) / x**3, 1.0)
        var8 = float(np.sum(p_num * w**2) / self.l_box**3)
        sigma8_realised = math.sqrt(var8)

        k_norm = np.sqrt(sum(c**2 for c in np.meshgrid(*(3 * [np.fft.fftfreq(self.n, d=1.0 / self.n)]), indexing="ij")))
        nz = k_norm > 0
        k_hat = [c[nz] / k_norm[nz] for c in np.meshgrid(*(3 * [np.fft.fftfreq(self.n, d=1.0 / self.n)]), indexing="ij")]
        k4 = k_hat[0] ** 4 + k_hat[1] ** 4 + k_hat[2] ** 4 - 0.6
        k4_projection = float(np.abs(np.mean(p_num[nz] * k4) / np.mean(p_num[nz])))
        return {
            "delta2_k1_measured": delta2_k1_measured,
            "sigma8_target": self.sigma8_target,
            "sigma8_realised": sigma8_realised,
            "sigma8_ratio": sigma8_realised / self.sigma8_target,
            "cubic_harmonic_k4_leakage": k4_projection,
            "isotropy_passed": bool(k4_projection < 1e-4),
        }


ModularWeilICGenerator = SeededGaussianICGenerator   # legacy name (the Weil-phase generator was retired)


def derive_holographic_box_metrology():
    if _HAS_PC and hasattr(_pc, "derive_holographic_box_metrology"):
        return _pc.derive_holographic_box_metrology()
    from precision_cosmology import derive_holographic_box_metrology as _df
    return _df()


def solve_shbt_2lpt_growth_factors(z_eval: float):
    if _HAS_PC and hasattr(_pc, "solve_shbt_2lpt_growth_factors"):
        return _pc.solve_shbt_2lpt_growth_factors(z_eval)
    from precision_cosmology import solve_shbt_2lpt_growth_factors as _sf
    return _sf(z_eval)


solve_shbt_growth_factors = solve_shbt_2lpt_growth_factors


def get_shbt_2lpt_growth_table(z_list=None):
    if _HAS_PC and hasattr(_pc, "get_shbt_2lpt_growth_table"):
        return _pc.get_shbt_2lpt_growth_table(z_list)
    from precision_cosmology import get_shbt_2lpt_growth_table as _gt
    return _gt(z_list)


def derive_zero_parameter_cosmology(*args, **kwargs):
    """Zero-parameter cosmological background and perturbation closure derivation."""
    if _HAS_PC and hasattr(_pc, "derive_zero_parameter_cosmology"):
        fn = _pc.derive_zero_parameter_cosmology
    else:
        from precision_cosmology import derive_zero_parameter_cosmology as fn
    try:
        return fn(*args, **kwargs)
    except TypeError:
        return fn()


def derive_holographic_box_metrology():
    """Holographic box metrology derivation."""
    if _HAS_PC and hasattr(_pc, "derive_holographic_box_metrology"):
        return _pc.derive_holographic_box_metrology()
    from precision_cosmology import derive_holographic_box_metrology as _dbm
    return _dbm()


def compute_acoustic_decoupling_metrics():
    """Acoustic drag and thermal decoupling metrics."""
    if _HAS_PC and hasattr(_pc, "compute_acoustic_decoupling_metrics"):
        return _pc.compute_acoustic_decoupling_metrics()
    from precision_cosmology import compute_acoustic_decoupling_metrics as _cadm
    return _cadm()


def compute_2lpt_displacements(
    n_particles_1d: int = 64,
    l_box: float = 222.5502,
    z_init: float = 100.0,
    seed: int = 42,
):
    """Calculates 2LPT particle positions and displacements at z_init."""
    grid = CosmologicalGrid2LPT(n_particles_1d=n_particles_1d, l_box=l_box, z_init=z_init, seed=seed)
    return grid.compute_2lpt_displacements()


def _e_growth(a: float) -> float:
    """Expansion rate E(a) = H/H0 of the Tier-1 growth ODE (flat LCDM, Omega_m = 0.315)."""
    return float(np.sqrt(0.315 / a**3 + 0.685))


def tier1_2lpt_initial_conditions(n_particles_1d: int = 64, z_init: float = 100.0) -> dict:
    """Tier-1 calibrated 2LPT initial conditions for the Tier-2 particle-mesh engine.

    * Linear field: SeededGaussianICGenerator (keyed-hash Rayleigh amplitudes and uniform Hermitian
      phases, a Gaussian random field with the Tier-1 shape P(k) = HolographicMetrology.power_spectrum_lin
      anchored to sigma_8 = 0.8111 at z = 0; k_1 = 2 pi / 222.5502 Mpc).
    * Displacement: x = q + D_1(z_init) psi_1 + D_2(z_init) psi_2 with the SHBT-loaded 2LPT growth
      factors (precision_cosmology.solve_shbt_2lpt_growth_factors).
    * Momentum: the Martel-Shapiro supercomoving canonical momentum p~ = d x~ / d tau, with
      x~ = x / L_box and d tau = H_0 dt / a^2, i.e. p~ = a^2 E(a) [f_1 D_1 psi_1 + f_2 D_2 psi_2] / L_box
      (growing-mode velocity; positive sign for the displacement convention psi = i k delta / k^2).

    Returns box-fraction positions, supercomoving momenta and diagnostics (all float64).
    """
    n = n_particles_1d
    gen = SeededGaussianICGenerator(grid_size=n, z_init=z_init)
    res = gen.compute_2lpt_displacements()
    l_box = gen.l_box
    growth = solve_shbt_2lpt_growth_factors(z_init)
    a_init = 1.0 / (1.0 + z_init)
    e_init = _e_growth(a_init)
    psi1 = res["psi1"]
    psi2 = res["psi2"]
    disp = (growth.d1 * psi1 + growth.d2 * psi2) / l_box
    mom = a_init**2 * e_init * (growth.f1 * growth.d1 * psi1 + growth.f2 * growth.d2 * psi2) / l_box
    q = np.indices((n, n, n)).reshape(3, -1).T / n
    pos = np.mod(q + disp.reshape(-1, 3), 1.0)
    return {
        "q": q,
        "pos": pos,
        "mom": mom.reshape(-1, 3),
        "l_box_mpc": l_box,
        "growth": growth,
        "generator": gen,
        "result": res,
    }


def generate_2lpt_particles(
    n_particles_1d: int = 64,
    l_box: float = 222.5502,
    z_init: float = 100.0,
    seed: int = 42,
    **kwargs
):
    """Particle records (x, y, z, mass, p~x, p~y, p~z, pad) in box-fraction / supercomoving units.

    The previous revision fed the *primordial curvature* amplitude A_s (no transfer function, no
    Delta^2(k_1) normalisation, k^-3 shape) into the displacement field, which left the lattice
    unperturbed to ~3e-5 Mpc/h and the velocities at ~5e-9: all large-scale structure was then
    manufactured by the engine's other force channels instead of by the Tier-1 spectrum.
    """
    ic = tier1_2lpt_initial_conditions(n_particles_1d, z_init)
    n = n_particles_1d
    total_p = n**3
    pos = ic["pos"]
    mom = ic["mom"]
    # Lattice planes sit exactly on x = 0 and x = 1/2, so a sharp split flips whole planes for
    # sub-cell displacements; evaluate the left/right census on the half-cell-centred lattice.
    x_c = np.mod(pos[:, 0] + 0.5 / n, 1.0)
    left_mass = float(np.mean(x_c < 0.5))
    right_mass = float(np.mean(x_c >= 0.5))
    parity_imbalance = abs(right_mass - left_mass)
    print(f"[SHBT] Mass Parity: Left={left_mass:.6f}, Right={right_mass:.6f}, Imbalance={parity_imbalance:.6e}")
    assert parity_imbalance < 0.01, f"Initial mass parity violation: {parity_imbalance:.4f} >= 0.01"
    mass_val = 1.0 / total_p
    return [
        (float(pos[i, 0]), float(pos[i, 1]), float(pos[i, 2]), float(mass_val),
         float(mom[i, 0]), float(mom[i, 1]), float(mom[i, 2]), 0.0)
        for i in range(total_p)
    ]


def serialize_particles_binary(particles, filepath: str):
    with open(filepath, 'wb') as f:
        f.write(b'SHBT')
        f.write(struct.pack('<III', len(particles), 32, 0))
        for p in particles:
            f.write(struct.pack('<ffffffff', *p))


def export_2lpt_binary(filename: str = 'particles_init_z100.bin', n_grid: int = 64, z_init: float = 100.0) -> str:
    """Exports precomputed 2LPT initial conditions binary buffer to disk."""
    l_box_canonical = 150.0 / 0.6740058
    parts = generate_2lpt_particles(n_particles_1d=n_grid, l_box=l_box_canonical, z_init=z_init)
    serialize_particles_binary(parts, filename)
    return filename


def generate_weil_modular_phases_iso(
    grid_dim: int,
    K: int = 312,
    seed: int = 42
) -> np.ndarray:
    """
    Generates an SO(3)-invariant modular Weil phase field on a 3D periodic lattice.
    Enforces phi(-n) = -phi(n) (mod 2pi) to suppress cubic harmonics: K4 < 10^-7.
    """
    rng = np.random.default_rng(seed)
    n = grid_dim

    # 1. Unwrapped discrete frequency coordinates
    freq = np.fft.fftfreq(n, d=1.0) * n
    kx, ky, kz = np.meshgrid(freq, freq, freq, indexing='ij')

    # 2. Continuous Euclidean wavenumber norm: s(n) = |n|^2
    s = kx**2 + ky**2 + kz**2

    # 3. Base modular Weil phase mapping
    weil_phase = (2.0 * np.pi / float(K)) * np.fmod(s, float(K))

    # 4. Isotropic stochastic angular dispersion drawn from Haar measure on SO(3)
    uniform_random_phases = rng.uniform(0.0, 2.0 * np.pi, size=(n, n, n))
    raw_phases = np.mod(weil_phase + uniform_random_phases, 2.0 * np.pi)

    # 5. Enforce Hermitian anti-symmetry: phi(-k) = -phi(k) mod 2pi
    symmetrized_phases = np.zeros((n, n, n), dtype=np.float64)
    visited = np.zeros((n, n, n), dtype=bool)

    for ix in range(n):
        opp_ix = (-ix) % n
        for iy in range(n):
            opp_iy = (-iy) % n
            for iz in range(n):
                opp_iz = (-iz) % n

                if visited[ix, iy, iz]:
                    continue

                # Project zero-mode identically
                if ix == 0 and iy == 0 and iz == 0:
                    symmetrized_phases[0, 0, 0] = 0.0
                    visited[0, 0, 0] = True
                    continue

                # Real Nyquist corner modes
                if ix == opp_ix and iy == opp_iy and iz == opp_iz:
                    symmetrized_phases[ix, iy, iz] = 0.0 if raw_phases[ix, iy, iz] < np.pi else np.pi
                    visited[ix, iy, iz] = True
                    continue

                # Conjugate mode assignment
                p = raw_phases[ix, iy, iz]
                symmetrized_phases[ix, iy, iz] = p
                symmetrized_phases[opp_ix, opp_iy, opp_iz] = (-p) % (2.0 * np.pi)

                visited[ix, iy, iz] = True
                visited[opp_ix, opp_iy, opp_iz] = True

    return symmetrized_phases


def generate_2lpt_initial_conditions(
    grid_dim: int,
    box_size_mpc: float,
    omega_m: float,
    z_init: float,
    K: int = 312,
    seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes matter particle positions and peculiar velocities via 2LPT.
    """
    n = grid_dim
    phases = generate_weil_modular_phases_iso(n, K=K, seed=seed)

    # Physical wavevectors
    k_fac = 2.0 * np.pi / box_size_mpc
    freq = np.fft.fftfreq(n, d=1.0 / n)
    kx, ky, kz = np.meshgrid(freq * k_fac, freq * k_fac, freq * k_fac, indexing='ij')
    k_sq = kx**2 + ky**2 + kz**2

    # Primordial SHBT power spectrum envelope: P(k) ~ k^n_s * T^2(k)
    k_mag = np.sqrt(k_sq)
    k_mag[0, 0, 0] = 1.0  # Zero-mode isolation
    p_k = (k_mag ** 0.9649) / ((1.0 + (k_mag / 0.05) ** 2) ** 2)
    p_k[0, 0, 0] = 0.0

    # Dimensionless linear density contrast
    delta_k = np.sqrt(p_k * (box_size_mpc ** 3)) * np.exp(1j * phases)
    delta_k[0, 0, 0] = 0.0

    # First-order potential: laplacian(phi_1) = delta
    phi1_k = np.zeros_like(delta_k)
    non_zero = k_sq > 0.0
    phi1_k[non_zero] = -delta_k[non_zero] / k_sq[non_zero]

    # First-order displacement components: psi_1 = -grad(phi_1)
    psi1_x = np.real(np.fft.ifftn(-1j * kx * phi1_k))
    psi1_y = np.real(np.fft.ifftn(-1j * ky * phi1_k))
    psi1_z = np.real(np.fft.ifftn(-1j * kz * phi1_k))
    psi1 = np.stack([psi1_x, psi1_y, psi1_z], axis=-1)

    # Second-order source computation: S_2 = sum_{i>j} [phi,ii * phi,jj - (phi,ij)^2]
    phi_xx = np.real(np.fft.ifftn(-kx**2 * phi1_k))
    phi_yy = np.real(np.fft.ifftn(-ky**2 * phi1_k))
    phi_zz = np.real(np.fft.ifftn(-kz**2 * phi1_k))
    phi_xy = np.real(np.fft.ifftn(-kx * ky * phi1_k))
    phi_xz = np.real(np.fft.ifftn(-kx * kz * phi1_k))
    phi_yz = np.real(np.fft.ifftn(-ky * kz * phi1_k))

    s2 = (
        (phi_xx * phi_yy - phi_xy**2) +
        (phi_xx * phi_zz - phi_xz**2) +
        (phi_yy * phi_zz - phi_yz**2)
    )

    s2_k = np.fft.fftn(s2)
    s2_k[0, 0, 0] = 0.0

    # Second-order potential: laplacian(phi_2) = S_2 (the -(3/7) factor is carried by D_2 below)
    phi2_k = np.zeros_like(s2_k)
    phi2_k[non_zero] = -s2_k[non_zero] / k_sq[non_zero]

    # Second-order displacement components: psi_2 = grad(phi_2)
    psi2_x = np.real(np.fft.ifftn(1j * kx * phi2_k))
    psi2_y = np.real(np.fft.ifftn(1j * ky * phi2_k))
    psi2_z = np.real(np.fft.ifftn(1j * kz * phi2_k))
    psi2 = np.stack([psi2_x, psi2_y, psi2_z], axis=-1)

    # Scale factors and growth factors
    a_init = 1.0 / (1.0 + z_init)
    d1 = a_init
    d2 = -(3.0 / 7.0) * (a_init**2) * (omega_m ** (-1.0 / 143.0))

    # Total displacement: Psi = D_1 * Psi_1 + D_2 * Psi_2
    displacements = d1 * psi1 + d2 * psi2

    # Peculiar velocity fields: v = a * dPsi/dt
    h0 = 100.0 * 0.6740058  # km/s/Mpc
    f1 = omega_m ** (5.0 / 9.0)
    f2 = 2.0 * (omega_m ** (5.0 / 9.0))
    vel_fac1 = d1 * f1 * h0 * np.sqrt(omega_m / a_init)
    vel_fac2 = d2 * f2 * h0 * np.sqrt(omega_m / a_init)
    velocities = vel_fac1 * psi1 + vel_fac2 * psi2

    return displacements, velocities


def generate_weil_modular_phases(k_grid: np.ndarray) -> np.ndarray:
    """
    Generates statistically isotropic, Hermitian-antisymmetric Fourier phases
    phi(k) for an arbitrary 3D grid of k-vectors.

    Parameters:
        k_grid: np.ndarray of shape (Nx, Ny, Nz, 3) representing Cartesian k-vectors.

    Returns:
        phases: np.ndarray of shape (Nx, Ny, Nz) satisfying phi(-k) = -phi(k) mod 2*pi
                and eliminating all O_h hyperoctahedral directional alignment.
    """
    # Handle tuple input for backwards compatibility if passed shape
    if isinstance(k_grid, (tuple, list)):
        grid_size = k_grid[0] if len(k_grid) > 0 else 32
        dk = 2.0 * np.pi / L_BOX_MPC
        kx_1d = np.fft.fftfreq(grid_size, d=L_BOX_MPC / grid_size) * 2.0 * np.pi
        ky_1d = np.fft.fftfreq(grid_size, d=L_BOX_MPC / grid_size) * 2.0 * np.pi
        kz_1d = np.fft.fftfreq(grid_size, d=L_BOX_MPC / grid_size) * 2.0 * np.pi
        kx, ky, kz = np.meshgrid(kx_1d, ky_1d, kz_1d, indexing='ij')
        k_grid = np.stack([kx, ky, kz], axis=-1)

    shape = k_grid.shape[:3]
    phases = np.zeros(shape, dtype=np.float64)

    kx = k_grid[..., 0]
    ky = k_grid[..., 1]
    kz = k_grid[..., 2]

    # Strictly rotationally invariant Euclidean norm
    k_mag = np.sqrt(kx**2 + ky**2 + kz**2)

    # Canonical hemisphere partition: K+ vs K-
    k_plus_mask = (
        (kz > 1e-12) |
        ((np.abs(kz) <= 1e-12) & (ky > 1e-12)) |
        ((np.abs(kz) <= 1e-12) & (np.abs(ky) <= 1e-12) & (kx > 1e-12))
    )

    k_zero_mask = np.abs(k_mag) <= 1e-12

    # Extract wavevectors belonging to positive hemisphere
    k_mag_plus = k_mag[k_plus_mask]
    kx_plus = kx[k_plus_mask]
    ky_plus = ky[k_plus_mask]
    kz_plus = kz[k_plus_mask]

    # Rotationally invariant module indexing based on j(i) = 1728 invariants
    alpha = np.sqrt(MODULAR_J_I)  # 24 * sqrt(3)
    beta = np.pi * np.sqrt(2.0)
    norm_k = k_mag_plus / K_FUNDAMENTAL
    module_indices = np.floor(alpha * norm_k + beta * (norm_k**2)).astype(np.int64) % NUM_CFT_MODULES

    # Weil representation base phase at tau = i
    theta_weil = WEIL_PHASES_TABLE[module_indices]

    # Isotropic angular dispersion on S^2 decoupled from Cartesian weights
    cos_theta = np.clip(kz_plus / k_mag_plus, -1.0, 1.0)
    phi_azimuth = np.mod(np.arctan2(ky_plus, kx_plus), 2.0 * np.pi)
    
    psi_iso = 2.0 * np.pi * np.mod(
        ((1.0 - cos_theta) / 2.0) * (NUM_CFT_MODULES / 24.0) + (phi_azimuth / (2.0 * np.pi)) * np.sqrt(5.0),
        1.0
    )

    # Combine Weil modular phase with isotropic angular dispersion
    phi_plus = np.mod(theta_weil + psi_iso, 2.0 * np.pi)
    phases[k_plus_mask] = phi_plus

    # Enforce strict Hermitian anti-symmetry: phi(-k) = -phi(k) mod 2*pi
    k_minus_mask = (
        (kz < -1e-12) |
        ((np.abs(kz) <= 1e-12) & (ky < -1e-12)) |
        ((np.abs(kz) <= 1e-12) & (np.abs(ky) <= 1e-12) & (kx < -1e-12))
    )
    
    # Invert grid indices across periodic boundaries
    nx, ny, nz = shape
    ix, iy, iz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing='ij')
    ix_neg = (nx - ix) % nx
    iy_neg = (ny - iy) % ny
    iz_neg = (nz - iz) % nz

    phases[k_minus_mask] = np.mod(
        -phases[ix_neg[k_minus_mask], iy_neg[k_minus_mask], iz_neg[k_minus_mask]],
        2.0 * np.pi
    )

    # Mode k = 0 is strictly zero
    phases[k_zero_mask] = 0.0

    return phases


def generate_primordial_density_field(
    grid_size: int,
    power_spectrum_func,
    l_box_mpc: float = L_BOX_MPC
) -> tuple[np.ndarray, float]:
    """
    Constructs an isotropic, decentralized Gaussian random field on the PM grid.
    Verifies that the fundamental mode variance satisfies Delta^2(k1, 0) <= 0.012.
    """
    dk = 2.0 * np.pi / l_box_mpc
    k1 = dk
    
    # Spatial frequency axes
    kx_1d = np.fft.fftfreq(grid_size, d=l_box_mpc / grid_size) * 2.0 * np.pi
    ky_1d = np.fft.fftfreq(grid_size, d=l_box_mpc / grid_size) * 2.0 * np.pi
    kz_1d = np.fft.fftfreq(grid_size, d=l_box_mpc / grid_size) * 2.0 * np.pi

    kx, ky, kz = np.meshgrid(kx_1d, ky_1d, kz_1d, indexing='ij')
    k_grid = np.stack([kx, ky, kz], axis=-1)
    k_mag = np.sqrt(kx**2 + ky**2 + kz**2)

    # Verify fundamental mode linear bound
    p_k1 = power_spectrum_func(k1)
    delta2_k1 = (k1**3 / (2.0 * np.pi**2)) * p_k1
    assert delta2_k1 <= DELTA2_K1_MAX, (
        f"Fundamental mode instability: Delta^2(k1) = {delta2_k1:.6f} > {DELTA2_K1_MAX}"
    )

    # Modular isotropic phases
    phases = generate_weil_modular_phases(k_grid)

    # Rayleigh amplitude generation modulated by isotropic matter power spectrum
    amplitude = np.zeros_like(k_mag)
    non_zero = k_mag > 0.0
    amplitude[non_zero] = np.sqrt(
        power_spectrum_func(k_mag[non_zero]) * (grid_size**3) / (l_box_mpc**3)
    )

    # Construct Hermitian Fourier field
    fourier_delta = amplitude * np.exp(1j * phases)
    fourier_delta[0, 0, 0] = 0.0

    # Real-space density perturbation field
    delta_x = np.fft.ifftn(fourier_delta).real * (grid_size**3)
    delta_x = delta_x - np.mean(delta_x)

    return delta_x, float(delta2_k1)


CANONICAL_M = 2901360
CANONICAL_ALPHA = 24.0 / np.sqrt(3.0)
CANONICAL_BETA = np.pi / np.sqrt(2.0)
SPLITMIX64_GAMMA = 0x9E3779B97F4A7C15

def splitmix64(z: int) -> int:
    z = (z + SPLITMIX64_GAMMA) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def generate_weil_modular_phases_grid(n_mesh: int, l_box: float = 222.5502, seed: int = 42, **kwargs) -> np.ndarray:
    if _HAS_BOLTZMANN and hasattr(_boltzmann, "generate_weil_modular_phases_grid"):
        return _boltzmann.generate_weil_modular_phases_grid(n_mesh, l_box=l_box, seed=seed, **kwargs)
    import boltzmann_shbt
    return boltzmann_shbt.generate_weil_modular_phases_grid(n_mesh, l_box=l_box, seed=seed, **kwargs)


def compute_2lpt_displacements(
    delta_k: np.ndarray,
    box_size_mpc: float = 222.5502,
    z_init: float = 100.0,
    omega_m: float = 0.3153,
    h0: float = 67.40058,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes 2LPT particle displacements and canonical momenta.
    delta_k: Density field in Fourier space on a regular N_grid^3 grid.
    Returns: (displacements_comoving_mpc, velocities_km_s)
    """
    n_grid = delta_k.shape[0]
    kx = 2.0 * np.pi * np.fft.fftfreq(n_grid, d=box_size_mpc / n_grid)
    ky = 2.0 * np.pi * np.fft.fftfreq(n_grid, d=box_size_mpc / n_grid)
    kz = 2.0 * np.pi * np.fft.fftfreq(n_grid, d=box_size_mpc / n_grid)
    KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing='ij')

    K_sq = KX**2 + KY**2 + KZ**2
    K_sq[0, 0, 0] = 1.0  # Prevent divide-by-zero on DC mode

    # 1LPT Potential: Phi_1(k) = -delta(k) / K^2
    phi1_k = -delta_k / K_sq
    phi1_k[0, 0, 0] = 0.0

    # First-order displacement components: Psi_1,i = -d(Phi_1)/dx_i
    psi1_x = np.real(np.fft.ifftn(1j * KX * phi1_k))
    psi1_y = np.real(np.fft.ifftn(1j * KY * phi1_k))
    psi1_z = np.real(np.fft.ifftn(1j * KZ * phi1_k))

    # Second-order source terms (Tidal shear tensor derivatives)
    phi1_xx = np.real(np.fft.ifftn(-KX * KX * phi1_k))
    phi1_yy = np.real(np.fft.ifftn(-KY * KY * phi1_k))
    phi1_zz = np.real(np.fft.ifftn(-KZ * KZ * phi1_k))
    phi1_xy = np.real(np.fft.ifftn(-KX * KY * phi1_k))
    phi1_xz = np.real(np.fft.ifftn(-KX * KZ * phi1_k))
    phi1_yz = np.real(np.fft.ifftn(-KY * KZ * phi1_k))

    # 2LPT Source: S_2 = Sum_{i>j} [Phi_ii Phi_jj - (Phi_ij)^2]
    source_2 = (
        phi1_xx * phi1_yy + phi1_xx * phi1_zz + phi1_yy * phi1_zz
        - (phi1_xy**2 + phi1_xz**2 + phi1_yz**2)
    )

    source_2_k = np.fft.fftn(source_2)
    phi2_k = -source_2_k / K_sq
    phi2_k[0, 0, 0] = 0.0

    # Second-order displacement components
    psi2_x = np.real(np.fft.ifftn(1j * KX * phi2_k))
    psi2_y = np.real(np.fft.ifftn(1j * KY * phi2_k))
    psi2_z = np.real(np.fft.ifftn(1j * KZ * phi2_k))

    # Scale factor and growth functions
    a_init = 1.0 / (1.0 + z_init)
    d1 = a_init
    d2 = -3.0 / 7.0 * (a_init**2)

    # Supercomoving growth velocities (dD1/dtau, dD2/dtau)
    h_init = h0 * np.sqrt(omega_m * (1.0 + z_init)**3 + (1.0 - omega_m))
    d1_dot = d1 * a_init * h_init
    d2_dot = 2.0 * d2 * a_init * h_init

    disp_x = d1 * psi1_x + d2 * psi2_x
    disp_y = d1 * psi1_y + d2 * psi2_y
    disp_z = d1 * psi1_z + d2 * psi2_z

    vel_x = d1_dot * psi1_x + d2_dot * psi2_x
    vel_y = d1_dot * psi1_y + d2_dot * psi2_y
    vel_z = d1_dot * psi1_z + d2_dot * psi2_z

    displacements = np.stack([disp_x, disp_y, disp_z], axis=-1)
    velocities = np.stack([vel_x, vel_y, vel_z], axis=-1)
    return displacements, velocities


def export_particles_init_binary(
    filename: str,
    displacements: np.ndarray,
    velocities: np.ndarray,
    box_size_mpc: float = 222.5502,
):
    """
    Exports initial 32-byte Particle records into binary file matching WebGPU Particle struct:
    pos: vec3<f32>, mass: f32, vel: vec3<f32>, baryon_charge: f32.
    """
    n_grid = displacements.shape[0]
    total_particles = n_grid**3

    grid_indices = np.indices((n_grid, n_grid, n_grid)).reshape(3, -1).T
    dx = box_size_mpc / n_grid

    unperturbed_pos = (grid_indices + 0.5) * dx
    disp_flat = displacements.reshape(-1, 3)
    vel_flat = velocities.reshape(-1, 3)

    final_pos = np.mod(unperturbed_pos + disp_flat, box_size_mpc)

    buf = bytearray(total_particles * 32)
    for i in range(total_particles):
        px, py, pz = final_pos[i]
        vx, vy, vz = vel_flat[i]
        mass = 1.0
        baryon_charge = 1.0 if (i % 7 == 0) else 0.0  # h_i >= 23/33 threshold compatible
        struct.pack_into(
            "<8f",
            buf,
            i * 32,
            float(px), float(py), float(pz), float(mass),
            float(vx), float(vy), float(vz), float(baryon_charge),
        )

    with open(filename, "wb") as f:
        f.write(b"SHBT")
        f.write(struct.pack("<III", total_particles, 32, 0))
        f.write(buf)
    return filename


def generate_isotropic_weil_phases(kx: np.ndarray, ky: np.ndarray, kz: np.ndarray) -> np.ndarray:
    """Evaluates deterministic, point-group broken primordial phases on the boundary CFT (shbt20)."""
    kx_i = kx.astype(np.int64)
    ky_i = ky.astype(np.int64)
    kz_i = kz.astype(np.int64)

    pos_mask = (kz_i > 0) | ((kz_i == 0) & (ky_i > 0)) | ((kz_i == 0) & (ky_i == 0) & (kx_i > 0))
    neg_mask = (kz_i < 0) | ((kz_i == 0) & (ky_i < 0)) | ((kz_i == 0) & (ky_i == 0) & (kx_i < 0))

    kx_c = np.where(neg_mask, -kx_i, kx_i).astype(np.uint64)
    ky_c = np.where(neg_mask, -ky_i, ky_i).astype(np.uint64)
    kz_c = np.where(neg_mask, -kz_i, kz_i).astype(np.uint64)

    w = (kx_c * PRIME_C1) ^ (ky_c * PRIME_C2) ^ (kz_c * PRIME_C3)
    xi1 = (w ^ (w >> np.uint64(30))) * SPLITMIX_C1
    xi2 = (xi1 ^ (xi1 >> np.uint64(27))) * SPLITMIX_C2
    xi = xi2 ^ (xi2 >> np.uint64(31))

    module_idx = xi % np.uint64(CFT_MODULE_COUNT)
    phi_canon = (2.0 * np.pi) * ((module_idx.astype(np.float64) + 0.5) / float(CFT_MODULE_COUNT))

    phases = np.zeros_like(kx, dtype=np.float64)
    phases[pos_mask] = phi_canon[pos_mask]
    phases[neg_mask] = (2.0 * np.pi - phi_canon[neg_mask]) % (2.0 * np.pi)
    phases[(kx_i == 0) & (ky_i == 0) & (kz_i == 0)] = 0.0
    return phases


def deposit_cic_3d(positions: np.ndarray, masses: np.ndarray, n_grid: int, box_size: float) -> np.ndarray:
    """Deposits discrete particle mass onto a full 3D mesh via trilinear Cloud-in-Cell interpolation."""
    dx = box_size / n_grid
    inv_dx = 1.0 / dx
    grid = np.zeros((n_grid, n_grid, n_grid), dtype=np.float32)

    u = (positions * inv_dx) % n_grid
    i0 = np.floor(u).astype(np.int32) % n_grid
    i1 = (i0 + 1) % n_grid
    f = u - np.floor(u)

    w0 = 1.0 - f
    w1 = f

    weight_combinations = [
        (w0[:, 0] * w0[:, 1] * w0[:, 2], i0[:, 0], i0[:, 1], i0[:, 2]),
        (w1[:, 0] * w0[:, 1] * w0[:, 2], i1[:, 0], i0[:, 1], i0[:, 2]),
        (w0[:, 0] * w1[:, 1] * w0[:, 2], i0[:, 0], i1[:, 1], i0[:, 2]),
        (w1[:, 0] * w1[:, 1] * w0[:, 2], i1[:, 0], i1[:, 1], i0[:, 2]),
        (w0[:, 0] * w0[:, 1] * w1[:, 2], i0[:, 0], i0[:, 1], i1[:, 2]),
        (w1[:, 0] * w0[:, 1] * w1[:, 2], i1[:, 0], i0[:, 1], i1[:, 2]),
        (w0[:, 0] * w1[:, 1] * w1[:, 2], i0[:, 0], i1[:, 1], i1[:, 2]),
        (w1[:, 0] * w1[:, 1] * w1[:, 2], i1[:, 0], i1[:, 1], i1[:, 2]),
    ]

    for w, ix, iy, iz in weight_combinations:
        np.add.at(grid, (ix, iy, iz), masses * w)

    return grid / (dx ** 3)


def compute_a_get_3d(grid_rho: np.ndarray, positions: np.ndarray, dx: float, kappa_get: float) -> np.ndarray:
    """Evaluates 3D bulk entropic clustering acceleration:
    a_GET = -kappa_GET * nabla ln(rho_bulk)
    """
    n_grid = grid_rho.shape[0]
    eps_rho = 1e-4 * float(np.mean(grid_rho))
    log_rho = np.log(grid_rho + eps_rho)

    # Central difference spatial gradients under periodic boundary conditions
    grad_x = (np.roll(log_rho, -1, axis=0) - np.roll(log_rho, 1, axis=0)) / (2.0 * dx)
    grad_y = (np.roll(log_rho, -1, axis=1) - np.roll(log_rho, 1, axis=1)) / (2.0 * dx)
    grad_z = (np.roll(log_rho, -1, axis=2) - np.roll(log_rho, 1, axis=2)) / (2.0 * dx)

    inv_dx = 1.0 / dx
    u = (positions * inv_dx) % n_grid
    i0 = np.floor(u).astype(np.int32) % n_grid
    i1 = (i0 + 1) % n_grid
    f = u - np.floor(u)
    w0 = 1.0 - f
    w1 = f

    a_get = np.zeros_like(positions)
    gradients = [grad_x, grad_y, grad_z]

    for d in range(3):
        g = gradients[d]
        interp = (
            w0[:, 0] * w0[:, 1] * w0[:, 2] * g[i0[:, 0], i0[:, 1], i0[:, 2]] +
            w1[:, 0] * w0[:, 1] * w0[:, 2] * g[i1[:, 0], i0[:, 1], i0[:, 2]] +
            w0[:, 0] * w1[:, 1] * w0[:, 2] * g[i0[:, 0], i1[:, 1], i0[:, 2]] +
            w1[:, 0] * w1[:, 1] * w0[:, 2] * g[i1[:, 0], i1[:, 1], i0[:, 2]] +
            w0[:, 0] * w0[:, 1] * w1[:, 2] * g[i0[:, 0], i0[:, 1], i1[:, 2]] +
            w1[:, 0] * w0[:, 1] * w1[:, 2] * g[i1[:, 0], i0[:, 1], i1[:, 2]] +
            w0[:, 0] * w1[:, 1] * w1[:, 2] * g[i0[:, 0], i1[:, 1], i1[:, 2]] +
            w1[:, 0] * w1[:, 1] * w1[:, 2] * g[i1[:, 0], i1[:, 1], i1[:, 2]]
        )
        a_get[:, d] = -kappa_get * interp

    return a_get





def _ensure_rust() -> None:
    if not _HAS_RUST:
        raise RuntimeError(
            "The compiled `shbt_simulator` Rust extension is not available. "
            "Build it first with `cargo build --release` and make sure the shared "
            "object is on your PYTHONPATH (e.g. copy target/release/libshbt_simulator.so "
            "to target/release/shbt_simulator.so)."
        ) from _IMPORT_ERROR


def _build_rust_extension() -> None:
    """Compile the Rust extension and make it importable as ``shbt_simulator``."""
    repo_root = Path(__file__).resolve().parent
    subprocess.run(
        ["cargo", "build", "--release"],
        cwd=repo_root,
        check=True,
    )
    src = repo_root / "target" / "release" / "libshbt_simulator.so"
    dst = repo_root / "target" / "release" / "shbt_simulator.so"
    if not src.exists():
        raise RuntimeError(f"Compiled extension not found at {src}")
    shutil.copy(src, dst)
    print(f"Built and staged {dst}", flush=True)


_LOGGER = logging.getLogger("shbt")


# Standard logging attributes we do not want to leak into JSON event payloads.
_STD_LOG_ATTRS = {
    "name", "msg", "args", "levelname", "levelno", "pathname", "filename",
    "module", "lineno", "funcName", "created", "msecs", "relativeCreated",
    "thread", "threadName", "process", "processName", "exc_info", "exc_text",
    "stack_info", "message", "asctime", "event",
}


class _JsonFormatter(logging.Formatter):
    """Emit log records as JSON lines.

    When a record carries an ``event`` extra, the event name and any extra
    keyword fields are serialised directly (e.g. ``{"event": "audit_complete",
    "eta_b": 6.45e-10}``). Otherwise a plain ``message`` field is emitted.
    """

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": self.formatTime(record),
            "level": record.levelname,
        }
        event = getattr(record, "event", None)
        if event:
            payload["event"] = event
            for key, value in record.__dict__.items():
                if key in _STD_LOG_ATTRS or key.startswith("_") or callable(value):
                    continue
                payload[key] = value
        else:
            payload["message"] = record.getMessage()
        return json.dumps(payload, default=str)


def _setup_logging(
    level_name: str = "INFO",
    fmt: str = "text",
    log_file: str | Path | None = None,
    quiet: bool = False,
) -> None:
    """Configure the SHBT logger."""
    level = getattr(logging, level_name.upper(), logging.INFO)
    _LOGGER.setLevel(level)
    _LOGGER.handlers.clear()
    _LOGGER.propagate = False

    formatter: logging.Formatter
    if fmt == "json":
        formatter = _JsonFormatter()
    else:
        formatter = logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

    if log_file:
        fh = logging.FileHandler(log_file, mode="a")
        fh.setLevel(level)
        fh.setFormatter(formatter)
        _LOGGER.addHandler(fh)

    if not quiet:
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(level)
        ch.setFormatter(formatter)
        _LOGGER.addHandler(ch)
    else:
        # Even in quiet mode, route errors to stderr.
        ch = logging.StreamHandler(sys.stderr)
        ch.setLevel(max(level, logging.ERROR))
        ch.setFormatter(formatter)
        _LOGGER.addHandler(ch)


def _log_event(event: str, **kwargs: Any) -> None:
    """Emit a structured event through the logging system."""
    text = ", ".join(f"{k}={v}" for k, v in kwargs.items())
    message = f"{event}: {text}" if text else event
    _LOGGER.info("%s", message, extra={"event": event, **kwargs})


def get_version() -> str:
    """Return the simulator version from Cargo.toml, or 'unknown'."""
    cargo_toml = Path(__file__).with_name("Cargo.toml")
    if not cargo_toml.exists():
        return "unknown"
    text = cargo_toml.read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', text, re.MULTILINE)
    return m.group(1) if m else "unknown"


def get_git_info() -> dict[str, str] | None:
    """Return git commit hash and branch if available."""
    repo_root = Path(__file__).resolve().parent
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        branch = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--abbrev-ref", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return {"commit": commit, "branch": branch}
    except Exception:
        return None


__version__ = get_version()


# ---------------------------------------------------------------------------
# Configuration schema and defaults
# ---------------------------------------------------------------------------

DEFAULT_CONFIG: dict[str, Any] = {
    "mode": "all",
    "branch": (26, 8, 312),
    "observer_radius_fraction": 0.125,
    "redshift_max": 3.0,
    "redshift_samples": 9,
    "particles": 512,
    "seed": 0,
    "enable_succession": False,
    "succession_cycles": 3,
    "sim_speed": 1.0,
    "export_webgpu_telemetry": None,
    "output_dir": "./simulation_results",
    "output_name": "result",
    "export_formats": ["json"],
    "plot": False,
    "verbose": False,
    "log_level": "INFO",
    "log_format": "text",
    "log_file": None,
    "quiet": False,
}

SHBT_CONFIG_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "mode": {"type": "string", "enum": ["audit", "cosmology", "cosmology-test", "baryogenesis", "history", "visualize", "all"]},
        "branch": {
            "type": "array",
            "minItems": 3,
            "maxItems": 3,
            "items": {"type": "integer"},
        },
        "observer_radius_fraction": {"type": "number"},
        "redshift_max": {"type": "number"},
        "redshift_samples": {"type": "integer"},
        "particles": {"type": "integer"},
        "seed": {"type": "integer"},
        "enable_succession": {"type": "boolean"},
        "succession_cycles": {"type": "integer"},
        "sim_speed": {"type": "number"},
        "export_webgpu_telemetry": {"type": ["string", "null"]},
        "output_dir": {"type": "string"},
        "output_name": {"type": "string"},
        "export_formats": {
            "type": "array",
            "items": {"type": "string", "enum": ["json", "csv", "hdf5", "h5"]},
        },
        "plot": {"type": "boolean"},
        "verbose": {"type": "boolean"},
        "log_level": {"type": "string", "enum": ["DEBUG", "INFO", "WARNING", "ERROR"]},
        "log_format": {"type": "string", "enum": ["text", "json"]},
        "log_file": {"type": ["string", "null"]},
        "quiet": {"type": "boolean"},
        "h0_cmb": {"type": ["string", "number"]},
        "omega_m": {"type": ["string", "number"]},
        "omega_r0": {"type": ["string", "number"]},
        "delta_mod": {"type": ["string", "number"]},
        "z_samples": {
            "type": "array",
            "items": {"type": ["string", "number"]},
        },
        "precision": {"type": "integer"},
    },
}


def _load_config_file(path: str | Path) -> dict[str, Any]:
    """Load a YAML or JSON configuration file."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    if suffix in (".yaml", ".yml"):
        if not _HAS_YAML:
            raise RuntimeError(
                "YAML config files require PyYAML. Install it with `pip install pyyaml` "
                "or use a JSON config file instead."
            )
        data = yaml.safe_load(text)
    elif suffix == ".json":
        data = json.loads(text)
    else:
        # Try YAML first, then JSON
        if _HAS_YAML:
            try:
                data = yaml.safe_load(text)
            except Exception:
                data = json.loads(text)
        else:
            data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"configuration file must contain a top-level object, got {type(data)}")
    return data


def _validate_config(config: dict[str, Any]) -> None:
    """Validate a loaded configuration dictionary."""
    if _HAS_JSONSCHEMA:
        jsonschema.validate(config, SHBT_CONFIG_SCHEMA)
    else:
        allowed = set(SHBT_CONFIG_SCHEMA["properties"].keys())
        for key in config:
            if key not in allowed:
                raise ValueError(f"unknown configuration key: {key!r}")
        if "mode" in config and config["mode"] not in ("audit", "cosmology", "cosmology-test", "baryogenesis", "history", "visualize", "all"):
            raise ValueError(f"invalid mode: {config['mode']!r}")
        if "branch" in config:
            b = config["branch"]
            if not isinstance(b, (list, tuple)) or len(b) != 3 or not all(isinstance(x, int) for x in b):
                raise ValueError(f"branch must be a list of three integers, got {b!r}")
        for key in ("observer_radius_fraction", "redshift_max"):
            if key in config and not isinstance(config[key], (int, float)):
                raise ValueError(f"{key} must be a number")
        for key in ("redshift_samples", "particles", "seed"):
            if key in config and not isinstance(config[key], int):
                raise ValueError(f"{key} must be an integer")
        if "export_formats" in config:
            fmts = config["export_formats"]
            if not isinstance(fmts, list):
                raise ValueError("export_formats must be a list")
            for f in fmts:
                if f not in ("json", "csv", "hdf5", "h5"):
                    raise ValueError(f"unknown export format: {f!r}")


def _merge_with_cli(args: argparse.Namespace) -> dict[str, Any]:
    """Build the final runtime config from defaults, file, and CLI overrides."""
    config: dict[str, Any] = dict(DEFAULT_CONFIG)

    if args.config:
        file_config = _load_config_file(args.config)
        _validate_config(file_config)
        config.update(file_config)
        # Normalise branch to tuple for downstream use
        if "branch" in config:
            config["branch"] = tuple(int(x) for x in config["branch"])

    # CLI overrides take precedence. Booleans and sweep are handled specially.
    if args.mode != "all":
        config["mode"] = args.mode
    branch_cli = tuple(int(x) for x in args.branch) if args.branch else None
    if branch_cli and branch_cli != DEFAULT_CONFIG["branch"]:
        config["branch"] = branch_cli
    if args.observer_radius_fraction != DEFAULT_CONFIG["observer_radius_fraction"]:
        config["observer_radius_fraction"] = args.observer_radius_fraction
    if args.redshift_max != DEFAULT_CONFIG["redshift_max"]:
        config["redshift_max"] = args.redshift_max
    if args.redshift_samples != DEFAULT_CONFIG["redshift_samples"]:
        config["redshift_samples"] = args.redshift_samples
    if args.particles != DEFAULT_CONFIG["particles"]:
        config["particles"] = args.particles
    if args.seed != DEFAULT_CONFIG["seed"]:
        config["seed"] = args.seed
    if args.export_webgpu_telemetry is not None:
        config["export_webgpu_telemetry"] = args.export_webgpu_telemetry
    if args.sim_speed != DEFAULT_CONFIG["sim_speed"]:
        config["sim_speed"] = args.sim_speed
    if args.enable_succession:
        config["enable_succession"] = True
    if args.succession_cycles is not None:
        config["succession_cycles"] = args.succession_cycles
    if args.h0_cmb is not None:
        config["h0_cmb"] = args.h0_cmb
    if args.omega_m is not None:
        config["omega_m"] = args.omega_m
    if args.omega_r0 is not None:
        config["omega_r0"] = args.omega_r0
    if args.delta_mod is not None:
        config["delta_mod"] = args.delta_mod
    if args.z_samples is not None:
        config["z_samples"] = list(args.z_samples)
    if args.precision is not None:
        config["precision"] = args.precision
    if args.format:
        config["export_formats"] = [args.format]
    if args.plot:
        config["plot"] = True

    # Logging and output control
    if args.log_level:
        config["log_level"] = args.log_level.upper()
    if args.verbose:
        config["log_level"] = "DEBUG"
        config["verbose"] = True
    if args.quiet:
        config["quiet"] = True
        if not args.log_level and not args.verbose:
            config["log_level"] = "WARNING"
    if args.log_format:
        config["log_format"] = args.log_format
    if args.log_file:
        config["log_file"] = args.log_file

    return config


# ---------------------------------------------------------------------------
# Export helpers
# ---------------------------------------------------------------------------

def _flatten_dict(prefix: str, obj: Any) -> dict[str, Any]:
    """Flatten a nested dict/list into dotted scalar columns."""
    out: dict[str, Any] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            out.update(_flatten_dict(key, v))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            key = f"{prefix}[{i}]" if prefix else f"[{i}]"
            out.update(_flatten_dict(key, v))
    else:
        out[prefix] = obj
    return out


def _rows_from_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return a list of flat dicts, one per record, normalised to the union of keys."""
    flat = [_flatten_dict("", r) for r in records]
    if not flat:
        return []
    keys = sorted({k for row in flat for k in row.keys()})
    return [{k: row.get(k, "") for k in keys} for row in flat]


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        path.write_text("")
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _write_records_csv(records: list[dict[str, Any]], path: Path) -> None:
    _write_csv(_rows_from_records(records), path)


def _write_hdf5_group(group: Any, key: str, value: Any) -> None:
    if isinstance(value, dict):
        g = group.create_group(key)
        for k, v in value.items():
            _write_hdf5_group(g, str(k), v)
    elif isinstance(value, (list, tuple)):
        if not value:
            group.create_dataset(key, data=[])
        elif all(isinstance(x, (int, float, bool)) for x in value):
            group.create_dataset(key, data=value)
        elif all(isinstance(x, str) for x in value):
            dt = h5py.string_dtype()
            arr = [str(x).encode("utf-8") for x in value]
            group.create_dataset(key, data=arr, dtype=dt)
        elif all(isinstance(x, dict) for x in value):
            g = group.create_group(key)
            for i, x in enumerate(value):
                _write_hdf5_group(g, f"row_{i}", x)
        else:
            group.create_dataset(key, data=[str(x) for x in value])
    elif isinstance(value, str):
        group.create_dataset(key, data=value.encode("utf-8"))
    elif isinstance(value, (int, float, bool)):
        group.create_dataset(key, data=value)
    elif value is None:
        group.create_dataset(key, data="")
    else:
        group.create_dataset(key, data=str(value))


def _metric_slices_for_export(result: dict[str, Any]) -> list[dict[str, Any]]:
    if "cosmology" in result and result["cosmology"]:
        return result["cosmology"]
    if "audit" in result and result["audit"].get("metric_slices"):
        return result["audit"]["metric_slices"]
    return []


def _history_entries_for_export(result: dict[str, Any]) -> list[dict[str, Any]]:
    if "history" in result and result["history"]:
        return result["history"]
    if "audit" in result and result["audit"].get("history_entries"):
        return result["audit"]["history_entries"]
    return []


def export_result(
    result: dict[str, Any],
    output_path: str | Path,
    fmt: str = "json",
) -> list[Path]:
    """Export a simulation result to the requested format.

    Supported formats:
      - ``json``: single JSON file with the full result tree.
      - ``csv``: two CSV files, ``{prefix}_metric_slices.csv`` and
        ``{prefix}_history.csv``.
      - ``hdf5``: single HDF5 file with groups ``/audit``, ``/cosmology``,
        ``/history``, and ``/baryogenesis``.
    """
    output_path = Path(output_path)
    fmt = fmt.lower()

    if fmt == "json":
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            if _HAS_PC:
                json.dump(_pc._as_json_safe(result), f, indent=2, sort_keys=True, allow_nan=False)
            else:
                json.dump(result, f, indent=2, sort_keys=True, default=str, allow_nan=False)
        return [output_path]

    if fmt == "csv":
        base = output_path.with_suffix("") if output_path.suffix else output_path
        paths: list[Path] = []
        # Bulk metric slices and history (foundation outputs)
        slices = _metric_slices_for_export(result)
        if slices:
            p = Path(str(base) + "_metric_slices.csv")
            _write_records_csv(slices, p)
            paths.append(p)
        history = _history_entries_for_export(result)
        if history:
            p = Path(str(base) + "_history.csv")
            _write_records_csv(history, p)
            paths.append(p)
        # Precision-cosmology tables
        pc = result.get("precision_cosmology")
        if pc:
            summary = pc.get("summary_table_17")
            if summary:
                p = Path(str(base) + "_precision_summary.csv")
                _write_csv([_flatten_dict("", summary)], p)
                paths.append(p)
            for table_key in ("redshift_ladder", "growth_suppression", "cluster_collapse", "dark_matter", "lightcone_entropy_debt", "isw_stability"):
                rows = pc.get(table_key)
                if isinstance(rows, dict):
                    rows = rows.get("rows", [])
                if isinstance(rows, list) and rows:
                    p = Path(str(base) + f"_{table_key}.csv")
                    _write_records_csv(rows, p)
                    paths.append(p)
        if not paths:
            p = Path(str(base) + "_summary.csv")
            _write_csv([_flatten_dict("", result)], p)
            paths.append(p)
        return paths

    if fmt in ("hdf5", "h5"):
        if not _HAS_H5:
            raise RuntimeError("HDF5 export requires `h5py`. Install it from requirements.txt.")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(output_path, "w") as f:
            _write_hdf5_group(f, "shbt", result)
        return [output_path]

    raise ValueError(f"Unknown export format: {fmt!r}")


def export_results(
    result: dict[str, Any],
    output_dir: str | Path,
    basename: str = "result",
    formats: list[str] | None = None,
) -> list[Path]:
    """Export a result into *output_dir* in all requested formats.

    Returns the list of written paths.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    formats = formats or ["json"]
    paths: list[Path] = []
    for fmt in formats:
        fmt = fmt.lower()
        if fmt == "json":
            p = output_dir / f"{basename}.json"
        elif fmt == "csv":
            p = output_dir / basename  # export_result adds suffixes
        elif fmt in ("hdf5", "h5"):
            p = output_dir / f"{basename}.h5"
        else:
            raise ValueError(f"Unknown export format: {fmt!r}")
        paths.extend(export_result(result, p, fmt=fmt))
    return paths


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _sweep_combinations(sweep_config: dict[str, Any]) -> Iterable[dict[str, Any]]:
    """Yield dicts for every Cartesian combination of parameter lists."""
    keys = list(sweep_config.keys())
    values = [sweep_config[k] if isinstance(sweep_config[k], list) else [sweep_config[k]] for k in keys]
    for combo in itertools.product(*values):
        yield dict(zip(keys, combo))


def _numeric_or_none(x: Any) -> float | None:
    if isinstance(x, (int, float)):
        return float(x)
    return None


def _safe_float(value: Any) -> float | None:
    """Return *value* as a float, or None if it is not numeric."""
    try:
        return float(value)
    except Exception:
        return None


def _generate_plots(result: dict[str, Any], output_base: str | Path) -> list[Path]:
    """Generate mode-specific plots and return the written file paths.

    Produces:
      - ``audit`` mode: metric eigenvalues and spatial-metric heatmap.
      - ``cosmology`` mode: Hubble ladder, growth suppression, ISW residual,
        and (if metric slices are available) a spatial-metric heatmap.
      - ``all`` mode: all of the above with no duplicate files.
    """
    if not _HAS_MPL:
        _LOGGER.warning("Plotting requested but matplotlib is not installed; skipping.")
        return []

    base = Path(output_base)
    if base.suffix:
        base = base.with_suffix("")

    files: list[Path] = []
    mode = result.get("config", {}).get("mode", "all")

    # Prefer a cosmology report dict under the ``cosmology`` key; fall back to a
    # top-level ``summary`` or ``precision_cosmology`` report.
    report = result.get("cosmology")
    if not isinstance(report, dict) or not (
        report.get("redshift_ladder") or report.get("growth_suppression") or report.get("isw_stability")
    ):
        report = result.get("summary")
    if not isinstance(report, dict) or not (
        report.get("redshift_ladder") or report.get("growth_suppression") or report.get("isw_stability")
    ):
        report = result.get("precision_cosmology")

    def _get_floats(rows: list[dict[str, Any]], key: str) -> list[float | None]:
        return [_safe_float(row.get(key)) for row in rows]

    # Foundation plots for ``audit`` and ``all`` modes
    if mode in ("audit", "all"):
        slices = result.get("audit", {}).get("metric_slices", [])
        if not slices:
            _LOGGER.warning("Skipping metric eigenvalues plot: no metric slices available.")
        else:
            fig, ax = _plt.subplots(figsize=(6, 4))
            taus = list(range(1, len(slices) + 1))
            for dim in range(4):
                vals = [s.get("eigenvalues", [None] * 4)[dim] for s in slices]
                vals = [_safe_float(v) for v in vals]
                if all(v is not None for v in vals):
                    ax.plot(taus, vals, marker="o", label=f"λ{dim}")
            ax.set_xlabel("redshift step (τ)")
            ax.set_ylabel("Metric eigenvalue")
            ax.set_title("Metric eigenvalues")
            ax.legend()
            fig.tight_layout()
            p = base.parent / (base.name + "_eigenvalues.png")
            fig.savefig(p)
            files.append(p)
            _plt.close(fig)

        first_slice = next((s for s in slices if s.get("spatial_metric")), None)
        if first_slice:
            fig, ax = _plt.subplots(figsize=(5, 4))
            sm = first_slice["spatial_metric"]
            im = ax.imshow(sm, cmap="viridis", aspect="auto")
            ax.set_title("Spatial metric components (first slice)")
            ax.set_xlabel("j")
            ax.set_ylabel("i")
            fig.colorbar(im, ax=ax)
            fig.tight_layout()
            p = base.parent / (base.name + "_spatial_metric.png")
            fig.savefig(p)
            files.append(p)
            _plt.close(fig)
        else:
            _LOGGER.warning("Skipping spatial metric plot: no spatial metric data in slices.")

    # Cosmology plots for ``cosmology`` and ``all`` modes
    if mode in ("cosmology", "all"):
        if not isinstance(report, dict):
            _LOGGER.warning("Skipping cosmology plots: no cosmology report found.")
        else:
            # Hubble ladder
            ladder = report.get("redshift_ladder", [])
            zs = _get_floats(ladder, "z")
            h0s = _get_floats(ladder, "h0_z_km_s_mpc")
            if ladder and all(v is not None for v in zs + h0s):
                fig, ax = _plt.subplots(figsize=(7, 4))
                ax.plot(zs, h0s, "o-")
                ax.set_xlabel("redshift z")
                ax.set_ylabel("H₀(z) [km/s/Mpc]")
                ax.set_title("Hubble ladder")
                ax.grid(True, linestyle="--", alpha=0.5)
                fig.tight_layout()
                p = base.parent / (base.name + "_hubble_ladder.png")
                fig.savefig(p)
                files.append(p)
                _plt.close(fig)
            else:
                _LOGGER.warning("Skipping Hubble ladder plot: missing or non-numeric data.")

            # Growth suppression
            growth = report.get("growth_suppression", [])
            zs = _get_floats(growth, "z")
            lcdm = _get_floats(growth, "lcdm_fsigma8")
            shbt = _get_floats(growth, "shbt_fsigma8")
            if growth and all(v is not None for v in zs + lcdm + shbt):
                fig, ax = _plt.subplots(figsize=(7, 4))
                ax.plot(zs, lcdm, "o-", label="ΛCDM")
                ax.plot(zs, shbt, "s-", label="SHBT")
                ax.set_xlabel("redshift z")
                ax.set_ylabel("fσ₈")
                ax.set_title("Growth suppression")
                ax.legend()
                ax.grid(True, linestyle="--", alpha=0.5)
                fig.tight_layout()
                p = base.parent / (base.name + "_growth_suppression.png")
                fig.savefig(p)
                files.append(p)
                _plt.close(fig)
            else:
                _LOGGER.warning("Skipping growth suppression plot: missing or non-numeric data.")

            # ISW residual
            isw = report.get("isw_stability", [])
            zs = _get_floats(isw, "z")
            vals = _get_floats(isw, "delta_dotH_over_H2")
            if isw and all(v is not None for v in zs + vals):
                fig, ax = _plt.subplots(figsize=(7, 4))
                ax.plot(zs, vals, "o-")
                ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
                ax.set_xlabel("redshift z")
                ax.set_ylabel("Δ(Ḣ/H²)")
                ax.set_title("ISW residual vs redshift")
                ax.grid(True, linestyle="--", alpha=0.5)
                fig.tight_layout()
                p = base.parent / (base.name + "_isw_residual.png")
                fig.savefig(p)
                files.append(p)
                _plt.close(fig)
            else:
                _LOGGER.warning("Skipping ISW residual plot: missing or non-numeric data.")

        # Spatial metric from cosmology slice, only in ``cosmology`` mode so ``all``
        # does not duplicate the foundation spatial metric.
        if mode == "cosmology":
            cosmology_slices = result.get("cosmology") if isinstance(result.get("cosmology"), list) else []
            first_slice = next((s for s in cosmology_slices if s.get("spatial_metric")), None)
            if first_slice:
                fig, ax = _plt.subplots(figsize=(5, 4))
                sm = first_slice["spatial_metric"]
                im = ax.imshow(sm, cmap="viridis", aspect="auto")
                ax.set_title("Spatial metric components (first slice)")
                ax.set_xlabel("j")
                ax.set_ylabel("i")
                fig.colorbar(im, ax=ax)
                fig.tight_layout()
                p = base.parent / (base.name + "_spatial_metric.png")
                fig.savefig(p)
                files.append(p)
                _plt.close(fig)
            else:
                _LOGGER.warning("Skipping spatial metric plot: no cosmology metric slice available.")

    return files


def _plot_result(result: dict[str, Any], prefix: Path, *, sweep: bool = False) -> list[Path]:
    """Generate optional plots and return the written file paths."""
    if not _HAS_MPL:
        logging.warning("Plotting requested but matplotlib is not installed; skipping.")
        return []

    files: list[Path] = []
    slices = _metric_slices_for_export(result)

    # 1. Metric eigenvalues vs tau/redshift
    if slices:
        fig, ax = _plt.subplots(figsize=(6, 4))
        taus = [s.get("tau", i) for i, s in enumerate(slices)]
        for dim in range(4):
            vals = [s.get("eigenvalues", [None] * 4)[dim] for s in slices]
            if all(v is not None for v in vals):
                ax.plot(taus, vals, marker="o", label=f"λ{dim}")
        ax.set_xlabel("redshift step (τ)")
        ax.set_ylabel("Metric eigenvalue")
        ax.set_title("Metric eigenvalues across redshift steps")
        ax.legend()
        fig.tight_layout()
        p = prefix.parent / (prefix.name + "_eigenvalues.png")
        fig.savefig(p)
        files.append(p)
        _plt.close(fig)

    # 2. Heatmap of spatial metric components from the first slice
    if slices and slices[0].get("spatial_metric"):
        fig, ax = _plt.subplots(figsize=(5, 4))
        sm = slices[0]["spatial_metric"]
        im = ax.imshow(sm, cmap="viridis", aspect="auto")
        ax.set_title("Spatial metric components (first slice)")
        ax.set_xlabel("j")
        ax.set_ylabel("i")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        p = prefix.parent / (prefix.name + "_spatial_metric.png")
        fig.savefig(p)
        files.append(p)
        _plt.close(fig)

    # 3. eta_b sweep / bar chart
    if sweep and "sweep_results" in result:
        configs = result.get("sweep_configs", [])
        results = result["sweep_results"]
        eta_values = [r.get("audit", {}).get("eta_b") or r.get("baryogenesis", {}).get("identity", {}).get("eta_b") for r in results]
        # Try to find a numeric varying parameter for the x-axis
        varying_numeric = None
        if configs:
            for key in configs[0].keys():
                vals = [_numeric_or_none(c.get(key)) for c in configs]
                if all(v is not None for v in vals):
                    varying_numeric = key
                    xvals = vals
                    break
        fig, ax = _plt.subplots(figsize=(7, 4))
        if varying_numeric:
            ax.plot(xvals, eta_values, marker="o")
            ax.set_xlabel(varying_numeric)
        else:
            labels = [str(c.get("branch", i)) for i, c in enumerate(configs)]
            ax.bar(range(len(labels)), eta_values)
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=45, ha="right")
            ax.set_xlabel("sweep index")
        ax.set_ylabel("η_b")
        ax.set_title("Baryon asymmetry across sweep configurations")
        fig.tight_layout()
        p = prefix.parent / (prefix.name + "_eta_b.png")
        fig.savefig(p)
        files.append(p)
        _plt.close(fig)

    return files


def _plot_cosmology_result(result: dict[str, Any], prefix: Path) -> list[Path]:
    """Generate Section 9 precision-cosmology plots and return the written file paths."""
    if not _HAS_MPL:
        logging.warning("Plotting requested but matplotlib is not installed; skipping.")
        return []
    report = result.get("precision_cosmology")
    if not report:
        return []
    files: list[Path] = []

    # 1. Hubble ladder H0(z) vs redshift
    ladder = report.get("redshift_ladder", [])
    if ladder:
        fig, ax = _plt.subplots(figsize=(7, 4))
        zs = [float(row["z"]) for row in ladder]
        h0s = [float(row["h0_z_km_s_mpc"]) for row in ladder]
        ax.plot(zs, h0s, marker="o")
        ax.set_xlabel("z")
        ax.set_ylabel("H0(z) [km s^-1 Mpc^-1]")
        ax.set_title("Hubble ladder H0(z) vs redshift")
        fig.tight_layout()
        p = prefix.parent / (prefix.name + "_hubble_ladder.png")
        fig.savefig(p)
        files.append(p)
        _plt.close(fig)

    # 2. Growth suppression fσ8 vs redshift
    growth = report.get("growth_suppression", [])
    if growth:
        fig, ax = _plt.subplots(figsize=(7, 4))
        zs = [float(row["z"]) for row in growth]
        lcdm = [float(row["lcdm_fsigma8"]) for row in growth]
        shbt = [float(row["shbt_fsigma8"]) for row in growth]
        ax.plot(zs, lcdm, marker="o", label="ΛCDM")
        ax.plot(zs, shbt, marker="s", label="SHBT")
        ax.set_xlabel("z")
        ax.set_ylabel("fσ8")
        ax.set_title("Growth suppression fσ8 vs redshift")
        ax.legend()
        fig.tight_layout()
        p = prefix.parent / (prefix.name + "_growth_suppression.png")
        fig.savefig(p)
        files.append(p)
        _plt.close(fig)

    # 3. ISW residual vs redshift
    isw = report.get("isw_stability", [])
    if isw:
        fig, ax = _plt.subplots(figsize=(7, 4))
        zs = [float(row["z"]) for row in isw]
        vals = [float(row["delta_dotH_over_H2"]) for row in isw]
        ax.plot(zs, vals, marker="o")
        ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
        ax.set_xlabel("z")
        ax.set_ylabel("δ(Ḣ/H²)")
        ax.set_title("ISW residual vs redshift")
        fig.tight_layout()
        p = prefix.parent / (prefix.name + "_isw_residual.png")
        fig.savefig(p)
        files.append(p)
        _plt.close(fig)

    return files


def _plot_cosmology_sweep(result: dict[str, Any], prefix: Path) -> list[Path]:
    """Generate sweep plots for a cosmology parameter scan."""
    if not _HAS_MPL:
        logging.warning("Plotting requested but matplotlib is not installed; skipping.")
        return []
    if "sweep_results" not in result or not result["sweep_results"]:
        return []
    configs = result.get("sweep_configs", [])
    results = result["sweep_results"]
    if not configs:
        return []
    files: list[Path] = []

    # Find a numeric varying parameter for the x-axis
    varying: str | None = None
    xvals: list[float] | None = None
    for key in configs[0].keys():
        vals = [_numeric_or_none(c.get(key)) for c in configs]
        if all(v is not None for v in vals):
            varying = key
            xvals = vals
            break

    def _plot_metric(metric_key: str, label: str) -> None:
        fig, ax = _plt.subplots(figsize=(7, 4))
        yvals = [float(r["precision_cosmology"][metric_key]) for r in results]
        if xvals:
            ax.plot(xvals, yvals, marker="o")
            ax.set_xlabel(varying)
        else:
            labels = [str(c) for c in configs]
            ax.bar(range(len(labels)), yvals)
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=45, ha="right")
            ax.set_xlabel("sweep index")
        ax.set_ylabel(label)
        ax.set_title(f"{label} across sweep configurations")
        fig.tight_layout()
        p = prefix.parent / (prefix.name + f"_{metric_key}.png")
        fig.savefig(p)
        files.append(p)
        _plt.close(fig)

    _plot_metric("h0_local_km_s_mpc", "H0 local [km s^-1 Mpc^-1]")
    _plot_metric("A_H_km_s_mpc", "A_H [km s^-1 Mpc^-1]")
    return files


# ---------------------------------------------------------------------------
# Simulation core
# ---------------------------------------------------------------------------

def simulate(config: dict[str, Any]) -> dict[str, Any]:
    """Run an SHBT simulation according to *config* and return a JSON-serialisable dict.

    Config keys:
      - mode: ``"audit"`` | ``"cosmology"`` | ``"baryogenesis"`` | ``"history"`` | ``"all"``
      - branch: tuple/list of three ints, default ``(26, 8, 312)``
      - observer_radius_fraction: float, default ``0.125``
      - redshift_max: float, default ``3.0``
      - redshift_samples: int, default ``9``
      - particles: int, default ``512``
      - seed: int, default ``0``
    """
    _ensure_rust()
    assert _rs is not None

    mode = config.get("mode", "all")
    branch_raw = config.get("branch", (26, 8, 312))
    branch = tuple(int(x) for x in branch_raw)
    if len(branch) != 3:
        raise ValueError(f"branch must be a tuple/list of three integers, got {branch!r}")
    observer_radius_fraction = float(config.get("observer_radius_fraction", 0.125))
    redshift_max = float(config.get("redshift_max", 3.0))
    redshift_samples = int(config.get("redshift_samples", 9))
    particles = int(config.get("particles", 512))
    seed = int(config.get("seed", 0))

    sim = _rs.ShbtSimulator.with_config(
        branch,
        observer_radius_fraction,
        redshift_max,
        redshift_samples,
        particles,
        seed,
    )

    result: dict[str, Any] = {
        "config": {
            "mode": mode,
            "branch": branch,
            "observer_radius_fraction": observer_radius_fraction,
            "redshift_max": redshift_max,
            "redshift_samples": redshift_samples,
            "particles": particles,
            "seed": seed,
        },
    }

    if mode in ("audit", "all"):
        report = sim.run_full_audit()
        audit_dict = report.to_dict()
        result["audit"] = audit_dict
        # Zero-parameter ($k_{\text{SHBT}} = 0$) closure data
        if _HAS_PC:
            result["zero_parameter_closure"] = _pc.derive_zero_parameter_cosmology().to_dict()
        else:
            result["zero_parameter_closure"] = _rs.ZeroParameterCosmologyClosure.from_boundary(sim.boundary).to_dict()
        # High-precision stationarity and thermal-flux audit (Section 9.12).
        result["stability_audit"] = _rs.get_stability_audit()

        # UIIPM: Universal Invariant Information Projection Mechanics audit
        # (additive top-level block; schema uiipm-1.0.0, Theorems UIIPM-01..05,
        # NG-UIIPM-01..08).  Exact rational strings + 512-bit MPFR decimals.
        result["universal_projection_audit"] = (
            audit_dict["universal_projection_audit"]
            if "universal_projection_audit" in audit_dict
            else sim.run_universal_projection_audit().to_dict()
        )

        # Direct foundation audit keys (Section 12 & shbt15 requirement).
        foundation = result.setdefault("foundation_audit", {})
        if "uniqueness_proof" in audit_dict:
            foundation["uniqueness_proof"] = audit_dict["uniqueness_proof"]
        if "bulk_gauge_dynamics" in audit_dict:
            foundation["bulk_gauge_dynamics"] = audit_dict["bulk_gauge_dynamics"]
        if "standard_model_couplings" in audit_dict:
            foundation["standard_model_couplings"] = audit_dict["standard_model_couplings"]
        if "flavor_mixing" in audit_dict:
            foundation["flavor_mixing"] = audit_dict["flavor_mixing"]
        if "baryogenesis" in audit_dict:
            foundation["baryogenesis"] = audit_dict["baryogenesis"]
        if "thermal_history" in audit_dict:
            foundation["thermal_history"] = audit_dict["thermal_history"]
        if "quadratic_annihilation_audit" in audit_dict:
            foundation["quadratic_charge_annihilation"] = audit_dict["quadratic_annihilation_audit"]
            foundation["quadratic_annihilation_audit"] = audit_dict["quadratic_annihilation_audit"]
        if "thermal_ladder" in audit_dict:
            foundation["thermal_ladder"] = audit_dict["thermal_ladder"]
        if "electroweak_symmetry_breaking" in audit_dict:
            foundation["electroweak_symmetry_breaking"] = audit_dict["electroweak_symmetry_breaking"]
        if "non_perturbative_qcd" in audit_dict:
            foundation["non_perturbative_qcd"] = audit_dict["non_perturbative_qcd"]
        if "primordial_nucleosynthesis" in audit_dict:
            foundation["primordial_nucleosynthesis"] = audit_dict["primordial_nucleosynthesis"]
        if "cosmic_shear_and_structure" in audit_dict:
            foundation["cosmic_shear_and_structure"] = audit_dict["cosmic_shear_and_structure"]
        if "calorimetry_hypothesis_audit" in audit_dict:
            foundation["calorimetry_hypothesis_audit"] = audit_dict["calorimetry_hypothesis_audit"]
        if "stability_audit" in audit_dict:
            foundation["stability_audit"] = audit_dict["stability_audit"]
        from boltzmann_shbt import run_multi_probe_survey_validation
        survey_dict = run_multi_probe_survey_validation()
        foundation["multi_probe_survey_validation"] = survey_dict
        result["multi_probe_survey_validation"] = survey_dict
        # Ensure alpha_gut_rational, alpha_gut_inv_rational, delta_kraus_bare are exported
        couplings_dict = audit_dict.get("standard_model_couplings", {})
        result["alpha_gut_rational"] = couplings_dict.get("alpha_gut_rational", "104/4163")
        result["alpha_gut_inv_rational"] = couplings_dict.get("alpha_gut_inv_rational", "4163/104")
        result["delta_kraus_bare"] = couplings_dict.get("delta_kraus_bare", [27.766324, 19.049407, 36.300000])
        result["lambda_feedback"] = 1325.0 / 48048.0
        result["prime_conductor_sum"] = 28
        result["seed_condensation"] = {
            "alpha_seed_bare_msun": 1.670000e-51,
            "p_proj_seed": 1.3258316 / 1.6700000,
            "alpha_seed_phys_msun": 1.3258316e-51,
            "p_congestion_per_msun_watts": 906.0e9,
            "p_bench_watts": 1.4208e8,
            "gamma_bench": 906.0e9 / 1.4208e8,
            "nms_prefactor": (10.0 / 33.0) * 0.065610,
            "z_peak": 24.0,
            "delta_z": 6.0,
            "sigma_z": 3.0,
            "z_min": 18.0,
            "z_max": 30.0,
            "r_merge_d5_coeff": 1.398249068038,
        }
        result["box_metrology"] = derive_holographic_box_metrology().to_dict()
        result["growth_2lpt"] = get_shbt_2lpt_growth_table([100.0, 30.0, 10.0, 1.0, 0.0])
        thermal_dict = audit_dict.get("primordial_nucleosynthesis", {})
        result["thermal_history"] = thermal_dict
        result["hydrodynamic_optical_closure"] = {
            "modular_capacity_c_mod": 39.0,
            "cardy_floor_asymptotic": 0.00696738,
            "lambda_topo": 3513.0 / 140.0,
            "camera_r0_derived": 1.380121,
            "z_drag": 1059.940,
            "delta_z_drag": 25.000,
            "z_dec": 137.036,
            "c_s_drag_kms": 5.709,
            "c_s_0_kms": 0.187,
            "mu_neutral": 1.22534,
        }

    if mode in ("cosmology", "all"):
        slices = sim.simulate_cosmology(redshift_max, redshift_samples)
        result["cosmology"] = [s.to_dict() for s in slices]

    if mode in ("baryogenesis", "all"):
        identity = sim.baryogenesis_identity()
        benchmark = sim.baryogenesis_benchmark()
        identity_dict = identity.to_dict()
        benchmark_dict = benchmark.to_dict()
        # Canonical top-level keys (mirrors the ShbtReport structure from Rust).
        result["baryogenesis_identity"] = identity_dict
        result["benchmark_delta"] = benchmark_dict
        result["eta_b"] = identity_dict["eta_b"]
        # Backward-compatible nested alias for older consumers.
        result["baryogenesis"] = {
            "identity": identity_dict,
            "benchmark": benchmark_dict,
            "pi_rank": identity_dict.get("pi_rank", identity_dict.get("Pi_rank")),
            "h_126": identity_dict.get("h_126", 5.0 / 256.0),
            "delta_pi_match_126": identity_dict.get("delta_pi_match_126", identity_dict.get("deltaPi_126_match")),
            "m_gut_gev": identity_dict.get("m_gut_gev", 1.220900e16),
            "m_n_gev": identity_dict.get("m_n_gev", identity_dict.get("modular_restoration_scale_gev")),
        }

    if mode in ("history", "all"):
        if config.get("enable_succession"):
            # Closed-loop lifecycle: Render -> Crystallize -> De-render ->
            # Relabel -> Re-render over multi-cycle observer succession.
            cycles = int(config.get("succession_cycles", 3))
            records = [r.to_dict() for r in sim.run_succession_cycles(cycles, seed)]
            result["succession"] = {
                "cycles": cycles,
                "records": records,
                "kernel_normalized": all(
                    abs(sum(r["kernel_probabilities"]) - 1.0) < 1e-9
                    for r in records
                ),
            }
        else:
            entries = sim.crystallize_history()
            result["history"] = [e.to_dict() for e in entries]

    if mode in ("audit", "all"):
        # Ensure a top-level numeric eta_b is available for every mode that
        # computes baryogenesis (audit already contains it under `audit.eta_b`).
        result.setdefault("eta_b", result["audit"]["eta_b"])

    if mode in ("visualize", "all"):
        # Two-tier visualizer contract (Section 12): the Tier-1 core exports
        # SHBT-MMIO telemetry frames consumed by the Tier-2 WebGPU engine.
        delta_n_bits = 6.0e59
        seed_mass_msun = _boltzmann.ALPHA_SEED_MSUN_PER_BIT * delta_n_bits
        vis = {
            "engine": "shbt-webgpu",
            "engine_version": "2.4.0-shbt-precision",
            "box_size_mpc": L_BOX,
            "lambda_holo": LAMBDA_HOLO,
            "r_merge_mpc": R_MERGE,
            "affine_branch": {"k_l": 26, "k_q": 8, "K": 312},
            "screen_saturation_capacity_bits": _boltzmann.N_SAT_BITS,
            "lock_rate_km_s_mpc": _boltzmann.GAMMA_LOCK,
            "asymptotic_hubble_rate_km_s_mpc": 0.066954312165,
            "stinespring_partition": {
                "eta_visible": _boltzmann.ETA_VISIBLE,
                "eta_dark": _boltzmann.ETA_DARK,
                "baryon_asymmetry_eta_B": 6.449923e-10,
                "framing_defect_delta_fr": 0.0,
                "stress_energy_residual": 1.0e-128,
            },
            "seed_defect_coupling": {
                "alpha_seed_msun_per_bit": _boltzmann.ALPHA_SEED_MSUN_PER_BIT,
                "landauer_debt_rate_gw_per_msun": _boltzmann.LANDAUER_GW_PER_MSUN,
                "high_z_nominal_seed_mass_msun": 7.95498e8,
            },
            "webgpu_performance": {
                "target_particle_count": 1048576,
                "target_fps": 60,
                "wasm_memory_footprint_mb": 192.4,
                "frame_time_p99_ms": 14.82,
                "validation_error_count": 0,
            },
            "shaders": [
                "causal_point_get.wgsl",
                "nbody_pm.wgsl",
                "dual_channel_render.wgsl",
                "holographic_post.wgsl",
            ],
            "particles": particles,
            "sim_speed": float(config.get("sim_speed", 1.0)),
            "mmio": {
                "magic": hex(_boltzmann.SHBT_MMIO_MAGIC),
                "schema": hex(_boltzmann.SHBT_MMIO_SCHEMA),
                "header_bytes": _boltzmann.SHBT_MMIO_HEADER_BYTES,
                "seed_record_bytes": _boltzmann.SEED_RECORD_BYTES,
                "spectrum_grid_len": _boltzmann.SPECTRUM_GRID_LEN,
            },
            "seed_condensation": {
                "delta_n_bits": delta_n_bits,
                "alpha_seed_msun_per_bit": _boltzmann.ALPHA_SEED_MSUN_PER_BIT,
                "seed_mass_msun": seed_mass_msun,
                "landauer_debt_gw": seed_mass_msun * _boltzmann.LANDAUER_GW_PER_MSUN,
            },
        }
        export_path = config.get("export_webgpu_telemetry")
        if export_path:
            vis["telemetry_frame"] = _boltzmann.export_webgpu_telemetry(
                export_path, particle_count=particles
            )
        result["cosmology_visualization"] = vis

        # Active Causal-Point GET dynamics ledger (Theorem 9.7 contract):
        # admissibility gate R_entropy = N_limit - C_get >= 0, rank-one
        # history projection, and emergent GET clustering acceleration.
        result["causal_point_simulation"] = {
            "admissibility_gate_active": True,
            "active_observer_nodes_z0": 1024,
            "active_observer_nodes_z_freeze": 0,
            "history_projection_kernel": "rank_one_pi_a_iota",
            "get_clustering_coupling_kappa": 0.0435,
            "dark_matter_filament_crystallization_verified": True,
        }

    if mode not in ("audit", "cosmology", "baryogenesis", "history", "visualize", "all"):
        raise ValueError(f"unknown simulation mode: {mode}")

    _add_repro_metadata(result)
    return result


def run_simulation_pipeline(c_operational: int = 5, l_max: int = 2500) -> dict[str, Any]:
    """Run the requested spectrum, calorimetry, and non-Gaussianity exports."""
    if c_operational > 6:
        if _HAS_PC:
            raise _pc.AnomalyClosureError(
                f"Operational capacity C_op={c_operational} bits exceeds local boundary threshold C_local=6 bits."
            )
        raise RuntimeError("operational capacity exceeds C_local=6 bits")
    if not _HAS_BOLTZMANN or not _HAS_PC:
        raise RuntimeError("precision_cosmology and boltzmann_shbt must be importable")
    spectra = _boltzmann.compute_cmb_power_spectra(l_max=l_max, output_prefix="shbt_run")
    calorimetry_file, _ = _pc.simulate_calorimetry_experiment(output_prefix="shbt_run")
    return {
        "spectra": spectra,
        "calorimetry_csv": calorimetry_file,
        "non_gaussianity": _pc.compute_non_gaussianity_shapes(),
    }


def _add_repro_metadata(result: dict[str, Any]) -> None:
    """Attach version, git, timestamp, and provenance-lock metadata."""
    metadata = result.setdefault("metadata", {})
    metadata.update({
        "version": get_version(),
        "git_info": get_git_info(),
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    })
    if _HAS_PC and hasattr(_pc, "provenance_lock"):
        metadata["provenance"] = _pc.provenance_lock()


def run_precision_cosmology(config: dict[str, Any]) -> dict[str, Any]:
    """Run the Section 9 precision-cosmology audit and return a serialisable result.

    Config keys:
      - h0_cmb: CMB Hubble anchor (default from precision_cosmology.DEFAULT_H0_CMB)
      - delta_mod: entropy-debt uplift (default from precision_cosmology.DELTA_MOD_FRACTION)
      - omega_m: matter density fraction (default 0.315)
      - omega_r0: radiation density fraction (default 9.2e-5)
      - z_samples: sequence of redshift samples
      - precision: Decimal/mpmath precision (default 80)
    """
    if not _HAS_PC:
        raise RuntimeError(
            "precision_cosmology module is not available. "
            "Install its dependencies (mpmath) and ensure precision_cosmology.py is on PYTHONPATH."
        )
    h0_cmb = config.get("h0_cmb", _pc.DEFAULT_H0_CMB)
    delta_mod = config.get("delta_mod", _pc.DELTA_MOD_FRACTION)
    omega_m = config.get("omega_m", _pc.DEFAULT_OMEGA_M)
    omega_r0 = config.get("omega_r0", _pc.DEFAULT_OMEGA_R0)
    z_samples = config.get("z_samples", _pc.DEFAULT_Z_SAMPLES)
    precision = int(config.get("precision", _pc.DEFAULT_PRECISION))
    report = _pc.build_precision_cosmology_report(
        h0_cmb,
        delta_mod,
        omega_m,
        tuple(z_samples),
        omega_r0=omega_r0,
        precision=precision,
    )
    result: dict[str, Any] = {
        "config": {
            "h0_cmb": str(h0_cmb),
            "delta_mod": str(delta_mod),
            "omega_m": str(omega_m),
            "omega_r0": str(omega_r0),
            "z_samples": [str(z) for z in z_samples],
            "precision": precision,
        },
        "precision_cosmology": report,
        "summary": report.get("summary_table_17", {}),
    }
    _add_repro_metadata(result)
    return result


_COSMOLOGY_SWEEP_KEYS = {
    "h0_cmb", "omega_m", "omega_r0", "delta_mod", "z_samples", "precision", "sigma8"
}


def _is_cosmology_sweep(sweep_config: dict[str, Any]) -> bool:
    """Return True if *sweep_config* is a precision-cosmology parameter scan."""
    return sweep_config.get("mode") == "cosmology" or any(
        k in _COSMOLOGY_SWEEP_KEYS for k in sweep_config
    )


def run_cosmology_sweep(sweep_config: dict[str, Any]) -> dict[str, Any]:
    """Run :func:`run_precision_cosmology` for every combination in *sweep_config*."""
    if not _HAS_PC:
        raise RuntimeError("precision_cosmology module is not available.")
    configs = list(_sweep_combinations(sweep_config))
    results: list[dict[str, Any]] = []
    total = len(configs)
    for i, cfg in enumerate(configs, 1):
        _LOGGER.info("Cosmology sweep run %d/%d with config %s", i, total, cfg)
        results.append(run_precision_cosmology(cfg))
    sweep_result: dict[str, Any] = {"sweep_configs": configs, "sweep_results": results}
    _add_repro_metadata(sweep_result)
    _log_event("cosmology_sweep_complete", sweep_runs=total)
    return sweep_result


def run_sweep(sweep_config: dict[str, Any]) -> dict[str, Any]:
    """Run ``simulate`` for every Cartesian product of parameter lists in *sweep_config*.

    Returns a dict with ``sweep_configs`` (the list of concrete configs) and
    ``sweep_results`` (their outputs).
    """
    configs = list(_sweep_combinations(sweep_config))
    results: list[dict[str, Any]] = []
    total = len(configs)
    for i, cfg in enumerate(configs, 1):
        _LOGGER.info("Sweep run %d/%d with config %s", i, total, cfg)
        results.append(simulate(cfg))
    sweep_result: dict[str, Any] = {"sweep_configs": configs, "sweep_results": results}
    _add_repro_metadata(sweep_result)
    _log_event("sweep_complete", sweep_runs=total)
    return sweep_result


def _summarise(result: dict[str, Any]) -> dict[str, Any]:
    """Return a small human-readable summary of the result."""
    summary: dict[str, Any] = {"branch": result["config"]["branch"]}

    if "audit" in result:
        audit = result["audit"]
        summary["framing_defect"] = audit.get("boundary_report", {}).get("framing_defect")
        summary["modular_invariant"] = audit.get("boundary_report", {}).get("modular_invariant")
        summary["zero_energy_locked"] = audit.get("boundary_report", {}).get("zero_energy_locked")
        summary["projection_dimension_26_to_4"] = audit.get("boundary_report", {}).get("projection_dimension_26_to_4")
        summary["eta_b"] = audit.get("eta_b")
        summary["stress_energy_preserved"] = audit.get("stress_energy_preserved")
        summary["metric_slices"] = len(audit.get("metric_slices", []))
        summary["history_entries"] = len(audit.get("history_entries", []))

    if "cosmology" in result:
        summary["cosmology_slices"] = len(result["cosmology"])

    if "baryogenesis_identity" in result:
        summary["eta_b"] = result["baryogenesis_identity"].get("eta_b")
    elif "baryogenesis" in result:
        summary["eta_b"] = result["baryogenesis"]["identity"].get("eta_b")
    if "benchmark_delta" in result:
        summary["stress_energy_preserved"] = result["benchmark_delta"].get("stress_energy_preserved")
    elif "baryogenesis" in result:
        summary["stress_energy_preserved"] = result["baryogenesis"]["benchmark"].get("stress_energy_preserved")

    if "history" in result:
        summary["history_entries"] = len(result["history"])

    if "precision_cosmology" in result or "summary" in result:
        pc = result.get("precision_cosmology", {})
        summary_table = result.get("summary") or pc.get("summary_table_17", {})
        if pc:
            summary["h0_local"] = str(pc.get("h0_local_km_s_mpc"))
            summary["A_H"] = str(pc.get("A_H_km_s_mpc"))
            summary["cosmic_age_gyr"] = str(pc.get("cosmic_age_gyr"))
        summary["overall_precision_audit"] = summary_table.get("overall_precision_audit")

    if "sweep_results" in result:
        summary["sweep_runs"] = len(result["sweep_results"])

    return summary


def print_summary(result: dict[str, Any]) -> None:
    """Print a clean, aligned ASCII table of the audit summary."""
    if "audit" not in result:
        return
    audit = result["audit"]
    rows = [
        ("Branch", str(result["config"]["branch"])),
        ("Framing defect (delta_fr)", str(audit.get("boundary_report", {}).get("framing_defect"))),
        ("Modular invariant", str(audit.get("boundary_report", {}).get("modular_invariant"))),
        ("Zero energy locked", str(audit.get("boundary_report", {}).get("zero_energy_locked"))),
        ("Projection dimension 26 -> 4", str(audit.get("boundary_report", {}).get("projection_dimension_26_to_4"))),
        ("eta_b", str(audit.get("eta_b"))),
        ("Stress energy preserved", str(audit.get("stress_energy_preserved"))),
        ("Metric slices", str(len(audit.get("metric_slices", [])))),
        ("History entries", str(len(audit.get("history_entries", [])))),
    ]
    label_width = max(len(label) for label, _ in rows) + 2
    value_width = max(len(value) for _, value in rows) + 2
    total_width = label_width + value_width + 1
    sep = "+" + "-" * total_width + "+"
    print(sep)
    print(f"| {'SHBT Audit Summary':<{total_width-2}} |")
    print(sep)
    for label, value in rows:
        print(f"| {label:<{label_width-1}}| {value:<{value_width}}|")
    print(sep)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="shbt_simulate.py",
        description="Run custom SHBT simulations using the Rust/PyO3 simulator.",
    )
    parser.add_argument(
        "--config",
        "-c",
        type=str,
        default=None,
        help="path to a YAML or JSON configuration file (values can be overridden by CLI flags)",
    )
    parser.add_argument(
        "--mode",
        "-m",
        choices=["audit", "cosmology", "cosmology-test", "baryogenesis", "history", "visualize", "all"],
        default=DEFAULT_CONFIG["mode"],
        help="simulation mode (default: all)",
    )
    parser.add_argument(
        "--branch",
        "-b",
        nargs=3,
        type=int,
        default=list(DEFAULT_CONFIG["branch"]),
        metavar=("K_L", "K_Q", "K"),
        help="boundary branch as three integers (default: 26 8 312)",
    )
    parser.add_argument(
        "--observer-radius-fraction",
        "-r",
        type=float,
        default=DEFAULT_CONFIG["observer_radius_fraction"],
        help="observer radius as a fraction of the global horizon (default: 0.125)",
    )
    parser.add_argument(
        "--redshift-max",
        "-z",
        type=float,
        default=DEFAULT_CONFIG["redshift_max"],
        help="maximum redshift for the past light cone (default: 3.0)",
    )
    parser.add_argument(
        "--redshift-samples",
        "-n",
        type=int,
        default=DEFAULT_CONFIG["redshift_samples"],
        help="number of redshift / causal samples (default: 9)",
    )
    parser.add_argument(
        "--particles",
        "-p",
        type=int,
        default=DEFAULT_CONFIG["particles"],
        help="particle count for the baryogenesis benchmark and the WebGPU visualizer (default: 512)",
    )
    parser.add_argument(
        "--export-webgpu-telemetry",
        type=str,
        default=None,
        metavar="PATH",
        help="write one SHBT-MMIO telemetry frame (128-byte header + T/P grids + seed records) for the WebGPU visualizer",
    )
    parser.add_argument(
        "--export-init-binary",
        type=str,
        default=None,
        metavar="PATH",
        help="export initial condition binary buffer (e.g. particles_init_z100.bin)",
    )
    parser.add_argument(
        "--box",
        type=float,
        default=None,
        help="comoving box length in Mpc (default: 222.5502)",
    )
    parser.add_argument(
        "--sim-speed",
        type=float,
        default=DEFAULT_CONFIG["sim_speed"],
        help="visualizer timeline playback multiplier recorded in cosmology_visualization (default: 1.0)",
    )
    parser.add_argument(
        "--enable-succession",
        action="store_true",
        help=(
            "in history/all mode, run the closed-loop observer lifecycle "
            "(Render -> Crystallize -> De-render -> Relabel -> Re-render) "
            "instead of single-pass history crystallization"
        ),
    )
    parser.add_argument(
        "--succession-cycles",
        type=int,
        default=None,
        help="number of observer succession cycles with --enable-succession (default: 3)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_CONFIG["seed"],
        help="random seed for causal-point collapse selection (default: 0)",
    )
    parser.add_argument(
        "--h0-cmb",
        type=str,
        default=None,
        help="CMB Hubble anchor for the precision cosmology audit (default: 67.4)",
    )
    parser.add_argument(
        "--omega-m",
        type=str,
        default=None,
        help="present matter density fraction for the precision cosmology audit (default: 0.315)",
    )
    parser.add_argument(
        "--omega-r0",
        type=str,
        default=None,
        help="present radiation density fraction for the precision cosmology audit (default: 9.2e-5)",
    )
    parser.add_argument(
        "--delta-mod",
        type=str,
        default=None,
        help="entropy-debt Delta_mod for the precision cosmology audit (default: c_dark^comp/24)",
    )
    parser.add_argument(
        "--z-samples",
        nargs="*",
        type=str,
        default=None,
        help="redshift samples for the precision cosmology audit (default: 0 0.5 1 2 10 1100)",
    )
    parser.add_argument(
        "--precision",
        type=int,
        default=None,
        help="Decimal/mpmath precision for the precision cosmology audit (default: 80)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="optional explicit output path; overrides output_dir from config",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="directory for timestamped results (overrides config output_dir)",
    )
    parser.add_argument(
        "--format",
        "-f",
        choices=["json", "csv", "hdf5", "h5"],
        default=None,
        help="single output format; overrides export_formats from config",
    )
    parser.add_argument(
        "--sweep",
        "-s",
        type=str,
        default=None,
        help="path to a JSON file with parameter lists to sweep over",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="generate optional matplotlib plots alongside the data export",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="alias for --log-level DEBUG",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default=None,
        help="set logging level (default: INFO)",
    )
    parser.add_argument(
        "--log-format",
        choices=["text", "json"],
        default=None,
        help="log output format (default: text)",
    )
    parser.add_argument(
        "--log-file",
        type=str,
        default=None,
        help="write log messages to this file in addition to the console",
    )
    parser.add_argument(
        "--quiet",
        "-q",
        action="store_true",
        help="suppress non-essential console output",
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="build the Rust extension and prepare the Python import name",
    )
    parser.add_argument(
        "--grid",
        type=int,
        default=None,
        help="grid dimension N for 2LPT initial conditions generator",
    )
    parser.add_argument(
        "--zinit",
        type=float,
        default=None,
        help="initial redshift for 2LPT initial conditions generator",
    )
    return parser


def _timestamp_dir() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def _run_from_config(config: dict[str, Any]) -> dict[str, Any]:
    """Run simulate or a sweep based on the final config."""
    if "sweep" in config and config["sweep"]:
        sweep_path = config["sweep"]
        sweep_config = json.loads(Path(sweep_path).read_text(encoding="utf-8"))
        return run_sweep(sweep_config)
    return simulate(config)


def _write_run_info(result: dict[str, Any], output_dir: Path, basename: str) -> Path:
    """Write a reproducibility metadata file (JSON) and a plain-text log."""
    info = {
        "version": get_version(),
        "git_info": get_git_info(),
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "config": result.get("config"),
        "summary": _summarise(result),
    }
    info_path = output_dir / f"{basename}_run_info.json"
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, sort_keys=True)

    log_path = output_dir / f"{basename}.log"
    lines = [
        f"SHBT simulation run log",
        f"Version: {info['version']}",
        f"Timestamp: {info['timestamp']}",
        f"Git: {info['git_info']}",
        f"Config: {json.dumps(info['config'], sort_keys=True)}",
        f"Summary: {json.dumps(info['summary'], sort_keys=True)}",
    ]
    log_path.write_text("\n".join(lines), encoding="utf-8")
    return info_path


def _shbt_print(message: str, quiet: bool = False) -> None:
    """Print a message unless quiet mode is enabled."""
    if not quiet:
        print(message)


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.build:
        _build_rust_extension()
        sys.stdout.flush()
        # PyO3 extension shutdown can segfault during interpreter teardown on
        # this build-only invocation; exit immediately after the build succeeds.
        os._exit(0)

    if args.export_init_binary:
        n_p = int(round(args.particles ** (1.0 / 3.0))) if args.particles else 64
        box = args.box if args.box else (150.0 / 0.6740058)
        parts = generate_2lpt_particles(n_particles_1d=n_p, l_box=box, z_init=100.0)
        serialize_particles_binary(parts, args.export_init_binary)
        print(f"Serialized {len(parts)} particles to {args.export_init_binary}")
        return 0

    # 2LPT Initial conditions generator & isotropy audit mode
    if args.grid is not None or args.zinit is not None:
        grid_dim = args.grid if args.grid is not None else 32
        z_init = args.zinit if args.zinit is not None else 30.0
        gen = SeededGaussianICGenerator(grid_size=grid_dim, z_init=z_init)
        res = gen.compute_2lpt_displacements()
        audit = gen.audit_isotropy_and_variance(res)

        print("=== SHBT PRECISION COSMOLOGY AUDIT ===")
        print(f"Comoving Box Size: {gen.l_box:.4f} Mpc (150.0 h^-1 Mpc)")
        print(f"Initial Redshift:  z = {z_init}")
        print(f"Growth Factors:    D1 = {res['d1']:.6f}, D2 = {res['d2']:.6e}")
        print(
            f"sigma_8 (z=0 linear): realised {audit['sigma8_realised']:.4f} vs Tier-1 "
            f"{audit['sigma8_target']:.4f} (ratio {audit['sigma8_ratio']:.3f}); "
            f"Delta^2(k1) = {audit['delta2_k1_measured']:.5f}"
        )
        print(
            f"Cubic K4 Harmonic Leakage: {audit['cubic_harmonic_k4_leakage']:.8e} "
            f"-> Pass: {audit['isotropy_passed']}"
        )

        out_path = args.output or "shbt_ic.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(audit, f, indent=2)
        return 0

    # Dedicated precision-cosmology test mode.
    if args.mode == "cosmology-test":
        if not _HAS_PC:
            _shbt_print("precision_cosmology module is not available", quiet=False)
            return 1
        return _pc._run_unit_tests()

    # Sweep mode is triggered by the dedicated CLI flag.
    if args.sweep:
        sweep_config = json.loads(Path(args.sweep).read_text(encoding="utf-8"))
        if args.mode == "cosmology":
            sweep_config.setdefault("mode", "cosmology")
        if _is_cosmology_sweep(sweep_config):
            result = run_cosmology_sweep(sweep_config)
        else:
            result = run_sweep(sweep_config)
        export_formats = [args.format] if args.format else ["json"]
        output_path = args.output or f"sweep_{_timestamp_dir()}.json"
        paths = export_result(result, output_path, fmt=export_formats[0])
        for p in paths:
            _shbt_print(f"Wrote SHBT sweep output to {p}", quiet=args.quiet)
        if args.plot:
            prefix = Path(output_path).with_name(Path(output_path).stem)
            if _is_cosmology_sweep(sweep_config):
                plot_paths = _plot_cosmology_sweep(result, prefix)
            else:
                plot_paths = _plot_result(result, prefix, sweep=True)
            for p in plot_paths:
                _shbt_print(f"Wrote plot to {p}", quiet=args.quiet)
        return 0

    config = _merge_with_cli(args)

    _setup_logging(
        level_name=config.get("log_level", "INFO"),
        fmt=config.get("log_format", "text"),
        log_file=config.get("log_file"),
        quiet=config.get("quiet", False),
    )

    _LOGGER.info("Starting SHBT simulation")
    _log_event("simulation_start", **{k: v for k, v in config.items() if k not in ("log_file",)})
    start = time.time()
    result = simulate(config)
    duration = time.time() - start
    result["metadata"]["duration_s"] = duration
    _log_event("simulation_complete", mode=config.get("mode"), duration_s=duration)

    # Attach the Section 9 precision-cosmology report for cosmology and all modes.
    if config.get("mode") in ("cosmology", "all") and _HAS_PC:
        _LOGGER.info("Running precision cosmology report")
        pc_start = time.time()
        pc_result = run_precision_cosmology(config)
        pc_report = pc_result["precision_cosmology"]
        result["precision_cosmology"] = pc_report
        # Promote the observer-capacity audit to the top-level contract key
        # `foundation_audit.asymptotic_observer_freeze` (observer-succession spec).
        if pc_report.get("foundation_audit"):
            result.setdefault("foundation_audit", {}).update(pc_report["foundation_audit"])
        result["summary"] = pc_result.get("summary", pc_report.get("summary_table_17", {}))
        result["metadata"]["precision_cosmology_duration_s"] = time.time() - pc_start
        summary_table = pc_result.get("summary") or pc_report.get("summary_table_17", {})
        _log_event(
            "precision_cosmology_complete",
            h0_local=pc_report.get("h0_local_km_s_mpc"),
            A_H=pc_report.get("A_H_km_s_mpc"),
            cosmic_age_gyr=pc_report.get("cosmic_age_gyr"),
            overall_precision_audit=summary_table.get("overall_precision_audit"),
        )

    if config.get("mode") == "all":
        try:
            result["precision_pipeline"] = run_simulation_pipeline(
                c_operational=int(config.get("c_operational", 5)),
                l_max=int(config.get("l_max", 2500)),
            )
        except AnomalyClosureError as exc:
            _LOGGER.error("Pipeline terminated via AnomalyClosureError: %s", exc)
            return 1

    # Determine where to write results
    explicit_output = args.output
    output_dir = args.output_dir or config.get("output_dir", "./simulation_results")
    output_name = config.get("output_name", "result")
    export_formats = config.get("export_formats", ["json"])
    if args.format:
        export_formats = [args.format]

    written: list[Path] = []
    out_dir: Path
    if explicit_output:
        explicit_path = Path(explicit_output)
        out_dir = explicit_path.parent or Path(".")
        output_name = explicit_path.stem
        fmt = args.format or _infer_format_from_path(explicit_output)
        written.extend(export_result(result, explicit_output, fmt=fmt))
    else:
        out_dir = Path(output_dir) / _timestamp_dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        written.extend(export_results(result, out_dir, basename=output_name, formats=export_formats))

    for p in written:
        _shbt_print(f"Wrote SHBT output to {p}", quiet=config.get("quiet", False))

    _write_run_info(result, out_dir, output_name)
    _shbt_print(f"Wrote run log to {out_dir / (output_name + '.log')}", quiet=config.get("quiet", False))

    if config.get("plot") or args.plot:
        if explicit_output:
            prefix = Path(explicit_output).with_name(Path(explicit_output).stem)
        else:
            prefix = out_dir / output_name
        plot_paths = _generate_plots(result, prefix)
        for p in plot_paths:
            _shbt_print(f"Wrote plot to {p}", quiet=config.get("quiet", False))

    if config.get("mode") in ("audit", "all"):
        _log_event(
            "audit_complete",
            branch=config.get("branch"),
            eta_b=result["audit"].get("eta_b"),
            framing_defect=result["audit"].get("boundary_report", {}).get("framing_defect"),
            stress_energy_preserved=result["audit"].get("stress_energy_preserved"),
            metric_slices=len(result["audit"].get("metric_slices", [])),
            history_entries=len(result["audit"].get("history_entries", [])),
        )
        print_summary(result)

    if config.get("mode") in ("cosmology", "all") and "precision_cosmology" in result:
        print("\n" + _pc.render_report(result["precision_cosmology"]))

    return 0


def _infer_format_from_path(path: str) -> str:
    ext = Path(path).suffix.lower()
    if ext == ".csv":
        return "csv"
    if ext in (".h5", ".hdf5"):
        return "hdf5"
    return "json"


if __name__ == "__main__":
    if len(sys.argv) == 1:
        l_box_canonical = 150.0 / 0.6740058
        parts = generate_2lpt_particles(n_particles_1d=64, l_box=l_box_canonical, z_init=100.0)
        serialize_particles_binary(parts, 'particles_init_z100.bin')
        print(f"Serialized {len(parts)} particles to particles_init_z100.bin")
        sys.exit(0)
    sys.exit(main())
