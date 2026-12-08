#!/usr/bin/env python3
"""
visualizer/tier1_reference.py
Tier-1 reference for the Tier-2 (WebGPU) particle-mesh engine.

* Linear spectrum / growth : precision_cosmology.HolographicMetrology.power_spectrum_lin and
                             solve_shbt_2lpt_growth_factors (SHBT-loaded 2LPT ODE; D1 -> a at early times).
* Initial conditions       : shbt_simulate.SeededGaussianICGenerator (keyed-hash Gaussian random field,
                             unbiased Rayleigh amplitudes, Hermitian uniform phases, spectrum normalised
                             to the Tier-1 P_m(k) and sigma_8 = 0.8111, 2LPT displacement fields).
* Reference PM integrator  : exactly the algorithm implemented in nbody_pm.wgsl (CIC deposit, separable DFT
                             Poisson solve with G(0)=0, CIC deconvolution, CIC force interpolation,
                             Martel-Shapiro supercomoving KDK with dtau = da / (a_half^3 E(a_half))).

Everything here is NumPy only; it is the oracle against which GPU particle dumps are compared.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OMEGA_M = 0.315
OMEGA_L = 1.0 - OMEGA_M
A_INIT = 1.0 / 101.0          # z_init = 100
GRID = 32                      # PM mesh (engine GRID_DIM)
NPART_1D = 64                  # particle lattice (2^18 particles)


def E_growth(a):
    """Expansion rate used by the Tier-1 growth ODE (flat LCDM, no radiation)."""
    return np.sqrt(OMEGA_M / a**3 + OMEGA_L)


def f_load_growth(a):
    """Forward loading fraction used inside the Tier-1 growth ODE."""
    return np.where(a < 0.05, 0.0, 0.101866 * a**3)


def A_coupling(a):
    return 1.5 * OMEGA_M * a * (1.0 - (10.0 / 33.0) * f_load_growth(a))


def d_tau(a0, a1):
    a_half = 0.5 * (a0 + a1)
    return (a1 - a0) / (a_half**3 * E_growth(a_half))


def tau_between(a0, a1, n=4096):
    s = np.linspace(math.log(a0), math.log(a1), n + 1)
    a = np.exp(s)
    f = 1.0 / (a**2 * E_growth(a))      # d tau = da/(a^3 E) = dln a /(a^2 E)
    return float(np.trapezoid(f, s))


def tier1_growth(z):
    from precision_cosmology import solve_shbt_2lpt_growth_factors as g
    return g(z)


def make_ics(n=NPART_1D, z_init=100.0):
    """Tier-1 2LPT initial conditions: (q, pos, vel) in box fraction / supercomoving momentum."""
    from shbt_simulate import ModularWeilICGenerator
    gen = ModularWeilICGenerator(grid_size=n, z_init=z_init)
    res = gen.compute_2lpt_displacements()
    L = gen.l_box
    g = tier1_growth(z_init)
    a = 1.0 / (1.0 + z_init)
    E = float(E_growth(a))
    psi1 = res["psi1"]; psi2 = res["psi2"]
    # dD/dtau = a^2 E f D  (dtau = H0 dt / a^2)
    p1 = a**2 * E * g.f1 * g.d1 * psi1 / L
    p2 = a**2 * E * g.f2 * g.d2 * psi2 / L
    disp = (g.d1 * psi1 + g.d2 * psi2) / L
    idx = (np.indices((n, n, n)).reshape(3, -1).T) / n
    pos = np.mod(idx + disp.reshape(-1, 3), 1.0)
    vel = (p1 + p2).reshape(-1, 3)
    return {"q": idx, "pos": pos, "vel": vel, "L": L, "gen": gen, "res": res, "g": g}


# ---------------------------------------------------------------------------------------------
# Particle-mesh machinery (identical algorithm to the WGSL passes)
# ---------------------------------------------------------------------------------------------
def _cic_indices(pos, ng):
    x = pos * ng
    i0 = np.floor(x).astype(np.int64)
    f = x - i0
    return i0, f


def cic_deposit(pos, ng=GRID):
    i0, f = _cic_indices(pos, ng)
    rho = np.zeros(ng**3)
    for dz in (0, 1):
        wz = f[:, 2] if dz else 1 - f[:, 2]
        iz = (i0[:, 2] + dz) % ng
        for dy in (0, 1):
            wy = f[:, 1] if dy else 1 - f[:, 1]
            iy = (i0[:, 1] + dy) % ng
            for dx in (0, 1):
                wx = f[:, 0] if dx else 1 - f[:, 0]
                ix = (i0[:, 0] + dx) % ng
                rho += np.bincount((ix * ng + iy) * ng + iz, weights=wx * wy * wz, minlength=ng**3)
    return rho.reshape(ng, ng, ng)


def cic_interp(field, pos, ng=GRID):
    """field: (ng,ng,ng,3) -> (N,3)"""
    i0, f = _cic_indices(pos, ng)
    out = np.zeros((pos.shape[0], field.shape[-1]))
    for dz in (0, 1):
        wz = f[:, 2] if dz else 1 - f[:, 2]
        iz = (i0[:, 2] + dz) % ng
        for dy in (0, 1):
            wy = f[:, 1] if dy else 1 - f[:, 1]
            iy = (i0[:, 1] + dy) % ng
            for dx in (0, 1):
                wx = f[:, 0] if dx else 1 - f[:, 0]
                ix = (i0[:, 0] + dx) % ng
                out += (wx * wy * wz)[:, None] * field[ix, iy, iz]
    return out


def pm_green(ng=GRID, k_nyq_trunc=True, deconvolve=True):
    m = np.fft.fftfreq(ng, 1.0 / ng)
    mx, my, mz = np.meshgrid(m, m, m, indexing="ij")
    k2 = (2 * np.pi) ** 2 * (mx**2 + my**2 + mz**2)
    msq = mx**2 + my**2 + mz**2
    g = np.zeros_like(k2)
    ok = msq > 0.25                      # G(0) = 0
    if k_nyq_trunc:
        ok &= msq < (ng / 2) ** 2         # spherical Nyquist truncation
    g[ok] = -1.0 / k2[ok]
    if deconvolve:
        s = lambda t: np.where(np.abs(t) < 1e-9, 1.0, np.sin(t) / np.where(np.abs(t) < 1e-9, 1.0, t)) ** 2
        w = s(np.pi * mx / ng) * s(np.pi * my / ng) * s(np.pi * mz / ng)
        g = g / np.maximum(w * w, 1e-5)
    return g, (mx, my, mz)


def pm_force_grid(pos, green, modes, ng=GRID):
    rho = cic_deposit(pos, ng)
    delta = rho / rho.mean() - 1.0
    dk = np.fft.fftn(delta)
    phi_k = green * dk
    mx, my, mz = modes
    fx = np.real(np.fft.ifftn(1j * 2 * np.pi * mx * phi_k))   # grad Phi
    fy = np.real(np.fft.ifftn(1j * 2 * np.pi * my * phi_k))
    fz = np.real(np.fft.ifftn(1j * 2 * np.pi * mz * phi_k))
    return np.stack([fx, fy, fz], axis=-1), delta


def run_pm(pos, vel, a_start, a_end_list, dlna=0.04, proper_kdk=False, ng=GRID, snapshots=None, verbose=False):
    green, modes = pm_green(ng)
    pos = pos.copy(); vel = vel.copy()
    a = a_start
    out = {}
    targets = sorted(a_end_list)
    ti = 0
    steps = 0
    while ti < len(targets):
        a_tgt = targets[ti]
        # step uniformly in ln a, landing exactly on the target
        n = max(1, int(math.ceil(math.log(a_tgt / a) / dlna - 1e-9)))
        ds = math.log(a_tgt / a) / n
        for _ in range(n):
            a1 = a * math.exp(ds)
            dtau = d_tau(a, a1)
            F, _d = pm_force_grid(pos, green, modes, ng)
            vel = vel - 0.5 * dtau * A_coupling(a) * cic_interp(F, pos, ng)
            pos = np.mod(pos + dtau * vel, 1.0)
            if proper_kdk:
                F, _d = pm_force_grid(pos, green, modes, ng)
            vel = vel - 0.5 * dtau * A_coupling(a1) * cic_interp(F, pos, ng)
            a = a1
            steps += 1
        out[a_tgt] = (pos.copy(), vel.copy())
        ti += 1
    return out, steps


def delta_field(pos, ng):
    rho = cic_deposit(pos, ng)
    return rho / rho.mean() - 1.0


def sigma_ng(pos, ng):
    return float(delta_field(pos, ng).std())
