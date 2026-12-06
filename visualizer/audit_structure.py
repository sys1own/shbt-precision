#!/usr/bin/env python3
"""
visualizer/audit_structure.py
Quantitative structure-formation audit of Tier-2 (WebGPU) particle snapshots.

Input : float32 [N, 8] arrays (x, y, z, vx, vy, vz, channel, grav_mass) dumped by
        record_simulation_events.py when SHBT_AUDIT_PARTICLES_DIR is set.
Output: CIC density-contrast statistics, shell-averaged P(k), fundamental-mode (|m|=1) power
        fraction, void statistics (connected components of rho < 0.2 rho_bar) and the T-web
        (tidal-tensor eigenvalue signature, lambda_th = 0) volume fractions.
Tier-1 reference: linear growth D1(z)/D1(z_ini) from precision_cosmology.solve_shbt_2lpt_growth_factors.
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

BOX = 200.0  # engine world units (src lib.rs BOX_SIZE); L_Tier-1 = 222.5502 Mpc is the same box in box fractions
NG = 64


def cic_density(pos: np.ndarray, box: float = BOX, ng: int = NG) -> np.ndarray:
    x = (pos / box) % 1.0 * ng
    i0 = np.floor(x).astype(np.int64)
    f = x - i0
    rho = np.zeros((ng, ng, ng), dtype=np.float64)
    for dx in (0, 1):
        wx = f[:, 0] if dx else 1 - f[:, 0]
        for dy in (0, 1):
            wy = f[:, 1] if dy else 1 - f[:, 1]
            for dz in (0, 1):
                wz = f[:, 2] if dz else 1 - f[:, 2]
                np.add.at(rho, ((i0[:, 0] + dx) % ng, (i0[:, 1] + dy) % ng, (i0[:, 2] + dz) % ng), wx * wy * wz)
    return rho / rho.mean() - 1.0


def power_spectrum(delta: np.ndarray, box: float = BOX):
    ng = delta.shape[0]
    dk = np.fft.rfftn(delta) / delta.size
    kf = 2 * np.pi / box
    kx = np.fft.fftfreq(ng, 1.0 / ng); kz = np.fft.rfftfreq(ng, 1.0 / ng)
    KX, KY, KZ = np.meshgrid(kx, kx, kz, indexing="ij")
    kmag = np.sqrt(KX**2 + KY**2 + KZ**2)
    p = np.abs(dk) ** 2 * box**3
    # CIC window deconvolution (order 2) and shot-noise subtraction are NOT applied: a common
    # convention across snapshots is what matters for growth-vs-step comparisons.
    bins = np.arange(0.5, ng // 2 + 0.5, 1.0)
    idx = np.digitize(kmag.ravel(), bins)
    w = np.where(KZ.ravel() == 0, 1.0, 2.0)  # rfft half-plane weights
    pk, kc = [], []
    for b in range(1, len(bins)):
        m = idx == b
        if m.any():
            pk.append(np.sum(p.ravel()[m] * w[m]) / np.sum(w[m])); kc.append(np.sum(kmag.ravel()[m] * w[m]) / np.sum(w[m]) * kf)
    return np.array(kc), np.array(pk), dk, kmag


def fundamental_fraction(dk: np.ndarray, kmag: np.ndarray) -> float:
    """Fraction of total variance in the |m|=1 (k = k_fund) shell."""
    p = np.abs(dk) ** 2
    kx = np.fft.fftfreq(dk.shape[0], 1.0 / dk.shape[0]); kz = np.fft.rfftfreq(dk.shape[0], 1.0 / dk.shape[0])
    KZ = np.broadcast_to(kz[None, None, :], dk.shape)
    w = np.where(KZ == 0, 1.0, 2.0)
    tot = np.sum(p * w) - p[0, 0, 0]
    shell = np.sum((p * w)[(kmag > 0.5) & (kmag < 1.5)])
    return float(shell / tot)


def void_stats(delta: np.ndarray, box: float = BOX, thresh: float = -0.8):
    from scipy import ndimage

    ng = delta.shape[0]
    mask = delta < thresh
    frac = float(mask.mean())
    lab, n = ndimage.label(mask, structure=np.ones((3, 3, 3)))
    # periodic merge is ignored (conservative: slightly under-estimates the largest void)
    if n == 0:
        return frac, 0.0, 0
    sizes = np.bincount(lab.ravel())[1:]
    vmax = sizes.max() * (box / ng) ** 3
    r_eq = (3 * vmax / (4 * np.pi)) ** (1 / 3)
    return frac, float(r_eq), int(n)


def tweb_fractions(delta: np.ndarray, box: float = BOX, smooth_cells: float = 1.5, lam_th: float = 0.0):
    ng = delta.shape[0]
    dk = np.fft.fftn(delta)
    k = 2 * np.pi * np.fft.fftfreq(ng, box / ng)
    KX, KY, KZ = np.meshgrid(k, k, k, indexing="ij")
    k2 = KX**2 + KY**2 + KZ**2
    k2[0, 0, 0] = 1.0
    sm = np.exp(-0.5 * k2 * (smooth_cells * box / ng) ** 2)
    phi = -dk / k2 * sm
    phi[0, 0, 0] = 0
    comps = [KX, KY, KZ]
    H = np.empty(delta.shape + (3, 3))
    for i in range(3):
        for j in range(i, 3):
            h = np.real(np.fft.ifftn(-comps[i] * comps[j] * phi))
            H[..., i, j] = h; H[..., j, i] = h
    ev = np.linalg.eigvalsh(H.reshape(-1, 3, 3))
    n_above = (ev > lam_th).sum(axis=1)
    return {name: float(np.mean(n_above == c)) for name, c in (("void", 0), ("sheet", 1), ("filament", 2), ("node", 3))}


def analyse(path: Path) -> dict:
    a = np.load(path)
    pos = a[:, :3].astype(np.float64)
    delta = cic_density(pos)
    kc, pk, dk, kmag = power_spectrum(delta)
    vfrac, rvoid, nvoid = void_stats(delta)
    return {
        "file": path.name,
        "sigma_delta_64": float(delta.std()),
        "delta_min": float(delta.min()), "delta_max": float(delta.max()),
        "fund_fraction": fundamental_fraction(dk, kmag),
        "pk_lowk": [float(pk[0]), float(pk[1]), float(pk[2])], "k_lowk": [float(kc[0]), float(kc[1]), float(kc[2])],
        "void_frac_rho_lt_0.2": vfrac, "largest_void_Req_Mpc": rvoid, "n_voids": nvoid,
        "tweb": tweb_fractions(delta),
        "rms_speed": float(np.sqrt((a[:, 3:6] ** 2).sum(axis=1)).mean()),
        "nan_count": int(np.isnan(a).sum()),
    }


if __name__ == "__main__":
    for p in sys.argv[1:]:
        r = analyse(Path(p))
        print(p, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k not in ("tweb", "pk_lowk", "k_lowk")}, {k: round(v, 3) for k, v in r["tweb"].items()}, flush=True)
