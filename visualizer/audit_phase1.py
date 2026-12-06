#!/usr/bin/env python3
"""
visualizer/audit_phase1.py -- Tier-2 (WebGPU PM) vs Tier-1 audit tables from particle dumps.

Reads gpu_<z>.npy / gpu_init.npy written by validate_pm_growth.py (float32 [N, 8] world units,
box = 200) and prints, per epoch:
  * sigma(16^3), sigma(32^3), sigma(64^3) of the CIC density contrast,
  * the |m| = 1 (k_fund) share of the variance,
  * shell power P(m) relative to the Tier-1 linear prediction  P_lin(m, z) = P(m, z_init) (D1(z)/D1(z_init))^2
    (same estimator on both sides, so the ratio is estimator-free) for m = 1, 2, 3, 4, 6, 8,
  * T-web volume fractions (void / sheet / filament / node, lambda_th = 0, 1.5-cell smoothing).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import audit_structure as A  # noqa: E402
from precision_cosmology import solve_shbt_2lpt_growth_factors as growth  # noqa: E402


def shell_power(delta):
    ng = delta.shape[0]
    dk = np.fft.fftn(delta) / delta.size
    m = np.fft.fftfreq(ng, 1.0 / ng)
    mx, my, mz = np.meshgrid(m, m, m, indexing="ij")
    mm = np.sqrt(mx**2 + my**2 + mz**2)
    # CIC window deconvolution (power): W^2 = prod sinc^4(pi m_i / ng)
    w = (np.sinc(mx / ng) * np.sinc(my / ng) * np.sinc(mz / ng)) ** 4
    p = np.abs(dk) ** 2 / w
    out = {}
    for sh in (1, 2, 3, 4, 6, 8):
        sel = (mm > sh - 0.5) & (mm <= sh + 0.5)
        out[sh] = float(p[sel].mean())
    tot = float((np.abs(dk) ** 2).sum() - abs(dk[0, 0, 0]) ** 2)
    fund = float((np.abs(dk) ** 2)[(mm > 0.5) & (mm < 1.5)].sum() / tot)
    return out, fund


def main(d: Path):
    zs = sorted([float(p.stem.split("_")[1]) for p in d.glob("gpu_*.npy") if p.stem != "gpu_init"], reverse=True)
    init = np.load(d / "gpu_init.npy")[:, :3].astype(np.float64)
    di = A.cic_density(init, ng=64)
    p0, _ = shell_power(di)
    d1i = growth(100.0).d1
    print(f"{'z':>6} {'s16':>8} {'s32':>8} {'s64':>8} {'fund%':>7}  P/P_lin(m=1,2,3,4,6,8)                    T-web void/sheet/fil/node")
    for z in [100.0] + zs:
        pos = init if z == 100.0 else np.load(d / f"gpu_{z}.npy")[:, :3].astype(np.float64)
        dl = {ng: A.cic_density(pos, ng=ng) for ng in (16, 32, 64)}
        sh, fund = shell_power(dl[64])
        g = (growth(z).d1 / d1i) ** 2 if z != 100.0 else 1.0
        rat = [sh[m] / (p0[m] * g) for m in (1, 2, 3, 4, 6, 8)]
        tw = A.tweb_fractions(dl[64])
        print(f"{z:6.2f} {dl[16].std():8.5f} {dl[32].std():8.5f} {dl[64].std():8.5f} {100*fund:7.2f}  "
              + " ".join(f"{r:6.3f}" for r in rat)
              + f"   {tw['void']:.3f}/{tw['sheet']:.3f}/{tw['filament']:.3f}/{tw['node']:.3f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
