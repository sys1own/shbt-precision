#!/usr/bin/env python3
"""What would each candidate IC fix deliver?  Zel'dovich z=0 CIC statistics + T_eff palette occupancy.

Scenarios (all on the 64^3 lattice, L = 150 Mpc/h, Tier-1 EH transfer shape):
  S0  as shipped in 6cb0313: ModularWeilICGenerator (Weil phases, hash-"Rayleigh" amplitudes, Delta^2(k1) = 0.012 norm)
  S1  S0 with the amplitude hash replaced by exact unit-mean-square Rayleigh draws (k-independent)
  S2  S1 renormalised to sigma_8 = 0.811 (Planck) instead of Delta^2(k1) = 0.012
  S3  S2 with i.i.d. Hermitian random phases instead of the deterministic Weil phases
The Zel'dovich map overstates shell crossing at sigma_8 = 0.8, so absolute numbers are indicative; the
comparison across scenarios (and the S0 check against the engine's own z=0 state) is what matters.
T_eff(rho) = 2500 + 6500 tanh(max(0, rho-1)/4) K is the render model (dual_channel_render.wgsl).
"""
import math, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import audit_ic_spectrum as A
from shbt_simulate import ModularWeilICGenerator

N = A.N
L = A.LBOX            # Mpc
V = L ** 3
rng = np.random.default_rng(7)


def kmag_mpc():
    f = np.fft.fftfreq(N, d=L / N) * 2 * math.pi
    kx, ky, kz = np.meshgrid(f, f, f, indexing="ij")
    return kx, ky, kz, np.sqrt(kx**2 + ky**2 + kz**2)


def power_grid(k):
    P = np.zeros_like(k)
    uniq = np.unique(np.round(k[k > 0], 9))
    tab = {u: A.METRO.power_spectrum_lin(u) for u in uniq}
    flat = np.round(k, 9)
    nz = k > 0
    P[nz] = np.array([tab[v] for v in flat[nz]])
    return P


def za_cic(delta_k_norm):
    """delta_k_norm: FFT-normalised (sum/N^3) linear delta at z=0 -> ZA displaced CIC overdensity at particles."""
    kx, ky, kz, k = kmag_mpc()
    k2 = np.where(k > 0, k * k, 1.0)
    psi = [np.real(np.fft.ifftn(1j * kk * delta_k_norm * N**3 / k2)) for kk in (kx, ky, kz)]
    q = A.lattice_q()
    pos = np.mod(q + np.stack([p.reshape(-1) for p in psi], 1) / L, 1.0)
    dl = A.cic_density(pos)
    g = dl + 1
    ix = np.floor(pos * N).astype(int) % N
    rho = g[ix[:, 0], ix[:, 1], ix[:, 2]]
    rms_cells = float(np.sqrt(sum((p.reshape(-1) / L - 0) ** 2 for p in psi).mean()) * N)
    return rho, dl.std(), rms_cells


def s8_of(delta_k_norm):
    return A.realised_sigma8(delta_k_norm)


def fixed_amp_field(norm_s8=None, rayleigh=False, weil=True):
    kx, ky, kz, k = kmag_mpc()
    P = power_grid(k)
    amp = np.sqrt(P / V)
    if rayleigh:
        amp = amp * np.sqrt(-np.log(rng.uniform(1e-12, 1.0, amp.shape)))
    if weil:
        gen = ModularWeilICGenerator(grid_size=N, z_init=100.0)
        ph = gen.generate_so3_modular_phases()
        dk = amp * np.exp(1j * ph)
    else:
        w = np.fft.fftn(rng.standard_normal((N, N, N)))
        dk = amp * w / np.maximum(np.abs(w), 1e-30)
    dk[0, 0, 0] = 0
    dk = np.fft.fftn(np.fft.ifftn(dk).real) / N**3 * N**3  # enforce Hermitian
    dk = dk / 1.0
    return dk


def report(name, dk_norm):
    rho, sig, rms = za_cic(dk_norm)
    t = 2500 + 6500 * np.tanh(np.maximum(0, rho - 1) / 4)
    f5 = (t > 5000).mean(); f3 = (t > 3000).mean()
    print(f"{name:<44} sigma8={s8_of(dk_norm):5.3f}  rms|Psi|={rms:6.2f} cells  sigma_CIC={sig:5.2f}  "
          f"rho p5/50/95/99=[{np.percentile(rho,5):.2f} {np.percentile(rho,50):.2f} {np.percentile(rho,95):.2f} {np.percentile(rho,99):.2f}]  "
          f"T_eff p50/p95/p99=[{np.percentile(t,50):.0f} {np.percentile(t,95):.0f} {np.percentile(t,99):.0f}] K  frac>3000K={f3:.3f}  frac>5000K={f5:.4f}")


if __name__ == "__main__":
    gen = ModularWeilICGenerator(grid_size=N, z_init=100.0)
    ph = gen.generate_so3_modular_phases()
    d_s0 = gen.generate_linear_density_fourier(ph) / N**3          # FFT-normalised delta_k at z=0 (Tier-1 target norm)
    # note generate_linear_density_fourier returns fftn(real field) = N^3 * delta_k
    report("S0 shipped (Weil phases, hash amp, D2(k1)=.012)", d_s0)
    k = kmag_mpc()[3]
    P = power_grid(k)
    base = np.sqrt(P / V)
    # S1: exact Rayleigh amplitudes (k-independent mean square), Weil phases
    ray = np.sqrt(-np.log(rng.uniform(1e-12, 1, P.shape)))
    d = base * ray * np.exp(1j * ph); d[0, 0, 0] = 0
    d = np.fft.fftn(np.fft.ifftn(d).real) / 1.0
    d1 = d
    report("S1 + exact Rayleigh amplitudes", d1)
    s = 0.811 / s8_of(d1)
    report("S2 + sigma_8 = 0.811 normalisation", d1 * s)
    w = np.fft.fftn(rng.standard_normal((N, N, N)))
    d3 = base * ray * (w / np.maximum(np.abs(w), 1e-30)); d3[0, 0, 0] = 0
    d3 = np.fft.fftn(np.fft.ifftn(d3).real)
    s3 = 0.811 / s8_of(d3)
    report("S3 + i.i.d. Hermitian phases (no Weil)", d3 * s3)
