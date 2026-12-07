#!/usr/bin/env python3
"""Forensic audit of the Tier-2 initial conditions and evolved particle fields.

Usage: audit_ic_spectrum.py IC_BIN [--dumps DIR] [--label NAME]

* Reads a particles_init_z100.bin (header 'SHBT', N, 32, 0; then N x 8 float32 = x y z m px py pz pad,
  box-fraction positions) and measures the displacement field Psi = pos - q (wrapped).
* Linear continuity delta(k) = -i k.Psi(k) gives the *realised* dimensionless spectrum
  Delta^2(k) = k^3 P(k) / 2 pi^2 per |m| shell (k = 2 pi m / L, L = 150 Mpc/h), compared with the Tier-1
  target (HolographicMetrology.power_spectrum_lin x (D1(z_init)/D1(0))^2) and with a sigma_8-normalised
  LCDM reference built from the same transfer function.
* Mode-amplitude statistics per |m| (Rayleigh ratio), phase-coherence (bispectrum closure) against an
  i.i.d.-phase control, axis/diagonal anisotropy, rms displacement.
* With --dumps DIR: the same displacement/density statistics for evolved particle dumps (particles_mNN.npy).
"""
import argparse, math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from precision_cosmology import HolographicMetrology, solve_shbt_2lpt_growth_factors  # noqa: E402

N = 64
H = 0.6740058
LBOX_H = 150.0                      # Mpc/h
LBOX = LBOX_H / H                   # Mpc
K1_H = 2 * math.pi / LBOX_H         # h/Mpc
METRO = HolographicMetrology()


def load_bin(path):
    raw = Path(path).read_bytes()
    assert raw[:4] == b"SHBT"
    n = int(np.frombuffer(raw[4:8], "<u4")[0])
    body = np.frombuffer(raw[16:], "<f4").reshape(n, 8)
    return body


def lattice_q():
    i = np.indices((N, N, N)).reshape(3, -1).T / N
    return i


def wrap(d):
    return d - np.round(d)


def kgrid():
    f = np.fft.fftfreq(N, 1.0 / N)
    kx, ky, kz = np.meshgrid(f, f, f, indexing="ij")
    return kx, ky, kz


def shells(m2):
    """Integer shell index = round(|m|)."""
    return np.rint(np.sqrt(m2)).astype(int)


def delta_from_psi(psi_box):
    """psi_box: (N^3,3) displacement in box fractions -> delta_k = -i k.Psi_k (Mpc/h units), normalised FFT."""
    kx, ky, kz = kgrid()
    L = LBOX_H
    ps = [np.fft.fftn(psi_box[:, a].reshape(N, N, N) * L) / N**3 for a in range(3)]
    kk = 2 * math.pi / L
    dk = -1j * kk * (kx * ps[0] + ky * ps[1] + kz * ps[2])
    return dk


def cic_density(pos_box):
    """Cloud-in-cell overdensity on N^3 (positions in box fractions)."""
    g = np.zeros((N, N, N))
    x = pos_box * N
    i0 = np.floor(x).astype(int)
    f = x - i0
    for dx in (0, 1):
        wx = f[:, 0] if dx else 1 - f[:, 0]
        for dy in (0, 1):
            wy = f[:, 1] if dy else 1 - f[:, 1]
            for dz in (0, 1):
                wz = f[:, 2] if dz else 1 - f[:, 2]
                np.add.at(g, ((i0[:, 0] + dx) % N, (i0[:, 1] + dy) % N, (i0[:, 2] + dz) % N), wx * wy * wz)
    return g / g.mean() - 1.0


def shell_table(dk, window=None):
    kx, ky, kz = kgrid()
    m2 = kx**2 + ky**2 + kz**2
    sh = shells(m2)
    pk = np.abs(dk) ** 2 * LBOX_H**3
    if window is not None:
        pk = pk / window**2
    rows = []
    for m in range(1, 33):
        sel = (sh == m) & (m2 > 0)
        if not sel.any():
            continue
        k = m * K1_H
        p = pk[sel].mean()
        amp = np.abs(dk[sel])
        rows.append(dict(m=m, k=k, n=int(sel.sum()), P=p, D2=k**3 * p / (2 * math.pi**2),
                         amp_mean=amp.mean(), amp_cv=amp.std() / max(amp.mean(), 1e-30)))
    return rows


def target_D2(k_h, z_init):
    """Tier-1 target (Delta^2 at z=0 linear) in h/Mpc units -> scaled to z_init."""
    k_mpc = k_h * H
    d2_0 = k_mpc**3 * METRO.power_spectrum_lin(k_mpc) / (2 * math.pi**2)
    g0 = solve_shbt_2lpt_growth_factors(0.0).d1
    gi = solve_shbt_2lpt_growth_factors(z_init).d1
    return d2_0, d2_0 * (gi / g0) ** 2


def sigma8_from_spectrum(norm=1.0):
    """sigma_8 of the Tier-1 target spectrum (z=0, linear), Mpc/h top-hat R=8."""
    ks = np.logspace(-4, 2.5, 6000)           # h/Mpc
    d2 = np.array([(k * H) ** 3 * METRO.power_spectrum_lin(k * H) / (2 * math.pi**2) for k in ks]) * norm
    x = ks * 8.0
    w = 3 * (np.sin(x) - x * np.cos(x)) / x**3
    return math.sqrt(np.trapezoid(d2 * w**2, np.log(ks)))


def realised_sigma8(dk):
    kx, ky, kz = kgrid()
    kk = 2 * math.pi / LBOX_H * np.sqrt(kx**2 + ky**2 + kz**2)
    x = kk * 8.0
    with np.errstate(all="ignore"):
        w = np.where(x > 0, 3 * (np.sin(x) - x * np.cos(x)) / x**3, 1.0)
    return math.sqrt(np.sum(np.abs(dk) ** 2 * w**2))


def anisotropy(dk):
    """P along the 6 axis directions vs the 8 body diagonals, shells 2..12 (cubic-harmonic leakage)."""
    f = np.fft.fftfreq(N, 1.0 / N).astype(int)
    out = []
    for m in range(2, 13):
        ax = np.mean([abs(dk[m % N, 0, 0]) ** 2, abs(dk[0, m % N, 0]) ** 2, abs(dk[0, 0, m % N]) ** 2])
        c = int(round(m / math.sqrt(3)))
        dg = np.mean([abs(dk[(sx * c) % N, (sy * c) % N, (sz * c) % N]) ** 2
                      for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        out.append((m, ax, dg))
    return out


def bispectrum_coherence(dk, rng, nmax=6, ntri=4000):
    """Normalised closure statistic <Re[d(k1) d(k2) d*(k1+k2)]> / <|d d d|> over random triads |m|<=nmax."""
    pts = np.array([(a, b, c) for a in range(-nmax, nmax + 1) for b in range(-nmax, nmax + 1)
                    for c in range(-nmax, nmax + 1) if 0 < a * a + b * b + c * c <= nmax * nmax])
    i1 = rng.integers(0, len(pts), ntri)
    i2 = rng.integers(0, len(pts), ntri)
    k1, k2 = pts[i1], pts[i2]
    k3 = k1 + k2
    ok = (np.abs(k3).max(1) <= N // 2 - 1) & (np.abs(k3).sum(1) > 0)
    k1, k2, k3 = k1[ok], k2[ok], k3[ok]
    a = dk[tuple((k1 % N).T)]
    b = dk[tuple((k2 % N).T)]
    c = dk[tuple((k3 % N).T)]
    prod = a * b * np.conj(c)
    return float(np.mean(prod.real) / np.mean(np.abs(prod))), len(k1)


def run_ic(path, label):
    body = load_bin(path)
    pos = body[:, :3].astype(np.float64)
    mom = body[:, 4:7].astype(np.float64)
    q = lattice_q()
    psi = wrap(pos - q)
    z_init = 100.0
    print(f"\n=== {label}: {path} ===")
    print(f"rms |Psi| = {np.sqrt((psi**2).sum(1).mean()) * N:.4e} cells ({np.sqrt((psi**2).sum(1).mean()) * LBOX_H:.4e} Mpc/h); "
          f"max |Psi| = {np.abs(psi).max() * N:.3e} cells; rms |p~| = {np.sqrt((mom**2).sum(1).mean()):.3e}")
    dk = delta_from_psi(psi)
    rows = shell_table(dk)
    print(f"{'|m|':>3} {'k[h/Mpc]':>9} {'Nmodes':>6} {'Delta2_meas(z=100)':>19} {'Delta2_tgt(z=100)':>18} {'meas/tgt':>9} {'Delta2_tgt(z=0)':>16} {'amp CV':>7}")
    for r in rows:
        if r["m"] in (1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 28, 31, 32):
            d0, di = target_D2(r["k"], z_init)
            print(f"{r['m']:>3} {r['k']:>9.4f} {r['n']:>6} {r['D2']:>19.4e} {di:>18.4e} {r['D2'] / di:>9.3f} {d0:>16.4e} {r['amp_cv']:>7.3f}")
    s8_t = sigma8_from_spectrum()
    print(f"sigma_8 of the Tier-1 target spectrum (z=0 linear) = {s8_t:.4f}; LCDM Planck sigma_8 = 0.811 -> power deficit x{(0.811 / s8_t) ** 2:.2f}")
    g0 = solve_shbt_2lpt_growth_factors(0.0).d1
    gi = solve_shbt_2lpt_growth_factors(z_init).d1
    print(f"sigma_8 realised in the IC file, scaled to z=0 by D1(0)/D1(100): {realised_sigma8(dk) * g0 / gi:.4f}")
    rng = np.random.default_rng(1)
    b_real, nt = bispectrum_coherence(dk, rng)
    ph = np.exp(1j * rng.uniform(0, 2 * np.pi, dk.shape))
    dk_ctrl = np.abs(dk) * ph
    # enforce Hermiticity for the control via real-space round trip
    dk_ctrl = np.fft.fftn(np.fft.ifftn(dk_ctrl).real)
    b_ctrl, _ = bispectrum_coherence(dk_ctrl, rng)
    print(f"bispectrum closure coherence ({nt} triads, |m|<=6): file {b_real:+.4f}, i.i.d.-phase control {b_ctrl:+.4f} (expect ~0 +- {1 / math.sqrt(nt):.3f})")
    an = anisotropy(dk)
    print("axis/diagonal power ratio (shells 2..12): " + ", ".join(f"{m}:{a / d:.2f}" for m, a, d in an))
    return dk


def run_dumps(dumpdir, label):
    dumpdir = Path(dumpdir)
    q = lattice_q()
    names = {2: 16.0, 3: 3.86, 4: 3.0, 5: 1.0, 6: 0.55, 7: 0.0, 8: -0.0142, 9: -0.70, 10: -0.999}
    print(f"\n=== {label}: evolved particle dumps ({dumpdir}) ===")
    print(f"{'z':>8} {'rms|Psi| [cells]':>17} {'Delta2(k1)':>11} {'Delta2(m=4)':>12} {'Delta2(m=16)':>13} {'Delta2(m=28)':>13} {'sigma(CIC delta, 64^3)':>23}")
    for mi, z in names.items():
        f = dumpdir / f"particles_m{mi:02d}.npy"
        if not f.exists():
            continue
        d = np.load(f)
        pos = d[:, :3].astype(np.float64) / 200.0
        psi = wrap(pos - q)
        rms = np.sqrt((psi**2).sum(1).mean()) * N
        dk = delta_from_psi(psi)
        rows = {r["m"]: r for r in shell_table(dk)}
        dl = cic_density(pos)
        print(f"{z:>8.3f} {rms:>17.3f} {rows[1]['D2']:>11.3e} {rows[4]['D2']:>12.3e} {rows[16]['D2']:>13.3e} {rows[28]['D2']:>13.3e} {dl.std():>23.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ic")
    ap.add_argument("--dumps")
    ap.add_argument("--label", default="IC")
    a = ap.parse_args()
    run_ic(a.ic, a.label)
    if a.dumps:
        run_dumps(a.dumps, a.label)
