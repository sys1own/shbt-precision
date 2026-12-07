#!/usr/bin/env python3
"""
visualizer/validate_pm_growth.py

GPU (SwiftShader/WebGPU) vs Tier-1 NumPy oracle validation of the Tier-2 particle-mesh engine.

For the float32 initial conditions in particles_init_z100.bin the engine is run in gravity-only
(`pm_only`) mode through z = 100 -> 16 -> 3.86 -> 3 -> 1 -> 0 using exactly the same
Delta ln a = 0.04 steps as `tier1_reference.run_pm(proper_kdk=True)`; the particle state, the
density-contrast power spectrum, and the amplitude of the lowest Fourier modes relative to the
Tier-1 linear growth factor D1(z) are compared.

Usage:  python3 visualizer/validate_pm_growth.py [--targets 16 3.86 3 1 0] [--out DIR] [--twice]
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import record_simulation_events as rec  # noqa: E402
import tier1_reference as T  # noqa: E402

BOX = 200.0
NG = 64


def load_ics():
    raw = (HERE.parent / "particles_init_z100.bin").read_bytes()
    a = np.frombuffer(raw[16:], dtype="<f4").reshape(-1, 8)
    return a[:, 0:3].astype(np.float64), a[:, 4:7].astype(np.float64)


def mode_amplitudes(pos, q, l_box_frac=1.0):
    """Amplitude of the displacement field in the lowest shells |m| = 1, sqrt2, 2, 2.5 (box units)."""
    d = pos - q
    d -= np.round(d)
    dg = d.reshape(NG, NG, NG, 3)
    out = {}
    fk = [np.fft.fftn(dg[..., c]) / NG**3 for c in range(3)]
    m = np.fft.fftfreq(NG, 1.0 / NG)
    mx, my, mz = np.meshgrid(m, m, m, indexing="ij")
    msq = mx**2 + my**2 + mz**2
    shells = {"1": 1.0, "1.4": 2.0, "2": 4.0, "2.5": 6.0}
    for name, m2 in shells.items():
        sel = np.isclose(msq, m2)
        out[name] = float(np.sqrt(np.mean([np.mean(np.abs(f[sel]) ** 2) for f in fk])))
    return out


def pk_delta(pos, ng=32):
    dl = T.delta_field(pos, ng)
    fk = np.fft.fftn(dl) / ng**3
    m = np.fft.fftfreq(ng, 1.0 / ng)
    mx, my, mz = np.meshgrid(m, m, m, indexing="ij")
    mm = np.sqrt(mx**2 + my**2 + mz**2)
    bins = np.arange(0.5, ng // 2 + 0.5, 1.0)
    idx = np.digitize(mm.ravel(), bins)
    p = np.abs(fk.ravel()) ** 2
    return np.array([p[idx == i].mean() if np.any(idx == i) else np.nan for i in range(1, len(bins))])


async def gpu_run(targets, pm_only=True, dlna=0.04, extra_init=None):
    from playwright.async_api import async_playwright

    srv = rec.start_server()
    snaps = {}
    async with async_playwright() as p:
        browser = await p.chromium.launch_persistent_context(
            user_data_dir=tempfile.mkdtemp(prefix="shbt_val_"),
            headless=True,
            args=rec.BROWSER_ARGS,
            viewport={"width": 640, "height": 360},
            **rec.chromium_launch_kwargs(),
        )
        page = browser.pages[0] if browser.pages else await browser.new_page()
        await page.add_init_script(rec.AUDIT_INIT_SCRIPT)
        errs = []
        page.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: errs.append(str(e)))
        await page.goto(rec.SIMULATION_URL, wait_until="networkidle")
        for fn in ("window.__SHBT_ENGINE__ !== undefined", "window.__particlesLoaded === true",
                   "window.__ENGINE_INITIALIZED__ === true"):
            await page.wait_for_function(f"() => {fn}", timeout=180_000)
        await page.evaluate("() => window.__SHBT_ENGINE__.syncGpu()")
        await page.evaluate("() => window.__SHBT_ENGINE__.setGlitchEnabled(false)")
        await page.evaluate(f"() => window.__SHBT_ENGINE__.setPmOnly({'true' if pm_only else 'false'})")
        await page.evaluate("() => window.__physReset && window.__physReset()")

        async def dump():
            b64 = await page.evaluate("() => window.__auditReadParticles()")
            return np.frombuffer(base64.b64decode(b64), dtype=np.float32).reshape(-1, 8).copy()

        snaps["init"] = await dump()
        a = 1.0 / 101.0
        for zt in targets:
            at = 1.0 / (1.0 + zt)
            n = max(1, int(math.ceil(math.log(at / a) / dlna - 1e-9)))
            ds = math.log(at / a) / n
            for k in range(n):
                a1 = at if k == n - 1 else a * math.exp(ds)
                await page.evaluate(f"() => window.__SHBT_ENGINE__.advancePhysical({1/a-1!r}, {1/a1-1!r})")
                a = a1
            snaps[zt] = await dump()
            print(f"[GPU] z={zt}: dumped", flush=True)
        print("[GPU] console errors:", errs[:5])
        await browser.close()
    if srv:
        srv.shutdown()
    return snaps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", type=float, nargs="*", default=[16.0, 3.86, 3.0, 1.0, 0.0])
    ap.add_argument("--out", default=None)
    ap.add_argument("--full", action="store_true", help="run with all SHBT force channels (not pm_only)")
    ap.add_argument("--twice", action="store_true", help="repeat the GPU run and check bit identity")
    ap.add_argument("--no-oracle", action="store_true")
    args = ap.parse_args()
    out = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="pmval_"))
    out.mkdir(parents=True, exist_ok=True)

    snaps = asyncio.run(gpu_run(args.targets, pm_only=not args.full))
    for k, v in snaps.items():
        np.save(out / f"gpu_{k}.npy", v)

    pos0, vel0 = load_ics()
    q = (np.indices((NG, NG, NG)).reshape(3, -1).T) / NG
    g100 = T.tier1_growth(100.0)
    res = {}
    print("\n z      sigma32(GPU)  sigma32(orc)  max|dx|/cell   amp(|m|=1,1.4,2,2.5)/D1-ratio (GPU)")
    if not args.no_oracle:
        a_t = [1.0 / (1.0 + z) for z in args.targets]
        orc, _ = T.run_pm(pos0, vel0, 1.0 / 101.0, a_t, dlna=0.04, proper_kdk=True)
    amp0 = mode_amplitudes(pos0, q)
    for z in args.targets:
        g = snaps[z]
        gpos = g[:, 0:3].astype(np.float64) / BOX
        gd = tier1d = T.tier1_growth(z).d1 / g100.d1
        amp = mode_amplitudes(gpos, q)
        ratio = [amp[k] / (amp0[k] * gd) for k in ("1", "1.4", "2", "2.5")]
        row = {"z": z, "sigma32_gpu": T.sigma_ng(gpos, 32), "ratio_gpu": ratio, "nan": bool(np.isnan(g).any())}
        if not args.no_oracle:
            opos = orc[1.0 / (1.0 + z)][0]
            dd = gpos - opos
            dd -= np.round(dd)
            row.update(sigma32_orc=T.sigma_ng(opos, 32), max_dx_cells=float(np.abs(dd).max() * 32),
                       rms_dx_cells=float(np.sqrt((dd**2).mean()) * 32),
                       ratio_orc=[mode_amplitudes(opos, q)[k] / (amp0[k] * gd) for k in ("1", "1.4", "2", "2.5")])
        res[z] = row
        print(f"{z:6.2f}  {row['sigma32_gpu']:.5f}     {row.get('sigma32_orc', float('nan')):.5f}     "
              f"{row.get('max_dx_cells', float('nan')):.4f}    {['%.3f' % r for r in ratio]}  "
              f"orc {['%.3f' % r for r in row.get('ratio_orc', [])]}  nan={row['nan']}")
    (out / "validation.json").write_text(json.dumps(res, indent=1, default=float))
    print("out:", out)

    if args.twice:
        snaps2 = asyncio.run(gpu_run(args.targets, pm_only=not args.full))
        same = all(np.array_equal(snaps[k], snaps2[k]) for k in snaps)
        print("TWO-RUN BIT IDENTITY:", same)


if __name__ == "__main__":
    main()
