#!/usr/bin/env python3
"""
visualizer/validate_determinism.py

Engine-level determinism / capture-schedule invariance gate (Phase 2).

One headless Chromium session replays a *capture schedule* of `stepPhysical(z, ..., {settle})` calls
and records, at each milestone redshift, (a) the HUD seed ledger (M_seed, P_debt, DeltaN, N_seeds)
and (b) a bit-exact dump of the particle table plus the seed table.

Schedules
  A  : milestones only, 1 render frame each            (stride-1-like, no settle frames)
  B  : the same schedule in an independent session      (bit-identity gate, 0 % particle divergence)
  C  : dense intermediate frames (--stride 4 emulation: every 4th frame of a 5400-frame path) with
       3 settle frames per call and 4 at milestones      (capture-schedule invariance gate)

Usage:
  python3 visualizer/validate_determinism.py --schedule A --out DIR [--zmax 0]
  python3 visualizer/validate_determinism.py --compare DIR_A DIR_B [DIR_C ...]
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

MILESTONE_Z = [16.0, 3.86, 3.0, 1.0, 0.55, 0.0, rec.Z_14GYR, -0.70, -0.999]
EYE = [0.0, 0.0, 280.0]
LOOK = [0.0, 0.0, 0.0]


def schedule(name: str, zmax_idx: int):
    ms = MILESTONE_Z[: zmax_idx + 1]
    if name in ("A", "B"):
        return [(z, 1, True) for z in ms]
    # C: dense, log-spaced intermediate frames in a, settle 3 (4 on milestones)
    out = []
    a0 = 1.0 / 101.0
    prev = a0
    for z in ms:
        a1 = 1.0 / (1.0 + z)
        n = max(2, int(math.ceil(math.log(a1 / prev) / 0.013)))
        for k in range(1, n):
            a = prev * math.exp(math.log(a1 / prev) * k / n) * 1.0000001  # off-lattice epochs
            out.append((1.0 / a - 1.0, 3, False))
        out.append((z, 4, True))
        prev = a1
    return out


async def run(name: str, out: Path, zmax_idx: int):
    from playwright.async_api import async_playwright

    out.mkdir(parents=True, exist_ok=True)
    srv = rec.start_server()
    sched = schedule(name, zmax_idx)
    ledger = {}
    async with async_playwright() as p:
        browser = await p.chromium.launch_persistent_context(
            user_data_dir=tempfile.mkdtemp(prefix="shbt_det_"),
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
        for js in ("setGlitchEnabled(false)", "setGlitchIntensity(0.0)", "setDarkGlow(0.0)",
                   "setShowObservers(false)", "setViewportMode(0)", "setLensingScale(0.025)"):
            await page.evaluate(f"() => window.__SHBT_ENGINE__.{js}")
        await page.evaluate("(zs) => window.__SHBT_ENGINE__.setPhysicalNodes(zs)", MILESTONE_Z)
        await page.evaluate("() => window.__physReset && window.__physReset()")
        n = 0
        for z, settle, is_ms in sched:
            m = await page.evaluate(
                "([z, pos, look, settle]) => window.__SHBT_ENGINE__.stepPhysical(z, pos, look, {settle})",
                [z, EYE, LOOK, settle],
            )
            n += 1
            if is_ms:
                b64 = await page.evaluate("() => window.__auditReadParticles()")
                arr = np.frombuffer(base64.b64decode(b64), dtype=np.float32).reshape(-1, 8)
                np.save(out / f"particles_{z:+.6f}.npy", arr)
                ledger[f"{z:+.6f}"] = {
                    "seedCount": m.get("seedCount"),
                    "totalMass": m.get("totalMass"),
                    "landauerDebt": m.get("landauerDebt"),
                    "delta_n_bits": m.get("delta_n_bits"),
                    "seed_mass_msun": m.get("seed_mass_msun"),
                    "f_load": m.get("f_load"),
                }
                print(f"[{name}] z={z:+.6f} N_seeds={m.get('seedCount')} M_seed={m.get('totalMass'):.6e} "
                      f"P_debt={m.get('landauerDebt'):.6e} dN={m.get('delta_n_bits'):.6e}  (calls so far {n})", flush=True)
        clock = await page.evaluate("() => window.__SHBT_ENGINE__.physicalClock()")
        print(f"[{name}] physical clock: {clock}  console errors: {errs[:4]}")
        await browser.close()
    (out / "ledger.json").write_text(json.dumps(ledger, indent=1))
    if srv:
        srv.shutdown()


def compare(dirs):
    base = Path(dirs[0])
    lb = json.loads((base / "ledger.json").read_text())
    ok_all = True
    for d in dirs[1:]:
        d = Path(d)
        ld = json.loads((d / "ledger.json").read_text())
        print(f"\n== {base.name} vs {d.name} ==")
        for key in lb:
            if key not in ld:
                continue
            pa = np.load(base / f"particles_{key}.npy")
            pb = np.load(d / f"particles_{key}.npy")
            diff = np.any(pa != pb, axis=1)
            frac = 100.0 * float(diff.mean())
            maxd = float(np.abs(pa[:, :6] - pb[:, :6]).max())
            led_same = lb[key] == ld[key]
            ok = (frac == 0.0) and led_same
            ok_all &= ok
            print(f"z={key}: particle divergence {frac:.4f}% (max |d| {maxd:.3e}); ledger identical: {led_same}"
                  f"{'' if led_same else '  A=' + str(lb[key]) + ' B=' + str(ld[key])}")
    print("\nALL IDENTICAL" if ok_all else "\nMISMATCH")
    return 0 if ok_all else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--schedule", choices=["A", "B", "C"])
    ap.add_argument("--out")
    ap.add_argument("--upto", type=int, default=5, help="last milestone index (0..8): 5 -> z=0")
    ap.add_argument("--compare", nargs="+")
    a = ap.parse_args()
    if a.compare:
        sys.exit(compare(a.compare))
    asyncio.run(run(a.schedule, Path(a.out), a.upto))
