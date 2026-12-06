#!/usr/bin/env python3
"""Render probe: advance the (pm_only) engine to a redshift and screenshot the canvas + HDR stats."""
import argparse, asyncio, sys, tempfile
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import record_simulation_events as rec

async def main(zs, out, size):
    from playwright.async_api import async_playwright
    srv = rec.start_server()
    async with async_playwright() as p:
        b = await p.chromium.launch_persistent_context(user_data_dir=tempfile.mkdtemp(prefix="shbt_probe_"), headless=True,
            args=rec.BROWSER_ARGS, viewport={"width": size[0], "height": size[1]}, **rec.chromium_launch_kwargs())
        page = b.pages[0] if b.pages else await b.new_page()
        await page.add_init_script(rec.AUDIT_INIT_SCRIPT)
        await page.goto(rec.SIMULATION_URL, wait_until="networkidle")
        for fn in ("window.__SHBT_ENGINE__ !== undefined", "window.__particlesLoaded === true", "window.__ENGINE_INITIALIZED__ === true"):
            await page.wait_for_function(f"() => {fn}", timeout=180_000)
        await page.evaluate("() => window.__SHBT_ENGINE__.syncGpu()")
        for js in ("setGlitchEnabled(false)", "setGlitchIntensity(0.0)", "setDarkGlow(0.0)", "setShowObservers(false)", "setViewportMode(0)", "setLensingScale(0.025)", "setPmOnly(true)"):
            await page.evaluate(f"() => window.__SHBT_ENGINE__.{js}")
        await page.evaluate("(zs) => window.__SHBT_ENGINE__.setPhysicalNodes(zs)", zs)
        await page.evaluate("() => window.__physReset && window.__physReset()")
        for z in zs:
            await page.evaluate("([z]) => window.__SHBT_ENGINE__.stepPhysical(z, [0,0,280], [0,0,0], {settle: 3})", [z])
            await page.screenshot(path=str(out / f"probe_z{z:+.3f}.png"))
            print("shot", z, flush=True)
        await b.close()
    if srv: srv.shutdown()

ap = argparse.ArgumentParser(); ap.add_argument("--z", type=float, nargs="+", default=[16.0, 3.0, 1.0]); ap.add_argument("--out", required=True)
a = ap.parse_args(); Path(a.out).mkdir(parents=True, exist_ok=True)
asyncio.run(main(a.z, Path(a.out), (1920, 1080)))
