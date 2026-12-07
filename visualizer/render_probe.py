#!/usr/bin/env python3
"""Render probe: advance the (pm_only) engine to a redshift and screenshot the canvas + HDR stats."""
import argparse, asyncio, sys, tempfile
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import record_simulation_events as rec

ABL = []

async def main(zs, out, size, static=False, ablate=None, gbuf=False, full=False):
    from playwright.async_api import async_playwright
    srv = rec.start_server()
    async with async_playwright() as p:
        b = await p.chromium.launch_persistent_context(user_data_dir=tempfile.mkdtemp(prefix="shbt_probe_"), headless=True,
            args=rec.BROWSER_ARGS, viewport={"width": size[0], "height": size[1]}, **rec.chromium_launch_kwargs())
        page = b.pages[0] if b.pages else await b.new_page()
        await page.add_init_script(rec.AUDIT_INIT_SCRIPT)
        page.on("console", lambda m: print("[console]", m.type, m.text[:300]) if m.type in ("error","warning") else None)
        page.on("pageerror", lambda e: print("[pageerror]", e))
        await page.goto(rec.SIMULATION_URL, wait_until="networkidle")
        for fn in ("window.__SHBT_ENGINE__ !== undefined", "window.__particlesLoaded === true", "window.__ENGINE_INITIALIZED__ === true"):
            await page.wait_for_function(f"() => {fn}", timeout=180_000)
        await page.evaluate("() => window.__SHBT_ENGINE__.syncGpu()")
        for js in ("setGlitchEnabled(false)", "setGlitchIntensity(0.0)", "setDarkGlow(0.0)", "setShowObservers(false)", "setViewportMode(0)", "setLensingScale(0.025)", f"setPmOnly({'false' if full else 'true'})"):
            await page.evaluate(f"() => window.__SHBT_ENGINE__.{js}")
        await page.evaluate("(zs) => window.__SHBT_ENGINE__.setPhysicalNodes(zs)", zs)
        await page.evaluate("() => window.__physReset && window.__physReset()")
        for z in zs:
            fn = "renderOnly" if static else "stepPhysical"
            arg = "3" if static else "{settle: 3}"
            await page.evaluate(f"([z]) => window.__SHBT_ENGINE__.{fn}(z, [0,0,280], [0,0,0], {arg})", [z])
            await page.screenshot(path=str(out / f"probe_z{z:+.3f}.png"))
            print("shot", z, flush=True)
            if gbuf:
                import base64, numpy as np
                for label in ("visible_tex", "distortion_tex"):
                    r = await page.evaluate("(l) => window.__auditReadTexture(l)", label)
                    arr = np.frombuffer(base64.b64decode(r["b64"]), dtype=np.float16).reshape(r["h"], r["w"], 4).astype(np.float32)
                    np.save(out / f"{label}_z{z:+.3f}.npy", arr)
                print("gbuf", z, arr.shape, flush=True)
            b64 = await page.evaluate("""async () => {
              const dev = window.__auditDev, src = window.__auditBufs["ParticleBuffer_Ping"];
              const n = 262144, stride = 64;
              const stage = dev.createBuffer({ size: n * stride, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
              const enc = dev.createCommandEncoder(); enc.copyBufferToBuffer(src, 0, stage, 0, n * stride);
              dev.queue.submit([enc.finish()]); await stage.mapAsync(GPUMapMode.READ);
              const f = new Float32Array(stage.getMappedRange().slice(0));
              const out = new Float32Array(n * 4);
              for (let i = 0; i < n; i++) { const o = i * 16; out[i*4]=f[o]; out[i*4+1]=f[o+1]; out[i*4+2]=f[o+2]; out[i*4+3]=f[o+14]; }
              stage.destroy(); let bin = ""; const bytes = new Uint8Array(out.buffer);
              for (let i = 0; i < bytes.length; i += 32768) bin += String.fromCharCode.apply(null, bytes.subarray(i, i + 32768));
              return btoa(bin); }""")
            import base64, numpy as np
            np.save(out / f"posrho_z{z:+.3f}.npy", np.frombuffer(base64.b64decode(b64), dtype=np.float32).reshape(-1, 4))
            if ablate and not static:
                for name, js in ablate:
                    await page.evaluate(js)
                    await page.evaluate("([z]) => window.__SHBT_ENGINE__.renderOnly(z, [0,0,280], [0,0,0], 3)", [z])
                    await page.screenshot(path=str(out / f"probe_z{z:+.3f}_{name}.png"))
                    print("ablation", name, flush=True)
        await b.close()
    if srv: srv.shutdown()

ap = argparse.ArgumentParser(); ap.add_argument("--z", type=float, nargs="+", default=[16.0, 3.0, 1.0]); ap.add_argument("--out", required=True); ap.add_argument("--ablate", action="store_true"); ap.add_argument("--gbuf", action="store_true"); ap.add_argument("--full", action="store_true"); ap.add_argument("--static", action="store_true", help="render the IC lattice at z without evolving")
a = ap.parse_args(); Path(a.out).mkdir(parents=True, exist_ok=True)
asyncio.run(main(a.z, Path(a.out), (1920, 1080), a.static, ABL if a.ablate else None, a.gbuf, a.full))
