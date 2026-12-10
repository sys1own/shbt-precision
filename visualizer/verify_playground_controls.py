#!/usr/bin/env python3
"""
Fast End-to-End Interactive Playground, HUD & Telemetry Dock Regression Suite
=============================================================================
Exercises every interactive control, HUD readout, keyboard shortcut, UIIPM
Stinespring projection control, Scientific Telemetry Dock tab, Click-to-Inspect
raycast, Export download, and bounding-box layout check in headless Chromium
with WebGPU/SwiftShader.

Uses deterministic `?capture=1&offline=1` stepping so SwiftShader renders
exact GPU frames at each visual checkpoint without background rAF contention,
completing the entire audit in ~3-5 minutes without touching committed
milestone stills or videos.

Usage:
    python3 visualizer/verify_playground_controls.py
    python3 visualizer/verify_playground_controls.py --save-screenshots /tmp/viz_playground_audit
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import http.server
import json
import os
import shutil
import socketserver
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from playwright.async_api import Page, async_playwright

REPO_ROOT = Path(__file__).resolve().parent.parent

_COMMON_BROWSER_ARGS = [
    "--enable-unsafe-webgpu",
    "--ignore-gpu-blocklist",
    "--disable-http-cache",
    "--disable-gpu-shader-disk-cache",
    "--disable-application-cache",
    "--no-sandbox",
]
if sys.platform.startswith("win"):
    BROWSER_ARGS = _COMMON_BROWSER_ARGS + [
        "--use-angle=d3d11",
        "--disable-dawn-features=use_dxc",
    ]
else:
    BROWSER_ARGS = _COMMON_BROWSER_ARGS + [
        "--enable-features=Vulkan",
        "--use-angle=swiftshader",
        "--use-webgpu-adapter=swiftshader",
        "--disable-vulkan-surface",
    ]


def chromium_launch_kwargs() -> Dict[str, Any]:
    exe = os.getenv("SHBT_CHROMIUM")
    if not exe:
        candidates = sorted(glob.glob("/opt/pw-browsers/chromium-*/chrome-linux*/chrome"))
        if candidates:
            exe = candidates[-1]
        else:
            for path in ("/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser"):
                if Path(path).exists():
                    exe = path
                    break
    return {"executable_path": exe} if exe and Path(exe).exists() else {}


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(REPO_ROOT), **kwargs)

    def log_message(self, format: str, *args: Any) -> None:
        pass


def start_http_server() -> Tuple[socketserver.TCPServer, int]:
    httpd = socketserver.TCPServer(("127.0.0.1", 0), _QuietHandler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, port


async def sync_hud(page: Page) -> Dict[str, Any]:
    """Synchronously flush WASM hud_json into the DOM and Telemetry Dock (<2 ms)."""
    return await page.evaluate("() => window.__SHBT_ENGINE__.refreshHud()")


async def render_frame(page: Page, dt: float = 1.0 / 60.0) -> Dict[str, Any]:
    """Render one deterministic WebGPU frame via capture_frame_rgba and flush HUD."""
    return await page.evaluate("(dt) => window.__SHBT_ENGINE__.stepOffline(dt)", dt)


async def read_canvas_rgb(page: Page, canvas_id: str = "capture-canvas") -> np.ndarray:
    """Read downsampled RGB pixels directly from the 2D capture or dock canvas."""
    data = await page.evaluate(
        """(cid) => {
            const c = document.getElementById(cid);
            if (!c) return null;
            const w = Math.min(c.width, 320);
            const h = Math.min(c.height, 180);
            const tmp = document.createElement('canvas');
            tmp.width = w;
            tmp.height = h;
            const ctx = tmp.getContext('2d');
            ctx.drawImage(c, 0, 0, w, h);
            const px = ctx.getImageData(0, 0, w, h).data;
            return { w, h, data: Array.from(px) };
        }""",
        canvas_id,
    )
    assert data is not None, f"Canvas #{canvas_id} not found"
    arr = np.asarray(data["data"], dtype=np.uint8).reshape((data["h"], data["w"], 4))
    return arr[:, :, :3]


def mean_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))))


def check_no_magenta_nan(rgb: np.ndarray, label: str) -> None:
    mean_lum = float(np.mean(rgb))
    assert mean_lum > 0.2, f"[{label}] Canvas appears completely black (mean_lum={mean_lum:.4f})"
    magenta = (rgb[:, :, 0] > 240) & (rgb[:, :, 1] < 20) & (rgb[:, :, 2] > 240)
    magenta_frac = float(np.mean(magenta))
    assert magenta_frac < 0.005, f"[{label}] Hot-pink shader artifact detected ({magenta_frac:.4%})"


async def assert_no_bad_hud_text(page: Page, ctx_label: str) -> None:
    bad = await page.evaluate(
        """() => {
            const ids = ['hud-telemetry-overlay', 'left-dock', 'phase-banner', 'inspector-popup'];
            const hits = [];
            const re = /\\b(NaN|Infinity|undefined|null)\\b/;
            for (const id of ids) {
                const el = document.getElementById(id);
                if (!el) continue;
                const txt = el.innerText || '';
                const m = txt.match(re);
                if (m) hits.push(`${id}: matched "${m[0]}" in "${txt.slice(0, 120)}"`);
            }
            return hits;
        }"""
    )
    assert not bad, f"[{ctx_label}] Invalid HUD text detected: {bad}"


async def assert_layout_clearance(page: Page, vw: int, vh: int, label: str) -> None:
    boxes = await page.evaluate(
        """() => {
            const ids = ['hud', 'controls', 'left-dock', 'hud-telemetry-overlay', 'phase-banner', 'status'];
            const out = {};
            for (const id of ids) {
                const el = document.getElementById(id);
                if (!el) continue;
                const st = getComputedStyle(el);
                if (st.display === 'none' || st.visibility === 'hidden') continue;
                const r = el.getBoundingClientRect();
                out[id] = { x: r.left, y: r.top, r: r.right, b: r.bottom, w: r.width, h: r.height };
            }
            return out;
        }"""
    )

    def overlaps(a: Dict[str, float], b: Dict[str, float], pad: float = -1.0) -> bool:
        return not (
            a["r"] <= b["x"] + pad
            or b["r"] <= a["x"] + pad
            or a["b"] <= b["y"] + pad
            or b["b"] <= a["y"] + pad
        )

    for eid, b in boxes.items():
        assert b["x"] >= -2 and b["y"] >= -2, f"[{label}] #{eid} clipped top-left: {b}"
        assert b["r"] <= vw + 2 and b["b"] <= vh + 2, f"[{label}] #{eid} clipped bottom-right ({vw}x{vh}): {b}"

    assert not overlaps(boxes["hud"], boxes["controls"]), (
        f"[{label}] #hud overlaps #controls: {boxes['hud']} vs {boxes['controls']}"
    )
    assert not overlaps(boxes["left-dock"], boxes["hud-telemetry-overlay"]), (
        f"[{label}] #left-dock overlaps #hud-telemetry-overlay"
    )
    assert not overlaps(boxes["left-dock"], boxes["phase-banner"]), (
        f"[{label}] #left-dock overlaps #phase-banner: {boxes['left-dock']} vs {boxes['phase-banner']}"
    )
    assert not overlaps(boxes["phase-banner"], boxes["hud-telemetry-overlay"]), (
        f"[{label}] #phase-banner overlaps #hud-telemetry-overlay"
    )


async def maybe_shot(page: Page, shot_dir: Optional[Path], name: str) -> None:
    if shot_dir is not None:
        shot_dir.mkdir(parents=True, exist_ok=True)
        await page.screenshot(path=str(shot_dir / f"{name}.png"))


async def run_audit(shot_dir: Optional[Path]) -> None:
    t_start = time.time()
    httpd, port = start_http_server()
    tmp_profile = tempfile.mkdtemp(prefix="shbt_playground_pw_")
    dl_dir = tempfile.mkdtemp(prefix="shbt_playground_dl_")
    browser_errors: List[str] = []

    try:
        async with async_playwright() as p:
            ctx = await p.chromium.launch_persistent_context(
                user_data_dir=tmp_profile,
                headless=True,
                accept_downloads=True,
                viewport={"width": 1920, "height": 1080},
                args=BROWSER_ARGS,
                **chromium_launch_kwargs(),
            )
            page = ctx.pages[0] if ctx.pages else await ctx.new_page()

            def _on_console(msg) -> None:
                if msg.type == "error":
                    browser_errors.append(f"CONSOLE_ERROR: {msg.text}")
                elif msg.type == "warning" and ("webgpu" in msg.text.lower() or "wgsl" in msg.text.lower()):
                    browser_errors.append(f"WEBGPU_WARN: {msg.text}")

            page.on("console", _on_console)
            page.on("pageerror", lambda e: browser_errors.append(f"PAGEERROR: {e}"))

            url = f"http://127.0.0.1:{port}/visualizer/index.html?capture=1&offline=1"
            print(f"[2.1] Loading {url} at 1920x1080 ...", flush=True)
            await page.goto(url, wait_until="domcontentloaded")
            await page.wait_for_function("() => window.__ENGINE_INITIALIZED__ === true", timeout=45000)

            # ---- 2.1 Boot, Canonical Defaults & HUD Layout Clearance ----
            m0 = await sync_hud(page)
            await assert_no_bad_hud_text(page, "boot_1920x1080")

            theta_txt = (await page.locator("#hud-stinespring-theta-val").inner_text()).strip()
            split_txt = (await page.locator("#hud-stinespring-split-val").inner_text()).strip()
            regime_txt = (await page.locator("#hud-uiipm-regime-val").inner_text()).strip()
            fault_txt = (await page.locator("#hud-uiipm-fault-val").inner_text()).strip()
            status_txt = (await page.locator("#status").inner_text()).strip()
            assert "0.987855" in theta_txt, f"Unexpected startup theta: {theta_txt}"
            assert "10/33 : 23/33" in split_txt, f"Unexpected startup split: {split_txt}"
            assert "Regime II" in regime_txt, f"Unexpected startup regime: {regime_txt}"
            assert "0x00" in fault_txt and "PASS" in fault_txt, f"Unexpected startup fault: {fault_txt}"
            assert "262,144" in status_txt, f"Expected 262,144 particles in status, got: {status_txt}"
            assert m0["particles"] == 262144
            assert not await page.locator("#toggle-glow").is_checked(), "Dark glow must default OFF"
            assert not await page.locator("#glitch-toggle").is_checked(), "Seed glitch must default OFF"

            await assert_layout_clearance(page, 1920, 1080, "1920x1080_default")

            # Jump to populated cosmic-web epoch z = 0.0 and render canonical Frame #1
            await page.evaluate("() => window.__SHBT_ENGINE__.setRedshift(0.0)")
            await render_frame(page, 1.0 / 60.0)
            rgb_z0 = await read_canvas_rgb(page)
            check_no_magenta_nan(rgb_z0, "canonical_z0")
            await assert_no_bad_hud_text(page, "canonical_z0")
            await maybe_shot(page, shot_dir, "01_canonical_z0")

            # Compact 1280x720 layout clearance check
            await page.set_viewport_size({"width": 1280, "height": 720})
            await page.wait_for_timeout(100)
            await assert_layout_clearance(page, 1280, 720, "1280x720_default")
            await maybe_shot(page, shot_dir, "08_layout_1280x720")
            await page.set_viewport_size({"width": 1920, "height": 1080})
            await page.wait_for_timeout(100)

            # H key: HUD hide & restore
            await page.keyboard.press("h")
            await page.wait_for_timeout(80)
            assert not await page.locator("#hud").is_visible(), "H key did not hide #hud"
            assert not await page.locator("#hud-telemetry-overlay").is_visible(), "H key did not hide #hud-telemetry-overlay"
            await page.keyboard.press("h")
            await page.wait_for_timeout(80)
            assert await page.locator("#hud").is_visible(), "Second H key did not restore #hud"
            assert await page.locator("#hud-telemetry-overlay").is_visible(), "Second H key did not restore #hud-telemetry-overlay"
            print(f"[2.1] PASS ({time.time()-t_start:.1f}s): Boot, canonical defaults, 1920x1080 & 1280x720 clearance, H toggle", flush=True)

            # ---- 2.2 Playback, Timeline Scrub, Speed & Camera Controls ----
            print("[2.2] Auditing playback, timeline scrub, speed & camera orbit/zoom ...", flush=True)
            # Play/Pause button toggles engine playing state
            await page.locator("#play").click()
            m_pause = await sync_hud(page)
            assert m_pause["playing"] is False, "Clicking #play did not pause engine"
            await page.locator("button.speed[data-s='100']").click()
            await page.locator("#play").click()
            m_play = await sync_hud(page)
            assert m_play["playing"] is True and abs(m_play["speed"] - 100.0) < 1e-3, f"Play/speed failed: {m_play}"
            await page.locator("button.speed[data-s='1']").click()

            # Epoch jumps (early z>10, cosmic-web z~0, late de Sitter z<-0.5)
            await page.locator("#epoch-bar button[data-epoch='seed']").click()
            m_early = await sync_hud(page)
            assert m_early["z"] > 10.0, f"Early epoch jump failed: z={m_early['z']}"

            await page.locator("#epoch-bar button[data-epoch='freeze']").click()
            m_late = await sync_hud(page)
            assert m_late["z"] < -0.5, f"Late de Sitter epoch jump failed: z={m_late['z']}"

            # Return to z = 0.0 (paused) for visual diffs
            await page.evaluate("() => window.__SHBT_ENGINE__.setRedshift(0.0)")
            await sync_hud(page)

            # Camera orbit (pointer drag) + wheel zoom -> Frame #2
            await page.mouse.move(960, 540)
            await page.mouse.down()
            await page.mouse.move(1180, 420, steps=6)
            await page.mouse.up()
            await page.mouse.wheel(0, -360)
            await render_frame(page, 1.0 / 60.0)
            rgb_orbit = await read_canvas_rgb(page)
            check_no_magenta_nan(rgb_orbit, "camera_orbit_zoom")
            diff_orbit = mean_abs_diff(rgb_z0, rgb_orbit)
            assert diff_orbit > 0.3, f"Camera orbit/zoom produced negligible pixel diff ({diff_orbit:.4f})"

            # Reset camera via double-click
            await page.mouse.dblclick(960, 540)
            print(f"[2.2] PASS ({time.time()-t_start:.1f}s): Playback, scrub/epochs, speed, camera orbit+zoom (diff={diff_orbit:.2f})", flush=True)

            # ---- 2.3 Channel, Gravitational Optics & Visual FX Controls ----
            print("[2.3] Auditing channels, gravitational optics, keybindings & NaN safety ...", flush=True)
            # Lensing [L], [ and ] keybindings + bidirectional slider sync
            await page.keyboard.press("l")
            assert not await page.locator("#toggle-lensing").is_checked(), "L key did not toggle lensing off"
            await page.keyboard.press("l")
            assert await page.locator("#toggle-lensing").is_checked(), "L key did not toggle lensing on"
            await page.keyboard.press("]")
            await page.keyboard.press("]")
            s_val = float(await page.locator("#slider-strength").input_value())
            ls_val = float(await page.locator("#slider-ls").input_value())
            assert abs(s_val - ls_val) < 1e-3 and s_val > 0.15, f"Lensing ] key / slider-ls desync: {s_val} vs {ls_val}"
            await page.keyboard.press("[")
            await page.locator("#slider-strength").fill("0.025")
            await page.locator("#slider-strength").dispatch_event("input")
            await page.evaluate("() => document.activeElement && document.activeElement.blur()")

            # Chromatic dispersion - and = keybindings + sync
            await page.keyboard.press("=")
            d_val = float(await page.locator("#slider-dispersion").input_value())
            cd_val = float(await page.locator("#slider-cd").input_value())
            assert abs(d_val - 0.30) < 1e-3 and abs(cd_val - 0.30) < 1e-3, f"Dispersion = sync failed: {d_val}, {cd_val}"
            await page.keyboard.press("-")

            # Doppler [D]
            await page.keyboard.press("d")
            assert not await page.locator("#toggle-doppler").is_checked(), "D key did not toggle Doppler off"
            await page.keyboard.press("d")
            assert await page.locator("#toggle-doppler").is_checked(), "D key did not toggle Doppler on"

            # Dark Glow [G] (must bump default 0.0 -> 0.50 and produce visible pixel diff) -> Frame #3
            await page.keyboard.press("g")
            assert await page.locator("#toggle-glow").is_checked(), "G key did not check #toggle-glow"
            glow_v = float(await page.locator("#slider-dark-glow").input_value())
            assert glow_v >= 0.45, f"G key failed to bump dark glow from 0.0 (got {glow_v})"
            await render_frame(page, 1.0 / 60.0)
            rgb_glow = await read_canvas_rgb(page)
            check_no_magenta_nan(rgb_glow, "dark_glow_on")
            diff_glow = mean_abs_diff(rgb_z0, rgb_glow)
            assert diff_glow > 0.15, f"Dark glow ON produced negligible pixel diff ({diff_glow:.4f})"
            await page.keyboard.press("g")
            await page.locator("#slider-dark-glow").fill("0.0")
            await page.locator("#slider-dark-glow").dispatch_event("input")

            # Channel A & B toggles + Seed Glitch toggle
            await page.locator("#ch-a").uncheck()
            await page.locator("#ch-a").check()
            await page.locator("#ch-b").uncheck()
            await page.locator("#ch-b").check()

            await page.locator("#glitch-toggle").check()
            assert (await sync_hud(page))["glitchEnabled"] is True, "Seed glitch did not enable"
            await page.locator("#glitch-toggle").uncheck()
            assert (await sync_hud(page))["glitchEnabled"] is False, "Seed glitch did not disable"

            # NaN / Inf / out-of-range WASM FFI safety
            await page.evaluate(
                """() => {
                    const e = window.__SHBT_ENGINE__;
                    e.setStinespringTheta(NaN);
                    e.setStinespringTheta(Infinity);
                    e.setLensingScale(NaN);
                    e.setDarkGlow(Infinity);
                    e.setGlitchIntensity(NaN);
                    e.setRedshift(NaN);
                }"""
            )
            await sync_hud(page)
            await assert_no_bad_hud_text(page, "post_nan_ffi")
            print(f"[2.3] PASS ({time.time()-t_start:.1f}s): Channels, optics, keybindings, dark glow (diff={diff_glow:.2f}), glitch & NaN FFI safety", flush=True)

            # ---- 2.4 UIIPM Stinespring Projection Controls & Invariance ----
            print("[2.4] Auditing UIIPM Pure-Dark Lock, theta slider, regime selector & audit summary ...", flush=True)
            await page.locator("#uiipm-controls summary").click()
            r_adm_before = await page.locator("#hud-observers").inner_text()
            r_ent_before = await page.locator("#hud-rentropy").inner_text()

            # Enable Pure-Dark Lock -> Frame #4
            await page.locator("#pure-dark-lock").check()
            await render_frame(page, 1.0 / 60.0)
            assert "1.570796" in await page.locator("#hud-stinespring-theta-val").inner_text()
            assert "0 : 1" in await page.locator("#hud-stinespring-split-val").inner_text()
            assert (await page.locator("#hud-uiipm-pvis-val").inner_text()).strip() == "0 W"
            assert await page.locator("#hud-observers").inner_text() == r_adm_before, "R_adm drifted under Pure-Dark Lock"
            assert await page.locator("#hud-rentropy").inner_text() == r_ent_before, "R_entropy drifted under Pure-Dark Lock"
            rgb_dark = await read_canvas_rgb(page)
            check_no_magenta_nan(rgb_dark, "pure_dark_lock")
            diff_dark = mean_abs_diff(rgb_z0, rgb_dark)
            assert diff_dark > 1.0, f"Pure-Dark Lock produced insufficient visual diff ({diff_dark:.4f})"
            await maybe_shot(page, shot_dir, "02_pure_dark_lock")

            # Disable Pure-Dark Lock -> exact restoration
            await page.locator("#pure-dark-lock").uncheck()
            await sync_hud(page)
            assert "0.987855" in await page.locator("#hud-stinespring-theta-val").inner_text()
            assert "10/33 : 23/33" in await page.locator("#hud-stinespring-split-val").inner_text()

            # Sweep #slider-theta
            for th in ("0.0", "0.5", "0.987855", "1.570796", "0.987855"):
                await page.locator("#slider-theta").fill(th)
                await page.locator("#slider-theta").dispatch_event("input")
                await sync_hud(page)
            assert await page.locator("#hud-observers").inner_text() == r_adm_before
            assert await page.locator("#hud-rentropy").inner_text() == r_ent_before

            # Regime selector II -> I -> II
            await page.locator("#select-regime").select_option("1")
            await sync_hud(page)
            assert "Regime I" in await page.locator("#hud-uiipm-regime-val").inner_text()
            await page.locator("#select-regime").select_option("0")
            await sync_hud(page)
            assert "Regime II" in await page.locator("#hud-uiipm-regime-val").inner_text()
            await page.evaluate("() => document.activeElement && document.activeElement.blur()")

            # projectionAuditSummary() schema & exact values
            audit = await page.evaluate("() => window.__SHBT_ENGINE__.projectionAuditSummary()")
            assert audit["conductor_modulus"] == 362670, f"Bad conductor_modulus: {audit}"
            assert audit["primary_modulus"] == 2901360, f"Bad primary_modulus: {audit}"
            assert audit["kappa_kz"] == 320, f"Bad kappa_kz: {audit}"
            assert abs(audit["tau_kz_as"] - 17.01) < 1e-6, f"Bad tau_kz_as: {audit}"
            assert audit["c_local_bits"] == 6, f"Bad c_local_bits: {audit}"
            assert abs(audit["phi_mera_threshold_bits"] - 64.0) < 1e-6, f"Bad phi_mera: {audit}"
            assert audit["fault_mask"] == 0, f"Bad fault_mask: {audit}"
            print(f"[2.4] PASS ({time.time()-t_start:.1f}s): UIIPM Pure-Dark Lock (diff={diff_dark:.2f}), theta sweep, Regime I/II, audit summary", flush=True)

            # ---- 2.5 Scientific Telemetry Dock — Every Tab ----
            print("[2.5] Auditing Scientific Telemetry Dock & all 8 tabs ...", flush=True)
            await page.keyboard.press("p")
            await sync_hud(page)
            assert await page.locator("#telemetry-dock-canvas").is_visible(), "First P press did not open Telemetry Dock"
            dock_box = await page.locator("#telemetry-dock-canvas").bounding_box()
            assert dock_box is not None and dock_box["width"] >= 300 and dock_box["height"] >= 400

            tab_count = await page.evaluate("() => window.__telemetryDock.tabs.length")
            assert tab_count == 8, f"Expected 8 dock tabs, found {tab_count}"
            for i in range(tab_count):
                css_x = dock_box["x"] + ((20 + (i + 0.5) * (600 / tab_count)) * dock_box["width"] / 640.0)
                css_y = dock_box["y"] + (50.0 * dock_box["height"] / 960.0)
                await page.mouse.click(css_x, css_y)
                await sync_hud(page)
                active_i = await page.evaluate("() => window.__telemetryDock.activeTab")
                assert active_i == i, f"Clicking dock tab {i} did not activate it (active={active_i})"
                dock_rgb = await read_canvas_rgb(page, "telemetry-dock-canvas")
                std_val = float(np.std(dock_rgb))
                assert std_val > 5.0, f"Dock tab {i} rendered blank/uniform canvas (std={std_val:.2f})"
                if i == 1:
                    await maybe_shot(page, shot_dir, "03_dock_pmk")
                elif i == 7:
                    rgb_uiipm_a = dock_rgb.copy()
                    await page.locator("#pure-dark-lock").check()
                    await page.locator("#select-regime").select_option("1")
                    await sync_hud(page)
                    rgb_uiipm_b = await read_canvas_rgb(page, "telemetry-dock-canvas")
                    assert mean_abs_diff(rgb_uiipm_a, rgb_uiipm_b) > 0.2, "UIIPM dock tab did not update dynamically"
                    await maybe_shot(page, shot_dir, "04_dock_uiipm")
                    await page.locator("#pure-dark-lock").uncheck()
                    await page.locator("#select-regime").select_option("0")
                    await sync_hud(page)
                    await page.evaluate("() => document.activeElement && document.activeElement.blur()")

            await page.keyboard.press("p")
            await page.wait_for_timeout(80)
            assert not await page.locator("#telemetry-dock-canvas").is_visible(), "Second P press did not dismiss dock"
            print(f"[2.5] PASS ({time.time()-t_start:.1f}s): Telemetry Dock opened on 1st P, all {tab_count} tabs rendered & UIIPM live-updated", flush=True)

            # ---- 2.6 Interactive Research Modes, Click-to-Inspect & Data Export ----
            print("[2.6] Auditing research modes (W, C, S, R, M, V), Click-to-Inspect & Export ...", flush=True)

            # W: Render Mode cycling -> WHIM Volumetric (Frame #5) & Cosmic Web Topology (Frame #6)
            await page.keyboard.press("w")
            assert (await render_frame(page, 1.0 / 60.0))["renderMode"] == 1
            rgb_whim = await read_canvas_rgb(page)
            check_no_magenta_nan(rgb_whim, "render_mode_whim")
            assert mean_abs_diff(rgb_z0, rgb_whim) > 0.5, "W -> WHIM Volumetric produced no visual diff"
            await maybe_shot(page, shot_dir, "05_mode_whim")

            await page.keyboard.press("w")
            assert (await render_frame(page, 1.0 / 60.0))["renderMode"] == 2
            rgb_topo = await read_canvas_rgb(page)
            check_no_magenta_nan(rgb_topo, "render_mode_topology")
            assert mean_abs_diff(rgb_whim, rgb_topo) > 0.5, "W -> Cosmic Web Topology produced no visual diff"

            await page.keyboard.press("w")
            assert (await sync_hud(page))["renderMode"] == 0

            # C: CausalPoint Lifecycle Billboarding on/off
            await page.keyboard.press("c")
            assert (await sync_hud(page))["showObservers"] is True
            await page.keyboard.press("c")
            assert (await sync_hud(page))["showObservers"] is False

            # S: 2D Slab Tomography Slicer on/off -> Frame #7
            await page.keyboard.press("s")
            assert (await render_frame(page, 1.0 / 60.0))["slabActive"] is True
            rgb_slab = await read_canvas_rgb(page)
            check_no_magenta_nan(rgb_slab, "slab_tomography")
            assert mean_abs_diff(rgb_z0, rgb_slab) > 0.5, "S -> 2D Slab Slicer produced no visual diff"
            await maybe_shot(page, shot_dir, "06_slab_tomography")
            await page.keyboard.press("s")
            assert (await sync_hud(page))["slabActive"] is False

            # R: Coordinate Representation (Real -> RSD -> 2LPT -> Real) -> Frame #8
            await page.keyboard.press("r")
            assert (await render_frame(page, 1.0 / 60.0))["rsdMode"] == 1
            rgb_rsd = await read_canvas_rgb(page)
            check_no_magenta_nan(rgb_rsd, "rsd_mode")
            assert mean_abs_diff(rgb_z0, rgb_rsd) > 0.05, "R -> RSD mode produced no visual diff"
            await page.keyboard.press("r")
            assert (await sync_hud(page))["rsdMode"] == 2
            await page.keyboard.press("r")
            assert (await sync_hud(page))["rsdMode"] == 0

            # M: BAO Sound Horizon Caliper on/off
            await page.keyboard.press("m")
            await page.wait_for_timeout(80)
            assert await page.locator("#bao-caliper-overlay").is_visible(), "M key did not show BAO Caliper overlay"
            assert "147.5" in await page.locator("#bao-caliper-label").inner_text()
            await page.keyboard.press("m")
            await page.wait_for_timeout(80)
            assert not await page.locator("#bao-caliper-overlay").is_visible(), "Second M press did not dismiss BAO Caliper"

            # V: Split-Screen SHBT vs LCDM on/off -> Frame #9
            await page.keyboard.press("v")
            assert (await render_frame(page, 1.0 / 60.0))["splitLcdm"] is True
            assert await page.locator("#split-lcdm-overlay").is_visible(), "V key did not show split-screen labels"
            rgb_split = await read_canvas_rgb(page)
            check_no_magenta_nan(rgb_split, "split_lcdm")
            assert mean_abs_diff(rgb_z0, rgb_split) > 1.0, "V -> Split-Screen SHBT vs LCDM produced no visual diff"
            await maybe_shot(page, shot_dir, "07_split_shbt_lcdm")
            await page.keyboard.press("v")
            assert (await sync_hud(page))["splitLcdm"] is False
            assert not await page.locator("#split-lcdm-overlay").is_visible()

            # Click-to-Inspect at multiple canvas coordinates (center + off-center)
            for cx, cy in ((960, 540), (820, 460), (1100, 620)):
                await page.mouse.click(cx, cy)
                await page.wait_for_timeout(80)
                assert await page.locator("#inspector-popup").is_visible(), f"Inspector popup did not open at ({cx},{cy})"
                insp_txt = await page.locator("#inspector-body").inner_text()
                assert "Pos:" in insp_txt and "T:" in insp_txt and "Pdebt:" in insp_txt, f"Incomplete inspector text: {insp_txt}"
                await assert_no_bad_hud_text(page, f"inspector_{cx}_{cy}")
            await maybe_shot(page, shot_dir, "09_click_to_inspect")
            await page.locator("#inspector-close").click()
            await page.wait_for_timeout(80)
            assert not await page.locator("#inspector-popup").is_visible(), "Inspector popup did not dismiss"

            # Export [E] download verification
            async with page.expect_download(timeout=10000) as dl_info:
                await page.keyboard.press("e")
            download = await dl_info.value
            dl_path = Path(dl_dir) / download.suggested_filename
            await download.save_as(str(dl_path))
            raw_json = dl_path.read_text(encoding="utf-8")
            assert len(raw_json) > 200, f"Exported JSON unexpectedly small ({len(raw_json)} B)"
            assert "NaN" not in raw_json and "Infinity" not in raw_json, "Exported JSON contains NaN/Infinity"
            payload = json.loads(raw_json)
            for key in ("timestamp", "metrics", "researchTools", "data"):
                assert key in payload, f"Export payload missing key '{key}'"
            assert "powerSpectrum" in payload["data"] and len(payload["data"]["powerSpectrum"]) == 256
            assert "twebFractions" in payload["data"] and len(payload["data"]["twebFractions"]) == 4

            # WASM linear memory ceiling check (< 256 MB)
            wasm_bytes = await page.evaluate("() => window.__SHBT_ENGINE__.wasmMemory()")
            wasm_mb = wasm_bytes / (1024 * 1024)
            assert 0 < wasm_bytes < 256 * 1024 * 1024, f"WASM linear memory out of bounds: {wasm_mb:.2f} MB"

            print(
                f"[2.6] PASS ({time.time()-t_start:.1f}s): W/C/S/R/M/V modes, Click-to-Inspect, "
                f"Export ({len(raw_json)} B), WASM mem={wasm_mb:.2f} MB",
                flush=True,
            )
            await ctx.close()
    finally:
        httpd.shutdown()
        shutil.rmtree(tmp_profile, ignore_errors=True)
        shutil.rmtree(dl_dir, ignore_errors=True)

    assert not browser_errors, "Browser/WebGPU errors recorded:\n" + "\n".join(browser_errors)
    print(f"[SUCCESS] All interactive playground controls, HUD readouts, UIIPM, Telemetry Dock & research modes verified in {time.time()-t_start:.1f}s with ZERO errors!", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify all SHBT WebGPU visualizer interactive controls & HUD.")
    parser.add_argument(
        "--save-screenshots",
        type=Path,
        default=None,
        help="Optional directory to save visual inspection PNGs (caller is responsible for cleanup).",
    )
    args = parser.parse_args()
    asyncio.run(run_audit(args.save_screenshots))


if __name__ == "__main__":
    main()
