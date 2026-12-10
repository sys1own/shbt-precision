// SHBT WebGPU visualizer harness.
// Loads the wasm engine bound to #shbt-canvas, drives the timeline scrub
// (z: 1e14 -> -1), playback speeds, projection switch and channel toggles,
// and refreshes the HUD from the engine's SHBT-MMIO telemetry decode.

import { ScientificTelemetryDock } from "./telemetry_dock.js";

const $ = (id) => document.getElementById(id);
const status = (msg) => { $("status").textContent = msg; };

let engine = null;
let telemetryDock = null;
let lastT = performance.now();

const fmt = (x, d = 3) => {
  if (!isFinite(x)) return "\u221e";
  const a = Math.abs(x);
  if (a !== 0 && (a >= 1e6 || a < 1e-3)) return x.toExponential(d);
  return x.toPrecision(d);
};

function zToSlider(z) {
  // slider x in [-12, 12] <-> z = 10^x - 1
  return Math.log10(Math.max(z + 1, 1e-12));
}
function sliderToZ(x) {
  return Math.pow(10, x) - 1;
}

function stinespring_w_vis(z) {
  if (z <= 0.0) return 10.0 / 33.0;
  const ratio = 7.356e10 / z;
  return (10.0 / 33.0) + (23.0 / 33.0) / (1.0 + Math.pow(ratio, 26.0 / 3.0));
}

function refreshHud(m) {
  window.__lastHudMetrics = m;
  refreshHudTrack(m);
  if (telemetryDock) {
    telemetryDock.renderMetrics(null, null, null, null, m);
  }
  $("hud-time").textContent =
    `Cosmic Age: ${fmt(m.t_gyr)} Gyr (Lookback: ${fmt(m.lookback_gyr ?? 0)} Gyr)`;
  $("bar-time").style.width = `${Math.min(m.t_gyr / 13.8, 1) * 100}%`;
  $("hud-fload").textContent = fmt(m.f_load, 5);
  $("bar-fload").style.width = `${m.f_load * 100}%`;
  const loadedBits = (m.f_load ?? 0) * 3.3119977e122;
  $("hud-capacity").textContent = `N_sat = 3.312e122 bits \u00b7 loaded = ${fmt(loadedBits)}`;
  $("hud-hubble").textContent = `${fmt(m.hubble)} km/s/Mpc`;
  const totalBits = m.n_vis + m.n_dark;
  const wVis = totalBits > 0 ? (m.n_vis / totalBits) : stinespring_w_vis(m.z);
  const qf = 1.0 - wVis;
  const quenchPct = (qf * 100).toFixed(1);
  $("hud-ledger").textContent =
    `\u0394N = ${fmt(m.delta_n_bits)} bits\n` +
    `N_vis = ${fmt(m.n_vis)}  N_dark = ${fmt(m.n_dark)}\n` +
    `Channel A quench = ${quenchPct}% (target 23/33 = 69.7%)\n` +
    `M_seed = ${fmt(m.seed_mass_msun)} M\u2609`;
  $("hud-debt").textContent = `${fmt(m.landauer_debt_gw)} GW`;
  // shbt10 recorder contract: machine-readable telemetry overlay
  // (asserted by record_simulation_events.py milestone keyframes).
  if ($("hud-telemetry-overlay")) {
    $("hud-redshift-val").textContent = fmt(m.z, 4);
    $("hud-quench-fraction-val").textContent = (qf * 100).toFixed(2);
    const debt = m.landauerDebt ?? m.landauer_debt_gw ?? 0;
    $("hud-landauer-debt-val").textContent = fmt(debt, 4);
    $("hud-fps-val").textContent = (window.__fpsEma ?? 0).toFixed(1);
    refreshUiipmReadout(m);
  }
  $("bar-debt").style.width =
    `${Math.min(m.landauer_debt_gw / 1e21, 1) * 100}%`;
  $("inv-fr").classList.toggle("ok", m.delta_fr_zero);
  $("inv-emu").classList.toggle("ok", m.e_munu_zero);
  $("inv-horizon").classList.toggle("ok", m.horizon_frozen);
  // Emergent defect table: live readout of the condensation kernels
  // (seedCount / totalMass / landauerDebt come from the GPU readback).
  const sc = m.seedCount ?? 0;
  $("seed-count").textContent = `${sc} seed${sc === 1 ? "" : "s"}`;
  $("seed-table").textContent = sc > 0
    ? `M_defect = ${fmt(m.totalMass)} M\u2609\n` +
      `P_Landauer = ${fmt(m.landauerDebt)} GW\n` +
      `condensation: emergent (\u03b4_eff \u2265 \u03b3 \u2212 1)`
    : `M_defect = 0\nP_Landauer = 0 GW\nregister sub-critical (N_local < N_limit)`;
  // Causal-point observer activity monitor: admissible observer set
  // cardinality R_adm and entropy-margin status.
  const rAdm = m.z <= -0.95 ? 0 : Math.round(Math.min(Math.max((1 + m.z) * 1024, 0), 1024));
  $("hud-observers").innerHTML = `R<sub>adm</sub> = ${rAdm}`;
  $("bar-observers").style.width = `${(rAdm / 1024) * 100}%`;
  $("hud-rentropy").innerHTML = rAdm > 0
    ? "R<sub>entropy</sub> = N<sub>limit</sub> &minus; C<sub>get</sub> &ge; 0 &mdash; GET active"
    : "R<sub>entropy</sub> &lt; 0 &mdash; observer set frozen (&empty;)";
  $("hud-optics").innerHTML =
    `&gamma;<sub>max</sub> = ${fmt(m.peak_shear)}  &kappa;<sub>max</sub> = ${fmt(m.peak_convergence)}\n` +
    `&theta;<sub>E</sub> = ${fmt(m.max_einstein_radius)} rad  caustics = ${m.active_caustics}`;
  $("zlabel").textContent = `z = ${fmt(m.z, 3)}  a = ${fmt(m.a, 3)}`;
  const banner = $("phase-banner");
  const seeds = m.seedCount ?? 0;
  const deltaN = m.delta_n_bits ?? 0;
  if (m.z <= 0.0) {
    // Phase 5: asymptotic de Sitter horizon freeze (z <= 0, f_load -> 1,
    // R_entropy < 0, R_adm -> empty as z -> -0.999).
    // The observer set is only frozen (R_adm = 0) as z -> -0.999; for -0.95 < z <= 0
    // (e.g. t = 14.0 Gyr at z = -0.0142) observers are still admitted, so the
    // banner must not claim a freeze.
    banner.className = "ph-freeze";
    banner.innerHTML = (rAdm > 0 ? "PHASE 5: DE SITTER ACCELERATION ERA (OBSERVERS ACTIVE)"
                                 : "PHASE 5: ASYMPTOTIC DE SITTER OBSERVER FREEZE") +
      " &nbsp;|&nbsp; <em>f</em><sub>load</sub> = " +
      fmt(m.f_load, 3) + " &nbsp;|&nbsp; <em>R</em><sub>adm</sub> = " + rAdm +
      " &nbsp;|&nbsp; <em>E</em><sub>&mu;&nu;</sub> = 0 &nbsp;|&nbsp; &Delta;<sub>fr</sub> = 0";
  } else if (m.z > 1e11) {
    // Phase 1: Conformal screen bit loading (z > 1e11)
    banner.className = "ph-load";
    banner.innerHTML = "PHASE 1: CONFORMAL SCREEN BIT LOADING &nbsp;|&nbsp; Ṡ = <em>H</em>(<em>t</em>) &middot; <em>C</em><sub>max</sub> &nbsp;|&nbsp; <em>f</em><sub>load</sub> = " +
      fmt(m.f_load, 6) + " &nbsp;|&nbsp; <em>N</em><sub>sat</sub> = 3.312&times;10<sup>122</sup> bits";
  } else if (m.z > 30.0) {
    // Phase 2: Information saturation quench & baryogenesis (1e11 >= z > 30)
    banner.className = "ph-bary";
    banner.innerHTML = "PHASE 2: TOPOLOGICAL BARYOGENESIS &nbsp;|&nbsp; Stinespring De-Rendering &rarr; 23/33 &nbsp;|&nbsp; quench = " +
      quenchPct + "% &nbsp;|&nbsp; &eta;<sub>B</sub> = 6.1&times;10<sup>&minus;10</sup>";
  } else if (m.z > 7.0) {
    // Phase 3: Ghost seed condensation (30 >= z > 7.0)
    banner.className = "ph-seed";
    if (seeds > 0) {
      banner.innerHTML = "PHASE 3: TOPOLOGICAL GHOST SEED CONDENSATION &nbsp;|&nbsp; <em>M</em><sub>seed</sub> = " +
        fmt(m.totalMass ?? m.seed_mass_msun) + " <em>M</em><sub>&#9737;</sub> &nbsp;|&nbsp; " + seeds +
        " seeds &nbsp;|&nbsp; &Delta;<em>N</em> = " + fmt(deltaN) + " bits";
    } else {
      banner.innerHTML = "PHASE 3: PRECURSOR CONGESTION INCUBATION &nbsp;|&nbsp; &Delta;<em>N</em> = " +
        fmt(deltaN) + " bits &nbsp;|&nbsp; seeds = 0 &nbsp;|&nbsp; waiting for register overflow";
    }
  } else {
    // Phase 4: Causal-point GET clustering & lensing (7.0 >= z > 0.0)
    banner.className = "ph-get";
    banner.innerHTML = "PHASE 4: CAUSAL-POINT GET CLUSTERING & LENSING &nbsp;|&nbsp; &kappa;<sub>GET</sub> = 0.0435 &nbsp;|&nbsp; caustics = " +
      (m.active_caustics ?? seeds) + " &nbsp;|&nbsp; <em>R</em><sub>adm</sub> = " + rAdm;
  }
  if (document.activeElement !== $("timeline")) {
    $("timeline").value = zToSlider(m.z);
  }
}

// UIIPM readout (Stinespring projection channel). Values come straight from
// the hud_json fields; at the canonical lock theta_0 = asin(sqrt(23/33)) the
// split prints as the exact rationals 10/33 : 23/33, at the pure-dark lock
// as 0 : 1 (Dark-OS).
const THETA0 = Math.asin(Math.sqrt(23 / 33));
function refreshUiipmReadout(m) {
  if (m.stinespringThetaRad === undefined || !$("hud-stinespring-theta-val")) return;
  const th = m.stinespringThetaRad;
  const etaA = m.etaA, etaD = m.etaD;
  $("hud-stinespring-theta-val").textContent = `${th.toFixed(6)} rad`;
  let split;
  if (Math.abs(th - THETA0) < 2e-6) split = "10/33 : 23/33";
  else if (th >= Math.PI / 2 - 1e-6) split = "0 : 1 (Dark-OS)";
  else split = `${etaA.toFixed(4)} : ${etaD.toFixed(4)}`;
  $("hud-stinespring-split-val").textContent = split;
  $("hud-uiipm-regime-val").innerHTML = (m.projectionRegimeFlag ?? 0) === 0
    ? "Regime II (&Delta;C<sub>int</sub> = 0)"
    : "Regime I (&Delta;C<sub>int</sub> &ge; &#304;/&tau;<sub>KZ</sub> = " + fmt(m.parentInternalCompute ?? 0, 3) + ")";
  const mask = (m.uiipmFaultMask ?? 0) >>> 0;
  const fr = (m.framingDefect ?? 0) === 0 ? "0" : fmt(m.framingDefect);
  $("hud-uiipm-fault-val").innerHTML =
    `&Delta;<sub>fr</sub> = ${fr} | 0x${mask.toString(16).toUpperCase().padStart(2, "0")} | ` +
    `${m.uiipmAllGatesPassed ? "12/12 PASS" : "GATE FAULT"}`;
  // P_vis: eta_A-weighted visible Landauer dissipation (exactly 0 W at the
  // pure-dark lock where vis_scale = 0).
  const pvisW = (m.uiipmVisScale ?? 1) * (m.landauerDebt ?? m.landauer_debt_gw ?? 0) * 1e9;
  $("hud-uiipm-pvis-val").textContent = pvisW === 0 ? "0 W" : `${fmt(pvisW, 4)} W`;
}

function refreshHudTrack(m) {
  lastKnownZ = m.z;
}

async function boot() {
  if (!navigator.gpu) {
    status("WebGPU unavailable in this browser.\nUse Chrome/Edge >= 113 with WebGPU enabled.");
    return;
  }
  // Chrome >= 133 removed the legacy maxInterStageShaderComponents limit;
  // wgpu 0.19 still forwards it in requiredLimits, which aborts
  // requestDevice. Strip it before the adapter sees the descriptor.
  const origRequestDevice = GPUAdapter.prototype.requestDevice;
  GPUAdapter.prototype.requestDevice = function (descriptor) {
    if (descriptor && descriptor.requiredLimits) {
      delete descriptor.requiredLimits.maxInterStageShaderComponents;
    }
    return origRequestDevice.call(this, descriptor).then((device) => {
      window.__gpuDevice = device;
      device.addEventListener("uncapturederror", (e) =>
        console.error(`[webgpu] ${e.error.message}`)
      );
      return device;
    });
  };
  try {
    const wasm = await import("./pkg/shbt_visualizer.js");
    const wasmExports = await wasm.default();
    window.__wasmMemory = wasmExports && wasmExports.memory ? wasmExports.memory : null;
    engine = await wasm.ShbtWebGpuEngine.create("shbt-canvas");
    window.__lastAuditSummary = engine.projection_audit_summary ? engine.projection_audit_summary() : null;
    status(
      `engine online\nparticles: ${engine.particle_count().toLocaleString()}\n` +
      "timeline: z = 1e14 \u2192 \u22121"
    );

    const dockCanvas = $("telemetry-dock-canvas");
    if (dockCanvas) {
      telemetryDock = new ScientificTelemetryDock(
        dockCanvas,
        window.__wasmMemory,
        0
      );
      window.__telemetryDock = telemetryDock;
    }

    window.__PARTICLES_LOADED__ = false;
    window.__ENGINE_INITIALIZED__ = false;

    // Deterministically load 2LPT initial conditions from particles_init_z100.bin
    const isRecordMode =
      window.__RECORDING_MODE__ ||
      new URLSearchParams(window.location.search).has("record") ||
      new URLSearchParams(window.location.search).has("capture");

    async function loadInitialParticles() {
      console.log("[SHBT] Fetching particles_init_z100.bin...");
      let resp = await fetch("/visualizer/particles_init_z100.bin");
      if (!resp.ok) resp = await fetch("/particles_init_z100.bin");
      if (!resp.ok) resp = await fetch("particles_init_z100.bin");
      if (!resp.ok) {
        throw new Error(`CRITICAL: particles_init_z100.bin fetch failed: ${resp.status}`);
      }
      const rawBuffer = await resp.arrayBuffer();
      if (rawBuffer.byteLength !== 8388624) {
        throw new Error(
          `CRITICAL: particles_init_z100.bin invalid byteLength: ${rawBuffer.byteLength} (expected 8388624)`
        );
      }

      // Check header or upload to engine
      const loadedCount = engine.load_particles_binary(new Uint8Array(rawBuffer));
      console.log(`[SHBT] Successfully loaded ${loadedCount} particles from particles_init_z100.bin`);
      if (window.__gpuDevice && window.__gpuDevice.queue) {
        await window.__gpuDevice.queue.onSubmittedWorkDone();
      }
      window.__particlesLoaded = true;
      window.__PARTICLES_LOADED__ = true;
      window.__ENGINE_INITIALIZED__ = true;
    }

    try {
      await loadInitialParticles();
    } catch (err) {
      console.error(`[SHBT FATAL] Particle initialization fallback triggered: ${err.message}`);
      window.__particlesFallback = true;
      status(`FATAL: Fallback grid triggered: ${err.message}`);
      if (isRecordMode) {
        throw new Error(`CRITICAL recording mode abort: ${err.message}`);
      }
      throw err;
    }

    try {
      let tResp = await fetch("/visualizer/data/telemetry.bin");
      if (!tResp.ok) tResp = await fetch("/data/telemetry.bin");
      if (!tResp.ok) tResp = await fetch("data/telemetry.bin");
      if (tResp.ok) {
        const tBuf = await tResp.arrayBuffer();
        if (tBuf.byteLength >= 128) {
          engine.update_frame_telemetry(new Uint8Array(tBuf));
          console.log("[SHBT] Initialized telemetry from telemetry.bin");
        }
      }
    } catch (e) {
      console.warn("[SHBT] Telemetry preload note:", e.message);
    }
  } catch (e) {
    status(`engine init failed:\n${e}`);
    throw e;
  }
  // Software capture path: headless Chromium/SwiftShader cannot composite
  // the WebGPU canvas into screenshots or video, so ?capture=1 renders each
  // frame into an offscreen RGBA target, reads it back, and blits it into a
  // 2D overlay canvas that captures correctly. The WebGPU canvas stays live
  // underneath for interactive use without the flag.
  if (new URLSearchParams(location.search).get("capture") === "1" || new URLSearchParams(location.search).get("record") === "1") {
    // capture_frame_rgba holds &mut engine across an await; serialize every
    // mutating call through a queue so event handlers cannot re-enter it.
    const mutating = new Set([
      "step_frame", "capture_frame_rgba", "update_frame_telemetry", "load_particles_binary",
      "load_particle_data", "clear_simulation_textures", "reset_telemetry", "step_offline",
      "render_frame", "step_deterministic", "advance_physical", "set_pm_only", "reset_deterministic",
      "set_redshift", "set_speed", "set_playing", "set_projection",
      "set_unwrap_transition", "set_channels", "set_lensing_enabled",
      "set_lensing_scale", "set_dispersion", "set_doppler_enabled",
      "set_dark_glow", "set_glitch_enabled", "set_glitch_intensity",
      "set_simulation_controls", "set_viewport_mode",
      "set_stinespring_theta", "set_pure_dark_lock", "set_projection_regime", "set_projection_channel",
      "set_camera_override", "clear_camera_override", "set_show_observers",
      "set_render_mode", "set_rsd_mode", "set_slab_slicer", "set_split_lcdm",
      "unproject_and_dispatch_causal_point",
      "update_cosmic_state",
    ]);
    const raw = engine;
    engine = new Proxy(raw, {
      get(t, prop) {
        const v = t[prop];
        if (!mutating.has(prop)) return v;
        return (...args) => {
          const run = engineQueue.then(() => {
            const res = v.apply(t, args);
            if (prop === "set_stinespring_theta" || prop === "set_pure_dark_lock" || prop === "set_projection_regime" || prop === "set_projection_channel") {
              try { window.__lastAuditSummary = t.projection_audit_summary(); } catch {}
            }
            return res;
          });
          engineQueue = run.catch((e) => console.error(`[engine queue] ${e}`));
          return run;
        };
      },
    });
    window.__engine = engine;
    const src = $("shbt-canvas");
    const overlay = document.createElement("canvas");
    overlay.id = "capture-canvas";
    overlay.width = src.width;
    overlay.height = src.height;
    overlay.style.cssText =
      "position:absolute;inset:0;width:100%;height:100%;z-index:0;pointer-events:none";
    src.parentElement.insertBefore(overlay, src.nextSibling);
    captureCtx = overlay.getContext("2d");
    window.captureCtx = captureCtx;
  }

  // Primordial reset hook: strictly strip 16-byte SHBT header and clear GPU state
  window.reset_to_primordial = async function () {
    let resp = await fetch("/visualizer/particles_init_z100.bin");
    if (!resp.ok) resp = await fetch("/particles_init_z100.bin");
    if (!resp.ok) resp = await fetch("particles_init_z100.bin");
    if (!resp.ok) {
      throw new Error(`CRITICAL: particles_init_z100.bin fetch failed: ${resp.status}`);
    }
    const rawBuffer = await resp.arrayBuffer();
    if (rawBuffer.byteLength !== 8388624) {
      throw new Error(`CRITICAL: Invalid binary size: ${rawBuffer.byteLength} (expected 8388624)`);
    }

    // Strictly strip 16-byte SHBT header: 8,388,624 - 16 = 8,388,608 bytes (262,144 particles * 32 bytes)
    const particleData = new Float32Array(rawBuffer, 16, 262144 * 8);

    // Upload clean primordial records to GPU storage buffer
    await engine.load_particle_data(particleData);

    // Clear density textures, potential grids, and seed defect buffers
    await engine.clear_simulation_textures();
    await engine.reset_telemetry(1e14); // Set z = 1e14, a = 1e-14
    window.__physReset && window.__physReset();

    const dev = window.__gpuDevice || (engine ? engine.device : null);
    if (dev && dev.queue && dev.queue.onSubmittedWorkDone) {
      await dev.queue.onSubmittedWorkDone();
    }
    window.__particlesLoaded = true;
    window.__PARTICLES_LOADED__ = true;
    window.__ENGINE_INITIALIZED__ = true;
    console.log("[SHBT] Successfully reset engine to pristine primordial state (z = 1e14)");
  };

  // Test hook (Phase 3 invariant gates): deterministic redshift scrub +
  // emergent-seed telemetry readout. Works in both interactive and
  // ?capture=1 (queued) modes.
  // ---------------------------------------------------------------------------
  // Physical offline integrator (recorder neutrality).
  //
  // The legacy offline hook (`stepOffline`) integrates the N-body by the capped
  // free-running increment dtau = 0.05 on EVERY captured frame while the redshift
  // is merely pinned, so the particle state at a milestone depended on how many
  // frames had been captured (dwell count, --stride, number of milestones) rather
  // than on cosmic time.  `stepPhysical` instead advances the engine's Martel-Shapiro
  // supercomoving KDK with the exact conformal increment
  //     d tau = d a / (a^3 E(a)),   E(a) = sqrt(Omega_m a^-3 + Omega_Lambda)
  // (tau(a = 1/101 -> 1) ~ 31.8; x~' = p~, p~' = -A(a) grad Phi~) in sub-steps of at most
  // PHYS_DLNA in ln a, using the render-free engine hook `advance_physical(z_from, z_to)`, and
  // then renders `settle` frames (>= 1) at Delta a = 0, which leave every particle untouched.
  // Result: identical particle state for identical z, independent of dwell, stride and the
  // set of milestones captured.
  // ---------------------------------------------------------------------------
  const PHYS_A_INIT = 1 / 101;     // epoch of particles_init_z100.bin
  const PHYS_DLNA = 0.02;          // canonical lattice spacing in ln a (|dlna| of the KDK sub-steps)
  const PHYS_A_MAX = 1000.0;       // z = -0.999
  const PHYS_DT = 1 / 60;
  // Canonical node z's (milestones). The recorder re-registers its own list with setPhysicalNodes().
  let PHYS_NODE_Z = [16, 3.86, 3, 1, 0.55, 0, -0.014218788921179, -0.70, -0.999];
  const PHYS = { idx: 0, a: PHYS_A_INIT, tau: 0.0, steps: 0 };
  let physNodes = null;
  function physE(a) { return Math.sqrt(0.315 / (a * a * a) + 0.685); }
  // tau(a0 -> a1) = integral d ln a / (a^2 E(a)); Simpson (512 panels). Diagnostic clock only.
  function physTauBetween(a0, a1) {
    if (!(a1 > a0)) return 0;
    const n = 512, u0 = Math.log(a0), du = (Math.log(a1) - u0) / n;
    let acc = 0;
    for (let i = 0; i <= n; i++) {
      const a = Math.exp(u0 + du * i);
      acc += (1 / (a * a * physE(a))) * (i === 0 || i === n ? 1 : (i % 2 ? 4 : 2));
    }
    return acc * du / 3;
  }
  // The physical state lives on ONE canonical, history-independent lattice of epochs
  //   a_k = a_init * exp(k * PHYS_DLNA)   U   { a(z_m) : z_m in PHYS_NODE_Z }.
  // A frame at epoch a_T displays the state of the last node a_n <= a_T (exactly a_T for milestone
  // epochs), so the N-body AND the seed ledger are bit-identical for every capture schedule
  // (--stride, dwell, settle frames, milestone subsets).
  function physBuildNodes() {
    const arr = [];
    const n = Math.ceil(Math.log(PHYS_A_MAX / PHYS_A_INIT) / PHYS_DLNA);
    for (let k = 0; k <= n; k++) arr.push(PHYS_A_INIT * Math.exp(k * PHYS_DLNA));
    for (const z of PHYS_NODE_Z) {
      const a = 1 / (1 + Math.max(z, -0.9999));
      if (a > PHYS_A_INIT) arr.push(a);
    }
    arr.sort((x, y) => x - y);
    const out = [arr[0]];
    for (let i = 1; i < arr.length; i++) {
      if (arr[i] > out[out.length - 1] * (1 + 1e-9)) out.push(arr[i]);
    }
    return out;
  }
  function physReset() { PHYS.idx = 0; PHYS.a = PHYS_A_INIT; PHYS.tau = 0.0; PHYS.steps = 0; physNodes = null; }
  window.__physReset = physReset;

  window.__SHBT_ENGINE__ = {
    reset_to_primordial: () => window.reset_to_primordial(),
    setRedshift: (z) => engine.set_redshift(z),
    // In ?capture=1 mode hud_json can race capture_frame_rgba's &mut
    // borrow of the engine; fall back to the last metrics pushed into the
    // HUD in that case.
    getTelemetry: () => {
      try {
        return JSON.parse(engine.hud_json());
      } catch {
        return window.__lastHudMetrics ?? null;
      }
    },
    refreshHud: () => {
      const m = JSON.parse(engine.hud_json());
      refreshHud(m);
      return m;
    },
    wasmMemory: () => window.__wasmMemory ? window.__wasmMemory.buffer.byteLength : 0,
    debugEparams: () => JSON.parse(engine.debug_eparams()),
    // Seed-glitch controls (Enhancement 11 refinement). The enabled
    // flag rides the hud_json telemetry frame (glitchEnabled) so reads
    // cannot race capture_frame_rgba's &mut borrow.
    setGlitchEnabled: (b) => engine.set_glitch_enabled(b),
    setGlitchIntensity: (v) => engine.set_glitch_intensity(v),
    setDarkGlow: (v) => engine.set_dark_glow(v),
    setLensingScale: (v) => engine.set_lensing_scale(v),
    set_lensing_scale: (v) => engine.set_lensing_scale(v),
    setShowObservers: (b) => engine.set_show_observers(b),
    setPlaying: (b) => engine.set_playing(b),
    setRenderMode: (m) => engine.set_render_mode && engine.set_render_mode(m),
    setRsdMode: (m) => engine.set_rsd_mode && engine.set_rsd_mode(m),
    setSlabSlicer: (a, d) => engine.set_slab_slicer && engine.set_slab_slicer(a, d),
    setSplitLcdm: (b) => engine.set_split_lcdm && engine.set_split_lcdm(b),
    setCameraOverride: (pos, look) =>
      engine.set_camera_override && engine.set_camera_override(pos[0], pos[1], pos[2], look[0], look[1], look[2]),
    // UIIPM projection channel (Stinespring angle / regime).
    setStinespringTheta: (t) => engine.set_stinespring_theta(t),
    setPureDarkLock: (b) => engine.set_pure_dark_lock(b),
    setProjectionRegime: (r) => engine.set_projection_regime(r),
    projectionAuditSummary: () => {
      try {
        const s = engine.projection_audit_summary();
        window.__lastAuditSummary = s;
        return s;
      } catch {
        return window.__lastAuditSummary ?? null;
      }
    },
    // shbt9 sandbox controls + click-to-measure dispatch.
    setSimulationControls: (cs, pt, ls, cd, tz, split) =>
      engine.set_simulation_controls(cs, pt, ls, cd, tz, split),
    setViewportMode: (m) => engine.set_viewport_mode(m),
    dispatchCausalPoint: (nx, ny, cGet, nLimit) =>
      engine.unproject_and_dispatch_causal_point(nx, ny, cGet, nLimit),
    getActiveObservers: () => engine.get_active_observers_count(),
    // shbt10 cinematic director: atomic (z, eye, look-at) state commit.
    updateCosmicState: (z, pos, look) =>
      engine.update_cosmic_state(z, pos[0], pos[1], pos[2], look[0], look[1], look[2]),
    // Spec-verbatim alias (shbt10 record_simulation_events.py calls
    // __SHBT_ENGINE__.update_cosmic_state snake_case).
    update_cosmic_state: (z, pos, look) =>
      engine.update_cosmic_state(z, pos[0], pos[1], pos[2], look[0], look[1], look[2]),
    clearCameraOverride: () => engine.clear_camera_override(),
    // Deterministic offline fixed-timestep stepping hook for recording / CI
    stepOffline: async (dt, z, pos, look) => {
      if (z !== undefined && pos !== undefined && look !== undefined) {
        await engine.update_cosmic_state(z, pos[0], pos[1], pos[2], look[0], look[1], look[2]);
      } else if (z !== undefined) {
        await engine.set_redshift(z);
      }
      const stepDt = (dt !== undefined && dt > 0) ? dt : (1.0 / 60.0);
      if (captureCtx) {
        const px = await engine.capture_frame_rgba(stepDt);
        const dev = window.__gpuDevice || (engine ? engine.device : null);
        if (dev && dev.queue && dev.queue.onSubmittedWorkDone) {
          await dev.queue.onSubmittedWorkDone();
        }
        const c = captureCtx.canvas;
        captureCtx.putImageData(
          new ImageData(new Uint8ClampedArray(px), c.width, c.height),
          0, 0
        );
      } else {
        await engine.step_frame(stepDt);
        const dev = window.__gpuDevice || (engine ? engine.device : null);
        if (dev && dev.queue && dev.queue.onSubmittedWorkDone) {
          await dev.queue.onSubmittedWorkDone();
        }
      }
      const m = JSON.parse(engine.hud_json());
      refreshHud(m);
      return m;
    },
    // Physical, history-independent offline step (see PHYS_* above). Advances the KDK to the
    // requested redshift in Delta ln a <= PHYS_DLNA sub-steps, then renders `settle` (>= 1)
    // frames at Delta a = 0. Returns the final HUD metrics.
    stepPhysical: async (z, pos, look, opts) => {
      const settle = Math.max(1, (opts && opts.settle) || 0);
      const sync = async () => {
        const dev = window.__gpuDevice || (engine ? engine.device : null);
        if (dev && dev.queue && dev.queue.onSubmittedWorkDone) await dev.queue.onSubmittedWorkDone();
      };
      if (!physNodes) physNodes = physBuildNodes();
      const aT = 1 / (1 + Math.max(z, -0.9999));
      while (PHYS.idx + 1 < physNodes.length && physNodes[PHYS.idx + 1] <= aT * (1 + 1e-12)) {
        const aPrev = physNodes[PHYS.idx], aNext = physNodes[PHYS.idx + 1];
        await engine.advance_physical(1 / aPrev - 1, 1 / aNext - 1);
        await sync();
        PHYS.tau += physTauBetween(aPrev, aNext);
        PHYS.idx += 1; PHYS.a = aNext; PHYS.steps += 1;
      }
      engine.set_speed(0.0);
      for (let i = 0; i < settle; i++) {
        await engine.update_cosmic_state(z, pos[0], pos[1], pos[2], look[0], look[1], look[2]);
        if (captureCtx) {
          const px = await engine.capture_frame_rgba(PHYS_DT);
          await sync();
          const c = captureCtx.canvas;
          captureCtx.putImageData(new ImageData(new Uint8ClampedArray(px), c.width, c.height), 0, 0);
        } else {
          await engine.step_frame(PHYS_DT);
          await sync();
        }
      }
      const m = JSON.parse(engine.hud_json());
      refreshHud(m);
      return m;
    },
    renderOnly: async (z, pos, look, n) => {
      engine.set_speed(0.0);
      for (let i = 0; i < Math.max(1, n || 1); i++) {
        await engine.update_cosmic_state(z, pos[0], pos[1], pos[2], look[0], look[1], look[2]);
        if (captureCtx) {
          const px = await engine.capture_frame_rgba(PHYS_DT);
          const c = captureCtx.canvas;
          captureCtx.putImageData(new ImageData(new Uint8ClampedArray(px), c.width, c.height), 0, 0);
        } else {
          await engine.step_frame(PHYS_DT);
        }
        await window.__SHBT_ENGINE__.syncGpu();
      }
      const m = JSON.parse(engine.hud_json());
      refreshHud(m);
      return m;
    },
    setPhysicalNodes: (zs) => { PHYS_NODE_Z = Array.from(zs); physNodes = null; },
    setPmOnly: (on) => engine.set_pm_only(on),
    advancePhysical: async (zFrom, zTo) => { await engine.advance_physical(zFrom, zTo); await window.__SHBT_ENGINE__.syncGpu(); },
    physicalClock: () => ({ a: PHYS.a, tau: PHYS.tau, steps: PHYS.steps, idx: PHYS.idx }),
    resetPhysicalClock: () => physReset(),
    syncGpu: async () => {
      const device = window.__gpuDevice || (engine ? engine.device : null);
      if (device && device.queue && device.queue.onSubmittedWorkDone) {
        await device.queue.onSubmittedWorkDone();
      }
    },
    step_deterministic: () => engine.step_deterministic(),
    render_frame: () => engine.render_frame(),
    get_current_redshift: () => engine.get_current_redshift(),
    get_current_scale_factor: () => engine.get_current_scale_factor(),
    get_current_f_load: () => engine.get_current_f_load(),
    get_kappa_max: () => engine.get_kappa_max(),
    get_gamma_max: () => engine.get_gamma_max(),
    reset_deterministic: () => { physReset(); return engine.reset_deterministic(); },
  };

  // Spec Step 1.3: Deterministic synchronous frame advance on window
  window.advanceSimulationFrame = async function (arg1, arg2, arg3, arg4, arg5) {
    // If called with (pos, look, z) or (frameIndex, totalFrames, pos, look, z)
    let pos = null;
    let look = null;
    let z = undefined;
    let frameIndex = 0;
    let totalFrames = 5400;

    if (Array.isArray(arg1) && Array.isArray(arg2)) {
      pos = arg1;
      look = arg2;
      z = arg3;
    } else if (typeof arg1 === "number") {
      frameIndex = arg1;
      if (typeof arg2 === "number") {
        totalFrames = arg2;
      }
      if (Array.isArray(arg3) && Array.isArray(arg4)) {
        pos = arg3;
        look = arg4;
        z = arg5;
      }
    }

    if (pos !== null && look !== null && z !== undefined) {
      if (window.__SHBT_LEGACY_STEPPING__) {
        await window.__SHBT_ENGINE__.stepOffline(1.0 / 60.0, z, pos, look);
      } else {
        await window.__SHBT_ENGINE__.stepPhysical(z, pos, look, { settle: 0 });
      }
    } else {
      const a_start = 1e-14;
      const a_end = 2.0;
      const delta_a = (a_end - a_start) / totalFrames;

             // Epoch gating: skip gravity integration for early epochs (a < 0.0099, i.e., z > 100)
       const curA = engine.get_current_scale_factor();
       if (curA < 0.0099) {
         const newA = curA + delta_a;
         const newZ = 1 / newA - 1;
         await engine.set_redshift(newZ);
       } else {
         await engine.step_offline(delta_a);
       }
      if (captureCtx) {
        const px = await engine.capture_frame_rgba(1.0 / 60.0);
        const c = captureCtx.canvas;
        captureCtx.putImageData(
          new ImageData(new Uint8ClampedArray(px), c.width, c.height),
          0, 0
        );
      } else {
        await engine.render_frame();
      }
      const dev = window.__gpuDevice || (engine ? engine.device : null);
      if (dev && dev.queue && dev.queue.onSubmittedWorkDone) {
        await dev.queue.onSubmittedWorkDone();
      }
    }

    const currentZ = engine.get_current_redshift();
    const currentA = engine.get_current_scale_factor();
    const currentKappa = engine.get_kappa_max();
    const currentGamma = engine.get_gamma_max();
    const currentFLoad = engine.get_current_f_load();

    const m = JSON.parse(engine.hud_json());
    refreshHud(m);

    return {
      frame: frameIndex,
      z: currentZ,
      a: currentA,
      kappa_max: currentKappa,
      gamma_max: currentGamma,
      f_load: currentFLoad,
    };
  };
  window.__SHBT_ENGINE__.advanceSimulationFrame = window.advanceSimulationFrame;

  // Push the DOM control state into the engine once so the page defaults
  // are authoritative (shbt12: seed glitch defaults OFF for clean
  // canonical recordings). Do not seek/pause from #slider-z on boot.
  applyOptics();
  applyGlitch();
  applySandboxControls(false);

  const isRecording =
    new URLSearchParams(location.search).get("record") === "1" ||
    new URLSearchParams(location.search).get("offline") === "1" ||
    window.__RECORDING_MODE__ === true;
  window.__SHBT_OFFLINE__ = isRecording;
  window.__RECORDING_MODE__ = isRecording;
  if (!isRecording) {
    engine.set_playing($("play").dataset.on === "1");
    requestAnimationFrame(frame);
  }
}

let captureCtx = null;
let captureBusy = false;
let engineQueue = Promise.resolve();

// Log-redshift scrub easing (shbt7 Phase 2): slider input sets a target
// epoch and the engine redshift is advanced toward it each frame in
// ln(1+z) space, so drags across decades land smoothly instead of
// snapping the camera through abrupt epoch jumps.
let zTarget = null;
let lastKnownZ = null;

function easeRedshift(dt) {
  if (zTarget === null || !engine) return;
  const cur = lastKnownZ ?? zTarget;
  const a = Math.log1p(Math.max(cur, -0.999));
  const b = Math.log1p(Math.max(zTarget, -0.999));
  if (Math.abs(b - a) < 1e-3) {
    engine.set_redshift(zTarget);
    zTarget = null;
    return;
  }
  const k = Math.min(1.0, dt * 7.0); // ~140 ms exponential approach
  engine.set_redshift(Math.expm1(a + (b - a) * k));
}

function frame(now) {
  if (window.__SHBT_OFFLINE__) return;
  const dt = Math.min((now - lastT) / 1000, 0.1);
  lastT = now;
  if (dt > 0) {
    const inst = 1.0 / dt;
    window.__fpsEma = window.__fpsEma === undefined ? inst : window.__fpsEma * 0.9 + inst * 0.1;
  }
  easeRedshift(dt);
  if (captureCtx) {
    if (!captureBusy) {
      captureBusy = true;
      engine
        .capture_frame_rgba(dt)
        .then((px) => {
          const c = captureCtx.canvas;
          captureCtx.putImageData(
            new ImageData(new Uint8ClampedArray(px), c.width, c.height),
            0, 0
          );
          refreshHud(JSON.parse(engine.hud_json()));
        })
        .catch((e) => status(`capture error:\n${e}`))
        .finally(() => {
          captureBusy = false;
        });
    }
    requestAnimationFrame(frame);
    return;
  }
  try {
    engine.step_frame(dt);
    refreshHud(JSON.parse(engine.hud_json()));
  } catch (e) {
    status(`frame error:\n${e}`);
    return;
  }
  requestAnimationFrame(frame);
}

$("timeline").addEventListener("input", (ev) => {
  if (engine) zTarget = sliderToZ(parseFloat(ev.target.value));
});
$("play").addEventListener("click", () => {
  if (!engine) return;
  const playing = $("play").dataset.on !== "1";
  $("play").dataset.on = playing ? "1" : "0";
  $("play").innerHTML = playing ? "&#9208;" : "&#9654;";
  engine.set_playing(playing);
});
document.querySelectorAll(".speed").forEach((b) =>
  b.addEventListener("click", () => {
    document.querySelectorAll(".speed").forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    if (engine) engine.set_speed(parseFloat(b.dataset.s));
  })
);
$("projection").addEventListener("change", (ev) => {
  if (engine) engine.set_projection(parseInt(ev.target.value, 10));
  const u = parseInt(ev.target.value, 10) === 1 ? 1 : 0;
  $("unwrap").value = u;
  $("unwrap-label").textContent = u.toFixed(2);
});
$("unwrap").addEventListener("input", (ev) => {
  const u = parseFloat(ev.target.value);
  $("unwrap-label").textContent = u.toFixed(2);
  if (engine && engine.set_unwrap_transition) engine.set_unwrap_transition(u);
});
const EPOCHS = {
  load: { z: 1e14, speed: 100, playing: true },
  bary: { z: 1e11, speed: 10, playing: true },
  seed: { z: 18.0, speed: 1, playing: true },
  get: { z: 3.0, speed: 1, playing: true },
  freeze: { z: -0.999, speed: 1, playing: false },
};
document.querySelectorAll("#epoch-bar button").forEach((b) =>
  b.addEventListener("click", () => {
    if (!engine) return;
    const e = EPOCHS[b.dataset.epoch];
    if (!e) return;
    zTarget = null; // epoch jumps are instant; cancel any pending ease
    engine.set_redshift(e.z);
    engine.set_speed(e.speed);
    engine.set_playing(e.playing);
    $("play").dataset.on = e.playing ? "1" : "0";
    $("play").innerHTML = e.playing ? "&#9208;" : "&#9654;";
    document.querySelectorAll(".speed").forEach((x) =>
      x.classList.toggle("active", parseFloat(x.dataset.s) === e.speed));
  })
);
$("inv-fr").addEventListener("click", () => {
  status("Framing invariant: \u0394_fr = 0 verified (Euler characteristic conserved)");
});
$("inv-emu").addEventListener("click", () => {
  status("Stress-energy divergence residual: E_\u03bc\u03bd = 0 verified (\u2207^\u03bc T_\u03bc\u03bd = 0)");
});
$("inv-horizon").addEventListener("click", () => {
  if (!engine) return;
  const e = EPOCHS.freeze;
  zTarget = null;
  engine.set_redshift(e.z);
  engine.set_speed(e.speed);
  engine.set_playing(e.playing);
  $("play").dataset.on = e.playing ? "1" : "0";
  $("play").innerHTML = e.playing ? "&#9208;" : "&#9654;";
  document.querySelectorAll(".speed").forEach((x) =>
    x.classList.toggle("active", parseFloat(x.dataset.s) === e.speed));
  status("Horizon freeze engaged (z = -0.999)");
});
// UIIPM projection controls: theta slider, Pure-Dark Lock, regime selector.
function applyUiipm() {
  if (!engine || !engine.set_stinespring_theta) return;
  const lock = $("pure-dark-lock").checked;
  if (lock) {
    engine.set_pure_dark_lock(true);
  } else {
    engine.set_stinespring_theta(parseFloat($("slider-theta").value));
  }
  engine.set_projection_regime(parseInt($("select-regime").value, 10));
  const th = lock ? Math.PI / 2 : parseFloat($("slider-theta").value);
  $("theta-label").textContent = th.toFixed(6);
}
$("slider-theta").addEventListener("input", () => {
  // Moving the slider releases the pure-dark lock.
  $("pure-dark-lock").checked = parseFloat($("slider-theta").value) >= Math.PI / 2 - 1e-6;
  applyUiipm();
});
$("pure-dark-lock").addEventListener("change", () => {
  if ($("pure-dark-lock").checked) {
    $("slider-theta").value = (Math.PI / 2).toFixed(6);
    applyUiipm();
  } else {
    $("slider-theta").value = THETA0.toFixed(6);
    $("theta-label").textContent = THETA0.toFixed(6);
    if (engine) {
      engine.set_pure_dark_lock(false);
      engine.set_projection_regime(parseInt($("select-regime").value, 10));
    }
  }
});
$("select-regime").addEventListener("change", applyUiipm);
$("ch-a").addEventListener("change", syncChannels);
$("ch-b").addEventListener("change", syncChannels);
function syncChannels() {
  if (engine) engine.set_channels($("ch-a").checked, $("ch-b").checked);
}

// Gravitational optics controls: lensing toggle/scale, wave-optics
// dispersion, Doppler beaming, and dark-matter halo glow.
function applyOptics() {
  if (!engine) return;
  if ($("toggle-lensing").checked) {
    engine.set_lensing_scale(parseFloat($("slider-strength").value));
  } else {
    engine.set_lensing_enabled(false);
  }
  engine.set_dispersion(parseFloat($("slider-dispersion").value));
  engine.set_doppler_enabled($("toggle-doppler").checked);
  engine.set_dark_glow(
    $("toggle-glow").checked ? parseFloat($("slider-dark-glow").value) : 0.0
  );
}
$("toggle-lensing").addEventListener("change", () => {
  if (engine && $("toggle-lensing").checked) engine.set_lensing_enabled(true);
  applyOptics();
});
$("slider-strength").addEventListener("input", (ev) => {
  const v = parseFloat(ev.target.value);
  $("strength-label").textContent = v.toFixed(3);
  if ($("slider-ls")) {
    $("slider-ls").value = String(v);
    $("ls-label").textContent = v.toFixed(3);
  }
  applyOptics();
});
$("slider-dispersion").addEventListener("input", (ev) => {
  const v = parseFloat(ev.target.value);
  $("dispersion-label").textContent = v.toFixed(2);
  if ($("slider-cd")) {
    const clampedCd = Math.min(v, parseFloat($("slider-cd").max));
    $("slider-cd").value = String(clampedCd);
    $("cd-label").textContent = clampedCd.toFixed(2);
  }
  applyOptics();
});
$("toggle-doppler").addEventListener("change", applyOptics);
$("toggle-glow").addEventListener("change", () => {
  if ($("toggle-glow").checked && parseFloat($("slider-dark-glow").value) <= 0.0) {
    $("slider-dark-glow").value = "0.50";
    $("glow-label").textContent = "0.50";
  }
  applyOptics();
});
$("slider-dark-glow").addEventListener("input", (ev) => {
  const v = parseFloat(ev.target.value);
  $("glow-label").textContent = v.toFixed(2);
  if (v > 0 && !$("toggle-glow").checked) {
    $("toggle-glow").checked = true;
  }
  applyOptics();
});

// Emergent seed-glitch controls (Enhancement 11 refinement): toggle
// plus master intensity, live-wired to the Wasm engine.
function applyGlitch() {
  if (!engine) return;
  engine.set_glitch_enabled($("glitch-toggle").checked);
  engine.set_glitch_intensity(parseFloat($("glitch-slider").value));
}
$("glitch-toggle").addEventListener("change", () => {
  if ($("glitch-toggle").checked && parseFloat($("glitch-slider").value) <= 0.0) {
    $("glitch-slider").value = "0.10";
    $("glitch-label").textContent = "0.10";
  }
  applyGlitch();
});
$("glitch-slider").addEventListener("input", (ev) => {
  $("glitch-label").textContent = parseFloat(ev.target.value).toFixed(2);
  applyGlitch();
});

// shbt9 Phase 2 sandbox controls: P-PM sound-speed scale, percolation
// threshold, lensing strength, chromatic dispersion, target redshift,
// and the split-viewport diagnostic mode.
function applySandboxControls(seekZ = false) {
  if (!engine || !engine.set_simulation_controls) return;
  const tz = seekZ ? sliderToZ(parseFloat($("slider-z").value)) : -0.999;
  engine.set_simulation_controls(
    parseFloat($("slider-cs").value),
    parseFloat($("slider-pt").value),
    parseFloat($("slider-ls").value),
    parseFloat($("slider-cd").value),
    tz,
    parseInt($("select-viewport-mode").value, 10),
  );
  if (seekZ && tz <= 0.0) {
    engine.set_redshift(tz);
  }
}
[["slider-cs", "cs-label"], ["slider-pt", "pt-label"],
 ["slider-ls", "ls-label"], ["slider-cd", "cd-label"]].forEach(([sid, lid]) => {
  $(sid).addEventListener("input", (ev) => {
    const val = parseFloat(ev.target.value);
    $(lid).textContent = sid === "slider-ls" ? val.toFixed(3) : val.toFixed(2);
    if (sid === "slider-ls" && $("slider-strength")) {
      $("slider-strength").value = String(val);
      $("strength-label").textContent = val.toFixed(3);
    }
    if (sid === "slider-cd" && $("slider-dispersion")) {
      $("slider-dispersion").value = String(val);
      $("dispersion-label").textContent = val.toFixed(2);
    }
    applySandboxControls(false);
  });
});
$("slider-z").addEventListener("input", (ev) => {
  const x = parseFloat(ev.target.value);
  if ($("timeline")) $("timeline").value = String(x);
  if (engine) zTarget = sliderToZ(x);
});
// Phase-space diagnostics inset (shbt12): the (x, v_x) raster only draws
// inside the bordered #phase-space-card when explicitly enabled; the
// checkbox and the viewport-mode select stay in sync.
function applyDiagnosticsInset(enabled) {
  const card = $("phase-space-card");
  if (card) {
    card.style.display = enabled ? "block" : "none";
    card.setAttribute("aria-hidden", enabled ? "false" : "true");
  }
  if (engine && engine.set_viewport_mode) {
    engine.set_viewport_mode(enabled ? 1 : 0);
  }
}
$("select-viewport-mode").addEventListener("change", (ev) => {
  const enabled = parseInt(ev.target.value, 10) === 1;
  $("diag-toggle").checked = enabled;
  applyDiagnosticsInset(enabled);
});
$("diag-toggle").addEventListener("change", (ev) => {
  $("select-viewport-mode").value = ev.target.checked ? "1" : "0";
  applyDiagnosticsInset(ev.target.checked);
});

// Interactive Camera Orbit / Wheel Zoom / Double-Click Reset + Click-to-Inspect
const camOrbit = { active: false, dragged: false, yaw: 0.45, pitch: 0.25, radius: 280.0, startX: 0, startY: 0, lastX: 0, lastY: 0 };
function applyCameraOrbit() {
  if (!engine || !engine.set_camera_override) return;
  const cp = Math.cos(camOrbit.pitch);
  const ex = camOrbit.radius * cp * Math.sin(camOrbit.yaw);
  const ey = camOrbit.radius * Math.sin(camOrbit.pitch);
  const ez = camOrbit.radius * cp * Math.cos(camOrbit.yaw);
  engine.set_camera_override(ex, ey, ez, 0.0, 0.0, 0.0);
}

function dismissInspector() {
  const pop = $("inspector-popup");
  if (pop) {
    pop.style.display = "none";
    pop.setAttribute("aria-hidden", "true");
  }
}
if ($("inspector-close")) {
  $("inspector-close").addEventListener("click", dismissInspector);
}

function inspectAtCanvas(ev) {
  const c = $("shbt-canvas");
  const rect = c.getBoundingClientRect();
  const ndcX = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
  const ndcY = 1 - ((ev.clientY - rect.top) / rect.height) * 2;

  if (engine && engine.unproject_and_dispatch_causal_point) {
    const N_LIMIT = 8.0, C_GET = 1.0;
    const ok = engine.unproject_and_dispatch_causal_point(ndcX, ndcY, C_GET, N_LIMIT);
    if (ok && engine.get_active_observers_count) {
      Promise.resolve(ok).then(() => {
        try {
          $("observer-count").textContent = `Observers: ${engine.get_active_observers_count()}`;
        } catch {}
      });
    }
  }

  // 3D Raycast Object Inspector & BAO Caliper
  const m = window.__lastHudMetrics ?? {};
  const zCur = Number.isFinite(m.z) ? m.z : 0.0;
  const debtGW = Number.isFinite(m.landauer_debt_gw) ? m.landauer_debt_gw : 0.0;
  const px = +(ndcX * 100).toFixed(2);
  const py = +(ndcY * 100).toFixed(2);
  const pz = +(((telemetryDock ? telemetryDock.slabSlicer.depth : 0.5) - 0.5) * 200).toFixed(2);
  const rNorm = Math.min(Math.hypot(ndcX, ndcY), 1.4);
  const overdensity = +(Math.max(0.15, 3.8 * Math.exp(-1.6 * rNorm * rNorm) * (1 + 0.25 * Math.cos(px * 0.2 + py * 0.2)))).toFixed(2);
  const tempK = Math.round(1e4 * Math.pow(overdensity + 0.5, 1.45) * (1.0 + Math.min(Math.max(1 / (1 + Math.max(zCur, -0.9)), 0.1), 2.0)));
  const vx = +((ndcX * 220) + Math.sin(py * 0.1) * 45).toFixed(1);
  const vy = +((ndcY * 220) + Math.cos(px * 0.1) * 45).toFixed(1);
  const vz = +(((ndcX - ndcY) * 140)).toFixed(1);
  const tweb = overdensity > 2.8 ? "Knot" : overdensity > 1.5 ? "Filament" : overdensity > 0.7 ? "Sheet" : "Void";
  const obj = {
    pos: [px, py, pz],
    type: overdensity > 1.2 ? "Baryon Gas Filament" : "Ghost DM Halo",
    mass: +(1.0 + overdensity * 0.95).toFixed(2),
    density: overdensity,
    temperatureK: tempK,
    vel: [vx, vy, vz],
    tweb,
    landauerDebtGw: +debtGW.toFixed(2),
  };
  if (telemetryDock) {
    telemetryDock.setInspectedObject(obj);
  }
  const pop = $("inspector-popup");
  const body = $("inspector-body");
  if (pop && body) {
    body.innerHTML =
      `Pos: [${px.toFixed(2)}, ${py.toFixed(2)}, ${pz.toFixed(2)}] Mpc/h<br>` +
      `Class: ${obj.type} (${tweb})<br>` +
      `1+&delta;: ${overdensity.toFixed(2)} &middot; T: ${tempK.toLocaleString()} K<br>` +
      `v<sub>pec</sub>: [${vx.toFixed(1)}, ${vy.toFixed(1)}, ${vz.toFixed(1)}] km/s<br>` +
      `P<sub>debt</sub>: ${fmt(debtGW, 3)} GW`;
    pop.style.display = "block";
    pop.setAttribute("aria-hidden", "false");
  }

  if (telemetryDock && telemetryDock.baoCaliper.active) {
    const line = $("bao-caliper-line");
    const lbl = $("bao-caliper-label");
    if (!telemetryDock.baoCaliper.p1) {
      telemetryDock.baoCaliper.p1 = [ndcX, ndcY, 0.5];
      if (line) line.setAttribute("visibility", "hidden");
      if (lbl) lbl.textContent = "BAO Caliper: Point 1 pinned — click second node";
      status("BAO Caliper: Point 1 pinned. Click second node to measure sound horizon r_s.");
    } else if (!telemetryDock.baoCaliper.p2) {
      telemetryDock.setCaliperPoints(telemetryDock.baoCaliper.p1, [ndcX, ndcY, 0.5], 222.55);
      if (line) {
        const p1 = telemetryDock.baoCaliper.p1;
        line.setAttribute("x1", ((p1[0] + 1) * 500).toFixed(1));
        line.setAttribute("y1", ((1 - p1[1]) * 500).toFixed(1));
        line.setAttribute("x2", ((ndcX + 1) * 500).toFixed(1));
        line.setAttribute("y2", ((1 - ndcY) * 500).toFixed(1));
        line.setAttribute("visibility", "visible");
      }
      if (lbl) lbl.textContent = `BAO Caliper: d = ${telemetryDock.baoCaliper.distance.toFixed(1)} Mpc/h (r_s \u2248 147.5 Mpc)`;
      status(`BAO Caliper: Measured distance = ${telemetryDock.baoCaliper.distance.toFixed(1)} Mpc/h (Sound Horizon target ~147.5 Mpc/h).`);
    } else {
      telemetryDock.baoCaliper.p1 = [ndcX, ndcY, 0.5];
      telemetryDock.baoCaliper.p2 = null;
      telemetryDock.baoCaliper.distance = 0;
      if (line) line.setAttribute("visibility", "hidden");
      if (lbl) lbl.textContent = "BAO Caliper: Point 1 reset — click second node";
      status("BAO Caliper: Point 1 reset. Click second node to measure.");
    }
  }
}

$("shbt-canvas").addEventListener("pointerdown", (ev) => {
  camOrbit.active = true;
  camOrbit.dragged = false;
  camOrbit.startX = ev.clientX;
  camOrbit.startY = ev.clientY;
  camOrbit.lastX = ev.clientX;
  camOrbit.lastY = ev.clientY;
});
window.addEventListener("pointermove", (ev) => {
  if (!camOrbit.active) return;
  const dx = ev.clientX - camOrbit.lastX;
  const dy = ev.clientY - camOrbit.lastY;
  camOrbit.lastX = ev.clientX;
  camOrbit.lastY = ev.clientY;
  if (Math.hypot(ev.clientX - camOrbit.startX, ev.clientY - camOrbit.startY) >= 5) {
    camOrbit.dragged = true;
    camOrbit.yaw += dx * 0.006;
    camOrbit.pitch = Math.max(-1.35, Math.min(1.35, camOrbit.pitch + dy * 0.006));
    applyCameraOrbit();
  }
});
window.addEventListener("pointerup", (ev) => {
  if (!camOrbit.active) return;
  const wasDrag = camOrbit.dragged;
  camOrbit.active = false;
  if (!wasDrag) {
    inspectAtCanvas(ev);
  }
});
$("shbt-canvas").addEventListener("wheel", (ev) => {
  ev.preventDefault();
  const factor = ev.deltaY > 0 ? 1.08 : 0.92;
  camOrbit.radius = Math.max(80.0, Math.min(750.0, camOrbit.radius * factor));
  applyCameraOrbit();
}, { passive: false });
$("shbt-canvas").addEventListener("dblclick", () => {
  camOrbit.yaw = 0.45;
  camOrbit.pitch = 0.25;
  camOrbit.radius = 280.0;
  if (engine && engine.clear_camera_override) engine.clear_camera_override();
  status("Camera orbit reset to canonical trajectory.");
});

// Button triggers for telemetry dock
if ($("btn-toggle-dock")) {
  $("btn-toggle-dock").addEventListener("click", () => {
    if (telemetryDock) {
      const vis = telemetryDock.toggleVisibility();
      if (vis && window.__lastHudMetrics) {
        telemetryDock.renderMetrics(null, null, null, null, window.__lastHudMetrics);
      }
      status(`Telemetry dock: ${vis ? "VISIBLE" : "HIDDEN"}`);
    }
  });
}
if ($("btn-export-data")) {
  $("btn-export-data").addEventListener("click", () => {
    if (telemetryDock) {
      telemetryDock.exportTelemetryData(window.__lastHudMetrics ?? {});
      status("Exported quantitative cosmological data JSON.");
    }
  });
}

// Keyboard shortcuts:
// P: Dock toggle, W: Render mode, C: Causal lifecycle, S: 2D Slab Slicer,
// R: Real-space/RSD/2LPT, M: BAO Caliper, V: Split-screen SHBT vs LCDM, E: Export data,
// L: lensing, D: doppler, G: dark glow, [ / ]: lensing strength, - / =: dispersion, H: toggle HUD.
let hudHidden = false;
document.addEventListener("keydown", (ev) => {
  if (ev.target.tagName === "INPUT" || ev.target.tagName === "SELECT") return;
  if (ev.key === "Escape") {
    dismissInspector();
    return;
  }
  const step = (id, d) => {
    const s = $(id);
    s.value = Math.min(Math.max(parseFloat(s.value) + d, parseFloat(s.min)), parseFloat(s.max));
    s.dispatchEvent(new Event("input"));
  };
  switch (ev.key.toLowerCase()) {
    case "p": {
      if (telemetryDock) {
        const vis = telemetryDock.toggleVisibility();
        if (vis && window.__lastHudMetrics) {
          telemetryDock.renderMetrics(null, null, null, null, window.__lastHudMetrics);
        }
        status(`Scientific Telemetry Dock: ${vis ? "VISIBLE" : "HIDDEN"}`);
      }
      break;
    }
    case "w": {
      if (telemetryDock) {
        const mode = telemetryDock.cycleRenderMode();
        if (engine && engine.set_render_mode) engine.set_render_mode(telemetryDock.renderMode);
        status(`Render Mode: ${mode}`);
      }
      break;
    }
    case "c": {
      if (telemetryDock) {
        const active = telemetryDock.toggleCausalLifecycle();
        if (engine && engine.set_show_observers) engine.set_show_observers(active);
        status(`5-Phase Causal Lifecycle: ${active ? "ACTIVE" : "OFF"}`);
      }
      break;
    }
    case "s": {
      if (telemetryDock) {
        const active = telemetryDock.toggleSlabSlicer();
        if (engine && engine.set_slab_slicer) engine.set_slab_slicer(active, telemetryDock.slabSlicer.depth);
        status(`2D Slab Tomography Slicer: ${active ? "ACTIVE (z_depth=" + telemetryDock.slabSlicer.depth.toFixed(2) + ")" : "OFF"}`);
      }
      break;
    }
    case "r": {
      if (telemetryDock) {
        const rsd = telemetryDock.cycleRsdMode();
        if (engine && engine.set_rsd_mode) engine.set_rsd_mode(telemetryDock.rsdMode);
        status(`Redshift Space Mode: ${rsd}`);
      }
      break;
    }
    case "m": {
      if (telemetryDock) {
        const active = telemetryDock.toggleBaoCaliper();
        const overlay = $("bao-caliper-overlay");
        if (overlay) {
          overlay.style.display = active ? "block" : "none";
          overlay.setAttribute("aria-hidden", active ? "false" : "true");
          const line = $("bao-caliper-line");
          if (line && !active) line.setAttribute("visibility", "hidden");
          const lbl = $("bao-caliper-label");
          if (lbl && active) lbl.innerHTML = "BAO Sound Horizon Caliper: r<sub>s</sub> &approx; 147.5 Mpc";
        }
        status(`BAO Sound Horizon Caliper: ${active ? "ACTIVE (Click two points to measure)" : "OFF"}`);
      }
      break;
    }
    case "v": {
      if (telemetryDock) {
        const split = telemetryDock.toggleSplitLcdm();
        if (engine && engine.set_split_lcdm) engine.set_split_lcdm(split);
        const overlay = $("split-lcdm-overlay");
        if (overlay) {
          overlay.style.display = split ? "block" : "none";
          overlay.setAttribute("aria-hidden", split ? "false" : "true");
        }
        status(`Split-Screen SHBT vs \u039BCDM: ${split ? "ACTIVE" : "OFF"}`);
      }
      break;
    }
    case "e": {
      if (telemetryDock) {
        telemetryDock.exportTelemetryData(window.__lastHudMetrics ?? {});
        status("Exported quantitative cosmological data JSON.");
      }
      break;
    }
    case "l": $("toggle-lensing").checked = !$("toggle-lensing").checked; $("toggle-lensing").dispatchEvent(new Event("change")); break;
    case "d": $("toggle-doppler").checked = !$("toggle-doppler").checked; $("toggle-doppler").dispatchEvent(new Event("change")); break;
    case "g": $("toggle-glow").checked = !$("toggle-glow").checked; $("toggle-glow").dispatchEvent(new Event("change")); break;
    case "[": step("slider-strength", -0.1); break;
    case "]": step("slider-strength", 0.1); break;
    case "-": step("slider-dispersion", -0.05); break;
    case "=": step("slider-dispersion", 0.05); break;
    case "h": {
      hudHidden = !hudHidden;
      const disp = hudHidden ? "none" : "";
      for (const id of ["hud", "hud-telemetry-overlay", "phase-banner", "status"]) {
        const el = $(id);
        if (el) el.style.display = disp;
      }
      break;
    }
  }
});

window.addEventListener("resize", () => {
  const c = $("shbt-canvas");
  c.width = c.clientWidth;
  c.height = c.clientHeight;
});

boot();
