let wasm;

const cachedTextDecoder = (typeof TextDecoder !== 'undefined' ? new TextDecoder('utf-8', { ignoreBOM: true, fatal: true }) : { decode: () => { throw Error('TextDecoder not available') } } );

if (typeof TextDecoder !== 'undefined') { cachedTextDecoder.decode(); };

let cachedUint8Memory0 = null;

function getUint8Memory0() {
    if (cachedUint8Memory0 === null || cachedUint8Memory0.byteLength === 0) {
        cachedUint8Memory0 = new Uint8Array(wasm.memory.buffer);
    }
    return cachedUint8Memory0;
}

function getStringFromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return cachedTextDecoder.decode(getUint8Memory0().subarray(ptr, ptr + len));
}

const heap = new Array(128).fill(undefined);

heap.push(undefined, null, true, false);

let heap_next = heap.length;

function addHeapObject(obj) {
    if (heap_next === heap.length) heap.push(heap.length + 1);
    const idx = heap_next;
    heap_next = heap[idx];

    heap[idx] = obj;
    return idx;
}

function getObject(idx) { return heap[idx]; }

function dropObject(idx) {
    if (idx < 132) return;
    heap[idx] = heap_next;
    heap_next = idx;
}

function takeObject(idx) {
    const ret = getObject(idx);
    dropObject(idx);
    return ret;
}

let WASM_VECTOR_LEN = 0;

const cachedTextEncoder = (typeof TextEncoder !== 'undefined' ? new TextEncoder('utf-8') : { encode: () => { throw Error('TextEncoder not available') } } );

const encodeString = (typeof cachedTextEncoder.encodeInto === 'function'
    ? function (arg, view) {
    return cachedTextEncoder.encodeInto(arg, view);
}
    : function (arg, view) {
    const buf = cachedTextEncoder.encode(arg);
    view.set(buf);
    return {
        read: arg.length,
        written: buf.length
    };
});

function passStringToWasm0(arg, malloc, realloc) {

    if (realloc === undefined) {
        const buf = cachedTextEncoder.encode(arg);
        const ptr = malloc(buf.length, 1) >>> 0;
        getUint8Memory0().subarray(ptr, ptr + buf.length).set(buf);
        WASM_VECTOR_LEN = buf.length;
        return ptr;
    }

    let len = arg.length;
    let ptr = malloc(len, 1) >>> 0;

    const mem = getUint8Memory0();

    let offset = 0;

    for (; offset < len; offset++) {
        const code = arg.charCodeAt(offset);
        if (code > 0x7F) break;
        mem[ptr + offset] = code;
    }

    if (offset !== len) {
        if (offset !== 0) {
            arg = arg.slice(offset);
        }
        ptr = realloc(ptr, len, len = offset + arg.length * 3, 1) >>> 0;
        const view = getUint8Memory0().subarray(ptr + offset, ptr + len);
        const ret = encodeString(arg, view);

        offset += ret.written;
        ptr = realloc(ptr, len, offset, 1) >>> 0;
    }

    WASM_VECTOR_LEN = offset;
    return ptr;
}

function isLikeNone(x) {
    return x === undefined || x === null;
}

let cachedInt32Memory0 = null;

function getInt32Memory0() {
    if (cachedInt32Memory0 === null || cachedInt32Memory0.byteLength === 0) {
        cachedInt32Memory0 = new Int32Array(wasm.memory.buffer);
    }
    return cachedInt32Memory0;
}

function debugString(val) {
    // primitive types
    const type = typeof val;
    if (type == 'number' || type == 'boolean' || val == null) {
        return  `${val}`;
    }
    if (type == 'string') {
        return `"${val}"`;
    }
    if (type == 'symbol') {
        const description = val.description;
        if (description == null) {
            return 'Symbol';
        } else {
            return `Symbol(${description})`;
        }
    }
    if (type == 'function') {
        const name = val.name;
        if (typeof name == 'string' && name.length > 0) {
            return `Function(${name})`;
        } else {
            return 'Function';
        }
    }
    // objects
    if (Array.isArray(val)) {
        const length = val.length;
        let debug = '[';
        if (length > 0) {
            debug += debugString(val[0]);
        }
        for(let i = 1; i < length; i++) {
            debug += ', ' + debugString(val[i]);
        }
        debug += ']';
        return debug;
    }
    // Test for built-in
    const builtInMatches = /\[object ([^\]]+)\]/.exec(toString.call(val));
    let className;
    if (builtInMatches.length > 1) {
        className = builtInMatches[1];
    } else {
        // Failed to match the standard '[object ClassName]'
        return toString.call(val);
    }
    if (className == 'Object') {
        // we're a user defined class or Object
        // JSON.stringify avoids problems with cycles, and is generally much
        // easier than looping through ownProperties of `val`.
        try {
            return 'Object(' + JSON.stringify(val) + ')';
        } catch (_) {
            return 'Object';
        }
    }
    // errors
    if (val instanceof Error) {
        return `${val.name}: ${val.message}\n${val.stack}`;
    }
    // TODO we could test for more things here, like `Set`s and `Map`s.
    return className;
}

const CLOSURE_DTORS = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(state => {
    wasm.__wbindgen_export_2.get(state.dtor)(state.a, state.b)
});

function makeMutClosure(arg0, arg1, dtor, f) {
    const state = { a: arg0, b: arg1, cnt: 1, dtor };
    const real = (...args) => {
        // First up with a closure we increment the internal reference
        // count. This ensures that the Rust closure environment won't
        // be deallocated while we're invoking it.
        state.cnt++;
        const a = state.a;
        state.a = 0;
        try {
            return f(a, state.b, ...args);
        } finally {
            if (--state.cnt === 0) {
                wasm.__wbindgen_export_2.get(state.dtor)(a, state.b);
                CLOSURE_DTORS.unregister(state);
            } else {
                state.a = a;
            }
        }
    };
    real.original = state;
    CLOSURE_DTORS.register(real, state, state);
    return real;
}
function __wbg_adapter_26(arg0, arg1, arg2) {
    wasm._dyn_core_d941ad8722425d2e___ops__function__FnMut_______Output______as_wasm_bindgen_e3a812d265dbe7b2___closure__WasmClosure___describe__invoke___wgpu_e7d5378321898b37___backend__webgpu__webgpu_sys__gen_GpuUncapturedErrorEvent__GpuUncapturedErrorEvent_____(arg0, arg1, addHeapObject(arg2));
}

function __wbg_adapter_29(arg0, arg1, arg2) {
    wasm._dyn_core_d941ad8722425d2e___ops__function__FnMut_______Output______as_wasm_bindgen_e3a812d265dbe7b2___closure__WasmClosure___describe__invoke___wasm_bindgen_e3a812d265dbe7b2___JsValue_____(arg0, arg1, addHeapObject(arg2));
}

let cachedFloat32Memory0 = null;

function getFloat32Memory0() {
    if (cachedFloat32Memory0 === null || cachedFloat32Memory0.byteLength === 0) {
        cachedFloat32Memory0 = new Float32Array(wasm.memory.buffer);
    }
    return cachedFloat32Memory0;
}

function passArrayF32ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 4, 4) >>> 0;
    getFloat32Memory0().set(arg, ptr / 4);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passArray8ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 1, 1) >>> 0;
    getUint8Memory0().set(arg, ptr / 1);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

let cachedUint32Memory0 = null;

function getUint32Memory0() {
    if (cachedUint32Memory0 === null || cachedUint32Memory0.byteLength === 0) {
        cachedUint32Memory0 = new Uint32Array(wasm.memory.buffer);
    }
    return cachedUint32Memory0;
}

function getArrayU32FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getUint32Memory0().subarray(ptr / 4, ptr / 4 + len);
}

function handleError(f, args) {
    try {
        return f.apply(this, args);
    } catch (e) {
        wasm.__wbindgen_exn_store(addHeapObject(e));
    }
}
function __wbg_adapter_445(arg0, arg1, arg2, arg3) {
    wasm.wasm_bindgen_e3a812d265dbe7b2___convert__closures__invoke2_mut___wasm_bindgen_e3a812d265dbe7b2___JsValue__wasm_bindgen_e3a812d265dbe7b2___JsValue_____(arg0, arg1, addHeapObject(arg2), addHeapObject(arg3));
}

const ShbtWebGpuEngineFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_shbtwebgpuengine_free(ptr >>> 0));
/**
* WebGPU engine driving the SHBT cosmological visualizer.
*/
export class ShbtWebGpuEngine {

    static __wrap(ptr) {
        ptr = ptr >>> 0;
        const obj = Object.create(ShbtWebGpuEngine.prototype);
        obj.__wbg_ptr = ptr;
        ShbtWebGpuEngineFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }

    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        ShbtWebGpuEngineFinalization.unregister(this);
        return ptr;
    }

    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_shbtwebgpuengine_free(ptr);
    }
    /**
    * @returns {boolean}
    */
    get show_observers() {
        const ret = wasm.__wbg_get_shbtwebgpuengine_show_observers(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
    * @param {boolean} arg0
    */
    set show_observers(arg0) {
        wasm.__wbg_set_shbtwebgpuengine_show_observers(this.__wbg_ptr, arg0);
    }
    /**
    * Offline deterministic stepping frame counter (Theorem 15 fixed increments).
    * @returns {number}
    */
    get deterministic_step() {
        const ret = wasm.__wbg_get_shbtwebgpuengine_deterministic_step(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
    * Offline deterministic stepping frame counter (Theorem 15 fixed increments).
    * @param {number} arg0
    */
    set deterministic_step(arg0) {
        wasm.__wbg_set_shbtwebgpuengine_deterministic_step(this.__wbg_ptr, arg0);
    }
    /**
    * Create an engine bound to `<canvas id="canvas_id">` (async factory).
    * @param {string} canvas_id
    * @returns {Promise<ShbtWebGpuEngine>}
    */
    static create(canvas_id) {
        const ptr0 = passStringToWasm0(canvas_id, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.shbtwebgpuengine_create(ptr0, len0);
        return takeObject(ret);
    }
    /**
    * Physical, render-free KDK advance from redshift `z_from` to `z_target` in a single step
    * (Delta tau = Delta a / (a_half^3 E(a_half)), Delta a = a(z_target) - a(current)).
    * The epoch is pinned at `z_target` afterwards (timeline paused), so subsequent render
    * frames have Delta a = 0 and leave every particle untouched. Callers keep
    * Delta ln a <= ~0.04 per call so the symplectic step stays inside the validated regime.
    * @param {number} z_from
    * @param {number} z_target
    * @returns {Promise<void>}
    */
    advance_physical(z_from, z_target) {
        const ret = wasm.shbtwebgpuengine_advance_physical(this.__wbg_ptr, z_from, z_target);
        return takeObject(ret);
    }
    /**
    * Render one frame into an offscreen RGBA8 target and resolve the
    * pixels to JS. Used when the WebGPU canvas cannot be composited
    * (e.g. headless Chromium / SwiftShader): the page blits the bytes
    * into a 2D overlay canvas for capture.
    * @param {number} dt_seconds
    * @returns {Promise<Uint8Array>}
    */
    capture_frame_rgba(dt_seconds) {
        const ret = wasm.shbtwebgpuengine_capture_frame_rgba(this.__wbg_ptr, dt_seconds);
        return takeObject(ret);
    }
    /**
    * Advance the timeline and render one frame to the canvas.
    * @param {number} dt_seconds
    */
    step_frame(dt_seconds) {
        try {
            const retptr = wasm.__wbindgen_add_to_stack_pointer(-16);
            wasm.shbtwebgpuengine_step_frame(retptr, this.__wbg_ptr, dt_seconds);
            var r0 = getInt32Memory0()[retptr / 4 + 0];
            var r1 = getInt32Memory0()[retptr / 4 + 1];
            if (r1) {
                throw takeObject(r0);
            }
        } finally {
            wasm.__wbindgen_add_to_stack_pointer(16);
        }
    }
    /**
    * @param {boolean} playing
    */
    set_playing(playing) {
        wasm.shbtwebgpuengine_set_playing(this.__wbg_ptr, playing);
    }
    /**
    * Render and composite the current visualizer scene to the surface swapchain canvas.
    */
    render_frame() {
        try {
            const retptr = wasm.__wbindgen_add_to_stack_pointer(-16);
            wasm.shbtwebgpuengine_render_frame(retptr, this.__wbg_ptr);
            var r0 = getInt32Memory0()[retptr / 4 + 0];
            var r1 = getInt32Memory0()[retptr / 4 + 1];
            if (r1) {
                throw takeObject(r0);
            }
        } finally {
            wasm.__wbindgen_add_to_stack_pointer(16);
        }
    }
    /**
    * Enable/disable Channel A (visible) and Channel B (dark ghost).
    * @param {boolean} channel_a
    * @param {boolean} channel_b
    */
    set_channels(channel_a, channel_b) {
        wasm.shbtwebgpuengine_set_channels(this.__wbg_ptr, channel_a, channel_b);
    }
    /**
    * @param {number} z
    */
    set_redshift(z) {
        wasm.shbtwebgpuengine_set_redshift(this.__wbg_ptr, z);
    }
    /**
    * Coordinate representation: 0 = Real-Space, 1 = RSD, 2 = 2LPT.
    * @param {number} mode
    */
    set_rsd_mode(mode) {
        wasm.shbtwebgpuengine_set_rsd_mode(this.__wbg_ptr, mode);
    }
    /**
    * Advance one offline step by delta_a.
    * @param {number} delta_a
    */
    step_offline(delta_a) {
        wasm.shbtwebgpuengine_step_offline(this.__wbg_ptr, delta_a);
    }
    /**
    * Debug export: emergence uniform inputs + readback state as seen by
    * the wasm host (diagnoses host-vs-GPU discrepancies in Dawn runs).
    * @returns {string}
    */
    debug_eparams() {
        let deferred1_0;
        let deferred1_1;
        try {
            const retptr = wasm.__wbindgen_add_to_stack_pointer(-16);
            wasm.shbtwebgpuengine_debug_eparams(retptr, this.__wbg_ptr);
            var r0 = getInt32Memory0()[retptr / 4 + 0];
            var r1 = getInt32Memory0()[retptr / 4 + 1];
            deferred1_0 = r0;
            deferred1_1 = r1;
            return getStringFromWasm0(r0, r1);
        } finally {
            wasm.__wbindgen_add_to_stack_pointer(16);
            wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
        }
    }
    /**
    * Query current maximum shear gamma.
    * @returns {number}
    */
    get_gamma_max() {
        const ret = wasm.shbtwebgpuengine_get_gamma_max(this.__wbg_ptr);
        return ret;
    }
    /**
    * Query current maximum convergence kappa.
    * @returns {number}
    */
    get_kappa_max() {
        const ret = wasm.shbtwebgpuengine_get_kappa_max(this.__wbg_ptr);
        return ret;
    }
    /**
    * Volumetric dark-matter halo glow intensity, clamped to [0.0, 2.0].
    * @param {number} intensity
    */
    set_dark_glow(intensity) {
        wasm.shbtwebgpuengine_set_dark_glow(this.__wbg_ptr, intensity);
    }
    /**
    * Wave-optics chromatic dispersion coefficient, clamped to [0.0, 1.0].
    * @param {number} dispersion
    */
    set_dispersion(dispersion) {
        wasm.shbtwebgpuengine_set_dispersion(this.__wbg_ptr, dispersion);
    }
    /**
    * projection: 0 = comoving bulk, 1 = 2D boundary CFT.
    * @param {number} mode
    */
    set_projection(mode) {
        wasm.shbtwebgpuengine_set_projection(this.__wbg_ptr, mode);
    }
    /**
    * Split-screen SHBT vs LCDM comparison viewport toggle.
    * @param {boolean} enabled
    */
    set_split_lcdm(enabled) {
        wasm.shbtwebgpuengine_set_split_lcdm(this.__wbg_ptr, enabled);
    }
    /**
    * Reset deterministic frame counter and telemetry to redshift z.
    * @param {number} z
    */
    reset_telemetry(z) {
        wasm.shbtwebgpuengine_reset_telemetry(this.__wbg_ptr, z);
    }
    /**
    * Interactive render mode: 0 = Particle Splats, 1 = WHIM Volumetric, 2 = Cosmic Web Topology.
    * @param {number} mode
    */
    set_render_mode(mode) {
        wasm.shbtwebgpuengine_set_render_mode(this.__wbg_ptr, mode);
    }
    /**
    * 2D Slab Tomography Slicer toggle and normalized depth in [0, 1].
    * @param {boolean} active
    * @param {number} depth
    */
    set_slab_slicer(active, depth) {
        wasm.shbtwebgpuengine_set_slab_slicer(this.__wbg_ptr, active, depth);
    }
    /**
    * Lensing strength scale (lambda_lens), clamped to [0.0, 5.0].
    * @param {number} scale
    */
    set_lensing_scale(scale) {
        wasm.shbtwebgpuengine_set_lensing_scale(this.__wbg_ptr, scale);
    }
    /**
    * Viewport projection toggle: 0 = 3D bulk, 1 = split bulk | phase-space.
    * @param {number} mode
    */
    set_viewport_mode(mode) {
        wasm.shbtwebgpuengine_set_viewport_mode(this.__wbg_ptr, mode);
    }
    /**
    * Query current loaded fraction for the deterministic recorder harness.
    * @returns {number}
    */
    get_current_f_load() {
        const ret = wasm.shbtwebgpuengine_get_current_f_load(this.__wbg_ptr);
        return ret;
    }
    /**
    * Upload clean primordial particle records from raw Float32Array (262,144 * 8 floats).
    * @param {Float32Array} data
    * @returns {number}
    */
    load_particle_data(data) {
        try {
            const retptr = wasm.__wbindgen_add_to_stack_pointer(-16);
            const ptr0 = passArrayF32ToWasm0(data, wasm.__wbindgen_malloc);
            const len0 = WASM_VECTOR_LEN;
            wasm.shbtwebgpuengine_load_particle_data(retptr, this.__wbg_ptr, ptr0, len0);
            var r0 = getInt32Memory0()[retptr / 4 + 0];
            var r1 = getInt32Memory0()[retptr / 4 + 1];
            var r2 = getInt32Memory0()[retptr / 4 + 2];
            if (r2) {
                throw takeObject(r1);
            }
            return r0 >>> 0;
        } finally {
            wasm.__wbindgen_add_to_stack_pointer(16);
        }
    }
    /**
    * Toggle the emergent seed-glitch post effect (Enhancement 11).
    * @param {boolean} enabled
    */
    set_glitch_enabled(enabled) {
        wasm.shbtwebgpuengine_set_glitch_enabled(this.__wbg_ptr, enabled);
    }
    /**
    * Pure-Dark lock: `true` -> theta = pi/2, `false` -> theta_0 = 0.98785499.
    * @param {boolean} lock
    */
    set_pure_dark_lock(lock) {
        wasm.shbtwebgpuengine_set_pure_dark_lock(this.__wbg_ptr, lock);
    }
    /**
    * Advance one offline deterministic integration frame per Theorem 15:
    * Delta a = (a_end - a_start) / 5400 (for 90 s @ 60 FPS).
    * Supercomoving conformal time step Delta tau = Delta a / (a_{1/2}^{3/2} * H(a_{1/2})/H_0).
    */
    step_deterministic() {
        try {
            const retptr = wasm.__wbindgen_add_to_stack_pointer(-16);
            wasm.shbtwebgpuengine_step_deterministic(retptr, this.__wbg_ptr);
            var r0 = getInt32Memory0()[retptr / 4 + 0];
            var r1 = getInt32Memory0()[retptr / 4 + 1];
            if (r1) {
                throw takeObject(r0);
            }
        } finally {
            wasm.__wbindgen_add_to_stack_pointer(16);
        }
    }
    /**
    * Reset deterministic frame counter back to z = 100.
    */
    reset_deterministic() {
        wasm.shbtwebgpuengine_reset_deterministic(this.__wbg_ptr);
    }
    /**
    * Set interactive camera eye/look-at override without mutating redshift or playback.
    * @param {number} px
    * @param {number} py
    * @param {number} pz
    * @param {number} lx
    * @param {number} ly
    * @param {number} lz
    */
    set_camera_override(px, py, pz, lx, ly, lz) {
        wasm.shbtwebgpuengine_set_camera_override(this.__wbg_ptr, px, py, pz, lx, ly, lz);
    }
    /**
    * Toggle relativistic Doppler beaming + thermal color shift.
    * @param {boolean} enabled
    */
    set_doppler_enabled(enabled) {
        wasm.shbtwebgpuengine_set_doppler_enabled(this.__wbg_ptr, enabled);
    }
    /**
    * Toggle gravitational lensing (macro + seed deflection) on/off.
    * @param {boolean} enabled
    */
    set_lensing_enabled(enabled) {
        wasm.shbtwebgpuengine_set_lensing_enabled(this.__wbg_ptr, enabled);
    }
    /**
    * Cinematic director hook (shbt10 record_simulation_events.py):
    * atomically sets the cosmic epoch and the camera eye/look-at in
    * world coordinates. Passing eye == look keeps the previous orbit.
    * @param {number} z
    * @param {number} px
    * @param {number} py
    * @param {number} pz
    * @param {number} lx
    * @param {number} ly
    * @param {number} lz
    */
    update_cosmic_state(z, px, py, pz, lx, ly, lz) {
        wasm.shbtwebgpuengine_update_cosmic_state(this.__wbg_ptr, z, px, py, pz, lx, ly, lz);
    }
    /**
    * Query current redshift for the deterministic recorder harness.
    * @returns {number}
    */
    get_current_redshift() {
        const ret = wasm.shbtwebgpuengine_get_current_redshift(this.__wbg_ptr);
        return ret;
    }
    /**
    * Seed-glitch master intensity, clamped to [0.0, 1.0].
    * @param {number} intensity
    */
    set_glitch_intensity(intensity) {
        wasm.shbtwebgpuengine_set_glitch_intensity(this.__wbg_ptr, intensity);
    }
    /**
    * Clear the cinematic camera override (back to the procedural orbit).
    */
    clear_camera_override() {
        wasm.shbtwebgpuengine_clear_camera_override(this.__wbg_ptr);
    }
    /**
    * UIIPM regime selector: 0 = Regime II (Autonomous), 1 = Regime I (Coupled).
    * @param {number} regime
    */
    set_projection_regime(regime) {
        wasm.shbtwebgpuengine_set_projection_regime(this.__wbg_ptr, regime);
    }
    /**
    * Stinespring angle control `theta in [0, pi/2]` (clamped; NaN/Inf ignored).
    * @param {number} theta_rad
    */
    set_stinespring_theta(theta_rad) {
        wasm.shbtwebgpuengine_set_stinespring_theta(this.__wbg_ptr, theta_rad);
    }
    /**
    * Continuous torus-unwrap transition, 0.0 = comoving bulk,
    * 1.0 = flat boundary CFT torus [0, 2pi)^2.
    * @param {number} value
    */
    set_unwrap_transition(value) {
        wasm.shbtwebgpuengine_set_unwrap_transition(this.__wbg_ptr, value);
    }
    /**
    * UIIPM read-only projection metadata: Stinespring angle
    * `theta in [0, pi/2]` (clamped) and cobordism regime flag
    * (0 base, 1 Regime I, 2 Regime II).  Streams into the sandbox GET
    * uniform without altering any existing shader behavior.
    * @param {number} theta_rad
    * @param {number} regime_flag
    */
    set_projection_channel(theta_rad, regime_flag) {
        wasm.shbtwebgpuengine_set_projection_channel(this.__wbg_ptr, theta_rad, regime_flag);
    }
    /**
    * Write one 128-byte SHBT-MMIO telemetry frame into the GPU uniform
    * region and refresh the engine timeline.
    * @param {Uint8Array} header_bytes
    */
    update_frame_telemetry(header_bytes) {
        try {
            const retptr = wasm.__wbindgen_add_to_stack_pointer(-16);
            const ptr0 = passArray8ToWasm0(header_bytes, wasm.__wbindgen_malloc);
            const len0 = WASM_VECTOR_LEN;
            wasm.shbtwebgpuengine_update_frame_telemetry(retptr, this.__wbg_ptr, ptr0, len0);
            var r0 = getInt32Memory0()[retptr / 4 + 0];
            var r1 = getInt32Memory0()[retptr / 4 + 1];
            if (r1) {
                throw takeObject(r0);
            }
        } finally {
            wasm.__wbindgen_add_to_stack_pointer(16);
        }
    }
    /**
    * shbt9 Phase 2: stream the six sandbox controls from the DOM
    * (sound speed, percolation threshold, lensing strength, chromatic
    * dispersion, target redshift, viewport split mode).
    * @param {number} sound_speed_scale
    * @param {number} percolation_threshold_scale
    * @param {number} lensing_strength
    * @param {number} chromatic_dispersion
    * @param {number} target_redshift
    * @param {number} viewport_split_mode
    */
    set_simulation_controls(sound_speed_scale, percolation_threshold_scale, lensing_strength, chromatic_dispersion, target_redshift, viewport_split_mode) {
        wasm.shbtwebgpuengine_set_simulation_controls(this.__wbg_ptr, sound_speed_scale, percolation_threshold_scale, lensing_strength, chromatic_dispersion, target_redshift, viewport_split_mode);
    }
    /**
    * Query current scale factor for the deterministic recorder harness.
    * @returns {number}
    */
    get_current_scale_factor() {
        const ret = wasm.shbtwebgpuengine_get_current_scale_factor(this.__wbg_ptr);
        return ret;
    }
    /**
    * UIIPM `ProjectionAuditCAbi` summary + live angle/regime as a JS object.
    * @returns {any}
    */
    projection_audit_summary() {
        const ret = wasm.shbtwebgpuengine_projection_audit_summary(this.__wbg_ptr);
        return takeObject(ret);
    }
    /**
    * Clear density textures, potential grids, and seed defect buffers to pristine state.
    */
    clear_simulation_textures() {
        wasm.shbtwebgpuengine_clear_simulation_textures(this.__wbg_ptr);
    }
    /**
    * Count of active sandbox observers (click-dispatched records whose
    * entropy budget has not depleted).
    * @returns {number}
    */
    get_active_observers_count() {
        const ret = wasm.shbtwebgpuengine_get_active_observers_count(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
    * shbt9 Phase 2 click-to-measure: unproject the canvas NDC point and
    * dispatch a causal-point observer with entropy budget
    * R_entropy = n_limit - c_get. Returns true when the ray-volume
    * intersection landed inside the bulk box.
    * @param {number} ndc_x
    * @param {number} ndc_y
    * @param {number} c_get
    * @param {number} n_limit
    * @returns {boolean}
    */
    unproject_and_dispatch_causal_point(ndc_x, ndc_y, c_get, n_limit) {
        const ret = wasm.shbtwebgpuengine_unproject_and_dispatch_causal_point(this.__wbg_ptr, ndc_x, ndc_y, c_get, n_limit);
        return ret !== 0;
    }
    /**
    * JSON-encoded HUD metrics of the latest telemetry frame, including
    * the emergent-seed telemetry channel (seedCount, totalMass,
    * landauerDebt) read back from the condensation kernels.
    * @returns {string}
    */
    hud_json() {
        let deferred1_0;
        let deferred1_1;
        try {
            const retptr = wasm.__wbindgen_add_to_stack_pointer(-16);
            wasm.shbtwebgpuengine_hud_json(retptr, this.__wbg_ptr);
            var r0 = getInt32Memory0()[retptr / 4 + 0];
            var r1 = getInt32Memory0()[retptr / 4 + 1];
            deferred1_0 = r0;
            deferred1_1 = r1;
            return getStringFromWasm0(r0, r1);
        } finally {
            wasm.__wbindgen_add_to_stack_pointer(16);
            wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
        }
    }
    /**
    * @param {number} speed
    */
    set_speed(speed) {
        wasm.shbtwebgpuengine_set_speed(this.__wbg_ptr, speed);
    }
    /**
    * Enable / disable gravity-only validation mode (PM only).
    * @param {boolean} on
    */
    set_pm_only(on) {
        wasm.shbtwebgpuengine_set_pm_only(this.__wbg_ptr, on);
    }
    /**
    * @returns {number}
    */
    particle_count() {
        const ret = wasm.shbtwebgpuengine_particle_count(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
    * @param {boolean} show
    */
    set_show_observers(show) {
        wasm.__wbg_set_shbtwebgpuengine_show_observers(this.__wbg_ptr, show);
    }
    /**
    * Upload initial 2LPT particle records from binary format (particles_init_z100.bin).
    * @param {Uint8Array} data
    * @returns {number}
    */
    load_particles_binary(data) {
        try {
            const retptr = wasm.__wbindgen_add_to_stack_pointer(-16);
            const ptr0 = passArray8ToWasm0(data, wasm.__wbindgen_malloc);
            const len0 = WASM_VECTOR_LEN;
            wasm.shbtwebgpuengine_load_particles_binary(retptr, this.__wbg_ptr, ptr0, len0);
            var r0 = getInt32Memory0()[retptr / 4 + 0];
            var r1 = getInt32Memory0()[retptr / 4 + 1];
            var r2 = getInt32Memory0()[retptr / 4 + 2];
            if (r2) {
                throw takeObject(r1);
            }
            return r0 >>> 0;
        } finally {
            wasm.__wbindgen_add_to_stack_pointer(16);
        }
    }
}

const VisualizerEngineFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_visualizerengine_free(ptr >>> 0));
/**
* Zero-allocation lensing uniform / seed-table manager. Stages the
* `LensingUniforms` block and the 64-entry `SeedDefect` table for direct
* memory-copy upload to the GPU (get_uniform_ptr / get_seeds_ptr).
*/
export class VisualizerEngine {

    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        VisualizerEngineFinalization.unregister(this);
        return ptr;
    }

    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_visualizerengine_free(ptr);
    }
    /**
    */
    clear_seeds() {
        wasm.visualizerengine_clear_seeds(this.__wbg_ptr);
    }
    /**
    * @returns {number}
    */
    get_seeds_ptr() {
        const ret = wasm.visualizerengine_get_seeds_ptr(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
    * @param {number} idx
    * @param {number} u
    * @param {number} v
    * @param {number} theta_e
    * @param {number} core
    */
    register_seed(idx, u, v, theta_e, core) {
        wasm.visualizerengine_register_seed(this.__wbg_ptr, idx, u, v, theta_e, core);
    }
    /**
    * @param {number} intensity
    */
    set_dark_glow(intensity) {
        wasm.visualizerengine_set_dark_glow(this.__wbg_ptr, intensity);
    }
    /**
    * @param {number} dispersion
    */
    set_dispersion(dispersion) {
        wasm.visualizerengine_set_dispersion(this.__wbg_ptr, dispersion);
    }
    /**
    * @returns {number}
    */
    get_uniform_ptr() {
        const ret = wasm.visualizerengine_get_uniform_ptr(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
    * Peak shear/convergence plus dominant Einstein radius and active
    * caustic node count for the HUD ledger.
    * @param {number} peak_gamma
    * @param {number} peak_kappa
    */
    update_telemetry(peak_gamma, peak_kappa) {
        wasm.visualizerengine_update_telemetry(this.__wbg_ptr, peak_gamma, peak_kappa);
    }
    /**
    * @param {number} scale
    */
    set_lensing_scale(scale) {
        wasm.visualizerengine_set_lensing_scale(this.__wbg_ptr, scale);
    }
    /**
    * @param {boolean} enabled
    */
    set_doppler_enabled(enabled) {
        wasm.visualizerengine_set_doppler_enabled(this.__wbg_ptr, enabled);
    }
    /**
    * @param {boolean} enabled
    */
    set_lensing_enabled(enabled) {
        wasm.visualizerengine_set_lensing_enabled(this.__wbg_ptr, enabled);
    }
    /**
    * @param {Float32Array} vp
    * @param {Float32Array} inv_vp
    * @param {Float32Array} pos
    * @param {number} time
    */
    update_camera_matrices(vp, inv_vp, pos, time) {
        const ptr0 = passArrayF32ToWasm0(vp, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passArrayF32ToWasm0(inv_vp, wasm.__wbindgen_malloc);
        const len1 = WASM_VECTOR_LEN;
        const ptr2 = passArrayF32ToWasm0(pos, wasm.__wbindgen_malloc);
        const len2 = WASM_VECTOR_LEN;
        wasm.visualizerengine_update_camera_matrices(this.__wbg_ptr, ptr0, len0, ptr1, len1, ptr2, len2, time);
    }
    /**
    * @param {number} width
    * @param {number} height
    */
    constructor(width, height) {
        const ret = wasm.visualizerengine_new(width, height);
        this.__wbg_ptr = ret >>> 0;
        return this;
    }
    /**
    * @returns {boolean}
    */
    is_dirty() {
        const ret = wasm.visualizerengine_is_dirty(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
    * @returns {VisualizerTelemetry}
    */
    telemetry() {
        const ret = wasm.visualizerengine_telemetry(this.__wbg_ptr);
        return VisualizerTelemetry.__wrap(ret);
    }
}

const VisualizerTelemetryFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_visualizertelemetry_free(ptr >>> 0));
/**
* Caustic telemetry readout for the HUD ledger.
*/
export class VisualizerTelemetry {

    static __wrap(ptr) {
        ptr = ptr >>> 0;
        const obj = Object.create(VisualizerTelemetry.prototype);
        obj.__wbg_ptr = ptr;
        VisualizerTelemetryFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }

    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        VisualizerTelemetryFinalization.unregister(this);
        return ptr;
    }

    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_visualizertelemetry_free(ptr);
    }
    /**
    * @returns {number}
    */
    get peak_shear() {
        const ret = wasm.__wbg_get_visualizertelemetry_peak_shear(this.__wbg_ptr);
        return ret;
    }
    /**
    * @param {number} arg0
    */
    set peak_shear(arg0) {
        wasm.__wbg_set_visualizertelemetry_peak_shear(this.__wbg_ptr, arg0);
    }
    /**
    * @returns {number}
    */
    get peak_convergence() {
        const ret = wasm.__wbg_get_visualizertelemetry_peak_convergence(this.__wbg_ptr);
        return ret;
    }
    /**
    * @param {number} arg0
    */
    set peak_convergence(arg0) {
        wasm.__wbg_set_visualizertelemetry_peak_convergence(this.__wbg_ptr, arg0);
    }
    /**
    * @returns {number}
    */
    get max_einstein_radius() {
        const ret = wasm.__wbg_get_visualizertelemetry_max_einstein_radius(this.__wbg_ptr);
        return ret;
    }
    /**
    * @param {number} arg0
    */
    set max_einstein_radius(arg0) {
        wasm.__wbg_set_visualizertelemetry_max_einstein_radius(this.__wbg_ptr, arg0);
    }
    /**
    * @returns {number}
    */
    get active_caustics() {
        const ret = wasm.__wbg_get_visualizertelemetry_active_caustics(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
    * @param {number} arg0
    */
    set active_caustics(arg0) {
        wasm.__wbg_set_visualizertelemetry_active_caustics(this.__wbg_ptr, arg0);
    }
}

const WasmShbtEngineFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_wasmshbtengine_free(ptr >>> 0));
/**
* Wasm/JS-facing engine: owns the shared simulation buffers and the
* epoch ledger; exposes raw buffer pointers for zero-allocation upload.
*/
export class WasmShbtEngine {

    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        WasmShbtEngineFinalization.unregister(this);
        return ptr;
    }

    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_wasmshbtengine_free(ptr);
    }
    /**
    * @returns {number}
    */
    seed_count() {
        const ret = wasm.wasmshbtengine_seed_count(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
    * @param {number} z
    */
    update_epoch(z) {
        wasm.wasmshbtengine_update_epoch(this.__wbg_ptr, z);
    }
    /**
    * @returns {number}
    */
    particle_count() {
        const ret = wasm.wasmshbtengine_particle_count(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
    * @returns {number}
    */
    causal_point_count() {
        const ret = wasm.wasmshbtengine_causal_point_count(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
    * @returns {number}
    */
    get_seed_buffer_ptr() {
        const ret = wasm.wasmshbtengine_get_seed_buffer_ptr(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
    * @returns {string}
    */
    get_hud_telemetry_json() {
        let deferred1_0;
        let deferred1_1;
        try {
            const retptr = wasm.__wbindgen_add_to_stack_pointer(-16);
            wasm.wasmshbtengine_get_hud_telemetry_json(retptr, this.__wbg_ptr);
            var r0 = getInt32Memory0()[retptr / 4 + 0];
            var r1 = getInt32Memory0()[retptr / 4 + 1];
            deferred1_0 = r0;
            deferred1_1 = r1;
            return getStringFromWasm0(r0, r1);
        } finally {
            wasm.__wbindgen_add_to_stack_pointer(16);
            wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
        }
    }
    /**
    * Set the read-only Stinespring angle / regime metadata on the ledger.
    * @param {number} theta_rad
    * @param {number} regime_flag
    */
    set_projection_channel(theta_rad, regime_flag) {
        wasm.wasmshbtengine_set_projection_channel(this.__wbg_ptr, theta_rad, regime_flag);
    }
    /**
    * @returns {number}
    */
    get_particle_buffer_ptr() {
        const ret = wasm.wasmshbtengine_get_particle_buffer_ptr(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
    * Zero-copy pointer to the 80-byte UIIPM `ProjectionAuditCAbi` summary.
    * @returns {number}
    */
    get_projection_audit_ptr() {
        const ret = wasm.wasmshbtengine_get_projection_audit_ptr(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
    * @returns {number}
    */
    get_seed_buffer_byte_len() {
        const ret = wasm.wasmshbtengine_get_seed_buffer_byte_len(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
    * `WasmShbtEngine::projection_audit_summary() -> JsValue` returning the
    * UIIPM summary as a JS object (wasm32 only).
    * @returns {any}
    */
    projection_audit_summary() {
        const ret = wasm.wasmshbtengine_projection_audit_summary(this.__wbg_ptr);
        return takeObject(ret);
    }
    /**
    * @returns {number}
    */
    get_causal_point_buffer_ptr() {
        const ret = wasm.wasmshbtengine_get_causal_point_buffer_ptr(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
    * @returns {number}
    */
    get_particle_buffer_byte_len() {
        const ret = wasm.wasmshbtengine_get_particle_buffer_byte_len(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
    * @returns {number}
    */
    get_projection_audit_byte_len() {
        const ret = wasm.wasmshbtengine_get_projection_audit_byte_len(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
    * JSON view of the UIIPM summary plus the read-only Stinespring angle
    * and cobordism-regime metadata carried by the `HorizonLedger`.
    * @returns {string}
    */
    projection_audit_summary_json() {
        let deferred1_0;
        let deferred1_1;
        try {
            const retptr = wasm.__wbindgen_add_to_stack_pointer(-16);
            wasm.wasmshbtengine_projection_audit_summary_json(retptr, this.__wbg_ptr);
            var r0 = getInt32Memory0()[retptr / 4 + 0];
            var r1 = getInt32Memory0()[retptr / 4 + 1];
            deferred1_0 = r0;
            deferred1_1 = r1;
            return getStringFromWasm0(r0, r1);
        } finally {
            wasm.__wbindgen_add_to_stack_pointer(16);
            wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
        }
    }
    /**
    * @returns {number}
    */
    get_causal_point_buffer_byte_len() {
        const ret = wasm.wasmshbtengine_get_causal_point_buffer_byte_len(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
    * @param {number} particle_count
    * @param {number} causal_point_count
    * @param {number} seed_count
    */
    constructor(particle_count, causal_point_count, seed_count) {
        const ret = wasm.wasmshbtengine_new(particle_count, causal_point_count, seed_count);
        this.__wbg_ptr = ret >>> 0;
        return this;
    }
}

async function __wbg_load(module, imports) {
    if (typeof Response === 'function' && module instanceof Response) {
        if (typeof WebAssembly.instantiateStreaming === 'function') {
            try {
                return await WebAssembly.instantiateStreaming(module, imports);

            } catch (e) {
                if (module.headers.get('Content-Type') != 'application/wasm') {
                    console.warn("`WebAssembly.instantiateStreaming` failed because your server does not serve wasm with `application/wasm` MIME type. Falling back to `WebAssembly.instantiate` which is slower. Original error:\n", e);

                } else {
                    throw e;
                }
            }
        }

        const bytes = await module.arrayBuffer();
        return await WebAssembly.instantiate(bytes, imports);

    } else {
        const instance = await WebAssembly.instantiate(module, imports);

        if (instance instanceof WebAssembly.Instance) {
            return { instance, module };

        } else {
            return instance;
        }
    }
}

function __wbg_get_imports() {
    const imports = {};
    imports.wbg = {};
    imports.wbg.__wbindgen_string_new = function(arg0, arg1) {
        const ret = getStringFromWasm0(arg0, arg1);
        return addHeapObject(ret);
    };
    imports.wbg.__wbindgen_object_drop_ref = function(arg0) {
        takeObject(arg0);
    };
    imports.wbg.__wbindgen_object_clone_ref = function(arg0) {
        const ret = getObject(arg0);
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_shbtwebgpuengine_new = function(arg0) {
        const ret = ShbtWebGpuEngine.__wrap(arg0);
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_new_abda76e883ba8a5f = function() {
        const ret = new Error();
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_stack_658279fe44541cf6 = function(arg0, arg1) {
        const ret = getObject(arg1).stack;
        const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len1 = WASM_VECTOR_LEN;
        getInt32Memory0()[arg0 / 4 + 1] = len1;
        getInt32Memory0()[arg0 / 4 + 0] = ptr1;
    };
    imports.wbg.__wbg_error_f851667af71bcfc6 = function(arg0, arg1) {
        let deferred0_0;
        let deferred0_1;
        try {
            deferred0_0 = arg0;
            deferred0_1 = arg1;
            console.error(getStringFromWasm0(arg0, arg1));
        } finally {
            wasm.__wbindgen_free(deferred0_0, deferred0_1, 1);
        }
    };
    imports.wbg.__wbg_instanceof_GpuValidationError_5da6ac919fba8737 = function(arg0) {
        let result;
        try {
            result = getObject(arg0) instanceof GPUValidationError;
        } catch (_) {
            result = false;
        }
        const ret = result;
        return ret;
    };
    imports.wbg.__wbg_message_f2a2e76018f5d52f = function(arg0, arg1) {
        const ret = getObject(arg1).message;
        const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len1 = WASM_VECTOR_LEN;
        getInt32Memory0()[arg0 / 4 + 1] = len1;
        getInt32Memory0()[arg0 / 4 + 0] = ptr1;
    };
    imports.wbg.__wbg_instanceof_GpuOutOfMemoryError_fc6bfc92523aa4f4 = function(arg0) {
        let result;
        try {
            result = getObject(arg0) instanceof GPUOutOfMemoryError;
        } catch (_) {
            result = false;
        }
        const ret = result;
        return ret;
    };
    imports.wbg.__wbg_getMappedRange_ba391bfb20f2a393 = function(arg0, arg1, arg2) {
        const ret = getObject(arg0).getMappedRange(arg1, arg2);
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_error_11c623b752f3ff0f = function(arg0) {
        const ret = getObject(arg0).error;
        return addHeapObject(ret);
    };
    imports.wbg.__wbindgen_cb_drop = function(arg0) {
        const obj = takeObject(arg0).original;
        if (obj.cnt-- == 1) {
            obj.a = 0;
            return true;
        }
        const ret = false;
        return ret;
    };
    imports.wbg.__wbg_instanceof_GpuCanvasContext_a8f6b2929cf7ac72 = function(arg0) {
        let result;
        try {
            result = getObject(arg0) instanceof GPUCanvasContext;
        } catch (_) {
            result = false;
        }
        const ret = result;
        return ret;
    };
    imports.wbg.__wbg_maxTextureDimension1D_ddcb46c74b7a0ecc = function(arg0) {
        const ret = getObject(arg0).maxTextureDimension1D;
        return ret;
    };
    imports.wbg.__wbg_maxTextureDimension2D_706110d241f13182 = function(arg0) {
        const ret = getObject(arg0).maxTextureDimension2D;
        return ret;
    };
    imports.wbg.__wbg_maxTextureDimension3D_258d3e5dcbb7ae82 = function(arg0) {
        const ret = getObject(arg0).maxTextureDimension3D;
        return ret;
    };
    imports.wbg.__wbg_maxTextureArrayLayers_755cceaa7bf92db3 = function(arg0) {
        const ret = getObject(arg0).maxTextureArrayLayers;
        return ret;
    };
    imports.wbg.__wbg_maxBindGroups_77acf673701b2033 = function(arg0) {
        const ret = getObject(arg0).maxBindGroups;
        return ret;
    };
    imports.wbg.__wbg_maxBindingsPerBindGroup_ee30517e14ff6b3c = function(arg0) {
        const ret = getObject(arg0).maxBindingsPerBindGroup;
        return ret;
    };
    imports.wbg.__wbg_maxDynamicUniformBuffersPerPipelineLayout_5231b2712f207872 = function(arg0) {
        const ret = getObject(arg0).maxDynamicUniformBuffersPerPipelineLayout;
        return ret;
    };
    imports.wbg.__wbg_maxDynamicStorageBuffersPerPipelineLayout_2162be11827e6a9e = function(arg0) {
        const ret = getObject(arg0).maxDynamicStorageBuffersPerPipelineLayout;
        return ret;
    };
    imports.wbg.__wbg_maxSampledTexturesPerShaderStage_12c1ad11ed7f078b = function(arg0) {
        const ret = getObject(arg0).maxSampledTexturesPerShaderStage;
        return ret;
    };
    imports.wbg.__wbg_maxSamplersPerShaderStage_3dd93befa4cc2cfe = function(arg0) {
        const ret = getObject(arg0).maxSamplersPerShaderStage;
        return ret;
    };
    imports.wbg.__wbg_maxStorageBuffersPerShaderStage_212343371d2a6198 = function(arg0) {
        const ret = getObject(arg0).maxStorageBuffersPerShaderStage;
        return ret;
    };
    imports.wbg.__wbg_maxStorageTexturesPerShaderStage_ccc8044f9154afa1 = function(arg0) {
        const ret = getObject(arg0).maxStorageTexturesPerShaderStage;
        return ret;
    };
    imports.wbg.__wbg_maxUniformBuffersPerShaderStage_f9e3cbc44c488d8d = function(arg0) {
        const ret = getObject(arg0).maxUniformBuffersPerShaderStage;
        return ret;
    };
    imports.wbg.__wbg_maxUniformBufferBindingSize_cf56156fa5f6e50f = function(arg0) {
        const ret = getObject(arg0).maxUniformBufferBindingSize;
        return ret;
    };
    imports.wbg.__wbg_maxStorageBufferBindingSize_f13debb16f988742 = function(arg0) {
        const ret = getObject(arg0).maxStorageBufferBindingSize;
        return ret;
    };
    imports.wbg.__wbg_maxVertexBuffers_c76a6144b8e6ece0 = function(arg0) {
        const ret = getObject(arg0).maxVertexBuffers;
        return ret;
    };
    imports.wbg.__wbg_maxBufferSize_e54038e4bb003bc8 = function(arg0) {
        const ret = getObject(arg0).maxBufferSize;
        return ret;
    };
    imports.wbg.__wbg_maxVertexAttributes_84bd4a556f92c239 = function(arg0) {
        const ret = getObject(arg0).maxVertexAttributes;
        return ret;
    };
    imports.wbg.__wbg_maxVertexBufferArrayStride_ecc8a29222dea85e = function(arg0) {
        const ret = getObject(arg0).maxVertexBufferArrayStride;
        return ret;
    };
    imports.wbg.__wbg_minUniformBufferOffsetAlignment_f21bc6f52f591b23 = function(arg0) {
        const ret = getObject(arg0).minUniformBufferOffsetAlignment;
        return ret;
    };
    imports.wbg.__wbg_minStorageBufferOffsetAlignment_9a4902d10ccd3652 = function(arg0) {
        const ret = getObject(arg0).minStorageBufferOffsetAlignment;
        return ret;
    };
    imports.wbg.__wbg_maxInterStageShaderComponents_863b889702752696 = function(arg0) {
        const ret = getObject(arg0).maxInterStageShaderComponents;
        return ret;
    };
    imports.wbg.__wbg_maxComputeWorkgroupStorageSize_82448acb20a9efba = function(arg0) {
        const ret = getObject(arg0).maxComputeWorkgroupStorageSize;
        return ret;
    };
    imports.wbg.__wbg_maxComputeInvocationsPerWorkgroup_b22189caffbcf407 = function(arg0) {
        const ret = getObject(arg0).maxComputeInvocationsPerWorkgroup;
        return ret;
    };
    imports.wbg.__wbg_maxComputeWorkgroupSizeX_b7e9b87440bc44c0 = function(arg0) {
        const ret = getObject(arg0).maxComputeWorkgroupSizeX;
        return ret;
    };
    imports.wbg.__wbg_maxComputeWorkgroupSizeY_fe7fbb52a6a321d5 = function(arg0) {
        const ret = getObject(arg0).maxComputeWorkgroupSizeY;
        return ret;
    };
    imports.wbg.__wbg_maxComputeWorkgroupSizeZ_64d1cfa4663db82f = function(arg0) {
        const ret = getObject(arg0).maxComputeWorkgroupSizeZ;
        return ret;
    };
    imports.wbg.__wbg_maxComputeWorkgroupsPerDimension_efc3e953c71f81b3 = function(arg0) {
        const ret = getObject(arg0).maxComputeWorkgroupsPerDimension;
        return ret;
    };
    imports.wbg.__wbindgen_string_get = function(arg0, arg1) {
        const obj = getObject(arg1);
        const ret = typeof(obj) === 'string' ? obj : undefined;
        var ptr1 = isLikeNone(ret) ? 0 : passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        var len1 = WASM_VECTOR_LEN;
        getInt32Memory0()[arg0 / 4 + 1] = len1;
        getInt32Memory0()[arg0 / 4 + 0] = ptr1;
    };
    imports.wbg.__wbg_has_6dc604737cc778ea = function(arg0, arg1, arg2) {
        const ret = getObject(arg0).has(getStringFromWasm0(arg1, arg2));
        return ret;
    };
    imports.wbg.__wbg_queue_15e94b1ed1ba16f8 = function(arg0) {
        const ret = getObject(arg0).queue;
        return addHeapObject(ret);
    };
    imports.wbg.__wbindgen_is_object = function(arg0) {
        const val = getObject(arg0);
        const ret = typeof(val) === 'object' && val !== null;
        return ret;
    };
    imports.wbg.__wbg_instanceof_GpuAdapter_675bbcd7cd565366 = function(arg0) {
        let result;
        try {
            result = getObject(arg0) instanceof GPUAdapter;
        } catch (_) {
            result = false;
        }
        const ret = result;
        return ret;
    };
    imports.wbg.__wbg_Window_ae070805b1226083 = function(arg0) {
        const ret = getObject(arg0).Window;
        return addHeapObject(ret);
    };
    imports.wbg.__wbindgen_is_undefined = function(arg0) {
        const ret = getObject(arg0) === undefined;
        return ret;
    };
    imports.wbg.__wbg_gpu_60b5eb17eb957854 = function(arg0) {
        const ret = getObject(arg0).gpu;
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_WorkerGlobalScope_9af0f1983cb2092e = function(arg0) {
        const ret = getObject(arg0).WorkerGlobalScope;
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_unmap_f3d18e3fe556feaf = function(arg0) {
        getObject(arg0).unmap();
    };
    imports.wbg.__wbg_submit_f2517011b025285f = function(arg0, arg1) {
        getObject(arg0).submit(getObject(arg1));
    };
    imports.wbg.__wbg_limits_55da1c99f0e976e9 = function(arg0) {
        const ret = getObject(arg0).limits;
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_limits_1f1a4bb4c092ca2c = function(arg0) {
        const ret = getObject(arg0).limits;
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_destroy_405c5391dcc4114d = function(arg0) {
        getObject(arg0).destroy();
    };
    imports.wbg.__wbg_destroy_8ce1f83528791ca9 = function(arg0) {
        getObject(arg0).destroy();
    };
    imports.wbg.__wbg_features_0d562755efddf72c = function(arg0) {
        const ret = getObject(arg0).features;
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_destroy_0e473eb42eb825f1 = function(arg0) {
        getObject(arg0).destroy();
    };
    imports.wbg.__wbg_features_9f72c868d6af0b8d = function(arg0) {
        const ret = getObject(arg0).features;
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_draw_9d9deb4ea591ff53 = function(arg0, arg1, arg2, arg3, arg4) {
        getObject(arg0).draw(arg1 >>> 0, arg2 >>> 0, arg3 >>> 0, arg4 >>> 0);
    };
    imports.wbg.__wbg_popErrorScope_305d6755b4ec5d8d = function(arg0) {
        const ret = getObject(arg0).popErrorScope();
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_pushErrorScope_ce2f5d4046ca31f6 = function(arg0, arg1) {
        getObject(arg0).pushErrorScope(takeObject(arg1));
    };
    imports.wbg.__wbg_requestAdapter_b0d64c10f0bfd226 = function(arg0, arg1) {
        const ret = getObject(arg0).requestAdapter(getObject(arg1));
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_drawIndexed_650a64a8756c383a = function(arg0, arg1, arg2, arg3, arg4, arg5) {
        getObject(arg0).drawIndexed(arg1 >>> 0, arg2 >>> 0, arg3 >>> 0, arg4, arg5 >>> 0);
    };
    imports.wbg.__wbg_setPipeline_42b1b5a043c178a4 = function(arg0, arg1) {
        getObject(arg0).setPipeline(getObject(arg1));
    };
    imports.wbg.__wbg_setViewport_b528e642e8fba393 = function(arg0, arg1, arg2, arg3, arg4, arg5, arg6) {
        getObject(arg0).setViewport(arg1, arg2, arg3, arg4, arg5, arg6);
    };
    imports.wbg.__wbg_setPipeline_5927afa82a66b006 = function(arg0, arg1) {
        getObject(arg0).setPipeline(getObject(arg1));
    };
    imports.wbg.__wbg_drawIndirect_867d1f4498970ed6 = function(arg0, arg1, arg2) {
        getObject(arg0).drawIndirect(getObject(arg1), arg2);
    };
    imports.wbg.__wbg_setonuncapturederror_3ee57f1a17c2830d = function(arg0, arg1) {
        getObject(arg0).onuncapturederror = getObject(arg1);
    };
    imports.wbg.__wbg_draw_96226af23cab0d85 = function(arg0, arg1, arg2, arg3, arg4) {
        getObject(arg0).draw(arg1 >>> 0, arg2 >>> 0, arg3 >>> 0, arg4 >>> 0);
    };
    imports.wbg.__wbg_setBindGroup_dd735ae90f8f8bb5 = function(arg0, arg1, arg2) {
        getObject(arg0).setBindGroup(arg1 >>> 0, getObject(arg2));
    };
    imports.wbg.__wbg_setBindGroup_cf061f92a47bfc35 = function(arg0, arg1, arg2, arg3, arg4, arg5, arg6) {
        getObject(arg0).setBindGroup(arg1 >>> 0, getObject(arg2), getArrayU32FromWasm0(arg3, arg4), arg5, arg6 >>> 0);
    };
    imports.wbg.__wbg_setBindGroup_e6f36794ec41ec5c = function(arg0, arg1, arg2) {
        getObject(arg0).setBindGroup(arg1 >>> 0, getObject(arg2));
    };
    imports.wbg.__wbg_setBindGroup_4740f45d0dd9a40a = function(arg0, arg1, arg2, arg3, arg4, arg5, arg6) {
        getObject(arg0).setBindGroup(arg1 >>> 0, getObject(arg2), getArrayU32FromWasm0(arg3, arg4), arg5, arg6 >>> 0);
    };
    imports.wbg.__wbg_executeBundles_0af360b832437e34 = function(arg0, arg1) {
        getObject(arg0).executeBundles(getObject(arg1));
    };
    imports.wbg.__wbg_getCurrentTexture_708f1004c7e69d9a = function(arg0) {
        const ret = getObject(arg0).getCurrentTexture();
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_clearBuffer_52403064b3cc4cfb = function(arg0, arg1, arg2, arg3) {
        getObject(arg0).clearBuffer(getObject(arg1), arg2, arg3);
    };
    imports.wbg.__wbg_clearBuffer_ecf35ab0c911f925 = function(arg0, arg1, arg2) {
        getObject(arg0).clearBuffer(getObject(arg1), arg2);
    };
    imports.wbg.__wbg_setIndexBuffer_06903b407b49be6d = function(arg0, arg1, arg2, arg3, arg4) {
        getObject(arg0).setIndexBuffer(getObject(arg1), takeObject(arg2), arg3, arg4);
    };
    imports.wbg.__wbg_setIndexBuffer_043cf9e6b8d9bab8 = function(arg0, arg1, arg2, arg3) {
        getObject(arg0).setIndexBuffer(getObject(arg1), takeObject(arg2), arg3);
    };
    imports.wbg.__wbg_setScissorRect_93f569c9c20465ea = function(arg0, arg1, arg2, arg3, arg4) {
        getObject(arg0).setScissorRect(arg1 >>> 0, arg2 >>> 0, arg3 >>> 0, arg4 >>> 0);
    };
    imports.wbg.__wbg_createCommandEncoder_9012d7db325fa03e = function(arg0, arg1) {
        const ret = getObject(arg0).createCommandEncoder(getObject(arg1));
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_setVertexBuffer_cfbc801a11b2b2cd = function(arg0, arg1, arg2, arg3, arg4) {
        getObject(arg0).setVertexBuffer(arg1 >>> 0, getObject(arg2), arg3, arg4);
    };
    imports.wbg.__wbg_setVertexBuffer_ed7f0780773c2093 = function(arg0, arg1, arg2, arg3) {
        getObject(arg0).setVertexBuffer(arg1 >>> 0, getObject(arg2), arg3);
    };
    imports.wbg.__wbg_setBlendConstant_2b8a4d08db94ef4b = function(arg0, arg1) {
        getObject(arg0).setBlendConstant(getObject(arg1));
    };
    imports.wbg.__wbg_end_cf40d9d2d0da0542 = function(arg0) {
        getObject(arg0).end();
    };
    imports.wbg.__wbg_writeTimestamp_c8bbe7180194237d = function(arg0, arg1, arg2) {
        getObject(arg0).writeTimestamp(getObject(arg1), arg2 >>> 0);
    };
    imports.wbg.__wbg_end_df1f1196b983a2c1 = function(arg0) {
        getObject(arg0).end();
    };
    imports.wbg.__wbg_dispatchWorkgroups_1df593c3d6c79a7c = function(arg0, arg1, arg2, arg3) {
        getObject(arg0).dispatchWorkgroups(arg1 >>> 0, arg2 >>> 0, arg3 >>> 0);
    };
    imports.wbg.__wbg_resolveQuerySet_c9db96541b4a0f9d = function(arg0, arg1, arg2, arg3, arg4, arg5) {
        getObject(arg0).resolveQuerySet(getObject(arg1), arg2 >>> 0, arg3 >>> 0, getObject(arg4), arg5 >>> 0);
    };
    imports.wbg.__wbg_drawIndexedIndirect_468a8501dbcfbef7 = function(arg0, arg1, arg2) {
        getObject(arg0).drawIndexedIndirect(getObject(arg1), arg2);
    };
    imports.wbg.__wbg_setStencilReference_851edd0301443d9f = function(arg0, arg1) {
        getObject(arg0).setStencilReference(arg1 >>> 0);
    };
    imports.wbg.__wbg_drawIndexed_1c467644a1bc89ff = function(arg0, arg1, arg2, arg3, arg4, arg5) {
        getObject(arg0).drawIndexed(arg1 >>> 0, arg2 >>> 0, arg3 >>> 0, arg4, arg5 >>> 0);
    };
    imports.wbg.__wbg_setPipeline_e38eb1f97f5ecafa = function(arg0, arg1) {
        getObject(arg0).setPipeline(getObject(arg1));
    };
    imports.wbg.__wbg_drawIndirect_a9bee61f493b639e = function(arg0, arg1, arg2) {
        getObject(arg0).drawIndirect(getObject(arg1), arg2);
    };
    imports.wbg.__wbg_setBindGroup_f94d316567f1d0fc = function(arg0, arg1, arg2) {
        getObject(arg0).setBindGroup(arg1 >>> 0, getObject(arg2));
    };
    imports.wbg.__wbg_setBindGroup_48f3fbe512864ad9 = function(arg0, arg1, arg2, arg3, arg4, arg5, arg6) {
        getObject(arg0).setBindGroup(arg1 >>> 0, getObject(arg2), getArrayU32FromWasm0(arg3, arg4), arg5, arg6 >>> 0);
    };
    imports.wbg.__wbg_copyBufferToBuffer_b600364aa4c31d9a = function(arg0, arg1, arg2, arg3, arg4, arg5) {
        getObject(arg0).copyBufferToBuffer(getObject(arg1), arg2, getObject(arg3), arg4, arg5);
    };
    imports.wbg.__wbg_getBindGroupLayout_2ac2d497e38802ef = function(arg0, arg1) {
        const ret = getObject(arg0).getBindGroupLayout(arg1 >>> 0);
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_getBindGroupLayout_d0a82bab7bd9ca14 = function(arg0, arg1) {
        const ret = getObject(arg0).getBindGroupLayout(arg1 >>> 0);
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_setIndexBuffer_67342e26f64e0712 = function(arg0, arg1, arg2, arg3, arg4) {
        getObject(arg0).setIndexBuffer(getObject(arg1), takeObject(arg2), arg3, arg4);
    };
    imports.wbg.__wbg_setIndexBuffer_204a2b9a6758ab63 = function(arg0, arg1, arg2, arg3) {
        getObject(arg0).setIndexBuffer(getObject(arg1), takeObject(arg2), arg3);
    };
    imports.wbg.__wbg_setVertexBuffer_b0f91a955af9a83c = function(arg0, arg1, arg2, arg3, arg4) {
        getObject(arg0).setVertexBuffer(arg1 >>> 0, getObject(arg2), arg3, arg4);
    };
    imports.wbg.__wbg_setVertexBuffer_49de4dcb44a2ab41 = function(arg0, arg1, arg2, arg3) {
        getObject(arg0).setVertexBuffer(arg1 >>> 0, getObject(arg2), arg3);
    };
    imports.wbg.__wbg_dispatchWorkgroupsIndirect_a8acc06f153b6907 = function(arg0, arg1, arg2) {
        getObject(arg0).dispatchWorkgroupsIndirect(getObject(arg1), arg2);
    };
    imports.wbg.__wbg_drawIndexedIndirect_279217c40eb67f68 = function(arg0, arg1, arg2) {
        getObject(arg0).drawIndexedIndirect(getObject(arg1), arg2);
    };
    imports.wbg.__wbg_mapAsync_ce27ebba67f67f3f = function(arg0, arg1, arg2, arg3) {
        const ret = getObject(arg0).mapAsync(arg1 >>> 0, arg2, arg3);
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_configure_3d097f5e85c1b8be = function(arg0, arg1) {
        getObject(arg0).configure(getObject(arg1));
    };
    imports.wbg.__wbg_writeBuffer_a9ad83e7a9ac9d1e = function(arg0, arg1, arg2, arg3, arg4, arg5) {
        getObject(arg0).writeBuffer(getObject(arg1), arg2, getObject(arg3), arg4, arg5);
    };
    imports.wbg.__wbg_writeTexture_e418dedbd3c77a1c = function(arg0, arg1, arg2, arg3, arg4) {
        getObject(arg0).writeTexture(getObject(arg1), getObject(arg2), getObject(arg3), getObject(arg4));
    };
    imports.wbg.__wbg_createView_d94df2cf12f51051 = function(arg0, arg1) {
        const ret = getObject(arg0).createView(getObject(arg1));
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_createBuffer_8c862fe4a28b2d51 = function(arg0, arg1) {
        const ret = getObject(arg0).createBuffer(getObject(arg1));
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_createSampler_de0d16cd11a5cc7b = function(arg0, arg1) {
        const ret = getObject(arg0).createSampler(getObject(arg1));
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_createTexture_5f896538314d2e64 = function(arg0, arg1) {
        const ret = getObject(arg0).createTexture(getObject(arg1));
        return addHeapObject(ret);
    };
    imports.wbg.__wbindgen_number_new = function(arg0) {
        const ret = arg0;
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_requestDevice_9c83f27179a99e65 = function(arg0, arg1) {
        const ret = getObject(arg0).requestDevice(getObject(arg1));
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_label_c9198cdb1825abd5 = function(arg0, arg1) {
        const ret = getObject(arg1).label;
        const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len1 = WASM_VECTOR_LEN;
        getInt32Memory0()[arg0 / 4 + 1] = len1;
        getInt32Memory0()[arg0 / 4 + 0] = ptr1;
    };
    imports.wbg.__wbg_finish_d8e0cb06cfd278af = function(arg0, arg1) {
        const ret = getObject(arg0).finish(getObject(arg1));
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_finish_07611ae5e5c28379 = function(arg0) {
        const ret = getObject(arg0).finish();
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_createQuerySet_d54619d368d7dd22 = function(arg0, arg1) {
        const ret = getObject(arg0).createQuerySet(getObject(arg1));
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_createBindGroup_5123902bc1e36cc4 = function(arg0, arg1) {
        const ret = getObject(arg0).createBindGroup(getObject(arg1));
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_getPreferredCanvasFormat_45283b0bce3a7bda = function(arg0) {
        const ret = getObject(arg0).getPreferredCanvasFormat();
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_createShaderModule_f7e713da42dbb7ea = function(arg0, arg1) {
        const ret = getObject(arg0).createShaderModule(getObject(arg1));
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_usage_91c9f7b31b7b99c9 = function(arg0) {
        const ret = getObject(arg0).usage;
        return ret;
    };
    imports.wbg.__wbg_size_ac03167f62f8fc6f = function(arg0) {
        const ret = getObject(arg0).size;
        return ret;
    };
    imports.wbg.__wbg_finish_b9839222e037a51e = function(arg0, arg1) {
        const ret = getObject(arg0).finish(getObject(arg1));
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_finish_5753cfe75b8ff1af = function(arg0) {
        const ret = getObject(arg0).finish();
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_createPipelineLayout_37e0e3af31059fc1 = function(arg0, arg1) {
        const ret = getObject(arg0).createPipelineLayout(getObject(arg1));
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_createRenderPipeline_4d68c3e986df2a75 = function(arg0, arg1) {
        const ret = getObject(arg0).createRenderPipeline(getObject(arg1));
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_createComputePipeline_5ae4b1f242668dfa = function(arg0, arg1) {
        const ret = getObject(arg0).createComputePipeline(getObject(arg1));
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_createBindGroupLayout_b0c2f3a6f7d18059 = function(arg0, arg1) {
        const ret = getObject(arg0).createBindGroupLayout(getObject(arg1));
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_beginRenderPass_7584717956df77f1 = function(arg0, arg1) {
        const ret = getObject(arg0).beginRenderPass(getObject(arg1));
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_beginComputePass_90bd231e6b9ce199 = function(arg0, arg1) {
        const ret = getObject(arg0).beginComputePass(getObject(arg1));
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_createRenderBundleEncoder_5ae7675de454fbf0 = function(arg0, arg1) {
        const ret = getObject(arg0).createRenderBundleEncoder(getObject(arg1));
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_copyExternalImageToTexture_48505f2ff1cb0cf0 = function(arg0, arg1, arg2, arg3) {
        getObject(arg0).copyExternalImageToTexture(getObject(arg1), getObject(arg2), getObject(arg3));
    };
    imports.wbg.__wbg_copyBufferToTexture_4559e6d203d55ea4 = function(arg0, arg1, arg2, arg3) {
        getObject(arg0).copyBufferToTexture(getObject(arg1), getObject(arg2), getObject(arg3));
    };
    imports.wbg.__wbg_copyTextureToBuffer_16d76ec4aa2ee7d5 = function(arg0, arg1, arg2, arg3) {
        getObject(arg0).copyTextureToBuffer(getObject(arg1), getObject(arg2), getObject(arg3));
    };
    imports.wbg.__wbg_copyTextureToTexture_f00441e7f7ae92ba = function(arg0, arg1, arg2, arg3) {
        getObject(arg0).copyTextureToTexture(getObject(arg1), getObject(arg2), getObject(arg3));
    };
    imports.wbg.__wbg_queueMicrotask_3cbae2ec6b6cd3d6 = function(arg0) {
        const ret = getObject(arg0).queueMicrotask;
        return addHeapObject(ret);
    };
    imports.wbg.__wbindgen_is_function = function(arg0) {
        const ret = typeof(getObject(arg0)) === 'function';
        return ret;
    };
    imports.wbg.__wbg_queueMicrotask_481971b0d87f3dd4 = function(arg0) {
        queueMicrotask(getObject(arg0));
    };
    imports.wbg.__wbg_document_5100775d18896c16 = function(arg0) {
        const ret = getObject(arg0).document;
        return isLikeNone(ret) ? 0 : addHeapObject(ret);
    };
    imports.wbg.__wbg_navigator_6c8fa55c5cc8796e = function(arg0) {
        const ret = getObject(arg0).navigator;
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_instanceof_Window_f401953a2cf86220 = function(arg0) {
        let result;
        try {
            result = getObject(arg0) instanceof Window;
        } catch (_) {
            result = false;
        }
        const ret = result;
        return ret;
    };
    imports.wbg.__wbg_querySelectorAll_4e0fcdb64cda2cd5 = function() { return handleError(function (arg0, arg1, arg2) {
        const ret = getObject(arg0).querySelectorAll(getStringFromWasm0(arg1, arg2));
        return addHeapObject(ret);
    }, arguments) };
    imports.wbg.__wbg_getElementById_c369ff43f0db99cf = function(arg0, arg1, arg2) {
        const ret = getObject(arg0).getElementById(getStringFromWasm0(arg1, arg2));
        return isLikeNone(ret) ? 0 : addHeapObject(ret);
    };
    imports.wbg.__wbg_get_8cd5eba00ab6304f = function(arg0, arg1) {
        const ret = getObject(arg0)[arg1 >>> 0];
        return isLikeNone(ret) ? 0 : addHeapObject(ret);
    };
    imports.wbg.__wbg_setwidth_83d936c4b04dcbec = function(arg0, arg1) {
        getObject(arg0).width = arg1 >>> 0;
    };
    imports.wbg.__wbg_setheight_6025ba0d58e6cc8c = function(arg0, arg1) {
        getObject(arg0).height = arg1 >>> 0;
    };
    imports.wbg.__wbg_getContext_c102f659d540d068 = function() { return handleError(function (arg0, arg1, arg2) {
        const ret = getObject(arg0).getContext(getStringFromWasm0(arg1, arg2));
        return isLikeNone(ret) ? 0 : addHeapObject(ret);
    }, arguments) };
    imports.wbg.__wbg_navigator_56803b85352a0575 = function(arg0) {
        const ret = getObject(arg0).navigator;
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_log_5bb5f88f245d7762 = function(arg0) {
        console.log(getObject(arg0));
    };
    imports.wbg.__wbg_info_530a29cb2e4e3304 = function(arg0) {
        console.info(getObject(arg0));
    };
    imports.wbg.__wbg_warn_63bbae1730aead09 = function(arg0) {
        console.warn(getObject(arg0));
    };
    imports.wbg.__wbg_debug_5fb96680aecf5dc8 = function(arg0) {
        console.debug(getObject(arg0));
    };
    imports.wbg.__wbg_error_8e3928cfb8a43e2b = function(arg0) {
        console.error(getObject(arg0));
    };
    imports.wbg.__wbg_width_aee8b8809b033b05 = function(arg0) {
        const ret = getObject(arg0).width;
        return ret;
    };
    imports.wbg.__wbg_setwidth_080107476e633963 = function(arg0, arg1) {
        getObject(arg0).width = arg1 >>> 0;
    };
    imports.wbg.__wbg_height_80053d3c71b338e0 = function(arg0) {
        const ret = getObject(arg0).height;
        return ret;
    };
    imports.wbg.__wbg_setheight_dc240617639f1f51 = function(arg0, arg1) {
        getObject(arg0).height = arg1 >>> 0;
    };
    imports.wbg.__wbg_getContext_df50fa48a8876636 = function() { return handleError(function (arg0, arg1, arg2) {
        const ret = getObject(arg0).getContext(getStringFromWasm0(arg1, arg2));
        return isLikeNone(ret) ? 0 : addHeapObject(ret);
    }, arguments) };
    imports.wbg.__wbg_instanceof_HtmlCanvasElement_46bdbf323b0b18d1 = function(arg0) {
        let result;
        try {
            result = getObject(arg0) instanceof HTMLCanvasElement;
        } catch (_) {
            result = false;
        }
        const ret = result;
        return ret;
    };
    imports.wbg.__wbg_call_27c0f87801dedf93 = function() { return handleError(function (arg0, arg1) {
        const ret = getObject(arg0).call(getObject(arg1));
        return addHeapObject(ret);
    }, arguments) };
    imports.wbg.__wbg_push_a5b05aedc7234f9f = function(arg0, arg1) {
        const ret = getObject(arg0).push(getObject(arg1));
        return ret;
    };
    imports.wbg.__wbg_new_16b304a2cfa7ff4a = function() {
        const ret = new Array();
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_newnoargs_e258087cd0daa0ea = function(arg0, arg1) {
        const ret = new Function(getStringFromWasm0(arg0, arg1));
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_call_b3ca7c6051f9bec1 = function() { return handleError(function (arg0, arg1, arg2) {
        const ret = getObject(arg0).call(getObject(arg1), getObject(arg2));
        return addHeapObject(ret);
    }, arguments) };
    imports.wbg.__wbg_new_72fb9a18b5ae2624 = function() {
        const ret = new Object();
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_valueOf_a0b7c836f68a054b = function(arg0) {
        const ret = getObject(arg0).valueOf();
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_buffer_12d079cc21e14bdb = function(arg0) {
        const ret = getObject(arg0).buffer;
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_newwithbyteoffsetandlength_aa4a17c33a06e5cb = function(arg0, arg1, arg2) {
        const ret = new Uint8Array(getObject(arg0), arg1 >>> 0, arg2 >>> 0);
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_new_63b92bc8671ed464 = function(arg0) {
        const ret = new Uint8Array(getObject(arg0));
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_set_a47bac70306a19a7 = function(arg0, arg1, arg2) {
        getObject(arg0).set(getObject(arg1), arg2 >>> 0);
    };
    imports.wbg.__wbg_length_c20a40f15020d68a = function(arg0) {
        const ret = getObject(arg0).length;
        return ret;
    };
    imports.wbg.__wbg_new_81740750da40724f = function(arg0, arg1) {
        try {
            var state0 = {a: arg0, b: arg1};
            var cb0 = (arg0, arg1) => {
                const a = state0.a;
                state0.a = 0;
                try {
                    return __wbg_adapter_445(a, state0.b, arg0, arg1);
                } finally {
                    state0.a = a;
                }
            };
            const ret = new Promise(cb0);
            return addHeapObject(ret);
        } finally {
            state0.a = state0.b = 0;
        }
    };
    imports.wbg.__wbg_resolve_b0083a7967828ec8 = function(arg0) {
        const ret = Promise.resolve(getObject(arg0));
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_then_0c86a60e8fcfe9f6 = function(arg0, arg1) {
        const ret = getObject(arg0).then(getObject(arg1));
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_then_a73caa9a87991566 = function(arg0, arg1, arg2) {
        const ret = getObject(arg0).then(getObject(arg1), getObject(arg2));
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_buffer_dd7f74bc60f1faab = function(arg0) {
        const ret = getObject(arg0).buffer;
        return addHeapObject(ret);
    };
    imports.wbg.__wbg_self_ce0dbfc45cf2f5be = function() { return handleError(function () {
        const ret = self.self;
        return addHeapObject(ret);
    }, arguments) };
    imports.wbg.__wbg_window_c6fb939a7f436783 = function() { return handleError(function () {
        const ret = window.window;
        return addHeapObject(ret);
    }, arguments) };
    imports.wbg.__wbg_globalThis_d1e6af4856ba331b = function() { return handleError(function () {
        const ret = globalThis.globalThis;
        return addHeapObject(ret);
    }, arguments) };
    imports.wbg.__wbg_global_207b558942527489 = function() { return handleError(function () {
        const ret = global.global;
        return addHeapObject(ret);
    }, arguments) };
    imports.wbg.__wbg_instanceof_Object_71ca3c0a59266746 = function(arg0) {
        let result;
        try {
            result = getObject(arg0) instanceof Object;
        } catch (_) {
            result = false;
        }
        const ret = result;
        return ret;
    };
    imports.wbg.__wbg_parse_66d1801634e099ac = function() { return handleError(function (arg0, arg1) {
        const ret = JSON.parse(getStringFromWasm0(arg0, arg1));
        return addHeapObject(ret);
    }, arguments) };
    imports.wbg.__wbg_set_1f9b04f170055d33 = function() { return handleError(function (arg0, arg1, arg2) {
        const ret = Reflect.set(getObject(arg0), getObject(arg1), getObject(arg2));
        return ret;
    }, arguments) };
    imports.wbg.__wbindgen_memory = function() {
        const ret = wasm.memory;
        return addHeapObject(ret);
    };
    imports.wbg.__wbindgen_throw = function(arg0, arg1) {
        throw new Error(getStringFromWasm0(arg0, arg1));
    };
    imports.wbg.__wbindgen_debug_string = function(arg0, arg1) {
        const ret = debugString(getObject(arg1));
        const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len1 = WASM_VECTOR_LEN;
        getInt32Memory0()[arg0 / 4 + 1] = len1;
        getInt32Memory0()[arg0 / 4 + 0] = ptr1;
    };
    imports.wbg.__wbindgen_closure_wrapper1162 = function(arg0, arg1, arg2) {
        const ret = makeMutClosure(arg0, arg1, 277, __wbg_adapter_26);
        return addHeapObject(ret);
    };
    imports.wbg.__wbindgen_closure_wrapper1285 = function(arg0, arg1, arg2) {
        const ret = makeMutClosure(arg0, arg1, 281, __wbg_adapter_29);
        return addHeapObject(ret);
    };

    return imports;
}

function __wbg_init_memory(imports, maybe_memory) {

}

function __wbg_finalize_init(instance, module) {
    wasm = instance.exports;
    __wbg_init.__wbindgen_wasm_module = module;
    cachedFloat32Memory0 = null;
    cachedInt32Memory0 = null;
    cachedUint32Memory0 = null;
    cachedUint8Memory0 = null;


    return wasm;
}

function initSync(module) {
    if (wasm !== undefined) return wasm;

    const imports = __wbg_get_imports();

    __wbg_init_memory(imports);

    if (!(module instanceof WebAssembly.Module)) {
        module = new WebAssembly.Module(module);
    }

    const instance = new WebAssembly.Instance(module, imports);

    return __wbg_finalize_init(instance, module);
}

async function __wbg_init(input) {
    if (wasm !== undefined) return wasm;

    if (typeof input === 'undefined') {
        input = new URL('shbt_visualizer_bg.wasm', import.meta.url);
    }
    const imports = __wbg_get_imports();

    if (typeof input === 'string' || (typeof Request === 'function' && input instanceof Request) || (typeof URL === 'function' && input instanceof URL)) {
        input = fetch(input);
    }

    __wbg_init_memory(imports);

    const { instance, module } = await __wbg_load(await input, imports);

    return __wbg_finalize_init(instance, module);
}

export { initSync }
export default __wbg_init;
