// Particle-mesh self-gravity for the Tier-2 visualizer (Martel-Shapiro supercomoving frame).
//
// Solves  Laplacian(Phi~) = delta  on the periodic unit box (k~ = 2*pi*m), with
//   * equal-mass CIC deposit in 2^16 fixed-point (integer atomics => bit-reproducible),
//   * G(0) = 0 (mass neutrality), spherical Nyquist truncation m^2 < (N/2)^2,
//   * CIC window deconvolution W^2(m) (deposit + interpolation),
//   * separable DFT with a fixed summation order (one thread per output element, so the result
//     is independent of thread scheduling),
//   * spectral gradient  grad Phi~ = i k~ Phi~ , written to the force_grid 3D texture (rgb).
//
// The particle kernels consume the texture through the same CIC kernel (node i sits at (i+1/2)/N
// in texture space) with F_PM = -A(a) * grad Phi~, A(a) = (3/2) Omega_m0 a (1 - 10/33 f_load).
//
// The twiddle table (TW_RE / TW_IM, N = 32) is prepended by the host as exact f64 -> f32 constants.

const N: u32 = 32u;
const N3: u32 = 32768u;
const FIXED_SCALE: f32 = 65536.0;
const TWO_PI: f32 = 6.283185307179586;

struct PmParams {
    num_particles: u32,
    box_size: f32,
    pad1: u32,
    pad2: u32,
};

struct Particle {
    position: vec3<f32>,
    channel: u32,
    velocity: vec3<f32>,
    charge_flags: u32,
    shear: vec4<f32>,
    landauer_debt: f32,
    grav_mass: f32,
    pad: vec2<f32>,
};

@group(0) @binding(0) var<uniform> pm: PmParams;
@group(0) @binding(1) var<storage, read> particles: array<Particle>;
@group(0) @binding(2) var<storage, read_write> dens: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> wa: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> wb: array<vec2<f32>>;
@group(0) @binding(5) var force_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(6) var<storage, read_write> rho_proj: array<f32>;

fn cell_index(x: u32, y: u32, z: u32) -> u32 {
    return (z * N + y) * N + x;
}

@compute @workgroup_size(64, 1, 1)
fn pm_clear(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < N3) {
        atomicStore(&dens[gid.x], 0u);
    }
}

// Equal-mass CIC deposit: every particle sources gravity with unit mass (the dual-channel
// grav_mass weights are a rendering / ledger attribute, not a gravitational one).
@compute @workgroup_size(64, 1, 1)
fn pm_deposit(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= pm.num_particles) {
        return;
    }
    let p = particles[i];
    // positions are stored in world units [0, box)
    let g = fract(p.position / pm.box_size) * f32(N);
    let base = vec3<i32>(floor(g));
    let f = g - floor(g);
    for (var dz = 0; dz < 2; dz = dz + 1) {
        let wz = select(1.0 - f.z, f.z, dz == 1);
        let cz = u32((base.z + dz + i32(N)) % i32(N));
        for (var dy = 0; dy < 2; dy = dy + 1) {
            let wy = select(1.0 - f.y, f.y, dy == 1);
            let cy = u32((base.y + dy + i32(N)) % i32(N));
            for (var dx = 0; dx < 2; dx = dx + 1) {
                let wx = select(1.0 - f.x, f.x, dx == 1);
                let cx = u32((base.x + dx + i32(N)) % i32(N));
                let w = u32(round(wx * wy * wz * FIXED_SCALE));
                atomicAdd(&dens[cell_index(cx, cy, cz)], w);
            }
        }
    }
}

// delta = rho / mean(rho) - 1, using the exact particle count for the mean (integer total).
@compute @workgroup_size(64, 1, 1)
fn pm_load(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= N3) {
        return;
    }
    let mean = f32(pm.num_particles) * FIXED_SCALE / f32(N3);
    let rho = f32(atomicLoad(&dens[i])) / mean;
    rho_proj[i] = rho;                       // projected density rho/rho_bar (GET entropic channel)
    wa[i] = vec2<f32>(rho - 1.0, 0.0);
}

// ---- separable DFT: out[k] = sum_t in[t] * exp(sign * 2*pi*i * t*k / N) -------------------------
fn tw(idx: u32, sign: f32) -> vec2<f32> {
    return vec2<f32>(TW_RE[idx & 31u], sign * TW_IM[idx & 31u]);
}

fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// decode a flat thread id into (component, x, y, z)
fn decode(t: u32) -> vec4<u32> {
    let comp = t / N3;
    let r = t - comp * N3;
    let z = r / (N * N);
    let y = (r / N) % N;
    let x = r % N;
    return vec4<u32>(comp, x, y, z);
}

fn dft_a(comp: u32, c: vec3<u32>, axis: u32, sign: f32) -> vec2<f32> {
    var acc = vec2<f32>(0.0);
    let k = c[axis];
    for (var t = 0u; t < N; t = t + 1u) {
        var q = c;
        q[axis] = t;
        acc = acc + cmul(wa[comp * N3 + cell_index(q.x, q.y, q.z)], tw(t * k, sign));
    }
    return acc;
}

fn dft_b(comp: u32, c: vec3<u32>, axis: u32, sign: f32) -> vec2<f32> {
    var acc = vec2<f32>(0.0);
    let k = c[axis];
    for (var t = 0u; t < N; t = t + 1u) {
        var q = c;
        q[axis] = t;
        acc = acc + cmul(wb[comp * N3 + cell_index(q.x, q.y, q.z)], tw(t * k, sign));
    }
    return acc;
}

// forward transforms act on the density only (component 0)
@compute @workgroup_size(64, 1, 1)
fn fwd_x(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= N3) { return; }
    let d = decode(gid.x);
    wb[gid.x] = dft_a(0u, d.yzw, 0u, -1.0);
}
@compute @workgroup_size(64, 1, 1)
fn fwd_y(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= N3) { return; }
    let d = decode(gid.x);
    wa[gid.x] = dft_b(0u, d.yzw, 1u, -1.0);
}
@compute @workgroup_size(64, 1, 1)
fn fwd_z(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= N3) { return; }
    let d = decode(gid.x);
    wb[gid.x] = dft_a(0u, d.yzw, 2u, -1.0);
}

fn sinc2(t: f32) -> f32 {
    if (abs(t) < 1.0e-6) {
        return 1.0;
    }
    let s = sin(t) / t;
    return s * s;
}

// delta~(k) in wb -> three spectral gradient components of Phi~ in wa[c * N3 + idx]
@compute @workgroup_size(64, 1, 1)
fn pm_greens(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= N3) { return; }
    let d = decode(i);
    var m = vec3<f32>(f32(d.y), f32(d.z), f32(d.w));
    if (m.x >= 16.0) { m.x = m.x - 32.0; }
    if (m.y >= 16.0) { m.y = m.y - 32.0; }
    if (m.z >= 16.0) { m.z = m.z - 32.0; }
    let msq = dot(m, m);
    var g = 0.0;
    // G(0) = 0 and spherical Nyquist truncation
    if (msq > 0.25 && msq < 256.0) {
        let k2 = TWO_PI * TWO_PI * msq;
        let pi_over_n = 3.141592653589793 / f32(N);
        let w = sinc2(pi_over_n * m.x) * sinc2(pi_over_n * m.y) * sinc2(pi_over_n * m.z);
        g = -1.0 / (k2 * max(w * w, 1.0e-5));
    }
    let phi = wb[i] * g;
    for (var c = 0u; c < 3u; c = c + 1u) {
        let kc = TWO_PI * m[c];
        // i * k * phi
        wa[c * N3 + i] = vec2<f32>(-kc * phi.y, kc * phi.x);
    }
}

// inverse transforms act on all three gradient components
@compute @workgroup_size(64, 1, 1)
fn inv_x(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= 3u * N3) { return; }
    let d = decode(gid.x);
    wb[gid.x] = dft_a(d.x, d.yzw, 0u, 1.0);
}
@compute @workgroup_size(64, 1, 1)
fn inv_y(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= 3u * N3) { return; }
    let d = decode(gid.x);
    wa[gid.x] = dft_b(d.x, d.yzw, 1u, 1.0);
}
@compute @workgroup_size(64, 1, 1)
fn inv_z(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= 3u * N3) { return; }
    let d = decode(gid.x);
    wb[gid.x] = dft_a(d.x, d.yzw, 2u, 1.0);
}

// real part / N^3 -> force_grid texture (rgb = grad Phi~, a = evolved projected density rho/rho_bar
// for the GET channel)
@compute @workgroup_size(64, 1, 1)
fn pm_store(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= N3) { return; }
    let z = i / (N * N);
    let y = (i / N) % N;
    let x = i % N;
    let s = 1.0 / f32(N3);
    let gx = wb[i].x * s;
    let gy = wb[N3 + i].x * s;
    let gz = wb[2u * N3 + i].x * s;
    let alpha = rho_proj[i];
    textureStore(force_out, vec3<i32>(i32(x), i32(y), i32(z)), vec4<f32>(gx, gy, gz, alpha));
}
