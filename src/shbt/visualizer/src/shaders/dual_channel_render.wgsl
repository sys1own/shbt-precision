// Dual-channel particle render pass (shbt6 visual enhancements).
// Channel A (visible_gauge_glow): emission & ionization weighted by the
// gauge-charge state; unquenched anti-baryons carry an oscillating 410 nm
// violet fringe (Enhancement 5), active seeds glow as starburst cores.
// Channel B (passive_metric_distortion): gravitational lensing shear and
// ghost mass density, persisting across de-rendering (E_munu = 0
// conserved); quenched particles emit a Landauer-debt blackbody heat map
// (Enhancement 2) and are billboard-stretched along the local tidal shear
// direction theta_shear = 0.5 atan2(2*gamma_2, gamma_1) (Enhancement 6).
// History crystallization flashes (Enhancement 9): expanding causal-limit
// shockwaves r(t) = c (t - t_GET) around rank-one GET acquisitions.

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

struct Camera {
    view_proj: mat4x4<f32>,
    // x: point extent (clip units), y: box_size, z: unwrap_transition
    // (0 = comoving bulk 3D, 1 = boundary CFT torus), w: redshift.
    params: vec4<f32>,
    // xyz: camera world position, w: relativistic Doppler beaming flag.
    aux: vec4<f32>,
    // x/y: viewport size in pixels; z/w: min/max splat radius in pixels
    // (dynamic SPH splat sizing, Thm 9.16).
    params2: vec4<f32>,
    // UIIPM projection channel (read-only metadata, host-computed):
    // x: Stinespring angle theta (rad), y: vis_scale = eta_A / (10/33)
    // with eta_A = cos^2(theta), z: dark_scale = eta_D / (23/33) with
    // eta_D = sin^2(theta), w: regime flag (0 = Regime II autonomous,
    // 1 = Regime I coupled). vis_scale == dark_scale == 1.0 exactly at the
    // canonical lock theta_0 = asin(sqrt(23/33)) = 0.98785499 rad.
    uiipm: vec4<f32>,
    // Interactive research tools (all 0.0 in canonical default mode):
    // x: render_mode (0 = Splats, 1 = WHIM Volumetric, 2 = Cosmic Web Topology),
    // y: rsd_mode (0 = Real-Space, 1 = RSD, 2 = 2LPT),
    // z: slab_active (0 = off, 1 = 2D tomography slice),
    // w: slab_depth in [0, 1].
    research: vec4<f32>,
};

// Emergent seed defect record (seed_emergence.wgsl output).
struct SeedDefectRecord {
    position: vec4<f32>,
    dynamics: vec4<f32>,
};

// History crystallization event written by causal_point_get.wgsl.
struct CrystallizationEvent {
    origin: vec3<f32>,
    start_time: f32,
    intensity: f32,
    _pad: f32,
};

// Velocity conventions (shbt8): particle.velocity stores the
// supercomoving momentum p_tilde; the physical peculiar velocity is
// v = p_tilde * V_0 / a with V_0 = H_0 * L_box ~ 2.0e4 km/s for the
// canonical 200 Mpc/h patch. Doppler beaming uses the physical beta.
const V0_KMS: f32 = 20000.0;
const C_SPEED: f32 = 299792.458;

// Thermal Stinespring channel overlap (shbt7 Section 4 / Thm 9.10):
// Channel-A visibility follows the anti-baryon scaling dimension
// Delta_Bbar = 26/3 across the modular crossover z_N = 7.356e10,
//   w_vis(z) = (1 - eta_D) + eta_D / (1 + (z_N/z)^Delta),
// with eta_D = 23/33. Channel-B emission is independent of w_vis.
const ETA_D: f32 = 0.6969696970;   // 23/33
const Z_N: f32 = 7.356e10;         // modular crossover redshift
const DELTA_BBAR: f32 = 8.6666667; // 26/3 anti-baryon scaling dimension
const GAMMA_CFT: f32 = 1.4339826830; // Cardy capacity ceiling (1325/924)
const Z_REF_CARDY: f32 = 17.0;     // condensation onset reference

// Cardy capacity ceiling in normalized units (mirror of the
// seed_emergence kernel): n_limit ~ gamma_CFT ((1+z)/18)^7.5.
fn cardy_limit_norm(z: f32) -> f32 {
    let rel = clamp((1.0 + z) / (1.0 + Z_REF_CARDY), 1.0e-3, 50.0);
    return GAMMA_CFT * pow(rel, 7.5);
}

// Logarithmic redshift easing chi_z over the simulation domain
// log10(z) in [-3, 14]: splat size eases continuously with the log
// scrub so early-universe markers do not collapse or pop (Thm 9.13).
fn chi_redshift(z: f32) -> f32 {
    return clamp((log2(max(z, 1.0e-3)) * 0.30103 + 3.0) / 17.0, 0.0, 1.0);
}

// Returns (w_vis(z), d w_vis / d z) — the thermal isometric overlap and
// its cooling rate across the modular crossover (shbt8 spec signature).
fn evaluate_stinespring_channel(z: f32) -> vec2<f32> {
    if (z <= 0.0 || z < 1.0e8) {
        return vec2<f32>(1.0 - ETA_D, 0.0);
    }
    if (z > 1.0e13) {
        return vec2<f32>(1.0, 0.0);
    }
    let zz = max(z, 1.0e-3);
    let ratio = clamp(Z_N / zz, 1.0e-4, 1.0e4);
    let power = pow(ratio, DELTA_BBAR);
    let denom = 1.0 + power;
    let w_vis = (1.0 - ETA_D) + ETA_D / denom;
    let dw_dz = ETA_D * power * DELTA_BBAR / (zz * denom * denom);
    return vec2<f32>(w_vis, dw_dz);
}

// Padé rational blackbody transfer function (Theorem 17)
fn pade_blackbody_rgb(temp_kelvin: f32) -> vec3<f32> {
    let theta = clamp(temp_kelvin / 1000.0, 2.5, 25.0);
    let theta2 = theta * theta;

    let r_num = 1.0254 + 0.18021 * theta + 0.0012541 * theta2;
    let r_den = 1.0 + 0.21140 * theta + 0.0012850 * theta2;
    let r = clamp(r_num / r_den, 0.0, 1.25);

    let g_num = -0.41205 + 0.35822 * theta + 0.0082410 * theta2;
    let g_den = 1.0 + 0.22415 * theta + 0.0115200 * theta2;
    let g = clamp(g_num / g_den, 0.0, 1.10);

    let b_num = -1.21500 + 0.31250 * theta + 0.0241800 * theta2;
    let b_den = 1.0 + 0.18210 * theta + 0.0240500 * theta2;
    let b = clamp(b_num / b_den, 0.0, 1.35);

    return max(vec3<f32>(r, g, b), vec3<f32>(0.0));
}

fn blackbody_to_linear_rgb(t_kelvin: f32) -> vec3<f32> {
    return pade_blackbody_rgb(t_kelvin);
}

// Thermodynamic mapping (Theorem 23 / shbt17): the web's effective temperature follows the projected
// overdensity on a log scale, u = log2(rho), piecewise-linear through
//   rho 1-1.7 -> 5300-5800 K amber-gold (diffuse gas),  2.5 -> 6500 K gold,  4.3 -> 13500 K white-cyan,
//   rho 8 -> 19300 K pale blue,  16+ -> ~21500 K blue-white (cores; seeds reach 24000 K)
// and condensed instanton seeds (sigma > 1) are driven toward the 24000 K stellar-blue asymptote.
fn compute_effective_temperature(rho_b: f32, sigma: f32) -> f32 {
    let u = clamp(log2(max(rho_b, 0.5)), -1.0, 7.0);
    // Piecewise-linear in u: saturated amber-gold up to rho ~ 2.4, then a fast crossing of the low-chroma
    // 7000-10000 K band (which reads as muddy beige on a dark ground) to blue-white by rho ~ 4.
    let t_web = 4200.0 + 400.0 * clamp(u + 1.0, 0.0, 1.0) + 700.0 * clamp(u, 0.0, 1.0)
        + 500.0 * clamp(u - 0.8, 0.0, 0.5) / 0.5 + 7000.0 * clamp(u - 1.3, 0.0, 0.8) / 0.8
        + 5800.0 * clamp(u - 2.1, 0.0, 0.9) / 0.9 + 3000.0 * clamp(u - 3.0, 0.0, 1.8) / 1.8;
    let core_activation = tanh(0.35 * max(0.0, sigma - 1.0));
    return clamp(mix(t_web, 24000.0, core_activation), 4200.0, 24000.0);
}

fn compute_thermodynamic_state(rho_b: f32, sigma: f32, mass_seed: f32) -> vec4<f32> {
    let t_eff = compute_effective_temperature(rho_b, sigma);
    let void_weight = smoothstep(0.08, 0.25, rho_b);
    let surface_brightness = void_weight * (0.65 * rho_b + 2.2 * sigma * sigma);
    let debt_activation = clamp(sigma - 0.8, 0.0, 1.0);
    return vec4<f32>(t_eff, surface_brightness, debt_activation, sigma);
}

// Blackbody thermal color mapping (Tanner Helland approximation):
// maps an effective Kelvin temperature onto an RGB tint.
fn kelvin_to_rgb(temp_kelvin: f32) -> vec3<f32> {
    let t = clamp(temp_kelvin, 1000.0, 40000.0) / 100.0;
    var r: f32;
    var g: f32;
    var b: f32;

    if (t <= 66.0) {
        r = 1.0;
        g = clamp((99.4708025861 * log(max(t, 1.0)) - 161.1195681661) / 255.0, 0.0, 1.0);
    } else {
        r = clamp((288.1221695283 * pow(t - 60.0, -0.0755148492)) / 255.0, 0.0, 1.0);
        g = clamp((285.6773943610 * pow(t - 60.0, -0.0507658035)) / 255.0, 0.0, 1.0);
    }

    if (t >= 66.0) {
        b = 1.0;
    } else if (t <= 19.0) {
        b = 0.0;
    } else {
        b = clamp((138.5177312231 * log(t - 10.0) - 305.0447927307) / 255.0, 0.0, 1.0);
    }

    return vec3<f32>(r, g, b);
}

// Landauer heat map (Enhancement 2): logarithmic blackbody emission profile
// over the accumulated bit-erasure debt Delta N.
fn compute_landauer_emission(debt: f32) -> vec3<f32> {
    // Normalizes debt across logarithmic operational scales up to 10^12 GW
    let norm = clamp(log(max(debt, 1.0)) / 27.63, 0.0, 1.0);
    let deep_red = vec3<f32>(0.55, 0.01, 0.0);
    let amber = vec3<f32>(1.0, 0.38, 0.05);
    let incandescent_white = vec3<f32>(0.95, 0.92, 1.0);

    var heat = mix(deep_red, amber, smoothstep(0.05, 0.55, norm));
    heat = mix(heat, incandescent_white, smoothstep(0.55, 1.0, norm));
    return heat * (norm * 3.8);
}

// Baryogenesis color map (shbt8 Phase 2): Channel-A baryons (10/33
// sector) render solar-gold (1.0, 0.85, 0.5); unquenched anti-baryons
// (23/33 sector) burn electric-violet (0.8, 0.2, 1.0) at z > 1e12 and
// pass through a thermal cooling gradient over z in [1e12, 1e9] as the
// Stinespring visibility weight w_vis -> 0. Below z = 1e9 anti-baryon
// Channel-A emission is extinguished — they persist only as Channel-B
// gravitational ghosts.
fn resolve_charge_color(p: Particle, time: f32, z: f32) -> vec4<f32> {
    let has_unquenched_charge = (p.charge_flags & 1u) != 0u;

    if (p.channel == 0u) {
        if (has_unquenched_charge && z < 1.0e13 && z > 1.0e9) {
            // Topological baryogenesis de-rendering window [1e12, 1e9]
            let osc = sin(time * 28.0 + dot(p.position, vec3<f32>(12.0)));
            let electric_violet = vec3<f32>(0.75, 0.25, 0.95);
            // Thermal cooling gradient: effective temperature slides
            // 40000 K -> 2500 K as z sweeps 1e12 -> 1e9.
            let cool = clamp((1.0e12 - z) / (1.0e12 - 1.0e9), 0.0, 1.0);
            let t_eff = 2500.0 + (40000.0 - 2500.0) * (1.0 - cool);
            let cooling = kelvin_to_rgb(t_eff);
            let tint = mix(electric_violet, cooling, cool * 0.8);
            // Anti-baryon visibility floor: w_vis -> 0 below z = 1e9.
            let vis_gate = smoothstep(1.0e9, 3.0e9, z);
            return vec4<f32>(tint * (0.8 + 0.2 * osc), 0.95 * vis_gate);
        }
        return vec4<f32>(1.0, 0.85, 0.5, 0.9);  // Solar-gold baryon (10/33)
    }
    return vec4<f32>(0.12, 0.14, 0.22, 0.25);   // Quenched Channel B ghost
}

@group(0) @binding(0) var<storage, read> particles: array<Particle>;
@group(0) @binding(1) var<uniform> camera: Camera;

@group(1) @binding(0) var<storage, read> events: array<CrystallizationEvent>;
@group(1) @binding(1) var<uniform> event_count: u32;
@group(1) @binding(2) var<storage, read> active_seeds: array<SeedDefectRecord, 1024>;
@group(1) @binding(3) var<storage, read> seed_state: array<u32, 4>;

// History crystallization flash (Enhancement 9): incandescent shockwave at
// the causal limit r(t) = c * (t - t_GET).
fn sample_crystallization_flash(pos: vec3<f32>, time: f32) -> vec3<f32> {
    var emission = vec3<f32>(0.0);
    let c = 1.95;
    let wave_thickness = 0.035;
    let count = min(event_count, 32u);

    for (var i = 0u; i < count; i = i + 1u) {
        let ev = events[i];
        let dt = time - ev.start_time;
        if (dt > 0.0 && dt < 0.55) {
            let radius = dt * c;
            let dist = distance(pos, ev.origin);
            let profile = exp(-pow((dist - radius) / wave_thickness, 2.0));
            let fade = 1.0 - (dt / 0.55);
            // 0.25: 64 concurrent condensation shells cover the whole box;
            // any higher gain fuses them into a uniform cyan-white wash.
            let cyan_flash = vec3<f32>(0.7, 0.95, 1.0) * (ev.intensity * 0.25);
            emission += cyan_flash * (profile * fade);
        }
    }
    return emission;
}

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) @interpolate(flat) world_pos: vec3<f32>,
    // Channel-A flux normalisation 1/CHANNEL_A_FOOTPRINT^2 for baryons, 1 for dark ghosts. (Replaces the former
    // vis_factor varying, which is a pure function of `channel` and is now derived in the fragment stage.)
    @location(1) @interpolate(flat) a_gain: f32,
    @location(2) @interpolate(flat) mass: f32,
    @location(3) point_coord: vec2<f32>,
    @location(4) @interpolate(flat) branch_hash: f32,
    @location(5) @interpolate(flat) seed_glow: f32,
    // Channel-B stacking normalisation (replaces the retired, identically-zero causal_env): per-fragment
    // convergence/shear are scaled by (K0 / splat_px)^2 / KAPPA_STACK so that the projected convergence is a
    // kernel-size-independent surface density (a mass-conserving deposit) of order unity.
    @location(6) @interpolate(flat) kappa_norm: f32,
    @location(7) @interpolate(flat) doppler_rgb: vec3<f32>,
    @location(8) @interpolate(flat) linear_depth: f32,
    @location(9) @interpolate(flat) landauer_debt: f32,
    @location(10) @interpolate(flat) channel: u32,
    @location(11) @interpolate(flat) charge_flags: u32,
    @location(12) @interpolate(flat) seed_debt: f32,
    // Normalized incubation density ratio n_local/mean written by
    // cs_advance_particles (Thm 9.13 cyan precursor glow).
    @location(13) @interpolate(flat) n_local: f32,
    // Depth-slab weight (thin projection slab through the box centre).
    @location(14) @interpolate(flat) slab_w: f32,
    // Crystallization-flash emission: depends only on the particle centre and the epoch,
    // so it is evaluated once per vertex instead of once per fragment (32-event loop).
    @location(15) @interpolate(flat) flash_rgb: vec3<f32>,
};

struct GBufferOutput {
    @location(0) visible_gauge_glow: vec4<f32>,        // Channel A: Emission & Ionization
    @location(1) passive_metric_distortion: vec4<f32>, // Channel B: Lensing Shear & Ghost Mass
};

// 1. Strict SPH density contraction: prevents dense regions from ballooning into solid sheets
fn compute_sph_radius(rho_b: f32, sigma: f32) -> f32 {
    let rho_excess = max(0.0, rho_b - 0.8);
    // Compress radius as density increases to preserve fine filament threads
    let density_compression = pow(1.0 + 0.65 * rho_excess, -0.33333333);
    let topo_compression = 1.0 / (1.0 + 25.092857 * sigma * sigma);
    let base_splat_radius = 1.0;
    return base_splat_radius * density_compression * topo_compression;
}

// Two draws share one billboard vertex stage: the baryon pass (writes Channel A + B) and the
// dark-branch pass (Channel-B ghosts only; its Channel-A target has an empty write mask, so the
// zero Channel-A output of ghosts costs no blend work). Each pass culls the other class first.
@vertex
fn vs_particle_billboard(
    @builtin(vertex_index) vertex_index: u32,
    @builtin(instance_index) instance_index: u32,
) -> VertexOutput {
    return billboard_vertex(vertex_index, instance_index, false);
}

@vertex
fn vs_particle_billboard_dark(
    @builtin(vertex_index) vertex_index: u32,
    @builtin(instance_index) instance_index: u32,
) -> VertexOutput {
    return billboard_vertex(vertex_index, instance_index, true);
}

fn billboard_vertex(vertex_index: u32, instance_index: u32, dark_pass: bool) -> VertexOutput {
    var out: VertexOutput;
    let p = particles[instance_index];
    if ((p.channel == 1u) != dark_pass) {
        out.clip_position = vec4<f32>(0.0, 0.0, -2.0, 1.0);
        return out;
    }

    // Comoving box [0, box] -> centered world coordinates [-box/2, box/2].
    var world = p.position - vec3<f32>(camera.params.y * 0.5);
    // Interactive Coordinate Representation (Key R): 0 = Real-Space (canonical),
    // 1 = Redshift-Space Distortions (line-of-sight peculiar velocity displacement),
    // 2 = 2LPT Lagrangian displacement field offset.
    if (camera.research.y > 0.5 && camera.research.y < 1.5) {
        let los = normalize(world - camera.aux.xyz);
        let v_los = dot(p.velocity, los);
        world += los * clamp(v_los * 18.0, -35.0, 35.0);
    } else if (camera.research.y >= 1.5) {
        world += clamp(p.velocity * 14.0, vec3<f32>(-30.0), vec3<f32>(30.0));
    }
    // Interactive 2D Slab Tomography Slicer (Key S): clip particles outside the
    // active Z-slice [slab_depth - 0.06, slab_depth + 0.06] in normalized box coords.
    if (camera.research.z > 0.5) {
        let u_z = p.position.z / max(camera.params.y, 1.0);
        if (abs(u_z - camera.research.w) > 0.06) {
            out.clip_position = vec4<f32>(0.0, 0.0, -2.0, 1.0);
            return out;
        }
    }
    // Boundary unwrapping: blend the depth coordinate onto the screen as
    // unwrap_transition (camera.params.z) goes 0 -> 1.
    world.z *= 1.0 - camera.params.z;

    // Triangle-strip corner order (draw(0..4) per particle instance).
    var corners = array<vec2<f32>, 4>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, 1.0),
    );
    var corner = corners[vertex_index];

    // Tidal shear billboard stretch (Enhancement 6): Channel-B ghosts are
    // deformed along theta_shear = 0.5 atan2(2*gamma_2, gamma_1) with an
    // area-preserving strain matrix (Eq. 358).
    if (p.channel == 1u) {
        let g1 = p.shear.x;
        let g2 = p.shear.y;
        let g_mag = length(vec2<f32>(g1, g2));
        let theta = 0.5 * atan2(2.0 * g2, g1);

        let ct = cos(theta);
        let st = sin(theta);
        let rot = mat2x2<f32>(ct, -st, st, ct);
        let inv_rot = mat2x2<f32>(ct, st, -st, ct);
        let strain = mat2x2<f32>(1.0 + g_mag * 2.2, 0.0, 0.0, 1.0 / (1.0 + g_mag * 2.2));

        corner = rot * strain * inv_rot * corner;
    }

    var clip = camera.view_proj * vec4<f32>(world, 1.0);

    // Thin projection slab: a full-box line-of-sight integral (~30 cells deep)
    // averages the web away, so the visible matter is the Gaussian slab of
    // thickness ~box/4 centred on the box centre (distance |cam - origin|).
    // Outside ~2.2 sigma the particle is culled before rasterisation.
    let slab_sigma = 0.12 * camera.params.y;
    let slab_u = (clip.w - length(camera.aux.xyz)) / slab_sigma;
    let slab_w = select(exp(-slab_u * slab_u), 1.35, camera.research.z > 0.5);

    let z_cam = camera.params.w;
    // Seed condensation window (z in [2, 30]): the only epochs where seed proximity
    // (seed_glow / seed_debt) can reach the fragment stage.
    let seed_window = z_cam <= 30.0 && z_cam >= 2.0;
    // Early-out: slab-culled particles outside the seed window skip all remaining vertex work.
    if (slab_w < 0.008 && !seed_window) {
        out.clip_position = vec4<f32>(0.0, 0.0, -2.0, 1.0);
        return out;
    }
    let branch_hash = fract(sin(f32(instance_index) * 12.9898) * 43758.5453);

    // Emergent seed attractor markers: distance to the closest active
    // condensation centroid in normalized box units (no hardcoded wells).
    let u_norm = fract(p.position / camera.params.y);
    var d_min = 1.0e9;
    var seed_debt = 0.0;
    let n_seeds = select(0u, min(seed_state[1], 256u), seed_window);
    for (var si = 0u; si < n_seeds; si = si + 1u) {
        let seed = active_seeds[si];
        if (seed.position.w > 0.5) {
            let s_norm = seed.position.xyz / camera.params.y;
            var dd = abs(u_norm - s_norm);
            dd = min(dd, vec3<f32>(1.0) - dd);
            let d = length(dd);
            // Carry the closest defect's Landauer dissipation power
            // P_debt = M_seed * 906 GW for the thermal corona (shbt7 5.3).
            seed_debt = select(seed_debt, seed.dynamics.z, d < d_min);
            d_min = min(d_min, d);
        }
    }

    // Seed condensation window z in [2, 30]: particles co-moving with an
    // emergent basin render as compact attractor markers.
    var seed_glow = 0.0;
    if (z_cam <= 30.0 && z_cam >= 2.0 && d_min < 0.025) {
        seed_glow = 1.0 - d_min / 0.025;
    }

    // Dynamic SPH splat radius in pixels (shbt11 / Thm 9.16): the
    // hydrodynamic smoothing length shrinks with the cube root of the
    // local overdensity, contracts under boundary-capacity saturation
    // sigma = N_local/N_limit, and projects through the camera distance.
    let cam_pos_w = camera.aux.xyz;
    let cam_dist = max(1.0e-3, length(world - cam_pos_w));
    // Incubation density carried on pad.x. Before incubation ignites (z > 30)
    // or before grid deposit, default to mean density rho_b = 1.0.
    var rho_b = p.pad.y;   // CIC-interpolated incubation density (pad.x is the NGP cell value used by the physics)
    if (z_cam > 30.0 || rho_b <= 0.0) {
        rho_b = 1.0;
    }
    // Discriminate between diffuse filaments (rho_b ~ 0.5 - 2.5) where sigma ~ 0
    // (allowing full SPH filament bridging without artificial topological collapse)
    // and condensed cluster cores / seeds where sigma > 0.8 contracts the core.
    let sigma = max(seed_glow, max(0.0, rho_b - 2.5) / 3.0);
    let min_px = max(camera.params2.z, 0.5);
    let max_px = max(camera.params2.w, min_px);
    let ref_dist = 280.0;
    let sph_radius = compute_sph_radius(rho_b, sigma);
    // SPH kernel support: smoothing length h = ~2 d_p (d_p = box/64 interparticle
    // spacing) so the particle lattice is resolved as a continuous density field
    // rather than as a regular dot grid. 19 px at the 280-unit reference distance
    // corresponds to a Gaussian sigma of ~2.2 box units.
    // Linear-epoch regime (z > 5): the field is a smooth lattice (epoch gain 0.015), so the
    // kernel relaxes to 5 px; fragment cost scales with the kernel area.
    let kernel_px = mix(11.0, 5.0, smoothstep(5.0, 8.0, z_cam));
    var splat_px = (kernel_px * max(sph_radius, 0.45) + 0.0 * (min_px + max_px)) * (ref_dist / cam_dist);
    // Early-universe fluid smoothing: for z > 15 low-density gas splats are
    // enlarged so Cartesian lattice points merge into a continuous medium.
    let early_fluid = smoothstep(15.0, 40.0, z_cam)
        * (1.0 - smoothstep(1.0, 3.0, rho_b));
    splat_px = splat_px * (1.0 + 0.0 * early_fluid);

    if (seed_glow > 0.0) {
        splat_px = splat_px * 1.15;
    }
    // Active-baryon branch renders slightly larger so the 10/33 share stays
    // legible against the 23/33 anti-baryon population.
    if (branch_hash >= (23.0 / 33.0)) {
        splat_px = splat_px * 1.25;
    }
    // Log-redshift easing (chi_z): splat extent grows 15% toward the
    // de Sitter floor so late-time structure stays resolved.
    splat_px = splat_px * (1.0 + 0.15 * (1.0 - chi_redshift(z_cam)));
    // Absolute 16 px cap (spec) once the seed/branch/chi multipliers land; 1.2 px floor for smooth continuity.
    let a_scale = select(CHANNEL_A_FOOTPRINT, 1.0, dark_pass);
    splat_px = clamp(splat_px * a_scale, 1.2, 36.0);
    // Pixels -> NDC half-extent per axis (clip-space offset * w).
    let psize_x = splat_px * 2.0 / max(camera.params2.x, 1.0);
    let psize_y = splat_px * 2.0 / max(camera.params2.y, 1.0);

    // Channel-B surface-density normalisation. The 19 px SPH kernel stacks ~10^2 splats per pixel, so the
    // raw per-fragment weights (0.05-0.2) summed to kappa ~ 150 (max ~ 560) and gamma ~ 20-80; the post
    // pass differentiates kappa to get the lens deflection, which then displaced the radiance lookup by
    // tens of pixels (liquid swirls / salt-and-pepper speckle). Dividing by the splat area makes the
    // deposited convergence independent of the kernel size; KAPPA_STACK sets the unit (p99 kappa ~ 1).
    let kappa_norm = pow(KAPPA_REF_SPLAT_PX / max(splat_px, 1.0), 2.0) / KAPPA_STACK;

    clip.x += corner.x * psize_x * clip.w;
    clip.y += corner.y * psize_y * clip.w;

    out.clip_position = clip;
    out.world_pos = world;
    out.a_gain = 1.0 / (a_scale * a_scale);
    out.mass = p.grav_mass;
    out.point_coord = corner * 0.5 + vec2<f32>(0.5);
    out.branch_hash = branch_hash;
    out.seed_glow = seed_glow;
    out.kappa_norm = kappa_norm;
    out.landauer_debt = p.landauer_debt;
    out.seed_debt = seed_debt;
    out.channel = p.channel;
    out.charge_flags = p.charge_flags;
    out.n_local = rho_b;
    out.slab_w = slab_w;
    out.flash_rgb = sample_crystallization_flash(world, z_cam * 0.01);
    if (slab_w < 0.008 && seed_glow <= 0.0) {
        out.clip_position = vec4<f32>(0.0, 0.0, -2.0, 1.0);
    }

    // Relativistic Doppler beaming: line-of-sight velocity beta_los,
    // Doppler factor D = sqrt(1 - beta^2) / (1 - beta_los), cubic
    // intensity boost I_obs = I_0 * D^3 with a blackbody color shift.
    let dist_cam = cam_dist;
    let to_cam = cam_pos_w - world;
    let n_los = to_cam / max(dist_cam, 1.0e-5);
    let a_cam = 1.0 / (1.0 + max(z_cam, -0.999));
    let v_phys = p.velocity * (V0_KMS / a_cam); // p_tilde -> km/s
    let v_mag = length(v_phys);
    let beta = clamp(v_mag / C_SPEED, 0.0, 0.999);
    let beta_los = clamp(dot(v_phys, n_los) / C_SPEED, -0.999, 0.999);
    var doppler_factor = 1.0;
    if (camera.aux.w > 0.5) {
        doppler_factor = sqrt(1.0 - beta * beta) / (1.0 - beta_los);
    }
    let eff_temp = 6500.0 * doppler_factor;
    out.doppler_rgb = kelvin_to_rgb(eff_temp) * pow(doppler_factor, 3.0);
    out.linear_depth = dist_cam;

    return out;
}

@fragment
fn fs_render_dual_channel(in: VertexOutput) -> GBufferOutput {
    var output: GBufferOutput;

    // Gaussian splat profile (shbt8 Phase 2): soft radial falloff
    // exp(-d^2 * 3.5) in quad-radius units replaces the hard-edged
    // point sprite.
    let quad_r = in.point_coord * 2.0 - vec2<f32>(1.0);
    let dist_sq = dot(quad_r, quad_r);
    let dist_from_center = sqrt(dist_sq);
    // Circular splat support (Thm 9.13): discard beyond unit quad
    // radius so the Gaussian never leaves square corner artifacts.
    if (dist_sq > 1.0) {
        discard;
    }

    let z = camera.params.w;
    let rho_b = max(in.n_local, 0.0);
    // Discriminate between diffuse filaments (rho_b ~ 0.5 - 2.5) where sigma ~ 0
    // and condensed cluster cores / seeds where sigma > 0.8 activates the Landauer corona.
    let sigma = max(in.seed_glow, max(0.0, rho_b - 2.5) / 3.0);
    let r2 = dist_sq;
    let splat_profile = exp(-3.5 * r2);
    let core_intensity = splat_profile;

    // Multi-tier thermodynamic transfer (shbt11 / Thm 9.16): the C-infty
    // state (rho_b, sigma) -> (T_eff, I_vis). mass_seed is the
    // log-normalized mass of the nearest condensed defect, M_seed =
    // P_debt / 906 GW in solar units; (1 + 0.1 m_log) stays a bounded
    // corona gain rather than a raw solar-mass multiplier.
    let mass_seed_log = log(1.0 + max(in.seed_debt, 0.0) / 906.0) * 0.4342945;
    // Capacity-saturated branch: past sigma ~ 8 the debt activation and
    // Landauer luminance are fully in their asymptotes, so clamping the
    // transfer input keeps surface_brightness finite (and the tone map
    // NaN-free) without changing the thermodynamic knee.
    let thermo = compute_thermodynamic_state(rho_b, min(sigma, 8.0), mass_seed_log);
    let spectral_rgb = blackbody_to_linear_rgb(thermo.x);

    // Channel A: Visible Gauge Emission via the charge-state color map.
    let is_dark_branch = in.channel == 1u;
    var charge_col = resolve_charge_color(
        Particle(vec3<f32>(0.0), in.channel, vec3<f32>(0.0), in.charge_flags,
                 vec4<f32>(0.0), 0.0, in.mass, vec2<f32>(0.0)),
        in.linear_depth * 0.001,
        z
    );

    let delta_b = max(0.0, rho_b - 0.85);
    // Emission-measure transfer: collisional emissivity scales as rho^2, so the
    // projected web carries the density contrast of the sampled field instead of
    // the (nearly flat) column density; void cells (rho < 0.25) stay dark.
    let void_weight = smoothstep(0.25, 0.90, rho_b);
    if (void_weight <= 0.001 && !is_dark_branch) {
        discard;
    }

    // First-principles self-absorbing radiative transfer:
    // I = I_bb * (1 - exp(-d_tau)) with mass absorption coefficient kappa = 0.045
    let kappa_abs = 0.045;
    let d_tau = kappa_abs * delta_b;
    let self_absorbed_lum = 1.0 - exp(-d_tau);
    let rho3 = pow(max(rho_b, 1.0e-4), EMISSION_EXPONENT);
    let emission_measure = rho3 / (1.0 + 0.10 * rho3);
    let slab_gain = in.slab_w;
    let compressed_lum = void_weight * 0.0095 * emission_measure * slab_gain + 0.0 * self_absorbed_lum;

    // Planckian palette: the emission colour is the blackbody chromaticity of T_eff(rho) (Pade transfer,
    // Theorem 17) normalised to unit peak channel, so luminance is carried by the emission measure below
    // and temperature only sets the hue (gold -> white -> pale blue/cyan-white).
    let col_seed = vec3<f32>(0.66, 0.84, 1.00);   // hot instanton core: blue-white (matches the 24000 K asymptote / ACES corona tint)
    let t_planck = compute_effective_temperature(rho_b, min(in.seed_glow * 3.0, 8.0));
    let bb = blackbody_to_linear_rgb(t_planck);
    // The Pade/Helland blackbody chromaticities are display-referred (sRGB-encoded); decode to linear light
    // before the additive splat accumulation and unit-luminance normalise, so the final sRGB encoding returns
    // saturated gold / white / blue instead of lifting every hue toward pale tan.
    let bb_lin = pow(bb / max(max(bb.r, bb.g), max(bb.b, 1.0e-4)), vec3<f32>(2.2));
    let base_planck = bb_lin / max(dot(bb_lin, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.05);
    var base_color = mix(base_planck, col_seed, smoothstep(0.7, 1.8, in.seed_glow));

    // Interactive Render Mode (Key W): 0 = canonical Particle Splats,
    // 1 = WHIM Volumetric (shock-heated warm-hot gas palette),
    // 2 = Cosmic Web Topology (T-Web Void/Sheet/Filament/Knot morphology).
    var mode_gain = 1.0;
    if (camera.research.x > 0.5 && camera.research.x < 1.5) {
        let whim_cool = vec3<f32>(0.08, 0.78, 0.92);
        let whim_warm = vec3<f32>(0.22, 0.96, 0.58);
        let whim_hot  = vec3<f32>(1.00, 0.52, 0.14);
        let t_whim = smoothstep(0.5, 4.0, rho_b);
        base_color = mix(mix(whim_cool, whim_warm, smoothstep(0.3, 1.8, rho_b)), whim_hot, t_whim);
        mode_gain = 1.25;
    } else if (camera.research.x >= 1.5) {
        let c_void = vec3<f32>(0.18, 0.28, 0.92);
        let c_sheet = vec3<f32>(0.10, 0.75, 1.00);
        let c_fil = vec3<f32>(0.10, 0.96, 0.68);
        let c_knot = vec3<f32>(1.00, 0.78, 0.12);
        var topo = mix(c_void, c_sheet, smoothstep(0.4, 1.1, rho_b));
        topo = mix(topo, c_fil, smoothstep(1.1, 2.4, rho_b));
        topo = mix(topo, c_knot, smoothstep(2.4, 4.5, rho_b));
        base_color = topo;
        mode_gain = 1.30;
    }

    // Splat emission with clean Gaussian falloff
    var emission = base_color * (compressed_lum * splat_profile * 1.5 * in.a_gain * mode_gain);

    // Restrained Landauer corona on active instanton seeds
    if (sigma > 0.7 && !is_dark_branch) {
        let corona_profile = pow(max(0.0, 1.0 - r2), 3.5) * 0.08;
        emission += col_seed * (0.693147 * sigma * 0.10 * corona_profile);
    }

    // Effective visibility weight: unquenched baryons glow fully; quenched Channel-B ghosts are dimmed.
    let vis_factor = select(1.0, 0.25, in.channel == 1u);
    let dark_ghost_weight = (1.0 - vis_factor) * in.mass;

    // Stinespring carrying fractions: eta_v ramps down while the
    // quenched share eta_d ramps up across the modular crossover.
    let w_vis_pre = evaluate_stinespring_channel(z).x;
    let quench_frac = 1.0 - w_vis_pre;
    let eta_v = max(0.05, w_vis_pre);
    let eta_d = quench_frac;

    if (is_dark_branch) {
        // Channel B is strictly non-emissive by default
        emission = vec3<f32>(0.0);
    } else if (z > 1.0e9 && (in.charge_flags & 1u) != 0u) {
        // Topological baryogenesis de-rendering window [1e12, 1e9]:
        // unquenched anti-baryons cool from electric-violet to dark
        emission = charge_col.rgb * (charge_col.a / 0.95) * (compressed_lum * splat_profile);
    }
    let pulse = 0.75 + 0.25 * sin(in.branch_hash * 40.0 + z * 0.7);

    // Apply relativistic beaming: thermal tint keyed to the Doppler-
    // shifted effective temperature plus the cubic intensity boost.
    let doppler_boost = max(in.doppler_rgb, vec3<f32>(0.0));
    var glow_rgb = emission * doppler_boost;
    var glow_a = vis_factor * core_intensity * void_weight;

    // History crystallization shockwave (Enhancement 9).
    glow_rgb += in.flash_rgb * core_intensity;

    // Emergent-seed starburst modulated by the instantaneous Landauer
    // dissipation P_debt = M_seed * 906 GW (shbt7 Phase 2): heavier
    // defects burn brighter amber/white cores with a radiant thermal
    // corona keyed to the same blackbody debt curve.
    if (in.seed_glow > 0.0) {
        let ring_dist = abs(dist_from_center - 0.40);
        let caustic_fringe = exp(-pow(ring_dist * 30.0, 2.0)) * (0.85 + 0.15 * sin(dist_from_center * 45.0 + z * 0.4));
        // Log-normalized debt luminosity: M_seed x 906 GW spans ~1e10-1e12
        // at these seed masses; normalize into [0, 1] on the debt curve.
        let debt_lum = clamp(log(max(in.seed_debt, 1.0)) / 27.63, 0.0, 1.0);
        let core_gain = 0.4 + 0.8 * debt_lum;
        let seed_core = vec3<f32>(0.90, 0.85, 0.70) * exp(-8.0 * dist_sq) * pulse * core_gain;
        let seed_ring = (vec3<f32>(0.85, 0.70, 0.30) * pulse * 1.0 + vec3<f32>(0.2, 0.6, 0.9)) * caustic_fringe * 0.2;
        // Compact Landauer corona: w*w*exp(-4.5 r^2) falloff keeps the halo a
        // delicate glow tight around the star-like core.
        let corona_w = max(0.0, 1.0 - dist_sq);
        let corona = compute_landauer_emission(in.seed_debt)
            * (corona_w * corona_w * exp(-4.5 * dist_sq)) * 0.15;
        glow_rgb += (seed_core + seed_ring + corona) * in.seed_glow;
        glow_a = max(glow_a, in.seed_glow * (core_intensity + caustic_fringe));
    }
    // Near-camera emission fade: when the cinematic camera flies inside
    // the bulk, particles within ~10-35 code units would each cover a
    // 16 px splat disc; dozens of overlapping discs tile the frame as a
    // screen-door bokeh and drive runaway additive blowout. Fading
    // emission below the near-field regime keeps the fly-through legible:
    // mid/far particles at 1-4 px still carry the resolved structure.
    let near_fade = smoothstep(10.0, 35.0, in.linear_depth);

    // Linear-epoch attenuation: for z > 5 the register is sub-critical
    // (sigma ~ 0, delta rho/rho << 1), so unclustered primordial gas
    // is attenuated, preventing uniform gas from blowing out into a white sheet.
    let linear_epoch = smoothstep(5.0, 18.0, z) * (1.0 - smoothstep(0.3, 0.8, sigma));
    let epoch_gain = mix(1.0, 0.015, linear_epoch);
    glow_rgb = glow_rgb * epoch_gain;

    // Channel A: spectral radiance in RGB, normalized line-of-sight
    // depth in A for the depth-aware bilateral post pass.
    let depth_norm = clamp(in.linear_depth / 4000.0, 0.0, 1.0);

    // Asymptotic Horizon Freeze Crystallization (shbt19):
    // As z -> -0.999 (scale factor a -> 1000), active baryonic emission transitions
    // through a smooth Hermite cubic into degenerate ground-state nodes:
    // [0.12, 0.18, 0.28, 0.35] with constant base luminance.
    var ch_a_rgb = glow_rgb * near_fade;
    var ch_a_alpha = depth_norm * max(glow_a, 0.001);
    if (z <= -0.90) {
        let freeze_t = smoothstep(-0.90, -0.999, z);
        let ground_state = vec3<f32>(0.12, 0.18, 0.28);
        ch_a_rgb = mix(ch_a_rgb, ground_state * core_intensity, freeze_t);
        ch_a_alpha = mix(ch_a_alpha, 0.35 * core_intensity, freeze_t);
    }

    // UIIPM Stinespring modulation of Channel A: baryonic emission scales
    // with eta_A / (10/33). Identity (1.0) at theta_0 so kappa_abs = 0.045,
    // the Doppler D^3 boost, the D5 anchor and the ACES tone map are
    // untouched; exactly 0 at the pure-dark lock theta = pi/2. The alpha
    // (normalized depth) is left alone so the post pass stays NaN-free.
    let vis_scale = clamp(camera.uiipm.y, 0.0, 1.0e3);
    ch_a_rgb = ch_a_rgb * vis_scale;

    if (is_dark_branch) {
        output.visible_gauge_glow = vec4<f32>(0.0);
    } else {
        output.visible_gauge_glow = vec4<f32>(ch_a_rgb, ch_a_alpha);
    }

    // Channel B: Passive Gravitational Ghost Distortion
    // Persists regardless of vis_factor, tracking total stress-energy
    // E_munu = 0.
    var shear_dir = vec2<f32>(0.0);
    if (length(in.world_pos.xy) > 1.0e-4) {
        shear_dir = normalize(in.world_pos.xy);
    }
    // Landauer-debt shear bias uses the log-normalized heat scale (0..3.8),
    // not the raw debt: accumulated debts exceed 1e9 late in the scrub and
    // an unbounded bias warps the lens field into a full-screen white-out.
    let debt_heat = compute_landauer_emission(in.landauer_debt).r;
    var gravitational_shear = vec2<f32>(
        shear_dir.x * core_intensity * 0.05,
        shear_dir.y * core_intensity * 0.05
    ) + vec2<f32>(debt_heat * 0.02);

    // Enhanced caustic lensing shear for condensed seed cores
    if (in.seed_glow > 0.0) {
        let seed_caustic_shear = 0.20 * in.seed_glow * exp(-dist_from_center * 6.0);
        gravitational_shear.x += shear_dir.x * seed_caustic_shear;
        gravitational_shear.y += shear_dir.y * seed_caustic_shear;
    }

    // Channel B packing (thin-screen lensing contract):
    //   RG: gravitational shear components (gamma_1, gamma_2)
    //   B:  convergence kappa = 1/2 nabla^2 psi (ghost mass weighted)
    //   A:  observer causal entropy budget (visibility share)
    // κ is summed across ~10+ overlapping billboards in the post pass;
    // keep per-particle weights small so stacked convergence resolves as
    // structure instead of saturating the dark-glow palette.
    let kappa = (in.mass * 0.05 + dark_ghost_weight * 0.2) * core_intensity
        + in.seed_glow * 1.2 * core_intensity
        + debt_heat * 0.2;
    // Observer causal-entropy budget lives on observer nodes only (causal_env is
    // exactly zero on bulk particles). Writing vis_factor for every particle made
    // the post pass's entropy ripple, (0.2,0.4,0.7)*sin(40*sum_overlaps), a blue
    // high-frequency interference pattern of the splat overdraw count over the
    // whole bulk, i.e. a rendering artifact rather than a physical signal.
    let causal_entropy = 0.0;
    output.passive_metric_distortion = vec4<f32>(
        gravitational_shear.x * in.kappa_norm,
        gravitational_shear.y * in.kappa_norm,
        kappa * in.kappa_norm,
        causal_entropy
    );

    return output;
}

// ---------------------------------------------------------------------------
// First-principles 3D anisotropic ellipsoidal Gaussian splatting (D5 anchor)
// ---------------------------------------------------------------------------
const R0_D5: f32 = 1.380121;
// Channel-A (baryon) splat sharpening. The visible-matter kernel was 11 px * (280/cam_dist) * ~1.15, i.e. a median
// 13 px radius (p95 20 px, max 28 px) at 14 Gyr: ~20 px on screen after the 1.5x canvas upscale, which fused
// neighbouring particle streams into a soft cotton haze. CHANNEL_A_FOOTPRINT scales ONLY the baryon (Channel-A)
// splat radius; the emitted flux is renormalised by 1/scale^2 so the integrated radiance per particle (and hence
// the mean exposure) is conserved, and below ~0.5 the particle noise floor (speckle / lattice moire gates) is reached.
// The dark-branch (Channel-B) footprint is deliberately NOT scaled: the lensing convergence / Gate-4 statistics
// depend on it.
const CHANNEL_A_FOOTPRINT: f32 = 0.6;
// Emission-measure exponent: collisional emissivity ~ rho^2..3. 2.5 keeps the cluster knots saturated while giving
// the mid-density filaments / bridges more relative radiance than rho^3 did (dynamic range p99/median 3.4 -> 3.6).
const EMISSION_EXPONENT: f32 = 2.5;
const KAPPA_REF_SPLAT_PX: f32 = 23.0;   // splat size at which the raw weights stack to kappa ~ 150
const KAPPA_STACK: f32 = 320.0;         // raw stacked kappa mapped to ~1 (p99 of the canonical 14 Gyr field)
const TOPO_FACTOR: f32 = 25.09285714; // 3513.0 / 140.0

struct SplatVertexInput {
    @builtin(vertex_index) v_idx: u32,
    @builtin(instance_index) i_idx: u32,
};

struct SplatVertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) color: vec4<f32>,
    @location(2) conic: vec3<f32>,
};

@vertex
fn vs_splat(in: SplatVertexInput) -> SplatVertexOutput {
    var out: SplatVertexOutput;
    let p = particles[in.i_idx];
    let pos_cam = (camera.view_proj * vec4<f32>(p.position, 1.0)).xyz;
    if (pos_cam.z <= 0.05) {
        out.position = vec4<f32>(0.0, 0.0, -100.0, 1.0);
        return out;
    }
    let sigma_val = length(p.velocity) * 0.001;
    let phi_topo = 1.0 / (1.0 + TOPO_FACTOR * sigma_val * sigma_val);
    let r3 = R0_D5 * (1.0 + max(0.0, p.shear.x - p.shear.z));
    let r1 = R0_D5 * phi_topo / (1.0 + max(0.0, p.shear.x));
    let r2 = R0_D5 * phi_topo / (1.0 + max(0.0, p.shear.y));
    let S = mat3x3<f32>(
        r1, 0.0, 0.0,
        0.0, r2, 0.0,
        0.0, 0.0, r3
    );
    let sigma3d = S * transpose(S);
    let tz = max(pos_cam.z, 0.1);
    let tz2 = tz * tz;
    let f_x = max(camera.params2.x, 100.0);
    let f_y = max(camera.params2.y, 100.0);
    let J = mat3x2<f32>(
        f_x / tz, 0.0,
        0.0, f_y / tz,
        -(f_x * pos_cam.x) / tz2, -(f_y * pos_cam.y) / tz2
    );
    // J is the 2x3 projection Jacobian (WGSL mat3x2): V2d = J * Sigma * J^T.
    let V2d = J * sigma3d * transpose(J);
    let s_xx = V2d[0][0] + 0.33;
    let s_xy = V2d[0][1];
    let s_yy = V2d[1][1] + 0.33;
    let det = s_xx * s_yy - s_xy * s_xy;
    let inv_det = 1.0 / max(det, 1e-6);
    out.conic = vec3<f32>(s_yy * inv_det, -s_xy * inv_det, s_xx * inv_det);
    let mid = 0.5 * (s_xx + s_yy);
    let radius = sqrt(max(0.1, mid + sqrt(max(0.1, (mid - s_xx) * (mid - s_yy) + s_xy * s_xy))));
    let extent = 3.0 * sqrt(radius);
    var quad_offsets = array<vec2<f32>, 4>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0),
        vec2<f32>(-1.0,  1.0), vec2<f32>(1.0,  1.0)
    );
    let offset = quad_offsets[in.v_idx] * extent;
    out.uv = offset;
    let p_proj = camera.view_proj * vec4<f32>(p.position, 1.0);
    let screen_delta = offset / max(camera.params2.xy, vec2<f32>(1.0)) * p_proj.w;
    out.position = vec4<f32>(p_proj.xy + screen_delta, p_proj.zw);
    if (p.channel == 0u) {
        // Baryonic visible matter: cyan, eta_A-modulated (UIIPM vis_scale).
        out.color = vec4<f32>(0.2, 0.7, 1.0, 0.85 * clamp(camera.uiipm.y, 0.0, 1.0));
    } else {
        out.color = vec4<f32>(0.85, 0.15, 0.95, 0.35); // Ghost DM: infrared-magenta
    }
    return out;
}

@fragment
fn fs_splat(in: SplatVertexOutput) -> @location(0) vec4<f32> {
    let power = -0.5 * (in.conic.x * in.uv.x * in.uv.x +
                        2.0 * in.conic.y * in.uv.x * in.uv.y +
                        in.conic.z * in.uv.y * in.uv.y);
    if (power > 0.0) { discard; }
    let alpha = exp(power);
    if (alpha < 0.005) { discard; }
    return vec4<f32>(in.color.rgb, in.color.a * alpha);
}

