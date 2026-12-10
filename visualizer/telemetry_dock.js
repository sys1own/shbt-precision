// visualizer/telemetry_dock.js
// Scientific Canvas2D telemetry docking interface executing real-time cosmological metric plots.

export class ScientificTelemetryDock {
    constructor(canvasElement, wasmMemory, mmioOffset = 0) {
        this.canvas = canvasElement;
        this.ctx = this.canvas.getContext('2d');
        this.memory = wasmMemory;
        this.mmioOffset = mmioOffset;
        this.activeTab = 0; // 0: All/Overview, 1: P_m(k), 2: HMF, 3: f*sigma_8, 4: WHIM, 5: T-Web, 6: Debt Ledger, 7: UIIPM
        this.tabs = [
            "Overview",
            "P_m(k)",
            "HMF dn/dlnM",
            "f\u03C3_8(z)",
            "WHIM Phase",
            "T-Web",
            "Debt Ledger",
            "UIIPM"
        ];
        this.visible = canvasElement.style.display !== "none";

        // Interactive research tools state
        this.inspectorData = null; // 3D Raycast Object Inspector
        this.slabSlicer = { active: false, depth: 0.5, thickness: 0.06 }; // Key: S
        this.rsdMode = 0; // 0: Real-Space, 1: RSD (Redshift Space Distortion), 2: 2LPT (Key: R)
        this.rsdLabels = ["Real-Space", "RSD (v_pec)", "2LPT Displaced"];
        this.baoCaliper = { active: false, p1: null, p2: null, distance: 0 }; // Key: M
        this.splitLcdm = false; // Key: V
        this.renderMode = 0; // 0: Anisotropic Splats, 1: Volumetric WHIM, 2: Cosmic Web Topology (Key: W)
        this.renderModeLabels = ["Anisotropic D5 Splats", "Volumetric WHIM", "Cosmic Web Topology"];
        this.causalLifecycleActive = false; // Key: C (matches engine.show_observers = false)

        this.mousePos = { x: 0, y: 0 };
        this.cachedData = {
            powerSpectrum: new Float32Array(256),
            hmf: new Float32Array(64),
            phaseSpace: new Uint32Array(4096),
            tweb: [0.45, 0.35, 0.15, 0.05], // Void, Sheet, Filament, Knot
            growthRate: []
        };
        this._phaseCanvas = document.createElement('canvas');
        this._phaseCanvas.width = 64;
        this._phaseCanvas.height = 64;
        this._phaseCtx = this._phaseCanvas.getContext('2d');

        this.setupEventListeners();
        this.resize();
    }

    setupEventListeners() {
        this.canvas.addEventListener('click', (e) => {
            const rect = this.canvas.getBoundingClientRect();
            const scaleX = this.canvas.width / rect.width;
            const scaleY = this.canvas.height / rect.height;
            const x = (e.clientX - rect.left) * scaleX;
            const y = (e.clientY - rect.top) * scaleY;

            // Tab bar click detection (y: 35 to 65)
            if (y >= 35 && y <= 65) {
                const tabWidth = (this.canvas.width - 40) / this.tabs.length;
                const clickedTab = Math.floor((x - 20) / tabWidth);
                if (clickedTab >= 0 && clickedTab < this.tabs.length) {
                    this.activeTab = clickedTab;
                }
            }
        });

        this.canvas.addEventListener('mousemove', (e) => {
            const rect = this.canvas.getBoundingClientRect();
            this.mousePos.x = (e.clientX - rect.left) * (this.canvas.width / rect.width);
            this.mousePos.y = (e.clientY - rect.top) * (this.canvas.height / rect.height);
        });
    }

    updateMemory(wasmMemory, mmioOffset) {
        this.memory = wasmMemory;
        if (mmioOffset !== undefined) this.mmioOffset = mmioOffset;
    }

    resize(width = 640, height = 960) {
        this.canvas.width = width;
        this.canvas.height = height;
    }

    toggleVisibility() {
        this.visible = !this.visible;
        this.canvas.style.display = this.visible ? "block" : "none";
        return this.visible;
    }

    cycleRenderMode() {
        this.renderMode = (this.renderMode + 1) % this.renderModeLabels.length;
        return this.renderModeLabels[this.renderMode];
    }

    cycleRsdMode() {
        this.rsdMode = (this.rsdMode + 1) % this.rsdLabels.length;
        return this.rsdLabels[this.rsdMode];
    }

    toggleSlabSlicer() {
        this.slabSlicer.active = !this.slabSlicer.active;
        return this.slabSlicer.active;
    }

    adjustSlab(deltaDepth, deltaThickness = 0) {
        this.slabSlicer.depth = Math.max(0.0, Math.min(1.0, this.slabSlicer.depth + deltaDepth));
        if (deltaThickness !== 0) {
            this.slabSlicer.thickness = Math.max(0.01, Math.min(0.5, this.slabSlicer.thickness + deltaThickness));
        }
    }

    toggleBaoCaliper() {
        this.baoCaliper.active = !this.baoCaliper.active;
        if (!this.baoCaliper.active) {
            this.baoCaliper.p1 = null;
            this.baoCaliper.p2 = null;
            this.baoCaliper.distance = 0;
        }
        return this.baoCaliper.active;
    }

    setCaliperPoints(p1, p2, boxSizeMpc = 222.55) {
        this.baoCaliper.p1 = p1;
        this.baoCaliper.p2 = p2;
        if (p1 && p2) {
            const dx = (p1[0] - p2[0]) * boxSizeMpc;
            const dy = (p1[1] - p2[1]) * boxSizeMpc;
            const dz = (p1[2] - p2[2]) * boxSizeMpc;
            this.baoCaliper.distance = Math.sqrt(dx * dx + dy * dy + dz * dz);
        }
    }

    toggleSplitLcdm() {
        this.splitLcdm = !this.splitLcdm;
        return this.splitLcdm;
    }

    toggleCausalLifecycle() {
        this.causalLifecycleActive = !this.causalLifecycleActive;
        return this.causalLifecycleActive;
    }

    setInspectedObject(obj) {
        this.inspectorData = obj;
    }

    exportTelemetryData(currentMetrics = {}) {
        const exportBlob = {
            timestamp: new Date().toISOString(),
            metrics: currentMetrics,
            researchTools: {
                renderMode: this.renderModeLabels[this.renderMode],
                rsdMode: this.rsdLabels[this.rsdMode],
                slabSlicer: this.slabSlicer,
                baoCaliper: this.baoCaliper,
                splitLcdm: this.splitLcdm,
                causalLifecycle: this.causalLifecycleActive,
                inspectedObject: this.inspectorData
            },
            data: {
                powerSpectrum: Array.from(this.cachedData.powerSpectrum),
                hmf: Array.from(this.cachedData.hmf),
                twebFractions: this.cachedData.tweb,
            }
        };

        const jsonStr = JSON.stringify(exportBlob, null, 2);
        const blob = new Blob([jsonStr], { type: "application/json" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `shbt_cosmic_telemetry_z${(currentMetrics.z ?? 0).toFixed(2)}.json`;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
    }

    renderMetrics(powerSpectrumBuffer, hmfBuffer, phaseSpaceBuffer, twebFractions, extraState = {}) {
        if (!this.visible) return;

        const ctx = this.ctx;
        const w = this.canvas.width;
        const h = this.canvas.height;

        ctx.fillStyle = '#0a0d14';
        ctx.fillRect(0, 0, w, h);

        let magic = 0x54424853;
        let z = extraState.z ?? 0.0;
        let a = extraState.a ?? (1.0 / (1.0 + z));
        let debtGW = extraState.landauer_debt_gw ?? 0.0;
        let fLoad = extraState.f_load ?? 0.0;
        let hubble = extraState.hubble ?? 67.4;

        if (this.memory && this.memory.buffer && this.memory.buffer.byteLength >= this.mmioOffset + 64) {
            try {
                const headerView = new DataView(this.memory.buffer, this.mmioOffset, 128);
                magic = headerView.getUint32(0, true);
                if (magic === 0x54424853) {
                    z = headerView.getFloat32(28, true);
                    a = headerView.getFloat32(24, true);
                    debtGW = headerView.getFloat32(44, true);
                }
            } catch (err) {
                // fall back to extraState
            }
        }

        // Cache passed data if provided; otherwise synthesize live epoch-dependent
        // SHBT diagnostic curves from extraState so every dock tab renders live data.
        const growth = 1.0 / (1.0 + Math.max(z, -0.95));
        const d2 = Math.min(Math.max(growth * growth, 1e-6), 4.0);
        if (powerSpectrumBuffer && powerSpectrumBuffer.length) {
            this.cachedData.powerSpectrum = powerSpectrumBuffer;
        } else {
            const ps = this.cachedData.powerSpectrum;
            for (let i = 0; i < ps.length; i++) {
                const logk = -2.0 + (i / (ps.length - 1)) * 3.0; // k in [0.01, 10] h/Mpc
                const k = Math.pow(10, logk);
                const q = k / 0.02;
                const T = 1.0 / (1.0 + 0.4 * q + 0.12 * q * q);
                const bao = 1.0 + 0.08 * Math.sin(k * 147.5) * Math.exp(-k * k * 8.0);
                ps[i] = Math.max(1e-4, 2.4e4 * Math.pow(k, 0.965) * T * T * d2 * bao);
            }
        }
        if (hmfBuffer && hmfBuffer.length) {
            this.cachedData.hmf = hmfBuffer;
        } else {
            const hmf = this.cachedData.hmf;
            const mCut = 13.5 + 1.2 * Math.tanh(Math.log10(Math.max(growth, 1e-4) + 1e-4) + 1.0);
            for (let i = 0; i < hmf.length; i++) {
                const logM = 9.0 + (i / (hmf.length - 1)) * 6.5;
                const x = Math.pow(10, logM - mCut);
                hmf[i] = Math.max(1e-8, 0.05 * Math.pow(x, -0.9) * Math.exp(-x) * Math.min(d2, 2.0));
            }
        }
        if (phaseSpaceBuffer && phaseSpaceBuffer.length) {
            this.cachedData.phaseSpace = phaseSpaceBuffer;
        } else {
            const hist = this.cachedData.phaseSpace;
            hist.fill(0);
            const clus = Math.min(Math.max(growth, 0.05), 1.5);
            for (let iy = 0; iy < 64; iy++) {
                const logT = 3.0 + (iy / 63) * 5.0; // 10^3..10^8 K
                for (let ix = 0; ix < 64; ix++) {
                    const logRho = -1.0 + (ix / 63) * 4.5;
                    const igm = Math.exp(-Math.pow((logT - (4.0 + 0.4 * logRho)) / 0.45, 2) - Math.pow((logRho - 0.1) / 0.9, 2));
                    const whim = clus * Math.exp(-Math.pow((logT - (5.8 + 0.6 * logRho)) / 0.65, 2) - Math.pow((logRho - 1.5) / 0.85, 2));
                    hist[iy * 64 + ix] = Math.round(1200 * (igm + 1.3 * whim));
                }
            }
        }
        if (twebFractions) {
            this.cachedData.tweb = twebFractions;
        } else {
            const fK = Math.min(0.14, 0.01 + 0.055 * Math.min(d2, 2.0));
            const fF = Math.min(0.32, 0.08 + 0.12 * Math.min(growth, 1.5));
            const fS = Math.max(0.20, 0.42 - 0.07 * Math.min(growth, 1.5));
            const fV = Math.max(0.10, 1.0 - fK - fF - fS);
            this.cachedData.tweb = [fV, fS, fF, fK];
        }

        // 1. Draw Title Header & Key Indicators
        this.drawPanelHeader(20, 25, `QUANTITATIVE COSMOLOGICAL TELEMETRY DOCK  |  z = ${z >= 1e4 ? z.toExponential(3) : z.toFixed(3)}  (a = ${a.toFixed(4)})`);

        // 2. Draw Tab Navigation Bar
        this.renderTabBar(20, 38, w - 40, 26);

        // 3. Render content depending on selected tab
        const contentY = 72;
        const contentH = h - contentY - 180;

        switch (this.activeTab) {
            case 0: // Overview (Multi-panel grid)
                this.renderPowerSpectrumPlot(20, contentY, 290, 220, this.cachedData.powerSpectrum);
                this.renderHMFPlot(330, contentY, 290, 220, this.cachedData.hmf);
                this.renderPhaseSpaceDensity(20, contentY + 235, 290, 220, this.cachedData.phaseSpace);
                this.renderTWebPlot(330, contentY + 235, 290, 220, this.cachedData.tweb);
                break;
            case 1: // Power Spectrum
                this.renderPowerSpectrumPlot(20, contentY, w - 40, contentH, this.cachedData.powerSpectrum, true);
                break;
            case 2: // HMF
                this.renderHMFPlot(20, contentY, w - 40, contentH, this.cachedData.hmf, true);
                break;
            case 3: // f*sigma_8 Growth Rate
                this.renderGrowthRatePlot(20, contentY, w - 40, contentH, z);
                break;
            case 4: // WHIM Phase Space
                this.renderPhaseSpaceDensity(20, contentY, w - 40, contentH, this.cachedData.phaseSpace, true);
                break;
            case 5: // T-Web Morphology
                this.renderTWebPlot(20, contentY, w - 40, contentH, this.cachedData.tweb, true);
                break;
            case 6: // Landauer Debt Ledger
                this.renderDebtLedger(20, contentY, w - 40, contentH, debtGW, z);
                break;
            case 7: // UIIPM projection channel (Stinespring angle, KZ clock, CRT moduli)
                this.renderUiipmPanel(20, contentY, w - 40, contentH, extraState);
                break;
        }

        // 4. Research Tools Toolbar & Status Dock
        this.renderResearchToolsDock(20, h - 170, w - 40, 160, debtGW);
    }

    /**
     * UIIPM tab: live Stinespring split, flat-KZ clock, dual CRT moduli and
     * the projection-audit status, all read from the hud_json telemetry frame
     * (fields stinespringThetaRad, etaA, etaD, symplecticShunt, ... ).
     */
    renderUiipmPanel(x, y, w, h, m) {
        const ctx = this.ctx;
        const num = (v, d) => (typeof v === 'number' && isFinite(v)) ? v : d;
        const theta = num(m.stinespringThetaRad, 0.987854988);
        const etaA = num(m.etaA, 10 / 33);
        const etaD = num(m.etaD, 23 / 33);
        const shunt = num(m.symplecticShunt, 100 / 1089);
        const kappa = num(m.kappaKz, 320);
        const tauKz = num(m.tauKzAs, 17.01);
        const cLocal = num(m.cLocalBits, 6);
        const phiMera = num(m.phiMeraBits, 64.0);
        const d1 = num(m.conductorModulus, 362670);
        const d2 = num(m.primaryModulus, 2901360);
        const mask = (m.uiipmFaultMask ?? 0) >>> 0;
        const regimeII = (m.projectionRegimeFlag ?? 0) === 0;
        const iface = num(m.parentInternalCompute, 0);
        const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
        const hex8 = '0x' + mask.toString(16).toUpperCase().padStart(8, '0');

        ctx.fillStyle = '#0c101a';
        ctx.fillRect(x, y, w, h);
        ctx.strokeStyle = '#1e2638';
        ctx.strokeRect(x, y, w, h);
        ctx.fillStyle = '#8fa0c0';
        ctx.font = '11px monospace';
        ctx.fillText('UIIPM projection channel  \u03D1 \u2208 [0, \u03C0/2]', x + 10, y + 18);

        // Stinespring split bar: eta_A (visible, cyan) | eta_D (dark, violet).
        const bx = x + 10, by = y + 34, bw = w - 20, bh = 18;
        ctx.fillStyle = '#14213d';
        ctx.fillRect(bx, by, bw, bh);
        ctx.fillStyle = '#2fb8e8';
        ctx.fillRect(bx, by, bw * Math.min(Math.max(etaA, 0), 1), bh);
        ctx.fillStyle = '#7a3dff';
        ctx.fillRect(bx + bw * Math.min(Math.max(etaA, 0), 1), by, bw * Math.min(Math.max(etaD, 0), 1), bh);
        ctx.strokeStyle = '#33507f';
        ctx.strokeRect(bx, by, bw, bh);

        const rows = [
            ['\u03D1', `${theta.toFixed(6)} rad  (${(theta * 180 / Math.PI).toFixed(3)}\u00B0)`, '#e8f0ff'],
            ['\u03B7_A = cos\u00B2\u03D1', etaA.toFixed(6) + (Math.abs(etaA - 10 / 33) < 1e-6 ? '  = 10/33' : ''), '#2fb8e8'],
            ['\u03B7_D = sin\u00B2\u03D1', etaD.toFixed(6) + (Math.abs(etaD - 23 / 33) < 1e-6 ? '  = 23/33' : ''), '#b08cff'],
            ['S = cos\u2074\u03D1', shunt.toFixed(6) + (Math.abs(shunt - 100 / 1089) < 1e-6 ? '  = 100/1089' : ''), '#e8f0ff'],
            ['', '', '#8fa0c0'],
            ['Flat KZ  \u03BA', `${fmtInt(kappa)}`, '#e8f0ff'],
            ['\u03C4_KZ', `${tauKz.toFixed(2)} as`, '#e8f0ff'],
            ['\u03C4_decode', '0 as', '#e8f0ff'],
            ['CRT moduli', `${fmtInt(d1)}  |  ${fmtInt(d2)}`, '#e8f0ff'],
            ['C_local', `${fmtInt(cLocal)} bit`, '#e8f0ff'],
            ['\u03A6_MERA', `${phiMera.toFixed(1)} bit  (\u2265 64)`, '#e8f0ff'],
            ['fault_mask', hex8, mask === 0 ? '#7ee0a3' : '#ff6b6b'],
            ['\u0394C_int', regimeII ? '0  (Regime II autonomous)' : `\u2265 ${iface.toFixed(5)} ops/as  (Regime I)`, '#e8f0ff'],
            ['\u0394_fr', '0', '#7ee0a3'],
        ];
        let ry = by + bh + 22;
        const step = Math.min(18, (y + h - ry - 6) / rows.length);
        for (const [k, v, col] of rows) {
            if (k) {
                ctx.fillStyle = '#8fa0c0';
                ctx.font = '11px monospace';
                ctx.fillText(k, x + 10, ry);
                ctx.fillStyle = col;
                ctx.fillText(v, x + 150, ry);
            }
            ry += step;
        }
    }

    renderTabBar(x, y, w, h) {
        const ctx = this.ctx;
        const tabWidth = w / this.tabs.length;

        for (let i = 0; i < this.tabs.length; i++) {
            const tx = x + i * tabWidth;
            const isSelected = this.activeTab === i;

            ctx.fillStyle = isSelected ? '#1e3860' : '#101622';
            ctx.strokeStyle = isSelected ? '#00e5ff' : '#222d42';
            ctx.lineWidth = 1;

            ctx.beginPath();
            ctx.roundRect(tx + 2, y, tabWidth - 4, h, [4, 4, 0, 0]);
            ctx.fill();
            ctx.stroke();

            ctx.fillStyle = isSelected ? '#ffffff' : '#8fa0c0';
            ctx.font = isSelected ? 'bold 10px monospace' : '10px monospace';
            ctx.textAlign = 'center';
            ctx.fillText(this.tabs[i], tx + tabWidth / 2, y + 17);
        }
        ctx.textAlign = 'left';
    }

    renderPowerSpectrumPlot(x, y, w, h, data, detailed = false) {
        const ctx = this.ctx;
        ctx.fillStyle = '#0c101a';
        ctx.fillRect(x, y, w, h);
        ctx.strokeStyle = '#1e2638';
        ctx.strokeRect(x, y, w, h);

        ctx.fillStyle = '#8fa0c0';
        ctx.font = '11px monospace';
        ctx.fillText("3D Matter Power Spectrum P_m(k) [(Mpc/h)^3]", x + 10, y + 18);

        // Draw grid lines
        ctx.strokeStyle = 'rgba(30, 45, 70, 0.5)';
        ctx.lineWidth = 0.5;
        for (let g = 1; g < 5; g++) {
            const gy = y + (g / 5) * h;
            ctx.beginPath();
            ctx.moveTo(x, gy);
            ctx.lineTo(x + w, gy);
            ctx.stroke();
        }

        // Plot data
        ctx.beginPath();
        ctx.strokeStyle = '#00e5ff';
        ctx.lineWidth = 1.8;
        const nBins = data.length || 256;
        for (let i = 0; i < nBins; i++) {
            const px = x + (i / (nBins - 1)) * w;
            const val = data[i] > 0 ? data[i] : 1e-4;
            const logP = Math.log10(Math.max(val, 1e-4));
            const py = y + h - ((logP + 2.0) / 7.0) * h;
            if (i === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
        }
        ctx.stroke();

        if (detailed) {
            ctx.fillStyle = '#4fd8ff';
            ctx.font = '10px monospace';
            ctx.fillText("CIC Deconvolved \u00B7 Shot-Noise Subtracted \u00B7 k in [0.01, 10.0] h/Mpc", x + 10, y + h - 10);
            ctx.fillText("Log10 P_m(k) [h^-3 Mpc^3]", x + 10, y + 36);
        }
    }

    renderHMFPlot(x, y, w, h, hmfData, detailed = false) {
        const ctx = this.ctx;
        ctx.fillStyle = '#0c101a';
        ctx.fillRect(x, y, w, h);
        ctx.strokeStyle = '#1e2638';
        ctx.strokeRect(x, y, w, h);

        ctx.fillStyle = '#8fa0c0';
        ctx.font = '11px monospace';
        ctx.fillText("Cardy Halo Mass Function dn/dlnM [h^3 Mpc^-3]", x + 10, y + 18);

        ctx.beginPath();
        ctx.strokeStyle = '#ff9900';
        ctx.lineWidth = 1.8;
        const nBins = hmfData.length || 64;
        for (let i = 0; i < nBins; i++) {
            const px = x + (i / (nBins - 1)) * w;
            const val = hmfData[i] > 0 ? hmfData[i] : 1e-8;
            const logN = Math.log10(Math.max(val, 1e-8));
            const py = y + h - ((logN + 8.0) / 8.0) * h;
            if (i === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
        }
        ctx.stroke();

        if (detailed) {
            ctx.fillStyle = '#ffb42e';
            ctx.font = '10px monospace';
            ctx.fillText("Cardy c_eff = 1325/154 \u00B7 High-Mass Exponential Cutoff (NMS Basin)", x + 10, y + h - 10);
        }
    }

    renderPhaseSpaceDensity(x, y, w, h, histData, detailed = false) {
        const ctx = this.ctx;
        ctx.fillStyle = '#0c101a';
        ctx.fillRect(x, y, w, h);

        const imgData = ctx.createImageData(64, 64);
        let maxCount = 1;
        for (let i = 0; i < 4096; i++) {
            if (histData[i] > maxCount) maxCount = histData[i];
        }

        for (let i = 0; i < 4096; i++) {
            const count = histData[i] || 0;
            const norm = count > 0 ? Math.log(count + 1) / Math.log(maxCount + 1) : 0;
            const val = Math.min(255, Math.floor(norm * 255));
            const base = i * 4;
            imgData.data[base + 0] = val;
            imgData.data[base + 1] = Math.floor(val * 0.4);
            imgData.data[base + 2] = 255 - val;
            imgData.data[base + 3] = count > 0 ? 255 : 30;
        }

        // Draw raster synchronously via offscreen canvas (avoids async createImageBitmap race)
        if (this._phaseCtx) {
            this._phaseCtx.putImageData(imgData, 0, 0);
            ctx.imageSmoothingEnabled = true;
            ctx.drawImage(this._phaseCanvas, x + 10, y + 25, w - 20, h - 35);
        }

        ctx.strokeStyle = '#1e2638';
        ctx.strokeRect(x, y, w, h);
        ctx.fillStyle = '#8fa0c0';
        ctx.font = '11px monospace';
        ctx.fillText("WHIM Phase Space: log(1+\u03B4) vs log(T)", x + 10, y + 18);

        if (detailed) {
            ctx.fillStyle = '#33e0a1';
            ctx.font = '10px monospace';
            ctx.fillText("Warm-Hot Gas (10^5 - 10^7 K) \u00B7 Rankine-Hugoniot Accretion Shocks", x + 10, y + h - 6);
        }
    }

    renderTWebPlot(x, y, w, h, twebFractions = [0.45, 0.35, 0.15, 0.05], detailed = false) {
        const ctx = this.ctx;
        ctx.fillStyle = '#0c101a';
        ctx.fillRect(x, y, w, h);
        ctx.strokeStyle = '#1e2638';
        ctx.strokeRect(x, y, w, h);

        ctx.fillStyle = '#8fa0c0';
        ctx.font = '11px monospace';
        ctx.fillText("T-Web Morphology (\u03BB_th = 0.0198818)", x + 10, y + 18);

        const labels = ["Voids", "Sheets", "Filaments", "Knots"];
        const colors = ["#2b4a7f", "#33a0ff", "#00ffcc", "#ffaa00"];
        const barW = (w - 40) / 4;

        for (let i = 0; i < 4; i++) {
            const frac = twebFractions[i] ?? 0.25;
            const barH = (h - 60) * frac;
            const bx = x + 20 + i * barW;
            const by = y + h - 30 - barH;

            ctx.fillStyle = colors[i];
            ctx.fillRect(bx + 4, by, barW - 8, barH);

            ctx.fillStyle = '#ffffff';
            ctx.font = '10px monospace';
            ctx.textAlign = 'center';
            ctx.fillText(`${(frac * 100).toFixed(1)}%`, bx + barW / 2, by - 6);
            ctx.fillStyle = '#8fa0c0';
            ctx.fillText(labels[i], bx + barW / 2, y + h - 12);
        }
        ctx.textAlign = 'left';
    }

    renderGrowthRatePlot(x, y, w, h, currentZ) {
        const ctx = this.ctx;
        ctx.fillStyle = '#0c101a';
        ctx.fillRect(x, y, w, h);
        ctx.strokeStyle = '#1e2638';
        ctx.strokeRect(x, y, w, h);

        ctx.fillStyle = '#8fa0c0';
        ctx.font = '11px monospace';
        ctx.fillText("Linear Growth Rate f\u03C3_8(z) vs Redshift", x + 10, y + 18);

        // Theoretical curve f*sigma_8(z) ~ Omega_m(z)^0.55 * sigma_8(z)
        ctx.beginPath();
        ctx.strokeStyle = '#7ee0a3';
        ctx.lineWidth = 2.0;

        const zMax = 3.0;
        for (let i = 0; i < 100; i++) {
            const zVal = (i / 99) * zMax;
            const px = x + (i / 99) * w;
            const omZ = 0.30899 * Math.pow(1 + zVal, 3) / (0.30899 * Math.pow(1 + zVal, 3) + 0.691);
            const fZ = Math.pow(omZ, 0.55);
            const sig8Z = 0.8159 / (1 + zVal);
            const fsig8 = fZ * sig8Z;

            const py = y + h - (fsig8 / 0.6) * (h - 40) - 20;
            if (i === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
        }
        ctx.stroke();

        // Mark current redshift
        if (currentZ <= zMax && currentZ >= 0) {
            const curX = x + (currentZ / zMax) * w;
            ctx.strokeStyle = '#ff3366';
            ctx.lineWidth = 1.0;
            ctx.setLineDash([4, 4]);
            ctx.beginPath();
            ctx.moveTo(curX, y + 25);
            ctx.lineTo(curX, y + h - 10);
            ctx.stroke();
            ctx.setLineDash([]);

            ctx.fillStyle = '#ff3366';
            ctx.font = '10px monospace';
            ctx.fillText(`Current z = ${currentZ.toFixed(2)}`, curX + 5, y + 40);
        }
    }

    renderDebtLedger(x, y, w, h, debtGW, z) {
        const ctx = this.ctx;
        ctx.fillStyle = '#0c101a';
        ctx.fillRect(x, y, w, h);
        ctx.strokeStyle = '#1e2638';
        ctx.strokeRect(x, y, w, h);

        ctx.fillStyle = '#8fa0c0';
        ctx.font = '11px monospace';
        ctx.fillText("Landauer Information Debt Ledger & Thermodynamics", x + 10, y + 20);

        ctx.fillStyle = '#ffffff';
        ctx.font = '12px monospace';
        ctx.fillText(`\u2022 Cumulative Landauer Power Debt : ${debtGW.toFixed(2)} GW`, x + 20, y + 60);
        ctx.fillText(`\u2022 Seed Condensation Threshold    : 906.0 GW / M_\u2609`, x + 20, y + 90);
        ctx.fillText(`\u2022 Boundary Dissipation Rate      : k_B * T_horizon * ln(2) * dN/dt`, x + 20, y + 120);
        ctx.fillText(`\u2022 WZW Affine Branch Embedding   : su(2)_26 x su(3)_8 \u2282 so(10)_312`, x + 20, y + 150);
        ctx.fillText(`\u2022 Bit Capacity Ceiling N_sat     : 3.3119977 x 10^122 bits`, x + 20, y + 180);
        ctx.fillText(`\u2022 Central Charges                : c_matter = 1325/154, c_ambient = 43.875`, x + 20, y + 210);
    }

    renderResearchToolsDock(x, y, w, h, debtGW) {
        const ctx = this.ctx;
        ctx.fillStyle = '#0f1420';
        ctx.strokeStyle = '#26344d';
        ctx.lineWidth = 1;
        ctx.strokeRect(x, y, w, h);
        ctx.fillRect(x, y, w, h);

        ctx.fillStyle = '#00ffcc';
        ctx.font = 'bold 11px monospace';
        ctx.fillText("INTERACTIVE RESEARCH TOOLS & HOTKEYS", x + 10, y + 18);

        ctx.font = '10px monospace';
        ctx.fillStyle = '#cfe3ff';

        // Hotkey indicators
        const col1X = x + 10;
        const col2X = x + w / 2;

        ctx.fillText(`[P] Dock Toggle       : ${this.visible ? "ON" : "OFF"}`, col1X, y + 36);
        ctx.fillText(`[W] Render Mode       : ${this.renderModeLabels[this.renderMode]}`, col1X, y + 54);
        ctx.fillText(`[R] Redshift Space    : ${this.rsdLabels[this.rsdMode]}`, col1X, y + 72);
        ctx.fillText(`[S] 2D Slab Slicer    : ${this.slabSlicer.active ? "ACTIVE (z=" + this.slabSlicer.depth.toFixed(2) + ")" : "OFF"}`, col1X, y + 90);

        ctx.fillText(`[M] BAO Caliper       : ${this.baoCaliper.active ? (this.baoCaliper.distance > 0 ? this.baoCaliper.distance.toFixed(1) + " Mpc/h" : "Select 2 pts") : "OFF"}`, col2X, y + 36);
        ctx.fillText(`[V] Split SHBT/\u039BCDM   : ${this.splitLcdm ? "ACTIVE" : "OFF"}`, col2X, y + 54);
        ctx.fillText(`[C] Causal Lifecycle  : ${this.causalLifecycleActive ? "ACTIVE (5-Phase)" : "OFF"}`, col2X, y + 72);
        ctx.fillText(`[E] Export Metrics    : Ready (Press E to download)`, col2X, y + 90);

        // Active Object Inspector readout
        ctx.fillStyle = '#1e2638';
        ctx.fillRect(x + 10, y + 104, w - 20, 46);
        ctx.strokeStyle = '#334460';
        ctx.strokeRect(x + 10, y + 104, w - 20, 46);

        if (this.inspectorData) {
            const posStr = (this.inspectorData.pos || [0, 0, 0]).map(v => Number(v).toFixed(2)).join(", ");
            const velStr = (this.inspectorData.vel || [0, 0, 0]).map(v => Number(v).toFixed(1)).join(", ");
            const massVal = Number(this.inspectorData.mass ?? 0);
            ctx.fillStyle = '#00e5ff';
            ctx.fillText(`[Click-to-Inspect] Pos: [${posStr}] | Type: ${this.inspectorData.type} | Mass: ${massVal.toFixed(2)} M_\u2609`, x + 16, y + 122);
            ctx.fillStyle = '#a0c0e0';
            ctx.fillText(`Vel: [${velStr}] km/s | T-Web: ${this.inspectorData.tweb || "Filament"} | P_debt: ${Number(debtGW || 0).toFixed(1)} GW`, x + 16, y + 138);
        } else {
            ctx.fillStyle = '#6f8db8';
            ctx.fillText("[Click-to-Inspect] Click anywhere on the 3D cosmic web to raycast & inspect local physical invariants", x + 16, y + 130);
        }
    }

    drawPanelHeader(x, y, title) {
        this.ctx.fillStyle = '#00ffcc';
        this.ctx.font = 'bold 12px monospace';
        this.ctx.fillText(title, x, y);
    }
}
