# Project Context & Developer Guide: `mems_speaker_designer.py`

## 1. Purpose & Academic Goal
This Python application is an analytical modeling and layout-optimization tool built for an **ECE 542 (Microelectromechanical Systems)** final research project on **full-range piezoelectric MEMS speaker arrays** (20 Hz – 20 kHz).

Rather than acting as a general survey of microspeakers, the goal of this project is to quantitatively investigate a specific engineering problem:
1. **Structural & Modal Tuning:** How diaphragm topology, planar dimensions ($L, W$), aspect ratio ($AR = L/W$), boundary conditions, and thin-film residual stress govern the resonant frequencies ($f_0$), stiffness ($k$), static warpage, and peak mechanical stress of individual piezoelectric actuation units fabricated on a shared SOI wafer.
2. **Inter-Unit Array Interactions:** How arranging multiple frequency-tuned units (low-, mid-, and high-frequency) on a single die creates **crossover phase cancellation (destructive interference)**, **near-field lateral air sloshing** across unsealed slits, and **back-chamber acoustic coupling** (shared vs. independent DRIE cavities).

I am using this script to rapidly design, test, and compare different unit shapes, sizes, drive phases ($0^\circ$ vs. $180^\circ$), and spatial arrangements to optimize full-range Sound Pressure Level (SPL) and frequency-response flatness without needing slow 3D coupled multiphysics FEA sweeps.

---

## 2. Software Architecture & User Workflows
The program is a self-contained single-file Python script relying only on `numpy` and `matplotlib` (standard library: `sys`, `json`, `math`, `dataclasses`, `typing`).

### Input Modes
1. **Interactive Drag-and-Drop Canvas (`InteractiveChipCanvas`, default):**
   - Displays an $8.0\text{ mm} \times 8.0\text{ mm}$ (configurable) silicon die grid with $0.25\text{ mm}$ snap-to-grid.
   - Users select material stacks via number keys (`1`–`4`) and structural topologies via letter keys (`c`, `b`, `m`, `p`, `o`, `r`), then click and drag to place units with live size, aspect ratio, and resonant frequency ($f_0$) previews.
   - **Hotkeys:** `f` (flip drive phase $0^\circ \leftrightarrow 180^\circ$), `s` (toggle residual stress ON/OFF), `v` (toggle Independent vs. Shared back cavity), `k` (load the Cheng et al. 2023 3-unit reference benchmark), `u` (undo), `x` (clear), `Enter` (synthesize and generate report).
   - *Note:* Default Matplotlib keymaps (`keymap.save`, `keymap.fullscreen`, etc.) are explicitly cleared at startup so single-letter hotkeys do not collide with Matplotlib shortcuts.
2. **Exact Coordinate CLI Mode (`--text` flag):**
   - Prompts sequentially for topology, material key, start/end coordinates `(x1, y1)` and `(x2, y2)` in mm, drive phase, residual stress toggle, back-cavity mode, and $V_{\text{rms}}$.

### Core Data Structures
- `Layer`: Defines `name`, thickness `h` [m], Young's modulus `E` [Pa], density `rho` [kg/m³], Poisson's ratio `nu`, and residual stress `sigma` [Pa] ($+$ tensile, $-$ compressive).
- `MaterialStack`: Holds a list of `Layer` objects, active piezoelectric layer index, $d_{31}$ [m/V], relative permittivity $\varepsilon_r$, fracture stress limit [Pa], `sealed` boolean, and optional rigid-flexible polymer hinge parameters (`hinge_E`, `hinge_h`, `hinge_b`).
- `SpeakerUnit`: Holds `uid`, `topology`, `material`, bounding coordinates `(x1, y1, x2, y2)` in mm, `phase_deg`, and mechanical quality factor `Q_factor`.

### Outputs Generated on Synthesis (`Enter`)
1. `mems_array_report.txt`: Tabulated engineering metrics ($f_{\text{flex}}$, $f_{\text{loaded}}$, $k_{\text{total}}$, peak displacement, static residual warpage, peak stress, safety factor, capacitive power at 1 kHz, unit frequency bands, and detected destructive interference pairs).
2. `mems_array_dashboard.png`: A 6-panel Matplotlib figure showing:
   - (1) 2D chip floorplan with red dashed spatial interference vectors
   - (2) Individual vs. Coherent vs. Incoherent vs. Shared-Cavity SPL (20 Hz – 20 kHz)
   - (3) Inter-unit phase response and constructive/destructive interference gain/loss [dB]
   - (4) Out-of-plane vibration displacement amplitude [µm]
   - (5) Peak mechanical stress vs. fracture limit and static residual warpage [µm]
   - (6) Unit frequency bandwidth bars showing unstressed-to-stressed $f_0$ shift
3. `mems_array_layout.json`: Serialized list of `SpeakerUnit` dataclasses for reproducibility.

---

## 3. Governing Physics & Equations Implemented

### A. Multilayer Composite Mechanics (`compute_composite_properties`)
- **Neutral Axis:** $z_{\text{NA}} = \frac{\sum E_i h_i z_i}{\sum E_i h_i}$
- **Effective Flexural Rigidity per Unit Width & 2D Plate Rigidity:**
  $$\frac{(EI)_{\text{eff}}}{W} = \sum E_i \left[\frac{h_i^3}{12} + h_i(z_i - z_{\text{NA}})^2\right], \quad D_{\text{eff}} = \sum \frac{E_i}{1 - \nu_i^2} \left[\frac{h_i^3}{12} + h_i(z_i - z_{\text{NA}})^2\right]$$
- **Areal Mass Density, Net Residual Tension, & Residual Bending Moment:**
  $$\mu = \sum \rho_i h_i, \quad N_0 = \sum \sigma_i h_i, \quad M_{\text{res}} = \sum \sigma_i h_i (z_i - z_{\text{NA}})$$
- **Effective Piezoelectric Stress Constant:** $e_{31,\text{eff}} = \frac{d_{31} E_{\text{piezo}}}{1 - \nu_{\text{piezo}}}$

### B. Topology Resonance & Stiffness (`analyze_unit`)
- **Cantilever (`c`, Clamped-Free):** $f_{\text{flex}} = \frac{1.8751^2}{2\pi L^2}\sqrt{\frac{EI/W}{\mu}}$; free tip relieves axial tension ($f_{\text{tens}} = 0$) but curls under $M_{\text{res}}$.
- **Bridge Mode 1 (`b`, Clamped-Clamped):** $f_{\text{flex}} = \frac{4.7300^2}{2\pi L^2}\sqrt{\frac{EI/W}{\mu}}$; governed by long axis $L$.
- **Bridge Mode 3 (`m`, Dual-Electrode Mode-Activated):** $f_{\text{flex}} = \frac{10.9956^2}{2\pi L^2}\sqrt{\frac{EI/W}{\mu}}$; targets 3rd symmetric mode ($\lambda_3^2/\lambda_1^2 \approx 5.40\times$ higher than Mode 1).
- **Clamped Rectangular Plate (`p`):** Warburton/Leissa clamped plate formulation activating mode $(1,3)$ when $AR \ge 2.0$ or $(1,1)$ otherwise; stiffness is dominated by short axis $W$ ($f \propto 1/W^2$) and exhibits highest biaxial residual stress stiffening.
- **Circular Clamped Membrane (`o`):** $f_{\text{flex}} = \frac{10.2158}{2\pi R^2}\sqrt{\frac{D_{\text{eff}}}{\mu}}$ with optimal concentric electrode coverage ($70\%$ diameter).
- **Rigid-Flexible Coupling Piston (`r`, RFC):** Models a compliant polymer perimeter hinge (e.g., Parylene-C clamped-guided flexure $k_{\text{hinge}} = \frac{12 E_h I_h}{b_h^3}$) in series/parallel with segmented PZT actuators, lowering $f_0$, increasing piston effective area factor ($0.74$), and reducing slit-end stress concentration ($K_t = 0.15$).
- **Rayleigh Residual Stress & Back-Cavity Stiffening:**
  $$f_{\text{stressed}} = \sqrt{f_{\text{flex}}^2 + f_{\text{tens}}^2}, \quad k_{\text{mech}} = (2\pi f_{\text{stressed}})^2 M_{\text{eff}}, \quad f_{\text{loaded}} = \frac{1}{2\pi}\sqrt{\frac{k_{\text{mech}} + k_{\text{air}}}{M_{\text{eff}}}}$$

### C. Electro-Acoustic Superposition & Interference (`simulate_array`)
- **2nd-Order Damped Dynamic Response:** $w(\omega) = w_{\text{static}} \cdot \frac{e^{j(\theta + \Delta\theta_{\text{stress}})}}{[1 - (\omega/\omega_0)^2] + j(\omega / Q \omega_0)}$
- **Slit Acoustic Short-Circuit High-Pass Filter:** $H_{\text{leak}}(\omega) = \frac{j f / f_c}{1 + j f / f_c}$ (low $f_c$ for polymer-sealed stacks; high $f_c$ for unsealed slits).
- **Volume Velocity & IEC 60318-4 (711) Ear Coupler SPL:**
  $$U_i(\omega) = j\omega A_{\text{eff},i} w_i(\omega) H_{\text{leak}}(\omega), \quad Z_{\text{ear}}(\omega) = \frac{\rho_{\text{air}} c_{\text{air}}^2}{j\omega V_{\text{ear}}}, \quad \text{SPL}(\omega) = 20\log_{10}\left(\frac{|Z_{\text{ear}} \sum U_i(\omega) e^{-j k_a r_i}|}{20\ \mu\text{Pa}}\right)$$
- **Inter-Unit Interference:** Tracks phase opposition ($\cos \Delta\phi < 0$) across crossover bands between adjacent resonators and applies a near-field lateral sloshing penalty when unsealed units sit within $< 1.5\text{ mm}$ edge-to-edge gap.
- **Capacitive Power Consumption:** $P = V_{\text{rms}}^2 \omega C_{\text{elec}}$.

---

## 4. Literature Benchmarks Embedded in Presets
- **Material `1` & Preset `k`:** Cheng et al. (*IEEE MEMS 2023*), monolithic 3-unit array ($5.0 \times 1.5\text{ mm}$ diaphragms: Bridge M1, Bridge M3, Clamped Plate) on sputtered PZT/SOI with $-20\text{ MPa}$ PZT and $+100\text{ MPa}$ Cr/Au residual stress.
- **Material `2`:** Wang et al. (*Transducers 2019*), $5\ \mu\text{m}$ thinned ceramic PZT-5H circular membrane.
- **Material `3`:** Xu et al. (*IEEE MEMS 2023*), AlN/SOI cantilever array sealed with $15\ \mu\text{m}$ stretchable PDMS.
- **Material `4`:** Zheng et al. (*IEEE TED 2025*) & Wang et al. (*IEEE MEMS 2022*), sputtered PZT quasi-closed diaphragm with $2.3\ \mu\text{m}$ Parylene-C rigid-flexible coupling hinge ($b = 175\ \mu\text{m}$).

---

## 5. Guidelines for Future Edits
When modifying or extending this codebase:
1. **Preserve Analytical Speed:** Keep simulation runtime under ~1 second so interactive canvas edits and parameter sweeps remain instantaneous.
2. **Maintain Physical Consistency:** Any new topology, material stack, or optimization routine must derive stiffness, mass, stress, and acoustic volume velocity from the existing composite stack properties (`compute_composite_properties`) rather than hardcoded SPL offsets.
3. **Preserve Benchmark Accuracy:** After any physics change, verify that pressing `k` (Cheng et al. 2023 preset) still reproduces the expected modal separation ($\sim 0.7\text{ kHz}$, $\sim 4.0\text{ kHz}$, $\sim 11\text{ kHz}$ unstressed, shifting upward when residual stress `s` is toggled ON).
4. **UI & Export Compatibility:** Keep Matplotlib keymap overrides intact if adding new canvas hotkeys, and ensure any new metrics are written to both `mems_array_report.txt` and the visual dashboard.