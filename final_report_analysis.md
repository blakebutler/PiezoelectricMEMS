# ECE 542 Final Project — Comprehensive MEMS Speaker Array Analysis & RL Study Report

> **Purpose:** Structured technical brief and quantitative dataset designed to be fed directly into a report-writing assistant (e.g., Gemini) to draft or update the ECE 542 Final Project report on **Full-Range Piezoelectric MEMS Speaker Arrays (20 Hz – 20 kHz)**.  
> **Dataset:** Completed ~7.5-hour hardened overnight run (**41.98 million cumulative trials** across 8 parallel RL models + **98/99 live GPU Qwen4-35B-A3B supervisory check-ins**, `2026-12-09 03:52 – 11:24`).

---

## 1. Project Overview & Research Objective

This project develops an analytical multiphysics simulator ([mems_speaker_designer.py](mems_speaker_designer.py)), a parallel Reinforcement Learning (RL) + Branch-and-Prune evolutionary optimizer ([mems_rl_optimizer.py](mems_rl_optimizer.py)), an empirical SQLite analytics engine ([mems_trends_db.py](mems_trends_db.py)), a local GPU AI supervisory orchestrator ([mems_rl_orchestrator.py](mems_rl_orchestrator.py)), an interactive SPL acoustic sweep player ([mems_audio_player.py](mems_audio_player.py)), and a trend visualization suite ([mems_trends_visualizer.py](mems_trends_visualizer.py)).

**Core Engineering Question:**  
How can multiple piezoelectric MEMS actuation units—varying in diaphragm topology, planar geometry ($L \times W$), aspect ratio ($AR$), thin-film material stack, patterned top Au electrodes, DRIE isolation trenches, drive voltage ($V_{\text{rms}}$), phase ($\phi$), and mechanical damping ($Q$)—be monolithically co-integrated on an **$8.0 \times 8.0\text{ mm}$ ($64\text{ mm}^2$) SOI die** to achieve:
1. High full-range Sound Pressure Level (**SPL**, 60 Hz – 15 kHz) and strong bass output (60 – 300 Hz) in an IEC 60318-4 (711) ear simulator.
2. Flat frequency response (low SPL standard deviation $\sigma_{\text{SPL}}$) and wide usable bandwidth ($\ge 90\%$ within $12\text{ dB}$ of mean SPL).
3. Minimal destructive crossover phase interference (shallow max dip) and clean spectral band specialization without resonance clustering.
4. Mechanical reliability (**Safety Factor $\text{SF} \ge 1.5$**, controlled static residual warpage $\le 110\ \mu\text{m}$, stroke $\le 100\ \mu\text{m}$, electric field below dielectric breakdown, and driver-compatible capacitance $\le 150\text{ nF}$).

---

## 2. Analytical Physics Model & Literature Calibration

All designs are evaluated against classical multilayer composite mechanics and electro-acoustic coupling anchored to four peer-reviewed MEMS speaker benchmarks:

| Stack ID | Literature Reference | Thin-Film Stack (Bottom → Top) | Piezo $d_{31}$ [pC/N] | $\varepsilon_r$ | Brittle Limit [MPa] | Acoustic Sealing |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| **`1` Sputt-PZT** | Cheng et al. (*IEEE MEMS 2023*) | `2.0 µm Si / 2.0 µm PZT (-20 MPa) / 0.46 µm Cr-Au (+100 MPa)` | `-39.8` | `1000` | `120` | Unsealed slits ($f_c \approx 280\text{–}350\text{ Hz}$) |
| **`2` Ceram-PZT** | Wang et al. (*Transducers 2019*) | `3.0 µm Si / 5.0 µm PZT-5H (-15 MPa) / 0.45 µm Au (+60 MPa)` | `-220.0` | `1800` | `80` | Closed membrane |
| **`3` AlN+PDMS** | Xu et al. (*IEEE MEMS 2023*) | `10.0 µm Si / 0.25 µm AlN (+30 MPa) / 0.20 µm Mo (+50 MPa) / 15.0 µm PDMS` | `-2.6` | `10.5` | `250` | Stretchable PDMS seal ($f_c \approx 35\text{–}45\text{ Hz}$) |
| **`4` RFC-PZT** | Zheng et al. (*IEEE TED 2025*) / Wang et al. (*2022*) | `2.2 µm Si / 2.7 µm PZT (-15 MPa) / 0.45 µm Au-Pt (+70 MPa) / 2.3 µm Parylene-C (+5 MPa)` | `-110.0` | `1100` | `140` | Parylene-C hinge seal ($b = 175\ \mu\text{m}$, $f_c = 15\text{ Hz}$) |

### Key Validated Physics Equations
- **Composite Neutral Axis & Flexural Rigidity:** $z_{\text{NA}} = \frac{\sum E_i h_i z_i}{\sum E_i h_i}$, $(EI)/W = \sum E_i\left[\frac{h_i^3}{12} + h_i(z_i - z_{\text{NA}})^2\right]$, $D_{\text{eff}} = \sum \frac{E_i}{1-\nu_i^2}\left[\frac{h_i^3}{12} + h_i(z_i - z_{\text{NA}})^2\right]$.
- **Six Structural Topologies:** Cantilever (`CANT`, $\lambda_1 = 1.8751$), Bridge 1st Mode (`BRG1`, $\lambda_1 = 4.7300$), Bridge 3rd Mode (`BRG3`, $\lambda_3 = 10.9956$, exact modal integrals $M_{\text{eff}} = 0.437 M$, $A_{\text{eff}} = 0.2405 A$), Clamped Rectangular Plate (`PLAT`, Warburton/Leissa $(1,1)$ and $(1,3)$ modes), Circular Clamped Membrane (`CIRC`, $\lambda_{01}^2 = 10.2158$), and Rigid-Flexible Coupling Piston (`RFC`, segmented cantilever arms $L_{\text{act}} = 0.29 \min(L,W)$ coupled via Parylene-C perimeter hinge).
- **2D Electrode Curvature Overlap Integral:** $\eta = \left|\frac{\iint \text{sign}(V(x,y))\,\kappa_{\text{mode}}(x,y)\,dA}{\iint |\kappa_{\text{mode}}(x,y)|\,dA}\right|$ over placed `Au-A (+V)`, `Au-B (-V)`, `Au-C (+V)`, and `Au-GND (0V)` pads.
- **Acoustic Superposition in IEC 711 Coupler ($V_{\text{ear}} = 1.26\text{ cm}^3$):**
  $$U_i(\omega) = j\omega A_{\text{eff},i}\,w_i(\omega)\,H_{\text{leak},i}(\omega), \qquad p_{\text{ear}}(\omega) = \frac{\rho_{\text{air}} c_{\text{air}}^2}{j\omega V_{\text{ear}}} \sum_i U_i(\omega)\,e^{-j k_a r_i} \cdot \Gamma_{\text{slosh}}(\omega)$$
- **Literature Benchmarks Verified:**
  - **Cheng et al. (2023)** (`5.0 × 1.5 mm`, Stack 1): Unstressed `f0 = 0.74 / 4.01 / 11.29 kHz` (paper target `~1 / 4 / 11 kHz`); Stressed `f0 = 1.63 / 5.91 / 16.07 kHz` with piezo-layer Safety Factors **`3.04 / 3.27 / 4.12`** at `3.5 Vrms`.
  - **Zheng et al. (2025)** (`2.5 × 2.5 mm` RFC, Stack 4): **`f0 = 4.14 kHz`** (`SF = 3.80` at `20 Vpp`) matching measured ~`4–5 kHz` rigid-piston coupling.

---

## 3. Experimental Results: 42.0M-Trial Hardened Overnight RL Study

Data below summarizes the completed **41,979,060 cumulative trials** (`4.42M – 6.51M` trials per model) across 8 parallel hardened RL environments (`12,371` SQLite event snapshots, `40,733` individual unit observations, `26,208` pairwise destructive interference records, `1,673` promoted branches, `11,813` pruned branches, and **98/99 live GPU Qwen4-35B-A3B supervisory check-ins**).

> **Health Audit:** Every single model (**8 / 8**) finished **`HEALTHY`** with **`Min SF >= 1.50`**, **`0` aspect-ratio exploits**, **`0` unpowered units**, **`0` die-hog violations (`<= 45%` per unit)**, and **`Max Warp <= 66.4 µm`** (well under the `110 µm` ceiling).

### A. Final Overnight 8-Model Quantitative Scorecard (Baseline → Champion)

*(Note: `Ref` is the **weight-invariant Fixed Engineering Reference Score** so all 8 models can be compared apples-to-apples even after Qwen4 tuned per-model RL weights.)*

| Model | Material / Mode | Trials | Reward (Base → Best) | Fixed Ref | Mean SPL [dB] | Bass SPL [dB] | Flatness $\sigma$ [dB] | Max Dip [dB] | Min SF | Max Warp [µm] | Usable BW | Mean $\eta$ | Die Area | Sym | $V_{\text{rms}}$ | Cap [nF] / Power [mW] | Champion Architecture (`Units`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| **M1: Sputt-PZT** | Wafer 1 (Cheng '23) | 4,860,300 | -41.1 → **130.1** | `100.7` | 104.7 → **107.8** | 107.9 | 14.2 → **±7.0** | -25.5 → **-5.2** | 0.81 → **2.91** | 21.1 | 78% → **91.3%** | 46% | 54.9% | 75.1% | 3.75 V | 85.9 / 7.59 | 5u: `4×PLAT + 1×CANT` |
| **M2: RFC-PZT** | Wafer 4 (Zheng '25) | 5,563,047 | 4.3 → **171.6** | `101.2` | 102.7 → **112.0** | 112.5 | 9.3 → **±6.4** | -13.4 → **-3.5** | 0.98 → **3.09** | 66.4 | 89% → **92.2%** | 72% | 61.8% | **99.2%** | 3.50 V | 118.0 / 9.09 | 3u: `PLAT + BRG1 + BRG3` |
| **M3: Ceram-PZT** | Wafer 2 (Wang '19) | 5,655,074 | 12.6 → **143.0** | `99.8` | 111.2 → **116.2** | 116.2 | 4.9 → **±5.2** | -15.6 → **-4.1** | 0.40 → **1.50** | 44.5 | 93% → **92.2%** | 74% | 59.1% | **99.2%** | 3.00 V | 110.0 / 6.22 | 3u: `BRG1 + 2×BRG3` |
| **M4: AlN+PDMS** | Wafer 3 (Xu '23) | 4,965,969 | 27.2 → **165.5** | `102.2` | 91.6 → **103.8** | 105.2 | 11.8 → **±6.3** | -27.2 → **-4.8** | 4.45 → **4.36** | 31.0 | 80% → **91.8%** | **84%** | 64.6% | 77.8% | 4.50 V | **12.0 / 1.53** | 5u: `3×BRG1 + 2×CANT` |
| **M5: Hybrid #1** | Free 4-Stack (`1.35×`) | 5,308,758 | 44.6 → **135.5** | `104.1` | 105.1 → **114.3** | 118.1 | 7.4 → **±7.2** | -18.3 → **-3.5** | 1.69 → **3.10** | 53.7 | 92% → **91.7%** | 59% | 67.9% | 62.2% | 4.50 V | 42.1 / 5.36 | 3u: `CANT:3 + RFC:4 + BRG3:4` |
| **M6: Hybrid #2** | Free Quad (`1.75×`) | 4,692,588 | 28.7 → **156.5** | **`108.0`** | 112.2 → **116.6** | **119.4** | 8.0 → **±7.3** | -14.3 → **-3.9** | 0.90 → **3.10** | 61.0 | 87% → **91.0%** | 63% | **70.3%** | 59.4% | 3.75 V | 70.6 / 6.24 | 4u: `CANT:3 + 2×RFC:4 + BRG3:4` |
| **M7: Hybrid #3** | Free Dense (`2.25×`) | 4,424,589 | 46.9 → **161.0** | `104.2` | 107.8 → **107.2** | 109.5 | 11.9 → **±5.1** | -2.9 → **-4.2** | 2.24 → **3.10** | 58.5 | 92% → **93.3%** | 56% | 62.7% | 78.5% | 3.50 V | 63.0 / 4.85 | 4u: `CANT:3 + PLAT:4 + BRG3:4 + CANT:1` |
| **M8: Circular** | Circular `(0,1)` Only | 6,508,735 | -29.0 → **149.0** | `93.5` | 85.8 → **107.2** | 107.0 | 3.2 → **±4.4** | -12.8 → **-4.9** | 0.50 → **1.99** | **8.1** | 100% → **95.7%** | 72% | 46.6% | 72.2% | 3.50 V | 85.6 / 6.59 | 4u: `CIRC:1 (4.25) + 3×CIRC:4 (3.25/2.5/1.75)` |

### B. Major New Discoveries from the 42.0M-Trial Overnight Run
1. **Breakthrough Circular-Only Array (`M8`) Became the Flattest & Widest-Bandwidth Model Overall:**
   - Upgrading circular electrode patterning to a dual-ring inner `Au-A` + 4 outer-rim `Au-B` geometry matching the `(0,1)` radial curvature node ($r = 0.707R$) and true Euclidean circle-to-circle packing transformed `M8`. Across `6.51M` trials, `M8` jumped from `98.6 dB / ±6.0 dB / 35.2% area` to **`107.2 dB` Mean SPL**, **`±4.42 dB` flatness (FLATTEST of all 8 models!)**, **`95.7%` usable bandwidth (WIDEST of all 8 models!)**, **`46.6%` die area**, **`SF = 1.99`**, and **`8.1 µm` static warpage** (lowest warpage by 2.6×–8.2× due to axisymmetric clamping!). Its 4 concentric square-bounded circles (`4.25 / 3.25 / 2.50 / 1.75 mm`, spanning `2.0 / 4.1 / 6.9 / 14.1 kHz` with `16` patterned electrodes) prove circular arrays are competitive for audiophile flatness.
2. **Unanimous Independent Convergence of All 3 Free Hybrids (`M5`, `M6`, `M7`) — Beating Every Single-Wafer Baseline:**
   - Every single free hybrid beat every monolithic wafer baseline on Fixed Engineering Reference Score (`104.1 / 108.0 / 104.2` vs. `99.8 – 102.2`).
   - Remarkably, despite starting from completely different seeds and operating at different mutation randomness scales (`1.35×`, `1.75×`, `2.25×`), **all three free hybrids independently converged to the exact same core multi-material recipe**:
     - **Bass Woofer:** `AlN+PDMS` `CANT` (`6.0 mm`, `f0 ≈ 300 Hz`, `SF = 10.1 – 13.7`) — zero acoustic slit leak + high stroke + ultra-low capacitance.
     - **Treble Tweeter:** `RFC-PZT` `BRG3` (`3.50 × 1.75 mm`, `AR = 2.0`, `f0 = 9.8 – 9.9 kHz`, `SF = 3.10`) — high 3rd-mode efficiency at the exact `AR = 2.0` validity boundary.
     - **Midrange Driver:** `RFC-PZT` (`RFC` pistons on `M5`/`M6`, or `PLAT` on `M7`).
3. **Randomness Experiment Answer (`M5 = 1.35×` vs. `M6 = 1.75×` vs. `M7 = 2.25×`):**
   - **Moderate-high randomness (`M6 = 1.75×`) was the overall engineering winner:** highest Fixed Reference Score (**`108.0`**), highest Mean SPL (**`116.6 dB`**), highest Bass SPL (**`119.4 dB`**), highest Die Utilization (**`70.3%`**), `223` branch promotions (vs. `150` on `M5` and `187` on `M7`), and `10%` attribution win rate (`attribution_r1.75`).
   - **Maximum chaos (`M7 = 2.25×`)** traded peak SPL (`107.2 dB`) for **superior spectral balance and architectural diversity** — achieving **`±5.1 dB` flatness**, **`93.3%` usable bandwidth**, **`78.5%` symmetry**, and a unique **3-material 4-unit chip** (`AlN+PDMS` + `RFC-PZT` + `Sputt-PZT`), though its `9-step` chaos bursts had a lower promotion rate (`3%`, 9/348) than `M6`'s `7-step` bursts (`4%`, 16/365).
   - **Conclusion for Report:** Increasing branch mutation extremity accelerates escaping local basins up to an optimal exploration sweet spot around **`1.75×`**, beyond which (`2.25×`) additional randomness shifts gains from raw acoustic amplitude toward structural/flatness diversity.
4. **Monolithic Wafer Champions (`M1`–`M4`) Are Now High-Reliability & Highly Symmetric:**
   - **`M4` (`AlN+PDMS`, `Ref = 102.2`, best monolithic baseline):** **`SF = 4.36`**, **`84%` mean electrode efficiency**, `103.8 dB` SPL, `±6.3 dB` flatness, and only **`12.0 nF / 1.53 mW`** — **5–10× lower capacitance and power** than PZT chips, making it the standout lead-free monolithic design for battery-powered TWS earbuds.
   - **`M2` (`RFC-PZT`, `Ref = 101.2`):** **`112.0 dB` SPL**, **`-3.5 dB` max dip**, **`SF = 3.09`**, and **`99.2%` layout symmetry** (`PLAT 7.5×3.75 + BRG1 4.25×1.25 + BRG3 3.5×1.75`).
   - **`M3` (`Ceram-PZT`, `Ref = 99.8`):** **`116.2 dB` SPL** at `3.0 Vrms`, **`±5.2 dB` flatness**, **`99.2%` layout symmetry**, and valid **`SF = 1.50`** (`BRG1 + 2×BRG3`).
   - **`M1` (`Sputt-PZT`, `Ref = 100.7`):** Jumped from `SF = 1.00 / 100.1 dB` pre-audit to **`SF = 2.91 / 107.8 dB`** across 5 units (`4×PLAT + 1×CANT`).

---

## 4. Deep Empirical Trends Analysis (from 40,733 Unit & 26,208 Interference Records)

### 1. Best Material & Topology per Frequency Band (Hardened Overnight Dataset)
- **Bass (`< 1 kHz`):** **`CANT` + `AlN+PDMS`** (`223` samples, **Avg Reward `130.7`**, `Avg f₀ = 457 Hz`, `Stroke = 44.9 µm`, **`Avg SF = 11.05`**, `Band Share = 41.4%`) was the dominant workhorse across `M4`, `M5`, `M6`, and `M7`. **`BRG1` + `RFC-PZT`** (`7` samples, `Avg Reward 138.0`, `990 Hz`, `SF = 3.29`) and **`BRG1` + `Ceram-PZT`** (`36` samples, `111.5`, `859 Hz`) covered upper-bass on sealed PZT wafers.
- **Midrange (`1–5 kHz`):** **`PLAT` + `RFC-PZT`** (`116` samples, `Avg Reward 137.0`, `3,694 Hz`, `SF = 3.23`), **`BRG1` + `RFC-PZT`** (`37` samples, `138.6`, `1,388 Hz`), **`CANT` + `AlN+PDMS`** (`47` samples, `139.1`, `1,515 Hz`), **`BRG1` + `AlN+PDMS`** (`74` samples, `130.9`, `2,730 Hz`, `SF = 4.52`), and **`RFC` + `RFC-PZT`** (`106` samples, `121.7`, `3,615 Hz`, **`SF = 9.15`**) all excelled. On circular chips, `CIRC + Sputt-PZT` (`2.1 kHz`, `SF = 3.37`) and `CIRC + RFC-PZT` (`4.1 kHz`) shared the midrange seamlessly.
- **Treble (`5–18.5 kHz`):** **`BRG3` + `RFC-PZT`** (`177` samples, **Avg Reward `135.0`**, `Avg f₀ = 10.55 kHz`, `Avg AR = 2.01`, `SF = 3.14`) and **`BRG1` + `AlN+PDMS`** (`104` samples, **`137.0`**, `8.06 kHz`, `SF = 4.22`) dominated cleanly *without any aspect-ratio exploits* (`AR >= 2.0` on `BRG3`), followed by `BRG3 + Ceram-PZT` (`9.22 kHz`, `120.5`) and `CIRC + RFC-PZT` (`131` samples, `9.94 kHz`, `119.7`).

### 2. Unit Count Shift After Twin-Fair Scoring (`2` vs. `3` vs. `4` vs. `5` Units)
| Units | Samples | Avg Reward | Max Reward | Avg SPL [dB] | Bass SPL [dB] | Flatness $\sigma$ [dB] | Worst Dip [dB] | Avg Min SF | Usable BW | Max Unit Share |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **2** | 22 | 92.5 | 105.3 | 108.6 | 112.7 | ±9.01 | -3.2 | 2.72 | 88.1% | 71.5% |
| **3** | 282 | 115.2 | **167.8** | **110.2** | 111.9 | ±6.54 | -4.3 | 2.39 | 91.1% | 53.3% |
| **4** | 167 | 128.0 | 161.0 | 107.4 | 109.2 | **±6.17** | -4.9 | 2.86 | **92.5%** | **50.3%** |
| **5** | 79 | **133.2** | 167.2 | 105.8 | 106.9 | ±7.17 | -5.3 | **3.49** | 90.5% | 51.9% |

- **Major New Finding:** Before hardening, winner-take-all `argmax` scoring artificially favored 3-unit arrays (`99.3` vs. `65.2` for 4u). Once near-tie twin sharing and lower AR bounds were enforced, **4-unit arrays achieved the best average flatness (`±6.17 dB`), widest usable bandwidth (`92.5%`), and most balanced unit load (`50.3%` max share)**, while **5-unit arrays achieved the highest average reward (`133.2`) and highest average Safety Factor (`3.49`)** because smaller individual diaphragms distribute mechanical stress! Five of the eight final champions (`M1`, `M4`, `M6`, `M7`, `M8`) converged to 4–5 units.

### 3. Inter-Unit Destructive Interference & Trench Mitigation (`26,208` Pair Observations)
- **Most Frequent Cancelling Pairs:** `CANT + PLAT` (`5,002`×, avg sev `0.587` @ `808 Hz`, $\Delta\phi = 135^\circ$), `CIRC + CIRC` (`3,759`×, sev `0.424` @ `7,052 Hz`), `PLAT + PLAT` (`3,199`×, sev `0.465` @ `8,217 Hz`), `BRG1 + CANT` (`2,494`×, sev `0.458` @ `2,484 Hz`), and `BRG3 + CANT` (`1,956`×, **highest severity `0.715`** @ `1,135 Hz`, $\Delta\phi = 147^\circ$).
- **Trench Efficacy vs. Phase/Damping Control:** Void isolation trenches measurably reduced severity on **`BRG3 + CANT` (`0.716 → 0.669`)**, **`CANT + CANT` (`0.597 → 0.558`)**, and **`CIRC + CIRC` (`0.424 → 0.394`)**. Yet **all 8 final champions converged to `0` void trenches** because `15°` drive phase tuning and $Q$-factor damping eliminated crossover dips (`-13 to -27 dB` down to `-3.5 to -5.2 dB`) without sacrificing active die area. Qwen4 flagged adding a proximity-triggered trench incentive (when `gap < 0.5 mm` and $\Delta\phi > 90^\circ$) as a clear future improvement.

### 4. Back Cavity & Drive Voltage Regimes
- **Back-Cavity Coupling:** **100% of promoted champions (`550 / 550`) selected `INDEPENDENT` DRIE back cavities**, confirming Cheng et al.'s (2023) design rule that isolated back chambers prevent shared air-spring stiffening of low-frequency woofers.
- **Voltage Regimes (After Piezo Stress Fix):** With accurate brittle piezo stress, safe PZT operation expanded from `0.85–1.50 Vrms` up to **`3.00–3.75 Vrms` (`SF = 1.50 – 3.10`)**, while `AlN+PDMS` safely ran at **`4.50 Vrms` (`SF = 4.36`)**. High-voltage (`>3.5 Vrms`, `Avg Reward 126.8`, `Avg SF 3.00`) and medium-voltage (`2.0–3.5 Vrms`, `Avg Reward 117.4`, `Avg SPL 109.8 dB`) both decisively outperformed low-voltage operation (`<2.0 Vrms`, `83.1`).

### 5. Live GPU AI Orchestrator (`Qwen4-35B-A3B`) Performance & Insights
- **98 of 99 check-ins ran live on GPU via `llama-server`** (`ctx = 8192`, staggered 1-model-at-a-time round-robin with cross-model trend transfer), applying **99 dynamic weight refinements** and queueing **296 targeted branch recipes**.
- **Breakthrough AI-Invented Branch:** Qwen4's custom recipe **`voltage_boost_and_die_pack`** achieved a **`67%` promotion win rate (`6` promoted / `3` pruned, avg flatness `±4.44 dB`)**, outperforming all static heuristics! Among built-in strategies, `extreme_sym_twin_packing` led with **`87` promotions (`12%` win rate, peak `167.8`)**, followed by `attribution_r1.75` (`10%`, `±5.59 dB`) and `extreme_voltage_damping_phase` (`38` promotions, `6%`, `±6.12 dB`).
- **Recurring Qwen4 Engineering Diagnostics (Strong "Future Work" Talking Points):**
  1. **Electrode Under-Coverage on High-AR Beams:** Narrow `BRG1` (`AR = 4.2–4.75`) and large `CANT` units occasionally settled at `η = 35–39%` because the RL trimmed electrode pads slightly to trade SPL for smoother crossovers; Qwen4 recommended a geometry-aware electrode pitch and an explicit `η >= 50%` floor.
  2. **Trench Under-Utilization:** Qwen4 noted `0%` trench adoption across final layouts even on tight-gap (`< 0.5 mm`) high-phase-offset pairs and recommended a targeted proximity-weighted trench bonus.
  3. **Cross-Model Transfer Worked:** Qwen4 repeatedly transferred `M4`/`M5`'s `AlN+PDMS CANT` bass woofer and `M2`/`M3`'s `99.2%` symmetric packing patterns across models, accelerating `M6`, `M7`, and `M8` convergence.

---

## 5. Physics & Anti-Exploit Audit: Before vs. After Hardening

A rigorous adversarial audit of our earlier 18.8M-trial baseline uncovered **six real modeling & RL vulnerabilities**. Fixing all six before the 42.0M-trial overnight run produced dramatic, verifiable engineering improvements—an ideal *Validation & Engineering Safeguards* section for the final report:

| Audit Issue Discovered | Root Cause in Early Run | Hardened Physics / RL Fix | Measurable Overnight Impact (Before → After) |
| :--- | :--- | :--- | :--- |
| **1. Piezo Stress Misattribution** | Added ductile `Cr/Au (+100 MPa)` directly onto brittle PZT (`120 MPa`) and evaluated stress at top of soft PDMS | Compute dynamic + residual stress directly inside the **piezo ceramic layer** + check structural Si (`1.0 GPa`) | `M1 SF: 1.00 → 2.91` (`100.1 → 107.8 dB`); `M2 SF: 1.43 → 3.09` (`102.9 → 112.0 dB`); `M3 SF: 1.06 → 1.50` (`108.2 → 116.2 dB`) |
| **2. RFC Actuator Span** | Used full diaphragm width $W$ instead of Zheng '25 Table I arm length $L_{\text{act}} = 0.29 W$ | Updated `RFC` to segmented cantilever arms + Parylene-C hinge ($M_{\text{eff}} = 0.48M$, $A_{\text{eff}} = 0.65A$) | Zheng `2.5×2.5 mm` benchmark moved from `1.84 kHz` → **`4.14 kHz`** (`SF = 3.80`), matching measured `~4–5 kHz` |
| **3. Square 1D Beam Exploit** | RL widened `BRG3` into invalid square slabs (`AR = 1.22`, `63%` of die) where plate modes destroy Mode 3 | Enforced strict AR bounds (`BRG3 >= 2.0`, `BRG1 >= 1.5`, `CANT >= 1.25`, `CIRC <= 1.05`), `45%` unit-area cap, `110 µm` warp cap | **`0` AR violations** across all 8 champions; `BRG3` avg `AR = 2.01–2.09` |
| **4. Unpowered Unit & Circular Electrodes (`M8`)** | `M8` deleted electrodes to get free `70%` default coverage; rectangular pad overlay gave only `43.8%` $\eta$ | Blocked leaving any unit unpowered (`-25.0` penalty); added dual-ring inner `Au-A` + 4 outer `Au-B` at $r=0.707R$ | `M8` jumped `98.6 → 107.2 dB`, flatness **`±6.0 → ±4.4 dB` (flattest overall!)**, BW `89% → 95.7%`, $\eta$: `54% → 72%`, area `35.2% → 46.6%` |
| **5. Twin-Unit `argmax` Bias** | Winner-take-all `argmax` gave matched twins `100% / 0%` share, penalizing 4–5 unit arrays | Near-tie split share (within `0.5 dB` of peak $|U|$) + unit-count-scaled minimum share | 4-unit (`Avg Rew 128.0`, `±6.17 dB`) and 5-unit (`133.2`, `SF 3.49`) surpassed 3-unit (`115.2`); 5/8 champions use 4–5 units |
| **6. GPU AI Context Overflow** | Prompt + max tokens (`4,641`) exceeded `ctx_size = 4096`, causing `1,122/1,122` silent heuristic fallbacks | Raised `ctx_size = 8192`, compacted JSON prompts, added `180 s` overnight cooldown & 30-min thermal breaks | Live GPU Qwen4 check-ins jumped from **`0%` → `99.0%` (`98/99` live!)**, inventing `67%` win-rate branch recipe |

---

## 6. Available Figures & Visual Trend Dashboards for Your Report

In addition to the 8-model comparison dashboard ([comparison_dashboard.png](rl_runs/comparison_dashboard.png)) and each model's individual 8-panel physics/RL dashboard (`rl_runs/model_*/best_model_dashboard.png`), five dedicated empirical trend charts are generated by [mems_trends_visualizer.py](mems_trends_visualizer.py) in `rl_runs/trend_charts/`:
1. **[chart_1_band_winners.png](rl_runs/trend_charts/chart_1_band_winners.png)** — Top `Topology + Material` combinations across Bass (`<1 kHz`), Mid (`1–5 kHz`), and Treble (`5–18.5 kHz`) bands with Avg $f_0$, SF, and sample counts.
2. **[chart_2_geometry_physics.png](rl_runs/trend_charts/chart_2_geometry_physics.png)** — 4-panel physical scaling laws (`40,733` unit snapshots): Area vs. $f_0$, Aspect Ratio vs. Safety Factor (showing enforced beam bounds), Stroke vs. $f_0$, and Topology × Size Bucket electrode efficiency $\eta$.
3. **[chart_3_units_and_randomness.png](rl_runs/trend_charts/chart_3_units_and_randomness.png)** — 4-panel optimization trade-offs: Unit Count (`2–5`) impact, Randomness Experiment (`M5 1.35×` vs. `M6 1.75×` vs. `M7 2.25×` vs. single-wafer `1.0×`), Top Branch Win Rates (highlighting Qwen4's `67%` recipe), and SPL vs. Flatness Pareto frontier across all 8 models.
4. **[chart_4_interference_pairs.png](rl_runs/trend_charts/chart_4_interference_pairs.png)** — Destructive interference analysis (`26,208` pairs): top 12 cancelling topology pairs with average cancellation frequencies and No-Trench vs. With-Trench severity comparison.
5. **[chart_5_voltage_power_ai.png](rl_runs/trend_charts/chart_5_voltage_power_ai.png)** — Electrical operating regimes ($V_{\text{rms}}$ vs. SF / SPL / Capacitance across all 8 champions) + Live GPU Qwen4 Orchestrator reward-weight evolution across all 98 live check-ins.

---

## 7. Recommended Structure for Your ECE 542 Final Report (Gemini Prompting Guide)

When giving this file to Gemini to write or revise your paper, ask it to structure the report as:
1. **Abstract & Introduction:** Contrast single-diaphragm MEMS speakers (low-frequency SPL vs. bandwidth trade-off) with multi-unit monolithic arrays (Cheng '23, Wang '19, Xu '23, Zheng '25).
2. **Analytical Multiphysics Framework:** Composite laminate equations, 6 topologies, 2D modal electrode coupling $\eta$, IEC 711 ear-coupler acoustic superposition, and benchmark validation against Cheng et al. (2023) & Zheng et al. (2025).
3. **Parallel RL + Evolutionary Optimization & Live GPU AI Supervisory Orchestration:** Explain the 8 isolated models (`M1`–`M4` single-wafer baselines, `M5`–`M7` escalating-randomness free hybrids `1.35× / 1.75× / 2.25×`, `M8` circular-only Euclidean-packed array), 6-regime contextual advantage bandits, pre-conditioned Branch-and-Prune, thermal-safe overnight scheduling, and Qwen4-35B-A3B cross-model trend transfer (`98/99` live GPU check-ins).
4. **Quantitative Results & Empirical Design Laws:** Cite the Section 3 42.0M-trial scorecard, the Section 4 band-winner / 4–5 unit resurgence / randomness sweet-spot (`1.75×`) / interference trends, and embed the 5 charts from `rl_runs/trend_charts/` alongside `comparison_dashboard.png`.
5. **Adversarial Validation, Exploits Discovered & Hardening Impact:** Use the Section 5 Before-vs.-After table to show how RL stress-testing exposed subtle physical modeling flaws and how hardening transformed every model into a fabricable, `SF >= 1.50` design.
6. **Conclusion & Future Work:** Recommend top fabricable candidates for three distinct use cases—**`M4 AlN+PDMS`** (ultra-low `12 nF / 1.53 mW`, lead-free, `SF = 4.36` for TWS hearables), **`M6 Hybrid 1.75×`** (`116.6 dB` SPL, `119.4 dB` bass, `Ref = 108.0` for maximum heterogeneous performance), and **`M8 Circular-Only`** (`±4.4 dB` flattest response, `95.7%` BW, `8.1 µm` warpage)—and propose 3D coupled COMSOL/ANSYS FEA verification plus Qwen4's suggested `η >= 50%` electrode floor and proximity-triggered trench bonus.
