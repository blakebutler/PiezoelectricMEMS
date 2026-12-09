"""
MEMS Piezoelectric Speaker Array — Interactive Acoustic SPL Sweep Player
ECE 542 Final Project Companion Tool

Loads the latest optimized designs from rl_runs/ (M1-M5), simulates each array's
coherent SPL(f) response across 20 Hz - 20 kHz, and lets you:
  1. Select any of the 5 individual models (M1-M5) OR "All 5 (Overlapping Multi-Model)".
  2. Play an accurate, continuous 20 Hz -> 20 kHz logarithmic frequency sweep whose
     instantaneous volume tracks the chip's SPL(f) curve in real time.
  3. Watch a synchronized vertical playhead line + riding marker dots track the exact
     frequency and SPL across the graph as it plays.
  4. Click anywhere on the SPL graph to seek/play directly from that frequency.

Usage:
  python mems_audio_player.py
  python mems_audio_player.py --run-dir rl_runs --duration 10
"""

import os
import io
import sys
import wave
import time
import math
import tempfile
import argparse
from typing import Dict, List, Optional, Tuple

import numpy as np

if sys.platform == "win32":
    import winsound
else:
    winsound = None

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import mems_speaker_designer as msd
import mems_rl_optimizer as rlo


SAMPLE_RATE = 44100
F_MIN_HZ = 20.0
F_MAX_HZ = 20000.0


# ==============================================================================
# 1. DATA LOADING & MODEL SIMULATION
# ==============================================================================
def load_model_simulations(run_dir: str) -> Tuple[List[rlo.ModelSpec], Dict[str, Dict]]:
    """
    Loads checkpoints for M1-M5 from `run_dir` (falling back to baseline seed if a
    model hasn't been trained yet) and runs full array physics simulation for each.
    """
    specs = rlo.get_model_specs()
    ckpts = rlo.load_all_checkpoints(specs, run_dir)
    entries: Dict[str, Dict] = {}

    for sp in specs:
        ck = ckpts.get(sp.model_id)
        if ck and isinstance(ck.get("best_state"), dict):
            state = ck["best_state"]
            episode = int(ck.get("episode", 0))
            reward = float(ck.get("best_reward", ck.get("best_metrics", {}).get("reward", 0.0)))
            source = "checkpoint"
        else:
            state = rlo.build_seed_state(sp)
            episode = 0
            reward = 0.0
            source = "baseline_seed"

        units, trenches, electrodes = rlo._state_to_objects(state)
        sim = msd.simulate_array(
            units,
            V_rms=float(state.get("V_rms", 3.5)),
            include_stress=bool(state.get("include_stress", True)),
            shared_back_cavity=bool(state.get("shared_cavity", False)),
            trenches=trenches,
            electrodes=electrodes,
        )
        entries[sp.model_id] = {
            "spec": sp,
            "sim": sim,
            "state": state,
            "episode": episode,
            "reward": reward,
            "source": source,
            "freqs": np.asarray(sim["freqs"], dtype=float),
            "spl": np.asarray(sim["spl_total"], dtype=float),
        }

    return specs, entries


# ==============================================================================
# 2. ACOUSTIC LOG-SWEEP WAV SYNTHESIZER (SPL-MODULATED)
# ==============================================================================
def synthesize_sweep_wav(
    freqs_grid: np.ndarray,
    spl_curve_dB: np.ndarray,
    duration_sec: float = 10.0,
    f_start: float = F_MIN_HZ,
    f_end: float = F_MAX_HZ,
    ref_max_spl_dB: Optional[float] = None,
    db_scale: float = 0.70,
    master_vol: float = 0.65,
    start_offset_sec: float = 0.0,
    sample_rate: int = SAMPLE_RATE,
) -> Tuple[bytes, np.ndarray, np.ndarray]:
    """
    Synthesizes an in-memory 16-bit mono PCM WAV logarithmic frequency sweep from
    `f_start` to `f_end` over `duration_sec`, modulated continuously by `spl_curve_dB`.

    Mapping from SPL [dB] -> linear sample envelope:
      delta_dB = (SPL(f) - ref_max_spl_dB) * db_scale
      env(t)   = 10^(delta_dB / 20)
    where `db_scale=1.0` equals exact physical linear pressure ratio and `0.65-0.75`
    keeps quiet off-peak bands clearly audible on laptop/desktop speakers while
    preserving peaks and cancellation dips faithfully.

    Returns (wav_bytes, instant_freqs_Hz, instant_spl_dB).
    """
    duration_sec = max(1.0, float(duration_sec))
    t_offset = max(0.0, min(duration_sec - 0.1, float(start_offset_sec)))
    play_dur = max(0.1, duration_sec - t_offset)
    n_samples = max(100, int(round(play_dur * sample_rate)))

    t = np.linspace(t_offset, duration_sec, n_samples, endpoint=False)
    frac = t / duration_sec
    ratio = f_end / max(f_start, 1e-6)
    ln_ratio = math.log(ratio)

    # Instantaneous frequency & continuous phase integral phi(t) = 2*pi * int_0^t f(tau) dtau
    f_inst = f_start * np.power(ratio, frac)
    phi = (2.0 * math.pi * f_start * duration_sec / ln_ratio) * (np.power(ratio, frac) - 1.0)

    # Interpolate SPL on log-frequency axis cleanly
    log_grid = np.log10(np.maximum(freqs_grid, 1.0))
    log_inst = np.log10(np.maximum(f_inst, 1.0))
    spl_inst = np.interp(log_inst, log_grid, spl_curve_dB)

    ref_db = float(ref_max_spl_dB) if ref_max_spl_dB is not None else float(np.max(spl_curve_dB))
    delta_db = np.clip((spl_inst - ref_db) * float(db_scale), -60.0, 6.0)
    env = np.power(10.0, delta_db / 20.0)

    # Smooth 35 ms cosine fade-in & fade-out to eliminate start/stop pops
    fade_n = min(int(0.035 * sample_rate), n_samples // 4)
    if fade_n > 2:
        ramp_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade_n)))
        ramp_out = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fade_n)))
        env[:fade_n] *= ramp_in
        env[-fade_n:] *= ramp_out

    vol = max(0.02, min(1.0, float(master_vol)))
    raw = env * np.sin(phi)
    # Soft safety clamp against peaks > 1.0
    signal = np.clip(raw * vol * 0.90, -0.98, 0.98)
    pcm = (signal * 32767.0).astype("<i2")

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())

    return buf.getvalue(), f_inst, spl_inst


# ==============================================================================
# 3. INTERACTIVE VISUAL + AUDIO PLAYER UI
# ==============================================================================
class MEMSAudioPlayerApp:
    MODEL_COLORS = ["#2563eb", "#7c3aed", "#d97706", "#059669", "#dc2626", "#0891b2", "#db2777", "#4f46e5"]
    OVERLAP_KEY = "__OVERLAPPING__"

    def __init__(self, run_dir: str, initial_duration: float = 10.0):
        import matplotlib
        # Disable matplotlib single-key defaults that conflict with spacebar/save/zoom
        for k in list(matplotlib.rcParams.keys()):
            if k.startswith("keymap."):
                matplotlib.rcParams[k] = []
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button, RadioButtons, Slider, CheckButtons

        self.plt = plt
        self.run_dir = run_dir
        self.specs, self.entries = load_model_simulations(run_dir)
        self.keys = [sp.model_id for sp in self.specs] + [self.OVERLAP_KEY]
        self.labels = [sp.display_name.split(":")[0] + ": " + sp.display_name.split(":", 1)[1].split("(")[0].strip() for sp in self.specs]
        self.labels.append(f"All {len(self.specs)} (Overlapping Multi-Model)")
        self.label_to_key = dict(zip(self.labels, self.keys))

        # Global reference SPL peak across all 5 chips so loudness differences remain real
        self.global_max_spl = max(float(np.max(e["spl"])) for e in self.entries.values())
        self.ensemble_freqs = self.entries[self.specs[0].model_id]["freqs"]
        # Power-average SPL across the 5 overlapping models for the Overlapping playback curve
        p_lin_mean = np.mean([np.power(10.0, self.entries[sp.model_id]["spl"] / 10.0) for sp in self.specs], axis=0)
        self.ensemble_spl = 10.0 * np.log10(np.maximum(p_lin_mean, 1e-12))

        self.selected_key: str = self.specs[0].model_id
        self.duration_sec: float = float(initial_duration)
        self.db_scale: float = 0.70
        self.master_vol: float = 0.65
        self.relative_global: bool = True

        self.is_playing: bool = False
        self.play_start_perf: float = 0.0
        self.play_offset_sec: float = 0.0
        self.cursor_freq_hz: float = F_MIN_HZ
        self._cursor_line = None
        self._cursor_dots = []
        self._cursor_label = None
        self._timer = None
        self._tmp_wav_path: Optional[str] = None

        # ---- Build Figure Layout (compact laptop-friendly window size) ----
        self.fig = plt.figure(figsize=(11.8, 6.8))
        if getattr(self.fig.canvas, "manager", None) is not None:
            self.fig.canvas.manager.set_window_title("MEMS Speaker Array — Acoustic SPL Sweep Player")

        # Main SPL plot (left/center) + Right control sidebar
        self.ax = self.fig.add_axes([0.065, 0.22, 0.625, 0.68])
        self.ax_info = self.fig.add_axes([0.065, 0.04, 0.625, 0.11])
        self.ax_info.axis("off")

        # Right panel: Model Selector RadioButtons
        self.fig.text(0.745, 0.905, "Select Model / View", fontsize=11, fontweight="bold", color="#0f172a")
        ax_radio = self.fig.add_axes([0.74, 0.54, 0.24, 0.355], facecolor="#f8fafc")
        self.radio = RadioButtons(ax_radio, self.labels, active=0, activecolor="#2563eb")
        for lbl in self.radio.labels:
            lbl.set_fontsize(7.9)
        self.radio.on_clicked(self._on_model_select)

        # Play / Stop buttons
        ax_play = self.fig.add_axes([0.74, 0.47, 0.115, 0.055])
        ax_stop = self.fig.add_axes([0.865, 0.47, 0.115, 0.055])
        self.btn_play = Button(ax_play, "▶ Play Sweep", color="#dcfce7", hovercolor="#bbf7d0")
        self.btn_stop = Button(ax_stop, "■ Stop", color="#fee2e2", hovercolor="#fecaca")
        self.btn_play.label.set_fontweight("bold")
        self.btn_stop.label.set_fontweight("bold")
        self.btn_play.on_clicked(lambda _ev: self.play_from(0.0))
        self.btn_stop.on_clicked(lambda _ev: self.stop_playback(reset_cursor=True))

        # Sliders: Sweep Duration, Dynamic Range Scale, Master Volume
        ax_dur = self.fig.add_axes([0.785, 0.38, 0.175, 0.03], facecolor="#e2e8f0")
        ax_dbs = self.fig.add_axes([0.785, 0.31, 0.175, 0.03], facecolor="#e2e8f0")
        ax_vol = self.fig.add_axes([0.785, 0.24, 0.175, 0.03], facecolor="#e2e8f0")
        self.sl_dur = Slider(ax_dur, "Duration (s)", 4.0, 20.0, valinit=self.duration_sec, valstep=1.0, color="#2563eb")
        self.sl_dbs = Slider(ax_dbs, "dB Slope", 0.35, 1.00, valinit=self.db_scale, valstep=0.05, color="#7c3aed")
        self.sl_vol = Slider(ax_vol, "Volume", 0.10, 1.00, valinit=self.master_vol, valstep=0.05, color="#059669")
        for sl in (self.sl_dur, self.sl_dbs, self.sl_vol):
            sl.label.set_fontsize(8.5)
            sl.valtext.set_fontsize(8.5)
        self.sl_dur.on_changed(lambda v: setattr(self, "duration_sec", float(v)))
        self.sl_dbs.on_changed(lambda v: setattr(self, "db_scale", float(v)))
        self.sl_vol.on_changed(lambda v: setattr(self, "master_vol", float(v)))

        # Relative Level vs Peak-Normalized Toggle + Reload Button
        ax_chk = self.fig.add_axes([0.74, 0.13, 0.24, 0.08], facecolor="#f8fafc")
        self.chk_rel = CheckButtons(ax_chk, ["True Global SPL\n(Compare Chip Volumes)"], [self.relative_global])
        for lbl in self.chk_rel.labels:
            lbl.set_fontsize(8.3)
        self.chk_rel.on_clicked(self._on_toggle_rel)

        ax_reload = self.fig.add_axes([0.74, 0.05, 0.24, 0.05])
        self.btn_reload = Button(ax_reload, "↻ Reload Latest Checkpoints", color="#e0f2fe", hovercolor="#bae6fd")
        self.btn_reload.label.set_fontsize(8.8)
        self.btn_reload.on_clicked(self._on_reload)

        # Click inside SPL plot to jump & play from that exact frequency; Spacebar toggles Play/Stop
        self.fig.canvas.mpl_connect("button_press_event", self._on_plot_click)
        self.fig.canvas.mpl_connect("key_press_event", self._on_key_press)
        self.fig.canvas.mpl_connect("close_event", lambda _ev: self.stop_playback(reset_cursor=False))

        # 40 FPS timer for smooth synchronized vertical playhead tracking
        self._timer = self.fig.canvas.new_timer(interval=25)
        self._timer.add_callback(self._on_timer_tick)

        self._render_plot()

    def _active_freqs_and_spl(self) -> Tuple[np.ndarray, np.ndarray]:
        if self.selected_key == self.OVERLAP_KEY:
            return self.ensemble_freqs, self.ensemble_spl
        ent = self.entries[self.selected_key]
        return ent["freqs"], ent["spl"]

    def _render_plot(self):
        self.ax.clear()
        self._cursor_dots = []

        if self.selected_key == self.OVERLAP_KEY:
            for idx, sp in enumerate(self.specs):
                ent = self.entries[sp.model_id]
                sim = ent["sim"]
                col = self.MODEL_COLORS[idx % len(self.MODEL_COLORS)]
                self.ax.semilogx(
                    ent["freqs"], ent["spl"], linewidth=2.1, color=col, alpha=0.88,
                    label=f"{sp.display_name.split(':')[0]} (Mean {sim['mean_spl_60_15k']:.1f} dB, ±{sim['flatness_std_dB']:.1f}, {ent['episode']:,} ep)"
                )
                dot, = self.ax.plot([self.cursor_freq_hz], [np.interp(self.cursor_freq_hz, ent["freqs"], ent["spl"])],
                                    "o", color=col, markersize=7, markeredgecolor="white", markeredgewidth=1.2, zorder=8)
                self._cursor_dots.append((ent["freqs"], ent["spl"], dot))

            self.ax.semilogx(
                self.ensemble_freqs, self.ensemble_spl, color="#0f172a", linestyle="--", linewidth=1.8, alpha=0.75,
                label="Overlapping Ensemble Power-Mean (Audio Playback)"
            )
            e_dot, = self.ax.plot([self.cursor_freq_hz], [np.interp(self.cursor_freq_hz, self.ensemble_freqs, self.ensemble_spl)],
                                  "D", color="#ef4444", markersize=7, markeredgecolor="white", markeredgewidth=1.2, zorder=9)
            self._cursor_dots.append((self.ensemble_freqs, self.ensemble_spl, e_dot))
            self.ax.set_title(
                f"All {len(self.specs)} Models — Overlapping Coherent SPL Frequency Response (Playback = Ensemble Power-Mean)",
                fontweight="bold", fontsize=11.5, pad=10,
            )
            ymin = min(float(np.min(self.entries[s.model_id]["spl"])) for s in self.specs)
            ymax = max(float(np.max(self.entries[s.model_id]["spl"])) for s in self.specs)
        else:
            idx = [sp.model_id for sp in self.specs].index(self.selected_key)
            ent = self.entries[self.selected_key]
            sp = ent["spec"]
            sim = ent["sim"]
            col = self.MODEL_COLORS[idx % len(self.MODEL_COLORS)]

            # Individual unit curves (dashed subtle lines)
            for r in sim["results"]:
                u = r["unit"]
                self.ax.semilogx(
                    ent["freqs"], r["spl_unit"], linestyle="--", linewidth=1.1, alpha=0.55,
                    label=f"U{u.uid} {msd.TOPOLOGIES[u.topology]['short']} ({r['f_loaded']/1e3:.1f} kHz, φ={int(u.phase_deg)}°)"
                )
            self.ax.semilogx(ent["freqs"], sim["spl_incoherent"], color="#94a3b8", linestyle=":", linewidth=1.5,
                             label="Ideal Incoherent Sum (No Phase Cancel)")
            self.ax.semilogx(ent["freqs"], ent["spl"], color=col, linewidth=2.6,
                             label=f"Total Coherent SPL (Mean {sim['mean_spl_60_15k']:.1f} dB, ±{sim['flatness_std_dB']:.1f})")
            self.ax.fill_between(
                ent["freqs"], ent["spl"], sim["spl_incoherent"],
                where=(ent["spl"] < sim["spl_incoherent"]), color="#fca5a5", alpha=0.28, label="Phase Cancellation Loss"
            )
            dot, = self.ax.plot([self.cursor_freq_hz], [np.interp(self.cursor_freq_hz, ent["freqs"], ent["spl"])],
                                "o", color="#ef4444", markersize=8.5, markeredgecolor="white", markeredgewidth=1.5, zorder=9)
            self._cursor_dots.append((ent["freqs"], ent["spl"], dot))
            self.ax.set_title(
                f"{sp.display_name} — {sim['V_rms']:.2f} V_rms | Trials: {ent['episode']:,} | Max Dip: {sim['worst_dip_dB']:.1f} dB",
                fontweight="bold", fontsize=11.5, pad=10,
            )
            ymin = float(np.min(ent["spl"]))
            ymax = float(np.max(sim["spl_incoherent"]))

        # Vertical tracking line across the graph
        self._cursor_line = self.ax.axvline(self.cursor_freq_hz, color="#ef4444", linewidth=2.2, linestyle="-", zorder=10)
        self._cursor_label = self.ax.text(
            0.015, 0.96, "", transform=self.ax.transAxes, va="top", ha="left",
            fontsize=9.5, fontweight="bold", color="#991b1b",
            bbox=dict(boxstyle="round,pad=0.35", fc="#fff1f2", ec="#ef4444", lw=1.2, alpha=0.94),
            zorder=11,
        )

        self.ax.set_xscale("log")
        self.ax.set_xlim(F_MIN_HZ, F_MAX_HZ)
        self.ax.set_ylim(max(45.0, ymin - 6.0), ymax + 8.0)
        self.ax.set_xlabel("Frequency [Hz] (Logarithmic Sweep Axis)", fontsize=10.5, fontweight="bold")
        self.ax.set_ylabel("SPL [dB] (IEC 711 Ear Coupler)", fontsize=10.5, fontweight="bold")
        self.ax.grid(True, which="both", linestyle=":", alpha=0.55)
        self.ax.legend(fontsize=7.8, loc="lower left", ncol=2 if self.selected_key != self.OVERLAP_KEY else 1, framealpha=0.9)

        self._update_cursor_visuals(self.cursor_freq_hz, 0.0)
        self._update_footer_text("Ready — Press '▶ Play Sweep', Spacebar, or click anywhere on the SPL curve to play from that frequency.")
        self.fig.canvas.draw_idle()

    def _update_cursor_visuals(self, f_hz: float, elapsed_s: float):
        if self._cursor_line is not None:
            self._cursor_line.set_xdata([f_hz, f_hz])
        for freqs_arr, spl_arr, dot in self._cursor_dots:
            log_f = math.log10(max(f_hz, 1.0))
            spl_v = float(np.interp(log_f, np.log10(np.maximum(freqs_arr, 1.0)), spl_arr))
            dot.set_data([f_hz], [spl_v])

        f_grid, spl_grid = self._active_freqs_and_spl()
        spl_now = float(np.interp(math.log10(max(f_hz, 1.0)), np.log10(np.maximum(f_grid, 1.0)), spl_grid))
        state_tag = "PLAYING" if self.is_playing else "CURSOR"

        if self.selected_key == self.OVERLAP_KEY:
            per_m = " | ".join(
                f"M{i+1}:{np.interp(math.log10(max(f_hz, 1.0)), np.log10(self.entries[sp.model_id]['freqs']), self.entries[sp.model_id]['spl']):.1f}"
                for i, sp in enumerate(self.specs)
            )
            txt = f"{state_tag}: {f_hz:,.0f} Hz  |  Mean: {spl_now:.1f} dB  |  {elapsed_s:.1f}/{self.duration_sec:.0f}s\n[{per_m} dB]"
        else:
            txt = f"{state_tag}: {f_hz:,.0f} Hz  |  SPL: {spl_now:.1f} dB  |  {elapsed_s:.1f} / {self.duration_sec:.0f} s"
        if self._cursor_label is not None:
            self._cursor_label.set_text(txt)

    def _update_footer_text(self, status_msg: str):
        self.ax_info.clear()
        self.ax_info.axis("off")
        if self.selected_key == self.OVERLAP_KEY:
            info = (
                f"Mode: Overlapping Multi-Model Comparison (Audio follows Ensemble Power-Mean SPL) | "
                f"Global Ref Peak: {self.global_max_spl:.1f} dB"
            )
        else:
            ent = self.entries[self.selected_key]
            sim = ent["sim"]
            units_str = ", ".join(
                f"U{r['unit'].uid}:{msd.TOPOLOGIES[r['unit'].topology]['short']}({r['f_loaded']:.0f}Hz)"
                for r in sim["results"]
            )
            spl_floor = max(80.0, sim["mean_spl_60_15k"] - 12.0)
            usable_bw = 100.0 * float(np.mean(sim["spl_total"] >= spl_floor))
            info = (
                f"Units: {units_str}  |  Min SF: {min(r['safety_factor'] for r in sim['results']):.2f}  |  "
                f"Usable BW: {usable_bw:.0f}%  |  Area: {sim['total_area_mm2']:.1f} mm²"
            )
        self.ax_info.text(0.0, 0.72, info, fontsize=9.0, color="#1e293b", fontweight="bold", va="center")
        self.ax_info.text(0.0, 0.25, f"Status: {status_msg}", fontsize=8.8, color="#475569", va="center")

    def play_from(self, start_offset_sec: float = 0.0):
        self.stop_playback(reset_cursor=False)
        freqs_g, spl_g = self._active_freqs_and_spl()
        ref_db = self.global_max_spl if self.relative_global else float(np.max(spl_g))

        wav_bytes, _, _ = synthesize_sweep_wav(
            freqs_g,
            spl_g,
            duration_sec=self.duration_sec,
            f_start=F_MIN_HZ,
            f_end=F_MAX_HZ,
            ref_max_spl_dB=ref_db,
            db_scale=self.db_scale,
            master_vol=self.master_vol,
            start_offset_sec=start_offset_sec,
        )

        self.play_offset_sec = float(start_offset_sec)
        self.play_start_perf = time.perf_counter()
        self.is_playing = True
        self._timer.start()

        if winsound is not None:
            # Windows winsound forbids SND_MEMORY | SND_ASYNC together; write to a temp WAV and use SND_FILENAME | SND_ASYNC
            old_tmp = self._tmp_wav_path
            fd, new_tmp = tempfile.mkstemp(prefix="mems_sweep_", suffix=".wav")
            os.close(fd)
            with open(new_tmp, "wb") as wf:
                wf.write(wav_bytes)
            self._tmp_wav_path = new_tmp
            winsound.PlaySound(new_tmp, winsound.SND_FILENAME | winsound.SND_ASYNC)
            if old_tmp and os.path.exists(old_tmp):
                try:
                    os.remove(old_tmp)
                except OSError:
                    pass
        else:
            print("[AudioPlayer] Non-Windows OS detected; visual cursor running without winsound.", flush=True)

        self._update_footer_text(
            f"Playing {F_MIN_HZ:.0f} Hz -> {F_MAX_HZ:,.0f} Hz log sweep ({self.duration_sec:.0f}s, dB slope={self.db_scale:.2f}x)..."
        )
        self.fig.canvas.draw_idle()

    def stop_playback(self, reset_cursor: bool = True):
        if winsound is not None:
            try:
                winsound.PlaySound(None, 0)
            except Exception:
                pass
        if self._tmp_wav_path and os.path.exists(self._tmp_wav_path):
            try:
                os.remove(self._tmp_wav_path)
                self._tmp_wav_path = None
            except OSError:
                pass
        self.is_playing = False
        if self._timer is not None:
            self._timer.stop()
        if reset_cursor:
            self.cursor_freq_hz = F_MIN_HZ
            self._update_cursor_visuals(self.cursor_freq_hz, 0.0)
            self._update_footer_text("Stopped.")
            self.fig.canvas.draw_idle()

    def _on_timer_tick(self):
        if not self.is_playing:
            return
        elapsed = self.play_offset_sec + (time.perf_counter() - self.play_start_perf)
        if elapsed >= self.duration_sec:
            self.is_playing = False
            self._timer.stop()
            if winsound is not None:
                try:
                    winsound.PlaySound(None, 0)
                except Exception:
                    pass
            self.cursor_freq_hz = F_MAX_HZ
            self._update_cursor_visuals(F_MAX_HZ, self.duration_sec)
            self._update_footer_text("Sweep complete (20 Hz -> 20 kHz). Press '▶ Play Sweep' or click graph to replay.")
            self.fig.canvas.draw_idle()
            return

        frac = max(0.0, min(1.0, elapsed / self.duration_sec))
        self.cursor_freq_hz = F_MIN_HZ * ((F_MAX_HZ / F_MIN_HZ) ** frac)
        self._update_cursor_visuals(self.cursor_freq_hz, elapsed)
        self.fig.canvas.draw_idle()

    def _on_model_select(self, label: str):
        was_playing = self.is_playing
        self.stop_playback(reset_cursor=not was_playing)
        self.selected_key = self.label_to_key.get(label, self.specs[0].model_id)
        self._render_plot()
        if was_playing:
            self.play_from(0.0)

    def _on_toggle_rel(self, _label: str):
        self.relative_global = not self.relative_global
        if self.is_playing:
            elapsed = self.play_offset_sec + (time.perf_counter() - self.play_start_perf)
            self.play_from(min(elapsed, max(0.0, self.duration_sec - 0.5)))

    def _on_reload(self, _ev):
        self.stop_playback(reset_cursor=True)
        self.specs, self.entries = load_model_simulations(self.run_dir)
        self.global_max_spl = max(float(np.max(e["spl"])) for e in self.entries.values())
        p_lin_mean = np.mean([np.power(10.0, self.entries[sp.model_id]["spl"] / 10.0) for sp in self.specs], axis=0)
        self.ensemble_spl = 10.0 * np.log10(np.maximum(p_lin_mean, 1e-12))
        self._render_plot()
        self._update_footer_text("Reloaded latest checkpoints from disk.")
        self.fig.canvas.draw_idle()

    def _on_plot_click(self, event):
        if event.inaxes != self.ax or event.xdata is None:
            return
        f_click = max(F_MIN_HZ, min(F_MAX_HZ * 0.98, float(event.xdata)))
        frac = math.log(f_click / F_MIN_HZ) / math.log(F_MAX_HZ / F_MIN_HZ)
        t_off = max(0.0, min(self.duration_sec - 0.15, frac * self.duration_sec))
        self.cursor_freq_hz = f_click
        self.play_from(start_offset_sec=t_off)

    def _on_key_press(self, event):
        if event.key == " ":
            if self.is_playing:
                self.stop_playback(reset_cursor=False)
            else:
                self.play_from(0.0)

    def show(self):
        self.plt.show()


def main():
    parser = argparse.ArgumentParser(
        description="Interactive Acoustic SPL Sweep Player for MEMS RL Models (M1-M5 + Overlapping View)"
    )
    parser.add_argument("--run-dir", default=os.path.join(SCRIPT_DIR, "rl_runs"),
                        help="Directory containing RL model checkpoints (default: ./rl_runs)")
    parser.add_argument("--duration", type=float, default=10.0,
                        help="Initial sweep duration in seconds across 20 Hz - 20 kHz (default: 10s)")
    args = parser.parse_args()

    app = MEMSAudioPlayerApp(run_dir=args.run_dir, initial_duration=args.duration)
    app.show()


if __name__ == "__main__":
    main()
