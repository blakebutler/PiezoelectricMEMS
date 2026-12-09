"""
MEMS Piezoelectric Speaker Array — Empirical Trends & AI Orchestrator Visualizer
================================================================================
Reads the SQLite trend database (`rl_runs/trends.db`), model checkpoints
(`rl_runs/model_*/checkpoint.json`), and GPU AI orchestrator log
(`rl_runs/orchestrator_log.jsonl`) to generate 5 publication-ready, compact
trend charts and launch an interactive tabbed laptop-friendly viewer.

Charts generated (saved to `rl_runs/trend_charts/`):
  1. chart_1_band_winners.png         — Best Topology + Material per Frequency Band
  2. chart_2_geometry_physics.png     — Area/AR/Stroke Scaling & Electrode Efficiency
  3. chart_3_units_and_randomness.png — Unit Count, Randomness (M5/M6/M7), Branches & Pareto
  4. chart_4_interference_pairs.png   — Recurring Cancelling Pairs & Void Trench Impact
  5. chart_5_voltage_power_ai.png     — Drive Voltage/Capacitance & Qwen4 Weight Evolution

Usage:
  python mems_trends_visualizer.py                      # Save PNGs + open interactive viewer
  python mems_trends_visualizer.py --no-show            # Save PNGs only (headless)
  python mems_trends_visualizer.py --font-scale 0.85    # Adjust text size
  python mems_trends_visualizer.py --run-dir rl_runs    # Custom run directory
"""

import argparse
import glob
import json
import os
import sqlite3
from collections import defaultdict

import matplotlib
import numpy as np

# Use Agg backend only when explicitly requested via --no-show; parsed before pyplot import.
_PRE_PARSER = argparse.ArgumentParser(add_help=False)
_PRE_PARSER.add_argument("--no-show", action="store_true")
_PRE_ARGS, _ = _PRE_PARSER.parse_known_args()
if _PRE_ARGS.no_show:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.widgets import Button


# ---------------------------------------------------------------------------
# Color Palettes & Display Names
# ---------------------------------------------------------------------------

MODEL_META = {
    "model_1_cheng_sputt_pzt":   ("M1: Sputt-PZT",   "#2563EB", 1.00),
    "model_2_rfc_parylene":      ("M2: RFC-PZT",     "#0891B2", 1.00),
    "model_3_ceramic_high_spl":  ("M3: Ceram-PZT",   "#D97706", 1.00),
    "model_4_aln_pdms_sealed":   ("M4: AlN+PDMS",    "#059669", 1.00),
    "model_5_free_hybrid":       ("M5: Hyb 1.35x",   "#7C3AED", 1.35),
    "model_6_free_hybrid_quad":  ("M6: Hyb 1.75x",   "#DB2777", 1.75),
    "model_7_free_hybrid_dense": ("M7: Hyb 2.25x",   "#DC2626", 2.25),
    "model_8_circular_only":     ("M8: Circular",    "#0F766E", 1.00),
}

MAT_COLORS = {
    "Sputt-PZT": "#2563EB",
    "Ceram-PZT": "#D97706",
    "AlN+PDMS":  "#059669",
    "RFC-PZT":   "#7C3AED",
}

TOPO_COLORS = {
    "CANT": "#059669",
    "BRG1": "#2563EB",
    "BRG3": "#DC2626",
    "PLAT": "#D97706",
    "CIRC": "#0F766E",
    "RFC":  "#7C3AED",
}

TOPO_ORDER = ["CANT", "BRG1", "BRG3", "PLAT", "CIRC", "RFC"]

CHART_SPECS = [
    ("1", "Band Winners",     "chart_1_band_winners.png"),
    ("2", "Physics Scaling",  "chart_2_geometry_physics.png"),
    ("3", "RL & Randomness",  "chart_3_units_and_randomness.png"),
    ("4", "Interference",     "chart_4_interference_pairs.png"),
    ("5", "Voltage & AI Log", "chart_5_voltage_power_ai.png"),
]


# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------

class TrendsDataset:
    """Loads and caches aggregated datasets from trends.db, checkpoints, and AI logs."""

    def __init__(self, run_dir: str):
        self.run_dir = os.path.abspath(run_dir)
        self.db_path = os.path.join(self.run_dir, "trends.db")
        self.log_path = os.path.join(self.run_dir, "orchestrator_log.jsonl")

        if not os.path.isfile(self.db_path):
            raise FileNotFoundError(f"Trends database not found: {self.db_path}")

        self.checkpoints = self._load_checkpoints()
        self.orch_logs = self._load_orch_logs()
        self._load_sqlite_aggregates()

    def _load_checkpoints(self):
        out = {}
        pattern = os.path.join(self.run_dir, "model_*", "checkpoint.json")
        for path in sorted(glob.glob(pattern)):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    d = json.load(f)
                mid = d.get("model_id") or os.path.basename(os.path.dirname(path))
                out[mid] = d
            except Exception as exc:
                print(f"[Warn] Could not read {path}: {exc}")
        return out

    def _load_orch_logs(self):
        logs = []
        if not os.path.isfile(self.log_path):
            return logs
        with open(self.log_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    logs.append(json.loads(line))
                except Exception:
                    pass
        return logs

    def _load_sqlite_aggregates(self):
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()

        # Summary counts
        self.n_trials = cur.execute("SELECT COUNT(*) FROM trials").fetchone()[0]
        self.n_units = cur.execute("SELECT COUNT(*) FROM unit_snapshots").fetchone()[0]
        self.n_pairs = cur.execute("SELECT COUNT(*) FROM interference_pairs").fetchone()[0]
        self.total_episodes = sum(
            int(c.get("episode", 0) or 0) for c in self.checkpoints.values()
        )

        # 1. Band winners (promoted & checkin snapshots, n >= 5)
        self.band_winners = defaultdict(list)
        rows = cur.execute(
            """
            SELECT u.band, u.topology, u.material, COUNT(*) AS n,
                   AVG(u.trial_reward) AS avg_rew,
                   AVG(u.f_loaded_Hz) AS avg_f0,
                   AVG(u.w_peak_um) AS avg_stroke,
                   AVG(u.SF) AS avg_sf,
                   AVG(u.dom_share_pct) AS avg_share
            FROM unit_snapshots u
            JOIN trials t ON u.trial_id = t.id
            WHERE t.event_type IN ('promoted', 'checkin')
              AND u.band IN ('bass', 'mid', 'treble')
            GROUP BY u.band, u.topology, u.material
            HAVING n >= 5
            ORDER BY u.band, avg_rew DESC
            """
        ).fetchall()
        for r in rows:
            self.band_winners[r[0]].append({
                "topology": r[1],
                "material": r[2],
                "n": r[3],
                "avg_rew": r[4],
                "avg_f0": r[5],
                "avg_stroke": r[6],
                "avg_sf": r[7],
                "avg_share": r[8],
            })

        # 2. Stratified sample of unit_snapshots for physics scatter plots
        rng = np.random.default_rng(42)
        self.unit_scatter = {}
        for topo in TOPO_ORDER:
            pts = cur.execute(
                """
                SELECT area_mm2, f_loaded_Hz, AR, SF, w_peak_um, elec_eta
                FROM unit_snapshots
                WHERE topology = ? AND f_loaded_Hz > 20 AND w_peak_um > 0.05
                """,
                (topo,),
            ).fetchall()
            if pts:
                arr = np.array(pts, dtype=float)
                if len(arr) > 450:
                    idx = rng.choice(len(arr), size=450, replace=False)
                    arr = arr[idx]
                self.unit_scatter[topo] = arr

        # 2D. Topology x Size Bucket electrode efficiency matrix
        self.eta_matrix = np.full((len(TOPO_ORDER), 3), np.nan)
        self.eta_counts = np.zeros((len(TOPO_ORDER), 3), dtype=int)
        size_rows = cur.execute(
            """
            SELECT topology,
                   CASE
                     WHEN area_mm2 < 4.0 THEN 0
                     WHEN area_mm2 < 10.0 THEN 1
                     ELSE 2
                   END AS sz_idx,
                   COUNT(*) AS n,
                   AVG(elec_eta) AS avg_eta
            FROM unit_snapshots
            GROUP BY topology, sz_idx
            """
        ).fetchall()
        topo_idx = {t: i for i, t in enumerate(TOPO_ORDER)}
        for topo, sz, n, avg_eta in size_rows:
            if topo in topo_idx and avg_eta is not None:
                i = topo_idx[topo]
                # Store as % (handle either 0-1 or 0-100 scale cleanly)
                val = avg_eta * 100.0 if avg_eta <= 1.5 else avg_eta
                self.eta_matrix[i, sz] = val
                self.eta_counts[i, sz] = n

        # 3A. Unit count impact (promoted + checkin)
        self.unit_counts = []
        uc_rows = cur.execute(
            """
            SELECT n_units, COUNT(*) AS n,
                   AVG(reward), MAX(reward),
                   AVG(mean_spl), AVG(flatness_std),
                   AVG(min_sf), AVG(usable_bw)
            FROM trials
            WHERE event_type IN ('promoted', 'checkin')
              AND n_units BETWEEN 2 AND 6
            GROUP BY n_units
            HAVING n >= 5
            ORDER BY n_units
            """
        ).fetchall()
        for r in uc_rows:
            self.unit_counts.append({
                "n_units": r[0], "n": r[1], "avg_rew": r[2], "max_rew": r[3],
                "avg_spl": r[4], "avg_flat": r[5], "avg_sf": r[6], "avg_bw": r[7],
            })

        # 3C. Branch strategy win rates (exclude baseline, require >= 5 promoted)
        self.branches = []
        br_rows = cur.execute(
            """
            SELECT branch_name,
                   SUM(CASE WHEN event_type='promoted' THEN 1 ELSE 0 END) AS prom,
                   SUM(CASE WHEN event_type='pruned' THEN 1 ELSE 0 END) AS prun,
                   MAX(CASE WHEN event_type='promoted' THEN reward ELSE NULL END) AS peak_rew,
                   AVG(CASE WHEN event_type='promoted' THEN flatness_std ELSE NULL END) AS avg_flat
            FROM trials
            WHERE event_type IN ('promoted', 'pruned')
              AND branch_name IS NOT NULL
              AND branch_name != 'champion_baseline'
            GROUP BY branch_name
            HAVING prom >= 5
            """
        ).fetchall()
        for r in br_rows:
            prom, prun = int(r[1]), int(r[2])
            tot = prom + prun
            if tot > 0:
                self.branches.append({
                    "name": r[0],
                    "prom": prom,
                    "prun": prun,
                    "total": tot,
                    "win_rate": 100.0 * prom / tot,
                    "peak_rew": r[3] or 0.0,
                    "avg_flat": r[4] or 0.0,
                })
        self.branches.sort(key=lambda x: (x["win_rate"], x["prom"]), reverse=True)

        # 3D. Promoted trials for SPL vs Flatness Pareto scatter
        self.pareto_pts = defaultdict(list)
        p_rows = cur.execute(
            """
            SELECT model_id, mean_spl, flatness_std, min_sf, reward
            FROM trials
            WHERE event_type IN ('promoted', 'checkin')
              AND mean_spl > 60 AND flatness_std < 25
            """
        ).fetchall()
        for mid, spl, fl, sf, rew in p_rows:
            self.pareto_pts[mid].append((spl, fl, sf, rew))

        # 4. Interference pairs (canonical alphabetical pair)
        pair_rows = cur.execute(
            """
            SELECT CASE WHEN topo_a <= topo_b THEN topo_a || ' + ' || topo_b
                        ELSE topo_b || ' + ' || topo_a END AS pair_name,
                   COUNT(*) AS n,
                   AVG(severity) AS avg_sev,
                   AVG(freq_Hz) AS avg_freq,
                   AVG(phase_diff_deg) AS avg_phi,
                   AVG(CASE WHEN trench_isolated = 0 THEN severity ELSE NULL END) AS sev_no,
                   AVG(CASE WHEN trench_isolated = 1 THEN severity ELSE NULL END) AS sev_yes,
                   SUM(CASE WHEN trench_isolated = 1 THEN 1 ELSE 0 END) AS n_yes
            FROM interference_pairs
            GROUP BY pair_name
            ORDER BY n DESC
            LIMIT 12
            """
        ).fetchall()
        self.interference = []
        for r in pair_rows:
            self.interference.append({
                "pair": r[0], "n": r[1], "avg_sev": r[2],
                "avg_freq": r[3], "avg_phi": r[4],
                "sev_no": r[5], "sev_yes": r[6], "n_yes": r[7],
            })

        conn.close()


# ---------------------------------------------------------------------------
# Chart Drawing Functions
# ---------------------------------------------------------------------------

class TrendsVisualizer:
    def __init__(self, data: TrendsDataset, font_scale: float = 0.90):
        self.data = data
        self.fs = font_scale
        self._apply_style()

    def _apply_style(self):
        s = self.fs
        plt.rcParams.update({
            "font.family": "DejaVu Sans",
            "font.size": 8.8 * s,
            "axes.titlesize": 10.2 * s,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.8 * s,
            "xtick.labelsize": 8.0 * s,
            "ytick.labelsize": 8.0 * s,
            "legend.fontsize": 7.8 * s,
            "figure.titlesize": 12.2 * s,
            "figure.titleweight": "bold",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
        })

    @staticmethod
    def _clean_ax(ax, grid_axis="both"):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, axis=grid_axis, alpha=0.85, zorder=0)
        ax.set_axisbelow(True)

    # ------------------------------------------------------------------
    # Chart 1: Best Topology + Material per Frequency Band
    # ------------------------------------------------------------------
    def draw_chart_1(self, fig, rect=(0.0, 0.0, 1.0, 1.0)):
        x0, y0, w, h = rect
        gs = fig.add_gridspec(
            1, 3,
            left=x0 + 0.095 * w, right=x0 + 0.985 * w,
            bottom=y0 + 0.13 * h, top=y0 + 0.83 * h,
            wspace=0.44,
        )

        bands = [
            ("bass",   "Bass Band (< 1 kHz)"),
            ("mid",    "Midrange Band (1 – 5 kHz)"),
            ("treble", "Treble Band (5 – 18.5 kHz)"),
        ]

        for idx, (band_key, title) in enumerate(bands):
            ax = fig.add_subplot(gs[0, idx])
            self._clean_ax(ax, grid_axis="x")
            items = self.data.band_winners.get(band_key, [])[:7]
            if not items:
                ax.text(0.5, 0.5, "No samples (n >= 5)", ha="center", va="center")
                ax.set_title(title)
                continue

            items = list(reversed(items))
            labels = [f"{it['topology']}\n{it['material']}" for it in items]
            vals = [it["avg_rew"] for it in items]
            colors = [MAT_COLORS.get(it["material"], "#64748B") for it in items]
            y_pos = np.arange(len(items))

            bars = ax.barh(y_pos, vals, height=0.66, color=colors, alpha=0.90,
                           edgecolor="#1E293B", linewidth=0.5, zorder=3)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(labels, fontsize=7.6 * self.fs)
            ax.set_xlabel("Avg Champion Reward")
            ax.set_title(title, pad=8)

            vmax = max(max(vals), 10.0)
            vmin = min(0.0, min(vals) - 10.0)
            ax.set_xlim(vmin, vmax * 1.44)

            for bar, it in zip(bars, items):
                xv = bar.get_width()
                yc = bar.get_y() + bar.get_height() / 2.0
                f_str = (
                    f"{it['avg_f0']/1000:.1f}k"
                    if it["avg_f0"] >= 1000
                    else f"{it['avg_f0']:.0f}Hz"
                )
                txt = f"{xv:.0f} | {f_str}\nSF {it['avg_sf']:.1f} (n={it['n']})"
                ax.text(
                    max(xv, 0) + vmax * 0.025, yc, txt,
                    va="center", ha="left",
                    fontsize=6.8 * self.fs, color="#1E293B", linespacing=1.15,
                )

        # Shared material legend at bottom
        handles = [
            Patch(facecolor=col, edgecolor="#1E293B", linewidth=0.5, label=mat)
            for mat, col in MAT_COLORS.items()
        ]
        fig.legend(
            handles=handles, loc="lower center", ncol=4, frameon=True,
            facecolor="#F8FAFC", edgecolor="#CBD5E1",
            bbox_to_anchor=(x0 + 0.5 * w, y0 + 0.012 * h),
            title="Thin-Film Material Stack", title_fontsize=8.0 * self.fs,
        )

        ep_m = self.data.total_episodes / 1e6
        fig.text(
            x0 + 0.5 * w, y0 + 0.94 * h,
            f"1. Best-Performing Topology & Material Stack by Frequency Band ({ep_m:.1f}M Trials)",
            ha="center", va="top", fontsize=11.8 * self.fs, fontweight="bold", color="#0F172A",
        )
        fig.text(
            x0 + 0.5 * w, y0 + 0.89 * h,
            "Promoted champions & check-ins (filtered to n >= 5 samples per group)  |  Annotated with Avg Reward, Loaded f0, Safety Factor, and n",
            ha="center", va="top", fontsize=8.2 * self.fs, color="#475569",
        )

    # ------------------------------------------------------------------
    # Chart 2: Geometry & Multiphysics Scaling Laws
    # ------------------------------------------------------------------
    def draw_chart_2(self, fig, rect=(0.0, 0.0, 1.0, 1.0)):
        x0, y0, w, h = rect
        gs = fig.add_gridspec(
            2, 2,
            left=x0 + 0.075 * w, right=x0 + 0.975 * w,
            bottom=y0 + 0.12 * h, top=y0 + 0.85 * h,
            wspace=0.28, hspace=0.38,
        )

        ax_a = fig.add_subplot(gs[0, 0])
        ax_b = fig.add_subplot(gs[0, 1])
        ax_c = fig.add_subplot(gs[1, 0])
        ax_d = fig.add_subplot(gs[1, 1])

        # (A) Area vs f0
        self._clean_ax(ax_a)
        for topo in TOPO_ORDER:
            arr = self.data.unit_scatter.get(topo)
            if arr is None:
                continue
            ax_a.scatter(
                arr[:, 0], arr[:, 1], s=11, alpha=0.45,
                color=TOPO_COLORS[topo], edgecolors="none", label=topo, zorder=3,
            )
        ax_a.set_yscale("log")
        ax_a.set_ylim(150, 26000)
        ax_a.set_xlim(0, 32)
        ax_a.axhline(1000, color="#64748B", ls=":", lw=0.9)
        ax_a.axhline(5000, color="#64748B", ls=":", lw=0.9)
        ax_a.text(31.2, 1050, "1 kHz", ha="right", va="bottom", fontsize=6.8 * self.fs, color="#475569")
        ax_a.text(31.2, 5250, "5 kHz", ha="right", va="bottom", fontsize=6.8 * self.fs, color="#475569")
        ax_a.set_xlabel("Unit Footprint Area [mm²]")
        ax_a.set_ylabel("Loaded Resonance f₀ [Hz]")
        ax_a.set_title("(A) Footprint Area vs. Resonant Frequency")

        # (B) Aspect Ratio vs Safety Factor
        self._clean_ax(ax_b)
        for topo in TOPO_ORDER:
            arr = self.data.unit_scatter.get(topo)
            if arr is None:
                continue
            sf_clip = np.clip(arr[:, 3], 0.2, 18.0)
            ax_b.scatter(
                arr[:, 2], sf_clip, s=11, alpha=0.45,
                color=TOPO_COLORS[topo], edgecolors="none", zorder=3,
            )
        ax_b.axhline(1.5, color="#DC2626", ls="--", lw=1.1, zorder=4)
        ax_b.text(5.85, 1.75, "SF = 1.5 Floor", ha="right", va="bottom",
                  fontsize=7.0 * self.fs, color="#DC2626", fontweight="bold")
        ax_b.axvline(1.5, color="#2563EB", ls=":", lw=1.0, alpha=0.8)
        ax_b.axvline(2.0, color="#DC2626", ls=":", lw=1.0, alpha=0.8)
        ax_b.text(1.52, 16.8, "BRG1≥1.5", ha="left", va="top", fontsize=6.6 * self.fs, color="#1D4ED8")
        ax_b.text(2.04, 15.0, "BRG3≥2.0", ha="left", va="top", fontsize=6.6 * self.fs, color="#B91C1C")
        ax_b.set_xlim(0.85, 6.0)
        ax_b.set_ylim(0, 18.8)
        ax_b.set_xlabel("Aspect Ratio (L / W)")
        ax_b.set_ylabel("Safety Factor SF (capped at 18)")
        ax_b.set_title("(B) Aspect Ratio Bounds vs. Mechanical Safety Factor")

        # (C) Peak Stroke vs f0 (log-log acoustic scaling)
        self._clean_ax(ax_c)
        for topo in TOPO_ORDER:
            arr = self.data.unit_scatter.get(topo)
            if arr is None:
                continue
            ax_c.scatter(
                arr[:, 1], np.clip(arr[:, 4], 0.5, 220), s=11, alpha=0.45,
                color=TOPO_COLORS[topo], edgecolors="none", zorder=3,
            )
        ax_c.set_xscale("log")
        ax_c.set_yscale("log")
        ax_c.set_xlim(180, 25000)
        ax_c.set_ylim(0.8, 250)
        ax_c.axhline(100, color="#DC2626", ls="--", lw=1.1, zorder=4)
        ax_c.text(23000, 108, "100 µm Stroke Limit", ha="right", va="bottom",
                  fontsize=6.9 * self.fs, color="#DC2626", fontweight="bold")
        ax_c.set_xlabel("Loaded Resonance f₀ [Hz]")
        ax_c.set_ylabel("Peak Displacement Stroke [µm]")
        ax_c.set_title("(C) Fundamental Acoustic Stroke vs. Frequency Trade-Off")

        # (D) Heatmap: Topology x Size Bucket Mean Electrode Efficiency
        im = ax_d.imshow(self.data.eta_matrix, cmap="YlGnBu", vmin=40, vmax=82, aspect="auto")
        ax_d.set_xticks([0, 1, 2])
        ax_d.set_xticklabels(["Small (<4 mm²)", "Med (4–10 mm²)", "Large (≥10 mm²)"], fontsize=7.8 * self.fs)
        ax_d.set_yticks(np.arange(len(TOPO_ORDER)))
        ax_d.set_yticklabels(TOPO_ORDER, fontsize=8.0 * self.fs, fontweight="bold")
        ax_d.set_title("(D) Mean Electrode Coupling η [%] by Topology & Size")
        for i in range(len(TOPO_ORDER)):
            for j in range(3):
                val = self.data.eta_matrix[i, j]
                cnt = self.data.eta_counts[i, j]
                if not np.isnan(val):
                    tc = "white" if val >= 64 else "#0F172A"
                    ax_d.text(
                        j, i, f"{val:.0f}%\n(n={cnt})",
                        ha="center", va="center", fontsize=6.9 * self.fs,
                        color=tc, fontweight="bold",
                    )
        cbar = fig.colorbar(im, ax=ax_d, fraction=0.046, pad=0.03)
        cbar.set_label("Mean η [%]", fontsize=7.6 * self.fs)
        cbar.ax.tick_params(labelsize=7.2 * self.fs)

        # Shared topology legend at bottom
        handles = [
            Line2D([0], [0], marker="o", color="w", markerfacecolor=TOPO_COLORS[t],
                   markersize=7, label=t)
            for t in TOPO_ORDER
        ]
        fig.legend(
            handles=handles, loc="lower center", ncol=6, frameon=True,
            facecolor="#F8FAFC", edgecolor="#CBD5E1",
            bbox_to_anchor=(x0 + 0.5 * w, y0 + 0.012 * h),
        )

        fig.text(
            x0 + 0.5 * w, y0 + 0.945 * h,
            f"2. Multiphysics Geometry Scaling Laws & Electrode Efficiency ({self.data.n_units:,} Unit Snapshots)",
            ha="center", va="top", fontsize=11.8 * self.fs, fontweight="bold", color="#0F172A",
        )
        fig.text(
            x0 + 0.5 * w, y0 + 0.90 * h,
            "Stratified scatter samples from trends.db (450 pts/topology) showing enforced beam AR limits, SF >= 1.5 reliability, and dual-ring CIRC η gains",
            ha="center", va="top", fontsize=8.1 * self.fs, color="#475569",
        )

    # ------------------------------------------------------------------
    # Chart 3: Unit Count, Randomness Experiment, Branches & Pareto
    # ------------------------------------------------------------------
    def draw_chart_3(self, fig, rect=(0.0, 0.0, 1.0, 1.0)):
        x0, y0, w, h = rect
        gs = fig.add_gridspec(
            2, 2,
            left=x0 + 0.135 * w, right=x0 + 0.965 * w,
            bottom=y0 + 0.085 * h, top=y0 + 0.855 * h,
            wspace=0.38, hspace=0.42,
        )

        ax_a = fig.add_subplot(gs[0, 0])
        ax_b = fig.add_subplot(gs[0, 1])
        ax_c = fig.add_subplot(gs[1, 0])
        ax_d = fig.add_subplot(gs[1, 1])

        # (A) Unit count trade-off
        self._clean_ax(ax_a, grid_axis="y")
        ucs = self.data.unit_counts
        if ucs:
            xs = np.arange(len(ucs))
            xlabels = [f"{u['n_units']} Units\n(n={u['n']})" for u in ucs]
            avg_r = [u["avg_rew"] for u in ucs]
            flat = [u["avg_flat"] for u in ucs]
            sf = [u["avg_sf"] for u in ucs]

            b1 = ax_a.bar(xs - 0.18, avg_r, width=0.34, color="#2563EB", alpha=0.88,
                          label="Avg Reward", zorder=3)
            ax_a.set_xticks(xs)
            ax_a.set_xticklabels(xlabels, fontsize=7.6 * self.fs)
            ax_a.set_ylabel("Avg Champion Reward", color="#1D4ED8")
            ax_a.set_ylim(0, max(avg_r) * 1.44)
            for bar, v in zip(b1, avg_r):
                ax_a.text(bar.get_x() + bar.get_width() / 2, v + 3.0, f"{v:.0f}",
                          ha="center", va="bottom", fontsize=7.1 * self.fs,
                          fontweight="bold", color="#1D4ED8")

            ax_a2 = ax_a.twinx()
            ax_a2.spines["top"].set_visible(False)
            ax_a2.plot(xs + 0.14, flat, "o-", color="#DC2626", lw=1.8, ms=5.5,
                       label="Flatness σ [dB] (↓)")
            ax_a2.plot(xs + 0.14, sf, "s--", color="#059669", lw=1.6, ms=5.0,
                       label="Avg Min SF (↑)")
            ax_a2.set_ylabel("Flatness σ [dB] / Min SF", color="#334155")
            ax_a2.set_ylim(0, max(max(flat), max(sf)) * 1.52)
            for xi, fv, sv in zip(xs + 0.14, flat, sf):
                ax_a2.text(xi, fv + 0.35, f"±{fv:.1f}", ha="center", va="bottom",
                           fontsize=6.8 * self.fs, color="#B91C1C", fontweight="bold")
                ax_a2.text(xi, sv - 0.65, f"{sv:.1f}x", ha="center", va="top",
                           fontsize=6.7 * self.fs, color="#047857")

            h1, lb1 = ax_a.get_legend_handles_labels()
            h2, lb2 = ax_a2.get_legend_handles_labels()
            ax_a.legend(h1 + h2, lb1 + lb2, loc="upper center", ncol=3,
                        fontsize=6.4 * self.fs, columnspacing=0.9, handlelength=1.5,
                        frameon=True, facecolor="#FFFFFF", framealpha=0.94)
        ax_a.set_title("(A) Unit Count Impact (Twin-Fair Scoring)")

        # (B) All 8 Models & Randomness Experiment (Fixed Ref Score + Mean SPL)
        self._clean_ax(ax_b, grid_axis="x")
        mids = [m for m in MODEL_META if m in self.data.checkpoints]
        if mids:
            y_pos = np.arange(len(mids))
            refs = [self.data.checkpoints[m]["best_metrics"].get("ref_score", 0.0) for m in mids]
            spls = [self.data.checkpoints[m]["best_metrics"].get("mean_spl_dB", 0.0) for m in mids]
            flats = [self.data.checkpoints[m]["best_metrics"].get("flatness_std_dB", 0.0) for m in mids]
            labels = [MODEL_META[m][0] for m in mids]
            cols = [MODEL_META[m][1] for m in mids]

            bars = ax_b.barh(y_pos, refs, height=0.64, color=cols, alpha=0.88,
                             edgecolor="#1E293B", linewidth=0.5, zorder=3)
            ax_b.set_yticks(y_pos)
            ax_b.set_yticklabels(labels, fontsize=7.5 * self.fs)
            ax_b.set_ylim(len(mids) - 0.35, -0.95)
            ax_b.set_xlabel("Weight-Invariant Fixed Engineering Score (Ref)")
            ax_b.set_xlim(80, max(refs) + 14.5)
            # Vertical reference line at best single-wafer score (M1-M4)
            mono_best = max(refs[:4]) if len(refs) >= 4 else 100.0
            ax_b.axvline(mono_best, color="#64748B", ls="--", lw=1.0, zorder=2)
            ax_b.text(mono_best + 0.35, -0.62, f"Best Monolithic = {mono_best:.1f}",
                      fontsize=6.6 * self.fs, color="#475569", va="center", fontweight="bold")

            for bar, r_val, sp_val, fl_val in zip(bars, refs, spls, flats):
                yc = bar.get_y() + bar.get_height() / 2.0
                ax_b.text(
                    r_val + 0.45, yc,
                    f"{r_val:.1f} ({sp_val:.1f} dB, ±{fl_val:.1f})",
                    va="center", ha="left", fontsize=6.7 * self.fs, color="#0F172A",
                )
        ax_b.set_title("(B) 8-Model Fixed Score & Randomness Sweep (M5–M7)")

        # (C) Top Branch Strategies by Win Rate
        self._clean_ax(ax_c, grid_axis="x")
        top_br = self.data.branches[:9]
        if top_br:
            top_br = list(reversed(top_br))
            y_pos = np.arange(len(top_br))
            wr = [b["win_rate"] for b in top_br]
            short_map = {
                "voltage_boost_and_die_pack":    "Qwen4: volt+die_pack",
                "extreme_sym_twin_packing":      "sym_twin_packing",
                "extreme_voltage_damping_phase": "volt_damp_phase",
                "extreme_burst_7step_r1.75":     "burst_7step (1.75x)",
                "extreme_4unit_expansion":       "4unit_expansion",
                "extreme_burst_5step_r1.35":     "burst_5step (1.35x)",
                "extreme_burst_9step_r2.25":     "burst_9step (2.25x)",
                "extreme_topo_overhaul":         "topo_overhaul",
                "extreme_hybrid_shakeup":        "hybrid_shakeup",
            }
            names = [short_map.get(b["name"], b["name"][:22]) for b in top_br]
            bcols = [
                "#DB2777" if b["name"] == "voltage_boost_and_die_pack"
                else "#0891B2" if "sym" in b["name"]
                else "#7C3AED" if "r1.75" in b["name"] or "r2.25" in b["name"] or "r1.35" in b["name"]
                else "#2563EB"
                for b in top_br
            ]
            bars = ax_c.barh(y_pos, wr, height=0.66, color=bcols, alpha=0.88,
                             edgecolor="#1E293B", linewidth=0.5, zorder=3)
            ax_c.set_yticks(y_pos)
            ax_c.set_yticklabels(names, fontsize=7.2 * self.fs)
            ax_c.set_xlabel("Branch Promotion Win Rate [%]")
            ax_c.set_xlim(0, max(wr) * 1.42)
            for bar, b in zip(bars, top_br):
                yc = bar.get_y() + bar.get_height() / 2.0
                tag = " ★ AI" if b["name"] == "voltage_boost_and_die_pack" else ""
                ax_c.text(
                    b["win_rate"] + 1.0, yc,
                    f"{b['win_rate']:.0f}% ({b['prom']}/{b['total']}, ±{b['avg_flat']:.1f} dB){tag}",
                    va="center", ha="left", fontsize=6.6 * self.fs, color="#0F172A",
                    fontweight="bold" if tag else "normal",
                )
        ax_c.set_title("(C) Top Branch Strategies (Min 5 Promotions)")

        # (D) Mean SPL vs Flatness Pareto Scatter (Promoted Trials + Champions)
        self._clean_ax(ax_d)
        for mid, (short, col, _) in MODEL_META.items():
            pts = self.data.pareto_pts.get(mid, [])
            if pts:
                arr = np.array(pts)
                ax_d.scatter(arr[:, 0], arr[:, 1], s=14, alpha=0.25, color=col,
                             edgecolors="none", zorder=2)

        # Plot final champions with bold stars & clean non-overlapping callouts
        offsets = {
            "model_1_cheng_sputt_pzt":   (8, -14),
            "model_2_rfc_parylene":      (-26, 10),
            "model_3_ceramic_high_spl":  (-10, 12),
            "model_4_aln_pdms_sealed":   (-22, -13),
            "model_5_free_hybrid":       (-20, -17),
            "model_6_free_hybrid_quad":  (8, -14),
            "model_7_free_hybrid_dense": (-28, -2),
            "model_8_circular_only":     (9, 2),
        }
        for mid, (short, col, _) in MODEL_META.items():
            ck = self.data.checkpoints.get(mid)
            if not ck:
                continue
            bm = ck["best_metrics"]
            sx, sy = bm["mean_spl_dB"], bm["flatness_std_dB"]
            ax_d.scatter([sx], [sy], s=115, marker="*", color=col,
                         edgecolors="#0F172A", linewidths=0.8, zorder=5)
            dx, dy = offsets.get(mid, (5, 5))
            ax_d.annotate(
                short.split(":")[0], (sx, sy),
                xytext=(dx, dy), textcoords="offset points",
                fontsize=7.2 * self.fs, fontweight="bold", color=col,
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=col, alpha=0.90, lw=0.6),
                arrowprops=dict(arrowstyle="-", color=col, lw=0.6, alpha=0.7),
                zorder=6,
            )

        ax_d.invert_yaxis()
        ax_d.set_xlabel("Mean SPL (60 Hz – 15 kHz) [dB]  (→ louder)")
        ax_d.set_ylabel("Flatness Std σ [dB]  (↑ flatter)")
        ax_d.set_title("(D) Acoustic Pareto Frontier (Stars = Final Champions)")
        ax_d.set_xlim(94, 120.5)
        ax_d.set_ylim(12.2, 3.2)

        fig.text(
            x0 + 0.5 * w, y0 + 0.945 * h,
            "3. RL Exploration Trade-Offs: Unit Count, Randomness Sweep (M5–M7), Branches & Acoustic Pareto",
            ha="center", va="top", fontsize=11.6 * self.fs, fontweight="bold", color="#0F172A",
        )
        fig.text(
            x0 + 0.5 * w, y0 + 0.90 * h,
            "M6 (1.75x) wins Fixed Engineering Score (108.0) & SPL (116.6 dB)  |  M8 Circular achieves flattest response (±4.4 dB)  |  Qwen4 custom branch hits 67% win rate",
            ha="center", va="top", fontsize=8.0 * self.fs, color="#475569",
        )

    # ------------------------------------------------------------------
    # Chart 4: Destructive Interference Pairs & Void Trench Impact
    # ------------------------------------------------------------------
    def draw_chart_4(self, fig, rect=(0.0, 0.0, 1.0, 1.0)):
        x0, y0, w, h = rect
        gs = fig.add_gridspec(
            1, 2,
            left=x0 + 0.115 * w, right=x0 + 0.975 * w,
            bottom=y0 + 0.13 * h, top=y0 + 0.83 * h,
            wspace=0.28,
        )

        ax_l = fig.add_subplot(gs[0, 0])
        ax_r = fig.add_subplot(gs[0, 1])

        pairs = list(reversed(self.data.interference))
        if not pairs:
            ax_l.text(0.5, 0.5, "No interference data logged", ha="center", va="center")
            return

        y_pos = np.arange(len(pairs))
        labels = [p["pair"] for p in pairs]

        # Left: Occurrence count colored by Avg Severity
        self._clean_ax(ax_l, grid_axis="x")
        counts = [p["n"] for p in pairs]
        sevs = [p["avg_sev"] for p in pairs]
        cmap = plt.cm.YlOrRd
        norm_s = [(s - 0.30) / 0.48 for s in sevs]
        cols = [cmap(np.clip(ns, 0.15, 0.95)) for ns in norm_s]

        bars = ax_l.barh(y_pos, counts, height=0.66, color=cols, edgecolor="#1E293B",
                         linewidth=0.5, zorder=3)
        ax_l.set_yticks(y_pos)
        ax_l.set_yticklabels(labels, fontsize=7.8 * self.fs, fontweight="bold")
        ax_l.set_xlabel("Logged Interference Occurrences")
        ax_l.set_xlim(0, max(counts) * 1.40)
        ax_l.set_title("(A) Most Frequent Cancelling Pairs & Avg Frequency")

        for bar, p in zip(bars, pairs):
            yc = bar.get_y() + bar.get_height() / 2.0
            f_str = f"{p['avg_freq']/1000:.1f} kHz" if p["avg_freq"] >= 1000 else f"{p['avg_freq']:.0f} Hz"
            ax_l.text(
                p["n"] + max(counts) * 0.02, yc,
                f"{p['n']:,}  |  @{f_str}, Δφ={p['avg_phi']:.0f}°",
                va="center", ha="left", fontsize=7.0 * self.fs, color="#0F172A",
            )

        # Right: Severity No-Trench vs With-Trench
        self._clean_ax(ax_r, grid_axis="x")
        sev_no = [p["sev_no"] if p["sev_no"] is not None else 0.0 for p in pairs]
        sev_yes = [p["sev_yes"] if p["sev_yes"] is not None else 0.0 for p in pairs]

        bh = 0.34
        ax_r.barh(y_pos + bh / 2, sev_no, height=bh, color="#94A3B8", edgecolor="#334155",
                  linewidth=0.45, label="No Trench", zorder=3)
        yes_cols = [
            "#059669" if (sy > 0 and sy < sn) else "#EF4444"
            for sn, sy in zip(sev_no, sev_yes)
        ]
        ax_r.barh(y_pos - bh / 2, sev_yes, height=bh, color=yes_cols, edgecolor="#1E293B",
                  linewidth=0.45, alpha=0.90, zorder=3)

        ax_r.set_yticks(y_pos)
        ax_r.set_yticklabels([""] * len(pairs))
        ax_r.set_xlabel("Mean Cancellation Severity (0 = None, 1 = Complete)")
        ax_r.set_xlim(0, 0.90)
        ax_r.set_title("(B) Cancellation Severity: No Trench vs. With Void Trench")

        for i, (sn, sy) in enumerate(zip(sev_no, sev_yes)):
            if sy > 0:
                delta = sy - sn
                sign = "−" if delta < 0 else "+"
                col = "#047857" if delta < 0 else "#B91C1C"
                ax_r.text(
                    max(sn, sy) + 0.015, i,
                    f"{sn:.3f} → {sy:.3f} ({sign}{abs(delta):.3f})",
                    va="center", ha="left", fontsize=6.9 * self.fs,
                    color=col, fontweight="bold" if delta < 0 else "normal",
                )

        handles = [
            Patch(facecolor="#94A3B8", edgecolor="#334155", label="No Trench"),
            Patch(facecolor="#059669", edgecolor="#1E293B", label="With Trench (Severity Reduced ✓)"),
            Patch(facecolor="#EF4444", edgecolor="#1E293B", label="With Trench (No Reduction / Area Trade-Off)"),
        ]
        fig.legend(
            handles=handles, loc="lower center", ncol=3, frameon=True,
            facecolor="#F8FAFC", edgecolor="#CBD5E1",
            bbox_to_anchor=(x0 + 0.5 * w, y0 + 0.015 * h),
        )

        fig.text(
            x0 + 0.5 * w, y0 + 0.945 * h,
            f"4. Inter-Unit Destructive Phase Interference & Void Trench Mitigation ({self.data.n_pairs:,} Pairs)",
            ha="center", va="top", fontsize=11.8 * self.fs, fontweight="bold", color="#0F172A",
        )
        fig.text(
            x0 + 0.5 * w, y0 + 0.895 * h,
            "Void trenches reduce severity on BRG3+CANT, CANT+CANT, and CIRC+CIRC, while 15° drive phase + Q damping eliminated dips without trench die-area loss",
            ha="center", va="top", fontsize=8.0 * self.fs, color="#475569",
        )

    # ------------------------------------------------------------------
    # Chart 5: Electrical Operating Envelope & Live GPU Qwen4 AI Timeline
    # ------------------------------------------------------------------
    def draw_chart_5(self, fig, rect=(0.0, 0.0, 1.0, 1.0)):
        x0, y0, w, h = rect
        gs = fig.add_gridspec(
            1, 2,
            left=x0 + 0.075 * w, right=x0 + 0.965 * w,
            bottom=y0 + 0.14 * h, top=y0 + 0.83 * h,
            wspace=0.28,
        )

        ax_l = fig.add_subplot(gs[0, 0])
        ax_r = fig.add_subplot(gs[0, 1])

        # Left: Champion Drive Voltage vs Safety Factor (Bubble size = C_nF, color = Mean SPL)
        self._clean_ax(ax_l)
        mids = [m for m in MODEL_META if m in self.data.checkpoints]
        if mids:
            vs, sfs, spls, caps, pwrs, names = [], [], [], [], [], []
            for m in mids:
                ck = self.data.checkpoints[m]
                bm = ck["best_metrics"]
                vs.append(float(ck["best_state"].get("V_rms", 2.0)))
                sfs.append(float(bm["min_sf"]))
                spls.append(float(bm["mean_spl_dB"]))
                caps.append(float(bm["total_C_nF"]))
                pwrs.append(float(bm["power_mW"]))
                names.append(MODEL_META[m][0].split(":")[0])

            sizes = [max(90, c * 4.2) for c in caps]
            sc = ax_l.scatter(
                vs, sfs, s=sizes, c=spls, cmap="viridis",
                vmin=103, vmax=117, alpha=0.88,
                edgecolors="#0F172A", linewidths=1.1, zorder=4,
            )
            ax_l.axhline(1.5, color="#DC2626", ls="--", lw=1.1, zorder=2)
            ax_l.text(4.78, 1.56, "Min Reliability Floor (SF = 1.5)",
                      ha="right", fontsize=7.0 * self.fs, color="#DC2626", fontweight="bold")

            label_offsets = {
                "M1": (14, -22),
                "M2": (-54, 18),
                "M3": (18, 16),
                "M4": (-76, -12),
                "M5": (-68, -28),
                "M6": (-12, 26),
                "M7": (-76, -18),
                "M8": (16, -6),
            }
            for nm, vx, sy, cap, pwr, sp in zip(names, vs, sfs, caps, pwrs, spls):
                dx, dy = label_offsets.get(nm, (8, 8))
                ax_l.annotate(
                    f"{nm}\n{cap:.0f}nF | {pwr:.1f}mW",
                    (vx, sy), xytext=(dx, dy), textcoords="offset points",
                    fontsize=6.9 * self.fs, fontweight="bold", color="#0F172A",
                    bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#94A3B8", alpha=0.90, lw=0.6),
                    arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.7),
                    zorder=6,
                )

            cbar = fig.colorbar(sc, ax=ax_l, fraction=0.045, pad=0.03)
            cbar.set_label("Champion Mean SPL [dB]", fontsize=7.8 * self.fs)
            cbar.ax.tick_params(labelsize=7.2 * self.fs)

            ax_l.set_xlim(2.75, 4.82)
            ax_l.set_ylim(1.15, 4.85)
            ax_l.set_xlabel("Drive Voltage V_rms [V]")
            ax_l.set_ylabel("Minimum Mechanical Safety Factor (SF)")
            ax_l.set_title("(A) Champion Electrical Envelope (Bubble Size = Capacitance nF)")

        # Right: Qwen4 GPU Orchestrator Weight Evolution Timeline
        self._clean_ax(ax_r)
        logs = self.data.orch_logs
        live_cnt = sum(1 for d in logs if d.get("source") == "llama-server")
        tot_recipes = sum(len(d.get("queued_recipes") or []) for d in logs)

        if logs:
            tracked_keys = ["flatness", "dip", "overlap", "warp", "elec", "stress", "spl"]
            w_colors = {
                "flatness": "#2563EB",
                "dip":      "#DC2626",
                "overlap":  "#D97706",
                "warp":     "#0891B2",
                "elec":     "#059669",
                "stress":   "#7C3AED",
                "spl":      "#DB2777",
            }
            # Track per-model state of each weight starting from observed initial values
            # Find first old_val for each (model, key)
            model_w = defaultdict(lambda: {k: 1.0 for k in tracked_keys})
            seen_init = set()
            for d in logs:
                for mid, wdict in (d.get("applied_weight_changes") or {}).items():
                    for k, pair in wdict.items():
                        if k in tracked_keys and (mid, k) not in seen_init:
                            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                                model_w[mid][k] = float(pair[0])
                                seen_init.add((mid, k))

            all_mids = list(MODEL_META.keys())
            xs = [0]
            series = {k: [np.mean([model_w[m][k] for m in all_mids])] for k in tracked_keys}

            for d in logs:
                cnum = int(d.get("checkin_num", len(xs)))
                for mid, wdict in (d.get("applied_weight_changes") or {}).items():
                    for k, pair in wdict.items():
                        if k in tracked_keys and isinstance(pair, (list, tuple)) and len(pair) == 2:
                            model_w[mid][k] = float(pair[1])
                xs.append(cnum)
                for k in tracked_keys:
                    series[k].append(np.mean([model_w[m][k] for m in all_mids]))

            for k in tracked_keys:
                ax_r.plot(xs, series[k], lw=1.9, color=w_colors[k], label=k, alpha=0.92, zorder=3)

            ax_r.set_xlabel("GPU AI Orchestrator Check-In # (Staggered Across 8 Models)")
            ax_r.set_ylabel("Mean RL Reward Weight Across 8 Models")
            ax_r.set_xlim(0, max(xs) + 2)
            ax_r.set_title(f"(B) Qwen4-35B Weight Steering ({live_cnt}/{len(logs)} Live GPU, {tot_recipes} Recipes)")
            ax_r.legend(loc="upper left", ncol=2, fontsize=7.3 * self.fs,
                        frameon=True, facecolor="#FFFFFF", framealpha=0.92)
        else:
            ax_r.text(0.5, 0.5, "orchestrator_log.jsonl not found", ha="center", va="center")
            ax_r.set_title("(B) AI Orchestrator Weight Evolution")

        fig.text(
            x0 + 0.5 * w, y0 + 0.945 * h,
            "5. Electrical Operating Envelope (Voltage / Capacitance / SF) & Live GPU Qwen4 Orchestrator Steering",
            ha="center", va="top", fontsize=11.6 * self.fs, fontweight="bold", color="#0F172A",
        )
        fig.text(
            x0 + 0.5 * w, y0 + 0.895 * h,
            "M4 AlN+PDMS delivers 5–10× lower capacitive load (12 nF / 1.53 mW) at SF 4.36  |  Qwen4 actively ramped dip, warp, flatness, overlap & electrode weights overnight",
            ha="center", va="top", fontsize=7.9 * self.fs, color="#475569",
        )

    def draw_by_index(self, idx: int, fig, rect=(0.0, 0.0, 1.0, 1.0)):
        funcs = [
            self.draw_chart_1,
            self.draw_chart_2,
            self.draw_chart_3,
            self.draw_chart_4,
            self.draw_chart_5,
        ]
        funcs[idx](fig, rect=rect)


# ---------------------------------------------------------------------------
# Save PNGs + Interactive Tabbed Laptop-Friendly Viewer
# ---------------------------------------------------------------------------

def save_charts(viz: TrendsVisualizer, out_dir: str, chart_filter: str = "all"):
    os.makedirs(out_dir, exist_ok=True)
    saved = []
    for idx, (cid, label, fname) in enumerate(CHART_SPECS):
        if chart_filter != "all" and chart_filter != cid:
            continue
        fig = plt.figure(figsize=(12.2, 6.9), facecolor="#FFFFFF")
        viz.draw_by_index(idx, fig, rect=(0.0, 0.0, 1.0, 1.0))
        out_path = os.path.join(out_dir, fname)
        fig.savefig(out_path, dpi=180, facecolor="#FFFFFF")
        plt.close(fig)
        saved.append(out_path)
        print(f"[Saved] {out_path}")
    return saved


def launch_interactive_viewer(viz: TrendsVisualizer, start_idx: int = 0):
    # Clear single-key Matplotlib shortcuts that could interfere with 1-5 / arrows
    for key in ["keymap.fullscreen", "keymap.grid", "keymap.yscale", "keymap.xscale",
                "keymap.home", "keymap.back", "keymap.forward", "keymap.save"]:
        if key in plt.rcParams:
            plt.rcParams[key] = []

    fig = plt.figure(figsize=(12.2, 7.25), facecolor="#FFFFFF")
    try:
        fig.canvas.manager.set_window_title("MEMS Speaker Array — Empirical Trends Visualizer")
    except Exception:
        pass

    state = {"idx": start_idx, "buttons": []}

    def render(idx: int):
        state["idx"] = idx % len(CHART_SPECS)
        fig.clear()
        state["buttons"].clear()

        # Top navigation bar (height ~6% of figure)
        n_tabs = len(CHART_SPECS)
        tab_w = 0.165
        gap = 0.012
        total_w = n_tabs * tab_w + (n_tabs - 1) * gap
        start_x = 0.5 - total_w / 2.0

        for i, (cid, label, _) in enumerate(CHART_SPECS):
            bx = start_x + i * (tab_w + gap)
            bax = fig.add_axes([bx, 0.942, tab_w, 0.044])
            active = (i == state["idx"])
            btn = Button(
                bax, f"[{cid}] {label}",
                color="#1E3A8A" if active else "#F1F5F9",
                hovercolor="#2563EB" if active else "#E2E8F0",
            )
            btn.label.set_fontsize(8.0 * viz.fs)
            btn.label.set_fontweight("bold" if active else "normal")
            btn.label.set_color("#FFFFFF" if active else "#1E293B")
            btn.on_clicked(lambda _evt, target=i: render(target))
            state["buttons"].append(btn)

        # Draw active chart into the lower 92.5% of the window
        viz.draw_by_index(state["idx"], fig, rect=(0.0, 0.0, 1.0, 0.925))
        fig.canvas.draw_idle()

    def on_key(event):
        if event.key in ("1", "2", "3", "4", "5"):
            render(int(event.key) - 1)
        elif event.key == "right":
            render(state["idx"] + 1)
        elif event.key == "left":
            render(state["idx"] - 1)

    fig.canvas.mpl_connect("key_press_event", on_key)
    render(start_idx)
    plt.show()


def main():
    parser = argparse.ArgumentParser(
        description="Visualize empirical MEMS RL trends and GPU AI orchestrator logs."
    )
    parser.add_argument("--run-dir", default="rl_runs", help="Directory containing trends.db & checkpoints")
    parser.add_argument("--out-dir", default=None, help="Output PNG directory (default: <run-dir>/trend_charts)")
    parser.add_argument("--font-scale", type=float, default=0.90, help="Global text scale (default 0.90)")
    parser.add_argument("--chart", default="all", choices=["all", "1", "2", "3", "4", "5"],
                        help="Generate all charts or a specific chart number")
    parser.add_argument("--no-show", action="store_true", help="Save PNGs only without opening window")
    args = parser.parse_args()

    out_dir = args.out_dir or os.path.join(args.run_dir, "trend_charts")
    print(f"[TrendsVisualizer] Loading data from {os.path.abspath(args.run_dir)} ...")
    data = TrendsDataset(args.run_dir)
    print(
        f"[TrendsVisualizer] Loaded {data.total_episodes:,} total RL trials | "
        f"{data.n_trials:,} DB snapshots | {data.n_units:,} unit records | "
        f"{data.n_pairs:,} interference pairs | {len(data.orch_logs)} AI check-ins."
    )

    viz = TrendsVisualizer(data, font_scale=args.font_scale)
    save_charts(viz, out_dir, chart_filter=args.chart)

    if not args.no_show:
        start_idx = 0 if args.chart == "all" else int(args.chart) - 1
        print("[TrendsVisualizer] Opening interactive viewer (use tabs, keys 1-5, or Left/Right arrows)...")
        launch_interactive_viewer(viz, start_idx=start_idx)


if __name__ == "__main__":
    main()
