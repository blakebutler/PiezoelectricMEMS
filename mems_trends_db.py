"""
SQLite Trend Database & Cross-Model Analytics Engine for MEMS Speaker Array RL
ECE 542 Final Project

Stores event-driven snapshots (branch promotions, branch prunings, AI check-ins)
in a multi-process-safe WAL-mode SQLite database (rl_runs/trends.db) with 3 tables:
  1. trials             — array-level metrics, unit count, voltage, branch outcome
  2. unit_snapshots     — per-unit topology, material, L/W/AR/area, f0, band, stroke, SF, eta, share
  3. interference_pairs — cancelling unit pairs, frequency, phase diff, gap, trench isolation

Provides:
  - log_trial_event(...)          : safe concurrent logger for workers & orchestrator
  - query_cross_model_trends(...) : compact cross-model trend digest for staggered AI check-ins
  - generate_trends_report(...)   : human-readable Markdown report + CSV exports on stop / 'trends'
"""

import os
import csv
import math
import time
import sqlite3
from typing import Dict, List, Optional, Tuple

import numpy as np
import mems_speaker_designer as msd


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS trials (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    model_id TEXT NOT NULL,
    episode INTEGER NOT NULL,
    event_type TEXT NOT NULL,
    branch_name TEXT NOT NULL,
    reward REAL,
    mean_spl REAL,
    bass_spl REAL,
    flatness_std REAL,
    worst_dip REAL,
    min_sf REAL,
    max_warp REAL,
    usable_bw REAL,
    res_overlap REAL,
    max_unit_share REAL,
    total_C_nF REAL,
    n_units INTEGER,
    n_elecs INTEGER,
    n_trenches INTEGER,
    V_rms REAL,
    shared_cavity INTEGER
);

CREATE TABLE IF NOT EXISTS unit_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trial_id INTEGER NOT NULL,
    model_id TEXT NOT NULL,
    uid INTEGER,
    topology TEXT NOT NULL,
    material TEXT NOT NULL,
    L_mm REAL,
    W_mm REAL,
    AR REAL,
    area_mm2 REAL,
    f_loaded_Hz REAL,
    band TEXT NOT NULL,
    w_peak_um REAL,
    stress_MPa REAL,
    SF REAL,
    warp_um REAL,
    elec_eta REAL,
    phase_deg REAL,
    Q_factor REAL,
    dom_share_pct REAL,
    trial_reward REAL,
    FOREIGN KEY(trial_id) REFERENCES trials(id)
);

CREATE TABLE IF NOT EXISTS interference_pairs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trial_id INTEGER NOT NULL,
    model_id TEXT NOT NULL,
    topo_a TEXT NOT NULL,
    topo_b TEXT NOT NULL,
    mat_a TEXT NOT NULL,
    mat_b TEXT NOT NULL,
    freq_Hz REAL,
    phase_diff_deg REAL,
    gap_mm REAL,
    severity REAL,
    trench_isolated INTEGER,
    FOREIGN KEY(trial_id) REFERENCES trials(id)
);

CREATE INDEX IF NOT EXISTS idx_trials_model_event ON trials(model_id, event_type);
CREATE INDEX IF NOT EXISTS idx_units_band_topo ON unit_snapshots(band, topology, material);
CREATE INDEX IF NOT EXISTS idx_interf_pair ON interference_pairs(topo_a, topo_b);
"""


def _connect(db_path: str) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=20.0, isolation_level=None)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA busy_timeout=15000;")
    return conn


def init_db(db_path: str) -> None:
    """Initializes the SQLite trends database and tables safely."""
    for attempt in range(8):
        try:
            conn = _connect(db_path)
            try:
                conn.executescript(SCHEMA_SQL)
            finally:
                conn.close()
            return
        except sqlite3.OperationalError:
            time.sleep(0.05 * (attempt + 1))


def reset_db(db_path: str) -> None:
    """Removes an existing trends DB (and WAL/SHM sidecars) cleanly for --fresh runs."""
    for suffix in ("", "-wal", "-shm"):
        p = db_path + suffix
        if os.path.exists(p):
            try:
                os.remove(p)
            except OSError:
                pass
    init_db(db_path)


def _classify_band(f_hz: float) -> str:
    if f_hz < 150.0:
        return "sub_bass"
    if f_hz < 1000.0:
        return "bass"
    if f_hz < 5000.0:
        return "mid"
    if f_hz <= 18500.0:
        return "treble"
    return "ultrasonic"


def _compute_dom_shares(sim: Dict) -> Dict[int, float]:
    """Computes each unit's % ownership of the 60 Hz - 15 kHz audible band."""
    results = sim.get("results", [])
    if not results:
        return {}
    freqs = sim["freqs"]
    aud = (freqs >= 60.0) & (freqs <= 15000.0)
    n_aud = int(np.sum(aud))
    if n_aud <= 0:
        return {r["unit"].uid: 0.0 for r in results}
    u_mags = np.vstack([np.abs(r["U_complex"][aud]) for r in results])
    dom_idx = np.argmax(u_mags, axis=0)
    shares: Dict[int, float] = {}
    for i, r in enumerate(results):
        shares[r["unit"].uid] = round(100.0 * float(np.sum(dom_idx == i)) / n_aud, 1)
    return shares


def log_trial_event(
    db_path: str,
    model_id: str,
    episode: int,
    event_type: str,
    branch_name: str,
    state: Dict,
    metrics: Dict,
    sim: Optional[Dict] = None,
) -> bool:
    """
    Logs a high-signal event ('promoted', 'pruned', 'checkin', 'baseline') into SQLite.
    If sim is None, reconstructs it quickly from state (works for both main RL and sandbox).
    Safe for simultaneous calls from 5 parallel worker processes + coordinator.
    """
    if not db_path:
        return False

    if sim is None:
        try:
            import mems_rl_optimizer as rlo
            units, trenches, electrodes = rlo._state_to_objects(state)
            sim = msd.simulate_array(
                units,
                V_rms=float(state.get("V_rms", 3.5)),
                include_stress=bool(state.get("include_stress", True)),
                shared_back_cavity=bool(state.get("shared_cavity", False)),
                trenches=trenches,
                electrodes=electrodes,
            )
        except Exception:
            sim = None

    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    shares = _compute_dom_shares(sim) if sim else {}

    unit_rows = []
    interf_rows = []
    if sim:
        uid_to_meta: Dict[int, Tuple[str, str]] = {}
        for r in sim.get("results", []):
            u = r["unit"]
            topo_short = msd.TOPOLOGIES[u.topology]["short"]
            mat_short = r["stack"].short_name
            uid_to_meta[u.uid] = (topo_short, mat_short)
            f_ld = float(r["f_loaded"])
            unit_rows.append((
                model_id,
                int(u.uid),
                topo_short,
                mat_short,
                round(u.L * 1e3, 3),
                round(u.W * 1e3, 3),
                round(float(u.aspect_ratio), 2),
                round(u.L * u.W * 1e6, 2),
                round(f_ld, 1),
                _classify_band(f_ld),
                round(float(r["w_peak_um"]), 2),
                round(float(r["sigma_total_MPa"]), 1),
                round(float(r["safety_factor"]), 2),
                round(float(r["delta_warp_um"]), 2),
                round(100.0 * float(r["elec_modal_eff"]), 1),
                float(u.phase_deg),
                float(u.Q_factor),
                float(shares.get(u.uid, 0.0)),
                float(metrics.get("reward", 0.0)),
            ))

        for p in sim.get("pairwise_interactions", []):
            u1_id, u2_id = p["pair"]
            t1, m1 = uid_to_meta.get(u1_id, ("UNK", "UNK"))
            t2, m2 = uid_to_meta.get(u2_id, ("UNK", "UNK"))
            # Canonical alphabetical ordering so (CANT, BRG3) and (BRG3, CANT) aggregate together
            if (t1, m1) <= (t2, m2):
                ta, tb, ma, mb = t1, t2, m1, m2
            else:
                ta, tb, ma, mb = t2, t1, m2, m1
            interf_rows.append((
                model_id,
                ta,
                tb,
                ma,
                mb,
                round(float(p["freq_Hz"]), 1),
                round(float(p["phase_diff_deg"]), 1),
                round(float(p["gap_mm"]), 2),
                round(float(p["severity"]), 3),
                1 if p.get("trench_isolated", False) else 0,
            ))

    for attempt in range(8):
        try:
            conn = _connect(db_path)
            try:
                conn.execute("BEGIN IMMEDIATE;")
                cur = conn.execute(
                    """
                    INSERT INTO trials (
                        timestamp, model_id, episode, event_type, branch_name,
                        reward, mean_spl, bass_spl, flatness_std, worst_dip,
                        min_sf, max_warp, usable_bw, res_overlap, max_unit_share,
                        total_C_nF, n_units, n_elecs, n_trenches, V_rms, shared_cavity
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ts,
                        model_id,
                        int(episode),
                        str(event_type),
                        str(branch_name)[:48],
                        float(metrics.get("reward", 0.0)),
                        float(metrics.get("mean_spl_dB", 0.0)),
                        float(metrics.get("bass_spl_dB", 0.0)),
                        float(metrics.get("flatness_std_dB", 0.0)),
                        float(metrics.get("worst_dip_dB", 0.0)),
                        float(metrics.get("min_sf", 0.0)),
                        float(metrics.get("max_warp_um", 0.0)),
                        float(metrics.get("usable_bw_pct", 0.0)),
                        float(metrics.get("res_overlap", 0.0)),
                        float(metrics.get("max_unit_share_pct", 0.0)),
                        float(metrics.get("total_C_nF", 0.0)),
                        int(metrics.get("n_units", 0)),
                        int(metrics.get("n_elecs", 0)),
                        int(metrics.get("n_trenches", 0)),
                        round(float(state.get("V_rms", 3.5)), 2),
                        int(metrics.get("shared_cavity", 0)),
                    ),
                )
                trial_id = cur.lastrowid
                if unit_rows:
                    conn.executemany(
                        """
                        INSERT INTO unit_snapshots (
                            trial_id, model_id, uid, topology, material,
                            L_mm, W_mm, AR, area_mm2, f_loaded_Hz, band,
                            w_peak_um, stress_MPa, SF, warp_um, elec_eta,
                            phase_deg, Q_factor, dom_share_pct, trial_reward
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        [(trial_id, *row) for row in unit_rows],
                    )
                if interf_rows:
                    conn.executemany(
                        """
                        INSERT INTO interference_pairs (
                            trial_id, model_id, topo_a, topo_b, mat_a, mat_b,
                            freq_Hz, phase_diff_deg, gap_mm, severity, trench_isolated
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        [(trial_id, *row) for row in interf_rows],
                    )
                conn.execute("COMMIT;")
                return True
            except Exception:
                try:
                    conn.execute("ROLLBACK;")
                except Exception:
                    pass
                raise
            finally:
                conn.close()
        except sqlite3.OperationalError:
            time.sleep(0.04 * (attempt + 1))
        except Exception:
            return False
    return False


def query_cross_model_trends(db_path: str, exclude_model_id: Optional[str] = None) -> Dict:
    """
    Returns a compact, high-signal JSON-serializable summary of empirical trends
    observed across trials/models in trends.db — fed directly into staggered AI
    check-ins so Qwen4 can cross-pollinate winning patterns across models.
    """
    if not db_path or not os.path.exists(db_path):
        return {}

    try:
        conn = _connect(db_path)
    except Exception:
        return {}

    try:
        cur = conn.cursor()
        total_events = cur.execute("SELECT COUNT(*) FROM trials").fetchone()[0]
        if total_events < 3:
            return {"logged_events": int(total_events), "note": "Still collecting initial trend data."}

        where_other = "AND u.model_id != ?" if exclude_model_id else ""
        params_other = (exclude_model_id,) if exclude_model_id else ()

        # 1. Best topology + material per audio band (among promoted / checkin winners)
        band_winners: Dict[str, List[Dict]] = {}
        for band in ("bass", "mid", "treble"):
            rows = cur.execute(
                f"""
                SELECT u.topology, u.material, COUNT(*) AS n,
                       ROUND(AVG(u.trial_reward), 1) AS avg_rew,
                       ROUND(AVG(u.w_peak_um), 1) AS avg_stroke,
                       ROUND(AVG(u.SF), 2) AS avg_sf,
                       ROUND(AVG(u.AR), 2) AS avg_ar,
                       ROUND(AVG(u.area_mm2), 1) AS avg_area,
                       ROUND(AVG(u.dom_share_pct), 1) AS avg_share
                FROM unit_snapshots u
                JOIN trials t ON t.id = u.trial_id
                WHERE u.band = ? AND t.event_type IN ('promoted', 'checkin') {where_other}
                GROUP BY u.topology, u.material
                HAVING n >= 2
                ORDER BY avg_rew DESC
                LIMIT 3
                """,
                (band, *params_other),
            ).fetchall()
            if rows:
                band_winners[band] = [
                    {
                        "topo": r[0], "mat": r[1], "n": r[2],
                        "avg_reward": r[3], "avg_stroke_um": r[4], "avg_sf": r[5],
                        "avg_AR": r[6], "avg_area_mm2": r[7], "avg_share_pct": r[8],
                    }
                    for r in rows
                ]

        # 2. Best unit count across models
        where_t = "AND model_id != ?" if exclude_model_id else ""
        unit_count_rows = cur.execute(
            f"""
            SELECT n_units, COUNT(*) AS n,
                   ROUND(AVG(reward), 1) AS avg_rew,
                   ROUND(AVG(mean_spl), 1) AS avg_spl,
                   ROUND(AVG(flatness_std), 2) AS avg_flat,
                   ROUND(AVG(worst_dip), 1) AS avg_dip,
                   ROUND(AVG(min_sf), 2) AS avg_sf
            FROM trials
            WHERE event_type IN ('promoted', 'checkin') {where_t}
            GROUP BY n_units
            HAVING n >= 2
            ORDER BY avg_rew DESC
            """,
            params_other,
        ).fetchall()
        unit_count_trends = [
            {
                "n_units": r[0], "n": r[1], "avg_reward": r[2],
                "avg_spl_dB": r[3], "avg_flat_std": r[4], "avg_dip_dB": r[5], "avg_sf": r[6],
            }
            for r in unit_count_rows
        ]

        # 3. Most frequent cancelling structure pairs
        pair_rows = cur.execute(
            """
            SELECT topo_a, topo_b, COUNT(*) AS n,
                   ROUND(AVG(severity), 2) AS avg_sev,
                   ROUND(AVG(freq_Hz), 0) AS avg_f_hz,
                   ROUND(AVG(gap_mm), 2) AS avg_gap,
                   ROUND(100.0 * AVG(trench_isolated), 0) AS trench_pct
            FROM interference_pairs
            GROUP BY topo_a, topo_b
            HAVING n >= 2
            ORDER BY n DESC, avg_sev DESC
            LIMIT 4
            """
        ).fetchall()
        cancelling_pairs = [
            {
                "pair": f"{r[0]} + {r[1]}", "count": r[2], "avg_severity": r[3],
                "avg_freq_Hz": int(r[4]), "avg_gap_mm": r[5], "trench_isolated_pct": int(r[6]),
            }
            for r in pair_rows
        ]

        # 4. Top-performing branch names (promotion rate)
        branch_rows = cur.execute(
            f"""
            SELECT branch_name,
                   SUM(CASE WHEN event_type='promoted' THEN 1 ELSE 0 END) AS prom,
                   SUM(CASE WHEN event_type='pruned' THEN 1 ELSE 0 END) AS pruned,
                   ROUND(MAX(reward), 1) AS peak_rew
            FROM trials
            WHERE event_type IN ('promoted', 'pruned') {where_t}
            GROUP BY branch_name
            HAVING (prom + pruned) >= 2
            ORDER BY (1.0 * prom / (prom + pruned)) DESC, peak_rew DESC
            LIMIT 4
            """,
            params_other,
        ).fetchall()
        winning_branches = [
            {
                "branch": r[0], "promoted": r[1], "pruned": r[2],
                "win_rate_pct": round(100.0 * r[1] / max(r[1] + r[2], 1), 0),
                "peak_reward": r[3],
            }
            for r in branch_rows
        ]

        # 5. Optimal voltage / Q ranges in top 25% promoted designs
        top_v = cur.execute(
            """
            SELECT ROUND(AVG(V_rms), 2), ROUND(MIN(V_rms), 2), ROUND(MAX(V_rms), 2)
            FROM (
                SELECT V_rms FROM trials
                WHERE event_type IN ('promoted', 'checkin') AND min_sf >= 1.3
                ORDER BY reward DESC LIMIT 20
            )
            """
        ).fetchone()

        return {
            "logged_events": int(total_events),
            "top_structures_by_band": band_winners,
            "performance_by_unit_count": unit_count_trends,
            "recurring_cancelling_pairs": cancelling_pairs,
            "best_branch_strategies": winning_branches,
            "safe_top_voltage_V_rms": (
                {"avg": top_v[0], "min": top_v[1], "max": top_v[2]} if top_v and top_v[0] is not None else {}
            ),
        }
    except Exception:
        return {}
    finally:
        conn.close()


def generate_trends_report(
    db_path: str,
    out_md_path: str,
    out_csv_dir: Optional[str] = None,
) -> str:
    """
    Analyzes trends.db and writes a clean, actionable Markdown analytics report
    plus optional CSV table exports (trials.csv, unit_snapshots.csv, interference_pairs.csv).
    """
    os.makedirs(os.path.dirname(os.path.abspath(out_md_path)), exist_ok=True)
    ts = time.strftime("%Y-%m-%d %H:%M:%S")

    if not os.path.exists(db_path):
        with open(out_md_path, "w", encoding="utf-8") as f:
            f.write(f"# MEMS RL Empirical Trends Report\n\n- Generated: {ts}\n- No trend database found at `{db_path}` yet.\n")
        return out_md_path

    conn = _connect(db_path)
    try:
        cur = conn.cursor()
        n_trials = cur.execute("SELECT COUNT(*) FROM trials").fetchone()[0]
        n_units = cur.execute("SELECT COUNT(*) FROM unit_snapshots").fetchone()[0]
        n_interf = cur.execute("SELECT COUNT(*) FROM interference_pairs").fetchone()[0]
        n_prom = cur.execute("SELECT COUNT(*) FROM trials WHERE event_type='promoted'").fetchone()[0]
        n_pruned = cur.execute("SELECT COUNT(*) FROM trials WHERE event_type='pruned'").fetchone()[0]
        n_chk = cur.execute("SELECT COUNT(*) FROM trials WHERE event_type='checkin'").fetchone()[0]

        lines: List[str] = [
            "# MEMS Speaker Array RL — Cross-Model Empirical Trends Report",
            "",
            f"- **Generated:** {ts}",
            f"- **SQLite Database:** `{db_path}`",
            f"- **Logged Snapshots:** `{n_trials:,}` total (`{n_prom:,}` promoted, `{n_pruned:,}` pruned, `{n_chk:,}` check-ins)",
            f"- **Unit Observations:** `{n_units:,}` | **Interference Pair Observations:** `{n_interf:,}`",
            "",
        ]

        # Section 1: Best Material & Topology per Audio Frequency Band
        lines.append("## 1. Best Performing Material & Structure by Frequency Band")
        lines.append("_Aggregated over promoted champion updates & check-ins (`SF` = Safety Factor, `Share` = % of 60 Hz–15 kHz band owned)._")
        lines.append("")
        lines.append("| Band | Topology | Material | Samples | Avg Reward | Avg f₀ [Hz] | Avg Stroke [µm] | Avg SF | Avg Area [mm²] | Avg AR | Avg Band Share |")
        lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        band_rows = cur.execute(
            """
            SELECT u.band, u.topology, u.material, COUNT(*) AS n,
                   ROUND(AVG(u.trial_reward), 1),
                   ROUND(AVG(u.f_loaded_Hz), 0),
                   ROUND(AVG(u.w_peak_um), 1),
                   ROUND(AVG(u.SF), 2),
                   ROUND(AVG(u.area_mm2), 2),
                   ROUND(AVG(u.AR), 2),
                   ROUND(AVG(u.dom_share_pct), 1)
            FROM unit_snapshots u
            JOIN trials t ON t.id = u.trial_id
            WHERE t.event_type IN ('promoted', 'checkin') AND u.band IN ('bass', 'mid', 'treble')
            GROUP BY u.band, u.topology, u.material
            ORDER BY CASE u.band WHEN 'bass' THEN 1 WHEN 'mid' THEN 2 ELSE 3 END, AVG(u.trial_reward) DESC
            """
        ).fetchall()
        if band_rows:
            for r in band_rows:
                lines.append(
                    f"| **{r[0].upper()}** | `{r[1]}` | `{r[2]}` | {r[3]} | {r[4]:.1f} | {int(r[5]):,} | "
                    f"{r[6]:.1f} | {r[7]:.2f} | {r[8]:.2f} | {r[9]:.2f} | {r[10]:.1f}% |"
                )
        else:
            lines.append("| _No band data yet_ | - | - | 0 | - | - | - | - | - | - | - |")
        lines.append("")

        # Section 2: Shape, Size & Aspect Ratio vs Amplitude / Frequency / Safety Factor
        lines.append("## 2. Geometry & Aspect Ratio Trends (Size vs. Stroke, Frequency & Safety Factor)")
        lines.append("| Topology | Size Bucket (Area) | Samples | Avg L×W [mm] | Avg AR | Avg f₀ [Hz] | Avg Stroke [µm] | Avg SF | Avg η [%] |")
        lines.append("| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |")
        geo_rows = cur.execute(
            """
            SELECT topology,
                   CASE
                     WHEN area_mm2 < 4.0 THEN 'Small (<4 mm²)'
                     WHEN area_mm2 < 10.0 THEN 'Medium (4-10 mm²)'
                     ELSE 'Large (>=10 mm²)'
                   END AS size_bucket,
                   COUNT(*) AS n,
                   ROUND(AVG(L_mm), 2),
                   ROUND(AVG(W_mm), 2),
                   ROUND(AVG(AR), 2),
                   ROUND(AVG(f_loaded_Hz), 0),
                   ROUND(AVG(w_peak_um), 1),
                   ROUND(AVG(SF), 2),
                   ROUND(AVG(elec_eta), 0)
            FROM unit_snapshots
            GROUP BY topology, size_bucket
            ORDER BY topology, AVG(area_mm2)
            """
        ).fetchall()
        if geo_rows:
            for r in geo_rows:
                lines.append(
                    f"| `{r[0]}` | {r[1]} | {r[2]} | {r[3]:.2f}×{r[4]:.2f} | {r[5]:.2f} | {int(r[6]):,} | "
                    f"{r[7]:.1f} | {r[8]:.2f} | {int(r[9])}% |"
                )
        else:
            lines.append("| _No geometry data yet_ | - | 0 | - | - | - | - | - | - |")
        lines.append("")

        # Section 3: Impact of Number of Units on Array Performance
        lines.append("## 3. Unit Count Impact (Fewer vs. More Units on the 8×8 mm Die)")
        lines.append("| Units | Samples | Avg Reward | Max Reward | Avg SPL [dB] | Bass SPL [dB] | Flatness Std [dB] | Worst Dip [dB] | Avg Min SF | Usable BW [%] | Max Share [%] |")
        lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        uc_rows = cur.execute(
            """
            SELECT n_units, COUNT(*),
                   ROUND(AVG(reward), 1), ROUND(MAX(reward), 1),
                   ROUND(AVG(mean_spl), 1), ROUND(AVG(bass_spl), 1),
                   ROUND(AVG(flatness_std), 2), ROUND(AVG(worst_dip), 1),
                   ROUND(AVG(min_sf), 2), ROUND(AVG(usable_bw), 1),
                   ROUND(AVG(max_unit_share), 1)
            FROM trials
            WHERE event_type IN ('promoted', 'checkin')
            GROUP BY n_units
            ORDER BY n_units
            """
        ).fetchall()
        if uc_rows:
            for r in uc_rows:
                lines.append(
                    f"| **{r[0]}** | {r[1]} | {r[2]:.1f} | **{r[3]:.1f}** | {r[4]:.1f} | {r[5]:.1f} | "
                    f"±{r[6]:.2f} | {r[7]:.1f} | {r[8]:.2f} | {r[9]:.1f}% | {r[10]:.1f}% |"
                )
        else:
            lines.append("| _No unit-count data yet_ | 0 | - | - | - | - | - | - | - | - | - |")
        lines.append("")

        # Section 4: Recurring Destructive Interference & Cancellation Pairs
        lines.append("## 4. Recurring Overlapping & Cancelling Structure Pairs")
        lines.append("_Shows which topology pairs cancel most often, their typical cancellation frequency & gap, and whether void trenches helped._")
        lines.append("")
        lines.append("| Structure Pair | Occurrences | Avg Severity (0-1) | Avg Freq [Hz] | Avg Phase Diff [°] | Avg Gap [mm] | Sev (No Trench) | Sev (With Trench) |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        pair_rows = cur.execute(
            """
            SELECT topo_a, topo_b, COUNT(*) AS n,
                   ROUND(AVG(severity), 3),
                   ROUND(AVG(freq_Hz), 0),
                   ROUND(AVG(phase_diff_deg), 1),
                   ROUND(AVG(gap_mm), 2),
                   ROUND(AVG(CASE WHEN trench_isolated=0 THEN severity END), 3),
                   ROUND(AVG(CASE WHEN trench_isolated=1 THEN severity END), 3)
            FROM interference_pairs
            GROUP BY topo_a, topo_b
            ORDER BY n DESC, AVG(severity) DESC
            LIMIT 12
            """
        ).fetchall()
        if pair_rows:
            for r in pair_rows:
                no_t = f"{r[7]:.3f}" if r[7] is not None else "n/a"
                wi_t = f"{r[8]:.3f}" if r[8] is not None else "n/a"
                lines.append(
                    f"| `{r[0]} + {r[1]}` | {r[2]} | **{r[3]:.3f}** | {int(r[4]):,} | {r[5]:.1f}° | {r[6]:.2f} | {no_t} | {wi_t} |"
                )
        else:
            lines.append("| _No severe interference pairs logged yet_ | 0 | - | - | - | - | - | - |")
        lines.append("")

        # Section 5: Branch Strategy Effectiveness (Promoted vs Pruned)
        lines.append("## 5. Branch Strategy Effectiveness (Promotions vs. Prunings)")
        lines.append("| Branch Strategy | Promoted | Pruned | Win Rate | Peak Reward | Avg Promoted SPL [dB] | Avg Promoted Flatness [dB] |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        br_rows = cur.execute(
            """
            SELECT branch_name,
                   SUM(CASE WHEN event_type='promoted' THEN 1 ELSE 0 END) AS prom,
                   SUM(CASE WHEN event_type='pruned' THEN 1 ELSE 0 END) AS pruned,
                   ROUND(MAX(reward), 1),
                   ROUND(AVG(CASE WHEN event_type='promoted' THEN mean_spl END), 1),
                   ROUND(AVG(CASE WHEN event_type='promoted' THEN flatness_std END), 2)
            FROM trials
            WHERE event_type IN ('promoted', 'pruned')
            GROUP BY branch_name
            ORDER BY prom DESC, MAX(reward) DESC
            LIMIT 15
            """
        ).fetchall()
        if br_rows:
            for r in br_rows:
                tot = max(r[1] + r[2], 1)
                wr = 100.0 * r[1] / tot
                spl_s = f"{r[4]:.1f}" if r[4] is not None else "n/a"
                fl_s = f"±{r[5]:.2f}" if r[5] is not None else "n/a"
                lines.append(f"| `{r[0]}` | {r[1]} | {r[2]} | {wr:.0f}% | {r[3]:.1f} | {spl_s} | {fl_s} |")
        else:
            lines.append("| _No branch events logged yet_ | 0 | 0 | - | - | - | - |")
        lines.append("")

        # Section 6: Drive Voltage & Cavity Trends
        lines.append("## 6. Drive Voltage & Back-Cavity Performance Summary")
        lines.append("| Cavity Mode | Voltage Bucket | Samples | Avg Reward | Avg SPL [dB] | Avg Min SF | Avg Max Warp [µm] |")
        lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
        vc_rows = cur.execute(
            """
            SELECT CASE WHEN shared_cavity=1 THEN 'SHARED' ELSE 'INDEPENDENT' END AS cav,
                   CASE
                     WHEN V_rms < 2.0 THEN 'Low (<2.0V)'
                     WHEN V_rms <= 3.5 THEN 'Medium (2.0-3.5V)'
                     ELSE 'High (>3.5V)'
                   END AS v_bucket,
                   COUNT(*),
                   ROUND(AVG(reward), 1),
                   ROUND(AVG(mean_spl), 1),
                   ROUND(AVG(min_sf), 2),
                   ROUND(AVG(max_warp), 1)
            FROM trials
            WHERE event_type IN ('promoted', 'checkin')
            GROUP BY cav, v_bucket
            ORDER BY cav, AVG(V_rms)
            """
        ).fetchall()
        if vc_rows:
            for r in vc_rows:
                lines.append(f"| `{r[0]}` | {r[1]} | {r[2]} | {r[3]:.1f} | {r[4]:.1f} | {r[5]:.2f} | {r[6]:.1f} |")
        else:
            lines.append("| _No voltage/cavity data yet_ | - | 0 | - | - | - | - |")

        with open(out_md_path, "w", encoding="utf-8") as mf:
            mf.write("\n".join(lines) + "\n")

        # Optional CSV exports for deep analysis in Excel / Pandas
        if out_csv_dir:
            os.makedirs(out_csv_dir, exist_ok=True)
            for table in ("trials", "unit_snapshots", "interference_pairs"):
                c = conn.execute(f"SELECT * FROM {table}")
                cols = [d[0] for d in c.description]
                csv_p = os.path.join(out_csv_dir, f"{table}.csv")
                with open(csv_p, "w", newline="", encoding="utf-8") as cf:
                    w = csv.writer(cf)
                    w.writerow(cols)
                    w.writerows(c.fetchall())
    finally:
        conn.close()

    return out_md_path
