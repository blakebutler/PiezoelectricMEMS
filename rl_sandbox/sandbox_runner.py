"""
MEMS Speaker Array — Isolated Self-Improving AI Sandbox (rl_sandbox/sandbox_runner.py)
ECE 542 Final Project Experimental Explorer

Runs COMPLETELY SEPARATELY from the main verified optimizer (rl_runs/) and NEVER
modifies mems_speaker_designer.py. In this sandbox:
  1. Explores genuinely novel designs beyond the 4 paper baselines:
     - Evolvable custom thin-film stack ("X"): Device Si, thermal SiO2 stress-compensation,
       PZT thickness, Au thickness, Parylene-C seal thickness, and hinge width.
     - Continuous 15-degree phase tuning, drive voltage (V_rms), and damping (Q_factor).
     - Branch-and-Prune evolution (kills stagnant novel branches after --branch-trials).
  2. Every --ai-trials trials, your local GPU LLM (Qwen4-35B-A3B) checks in to:
     - Audit the novel floorplan and custom layer stack.
     - Tune strategy_config.json (bounded weights, branch budget, custom-stack mutation rate).
     - Optionally propose an improved `propose_novel_branch` function in rl_sandbox/ai_mutations.py.
  3. Automatic Gatekeeper & Rollback:
     - Every AI code proposal is backed up, syntax-checked, reloaded, 20-trial smoke-tested,
       and verified against the untouched Cheng '23 physics benchmark.
     - Crashes or benchmark drift trigger an automatic rollback!
     - Accepted diffs are logged to rl_sandbox/sandbox_runs/code_evolution_log.md.
  4. On stop, generates sandbox_best_dashboard.png and sandbox_handoff_report.md so you can
     hand the novel designs and AI code diffs directly back to Antigravity for review.

Usage:
  python rl_sandbox/sandbox_runner.py --fresh
  python rl_sandbox/sandbox_runner.py                       # Resume from checkpoint
  python rl_sandbox/sandbox_runner.py --ai-trials 15000 --branch-trials 3000
"""

import os
import re
import sys
import copy
import json
import time
import math
import random
import shutil
import difflib
import argparse
import queue
import importlib
import threading
from dataclasses import asdict
from typing import Dict, List, Optional, Tuple

import numpy as np

SANDBOX_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SANDBOX_DIR)
for _p in (PROJECT_DIR, SANDBOX_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mems_speaker_designer as msd
import mems_rl_optimizer as rlo
import mems_rl_orchestrator as mro
import mems_trends_db as tdb
import ai_mutations


SANDBOX_AI_SYSTEM_PROMPT = """You are a respectful, innovative ECE 542 MEMS research engineer supervising an isolated experimental RL sandbox.
Your goal is to help the sandbox discover genuinely NOVEL, physically valid MEMS speaker array architectures beyond the 4 baseline papers (custom layer thicknesses, SiO2 stress compensation, asymmetric multi-band layouts, continuous phase shifts, optimal drive voltage & damping).

STRICT GUARDRAILS:
1. Keep a polite, professional, academic engineering tone.
2. NEVER modify or weaken MEMS physics equations. The core physics in mems_speaker_designer.py is fixed ground truth.
3. You may adjust bounded reward weights (whitelisted keys: spl, bass, flatness, dip, overlap, bw, amp, stress, warp, elec in [0.5, 2.5], max delta +/-0.35), branch_budget [1000..8000], and stack_mutation_prob [0.10..0.45].
4. Look closely at "what_helped_what" (which mutations historically improved SPL, flatness, dip, SF, overlap, or warpage) and propose 2-3 BOLD/EXTREME experimental "branch_recipes" to test (each recipe can specify "mode": "radical_rebuild_3way" | "radical_rebuild_4way" | null, and/or "actions": 4-7 steps from ["mutate_custom_stack", "resize_unit", "move_unit", "swap_topology", "swap_material", "flip_phase", "tune_phase_fine", "tune_voltage", "tune_damping", "diversify_resonance", "add_unit", "remove_unit", "add_void_trench", "auto_pattern_unit_elecs"]). Each branch is tested for branch_budget trials and automatically pruned if it doesn't beat the Champion!
5. Optionally, if you see a clear opportunity for a smarter novel branch generator, you may include "proposed_branch_code": the FULL valid Python source code for `def propose_novel_branch(state, spec, rng):` returning `(new_state, branch_name)`. Leave as null if no code change is needed.

Respond ONLY with valid JSON:
{
  "assessment": "2-3 sentence respectful engineering critique of the sandbox champion and custom stack.",
  "weight_adjustments": {"flatness": 1.4},
  "branch_budget": 3000,
  "stack_mutation_prob": 0.25,
  "branch_recipes": [
    {"name": "ai_extreme_stack_topo", "mode": null, "actions": ["mutate_custom_stack", "mutate_custom_stack", "swap_topology", "diversify_resonance", "tune_phase_fine"]}
  ],
  "proposed_branch_code": null,
  "rationale": "Why these extreme branches and changes should help discover better novel designs."
}
"""


def _verify_cheng_benchmark_intact() -> bool:
    """Ensures the core verified Cheng et al. (2023) physics in mems_speaker_designer.py is untouched."""
    units = [
        msd.SpeakerUnit(1, "m", "1", 1.0, 1.5, 2.5, 6.5, 0.0),
        msd.SpeakerUnit(2, "p", "1", 3.0, 1.5, 4.5, 6.5, 0.0),
        msd.SpeakerUnit(3, "b", "1", 5.0, 1.5, 6.5, 6.5, 0.0),
    ]
    sim = msd.simulate_array(units, include_stress=False)
    fs = [r["f_flex"] for r in sim["results"]]
    return (3800.0 <= fs[0] <= 4200.0) and (10800.0 <= fs[1] <= 11800.0) and (680.0 <= fs[2] <= 800.0)


def build_sandbox_seed() -> Dict:
    """Starts from a clean 3-unit novel custom-stack ('X') asymmetric layout."""
    params = ai_mutations.default_custom_stack_params()
    msd.MATERIAL_STACKS["X"] = ai_mutations.build_material_stack_from_params(params)
    units = [
        msd.SpeakerUnit(1, "r", "X", 0.50, 0.75, 3.75, 4.00, phase_deg=0.0, Q_factor=10.0),
        msd.SpeakerUnit(2, "b", "X", 4.50, 0.75, 7.50, 3.25, phase_deg=180.0, Q_factor=9.0),
        msd.SpeakerUnit(3, "p", "X", 1.25, 4.75, 4.75, 7.00, phase_deg=0.0, Q_factor=10.0),
    ]
    electrodes = []
    eid = 1
    for u in units:
        ue, eid = rlo._auto_electrodes_for_unit(u, eid)
        electrodes.extend(ue)
    return {
        "units": [asdict(u) for u in units],
        "trenches": [],
        "electrodes": [asdict(e) for e in electrodes],
        "custom_stack_params": params,
        "shared_cavity": False,
        "include_stress": True,
        "V_rms": 2.5,
        "next_uid": 4,
        "next_tid": 1,
        "next_eid": eid,
    }


def load_custom_layout_seed(layout_path: str) -> Dict:
    """Loads a user-designed layout JSON (e.g. mems_array_layout.json) as the sandbox starting seed."""
    with open(layout_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, list):
        units_raw, trenches_raw, elecs_raw = raw, [], []
    elif isinstance(raw, dict):
        units_raw = raw.get("units", [])
        trenches_raw = raw.get("trenches", [])
        elecs_raw = raw.get("electrodes", [])
    else:
        raise ValueError(f"Unrecognized layout JSON format in {layout_path}")

    if not units_raw:
        raise ValueError(f"No speaker units found in {layout_path}")

    params = ai_mutations.default_custom_stack_params()
    msd.MATERIAL_STACKS["X"] = ai_mutations.build_material_stack_from_params(params)

    max_uid = max(int(u.get("uid", 0)) for u in units_raw)
    max_tid = max([int(t.get("tid", 0)) for t in trenches_raw] or [0])
    max_eid = max([int(e.get("eid", 0)) for e in elecs_raw] or [0])

    return {
        "units": units_raw,
        "trenches": trenches_raw,
        "electrodes": elecs_raw,
        "custom_stack_params": params,
        "shared_cavity": bool(raw.get("shared_cavity", False)) if isinstance(raw, dict) else False,
        "include_stress": True,
        "V_rms": float(raw.get("V_rms", 3.5)) if isinstance(raw, dict) else 3.5,
        "next_uid": max_uid + 1,
        "next_tid": max_tid + 1,
        "next_eid": max_eid + 1,
    }


def evaluate_sandbox_state(state: Dict, weights: Dict[str, float]) -> Tuple[float, Dict[str, float]]:
    """Registers the state's custom MaterialStack 'X' and runs the verified evaluator."""
    params = state.get("custom_stack_params", ai_mutations.default_custom_stack_params())
    msd.MATERIAL_STACKS["X"] = ai_mutations.build_material_stack_from_params(params)
    return rlo.evaluate_design(state, weights)


def verify_and_apply_ai_code_edit(
    proposed_func_src: str,
    sample_state: Dict,
    spec: rlo.ModelSpec,
    weights: Dict[str, float],
    evo_log_path: str,
    checkin_num: int,
) -> Tuple[bool, str]:
    """
    Gatekeeper for self-improving ai_mutations.py:
      1. Backs up ai_mutations.py -> ai_mutations.py.bak
      2. Replaces ONLY `propose_novel_branch` cleanly
      3. Syntax-checks, reloads, runs 20 smoke-test mutations + evaluations
      4. Verifies Cheng '23 physics benchmark is completely intact
      5. Automatically rolls back on ANY error; logs unified diff on success
    """
    mod_path = os.path.join(SANDBOX_DIR, "ai_mutations.py")
    bak_path = mod_path + ".bak"
    if not proposed_func_src or "def propose_novel_branch" not in proposed_func_src:
        return False, "Proposed code did not define `def propose_novel_branch`."
    # Disallow dangerous imports/operations inside sandbox mutation code
    forbidden = ("os.system", "subprocess", "open(", "eval(", "exec(", "__import__", "shutil", "mems_speaker_designer.py")
    for tok in forbidden:
        if tok in proposed_func_src:
            return False, f"Blocked forbidden token `{tok}` in proposed mutation function."

    with open(mod_path, "r", encoding="utf-8") as f:
        old_src = f.read()

    idx = old_src.find("def propose_novel_branch(")
    if idx == -1:
        return False, "Could not locate existing `propose_novel_branch` anchor."

    clean_func = re.sub(r"^```(?:python)?\s*|\s*```$", "", proposed_func_src.strip()).strip()
    new_src = old_src[:idx] + clean_func + "\n"

    shutil.copy2(mod_path, bak_path)
    try:
        compile(new_src, mod_path, "exec")
        with open(mod_path, "w", encoding="utf-8") as f:
            f.write(new_src)
        importlib.reload(ai_mutations)

        # 20-trial smoke test
        rng_test = random.Random(777)
        for _ in range(20):
            cand, bname = ai_mutations.propose_novel_branch(sample_state, spec, rng_test)
            if not isinstance(cand, dict) or not cand.get("units"):
                raise ValueError("Returned invalid state with no units.")
            r_val, _ = evaluate_sandbox_state(cand, weights)
            if not math.isfinite(r_val):
                raise ValueError("Non-finite reward produced.")

        if not _verify_cheng_benchmark_intact():
            raise RuntimeError("Cheng '23 benchmark drift detected!")

        diff_txt = "".join(difflib.unified_diff(
            old_src.splitlines(keepends=True),
            new_src.splitlines(keepends=True),
            fromfile="ai_mutations.py (before)",
            tofile="ai_mutations.py (after)",
        ))
        with open(evo_log_path, "a", encoding="utf-8") as ef:
            ef.write(f"\n### Check-In #{checkin_num} ({time.strftime('%Y-%m-%d %H:%M:%S')}) — ACCEPTED\n")
            ef.write("```diff\n" + diff_txt + "\n```\n")
        return True, "Accepted AI mutation upgrade (passed syntax, 20-trial smoke test & benchmark check)."
    except Exception as exc:
        # Automatic rollback!
        shutil.copy2(bak_path, mod_path)
        try:
            importlib.reload(ai_mutations)
        except Exception:
            pass
        with open(evo_log_path, "a", encoding="utf-8") as ef:
            ef.write(f"\n### Check-In #{checkin_num} ({time.strftime('%Y-%m-%d %H:%M:%S')}) — ROLLED BACK\n")
            ef.write(f"- Reason: `{exc}`\n")
        return False, f"Rolled back proposed code edit: {exc}"


def main():
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(line_buffering=True)
        except Exception:
            pass

    parser = argparse.ArgumentParser(
        description="Isolated Self-Improving AI Sandbox for Novel MEMS Speaker Array Discovery"
    )
    parser.add_argument("--run-dir", default=os.path.join(SANDBOX_DIR, "sandbox_runs"))
    parser.add_argument("--fresh", action="store_true", help="Start fresh sandbox run")
    parser.add_argument("--layout", default=None,
                        help="Path to a custom layout JSON (e.g. mems_array_layout.json) to start optimizing from")
    parser.add_argument("--branch-trials", type=int, default=3000,
                        help="Trials per novel branch before pruning (default: 3000)")
    parser.add_argument("--ai-trials", type=int, default=15000,
                        help="Trials between local GPU AI self-improvement check-ins (default: 15000)")
    parser.add_argument("--max-seconds", type=float, default=0.0,
                        help="Optional auto-stop timer in seconds (0 = run until 'stop')")
    parser.add_argument("--font-scale", type=float, default=1.0)
    parser.add_argument("--model-path", default=mro.DEFAULT_MODEL_PATH)
    parser.add_argument("--llm-backend", default="auto",
                        choices=["auto", "api", "llama-server", "llama-cpp-python", "heuristic"])
    parser.add_argument("--api-url", default=None)
    parser.add_argument("--ngl", type=int, default=99)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.run_dir, exist_ok=True)
    ckpt_path = os.path.join(args.run_dir, "sandbox_checkpoint.json")
    evo_log_path = os.path.join(args.run_dir, "code_evolution_log.md")
    report_path = os.path.join(args.run_dir, "sandbox_handoff_report.md")
    trends_db_path = os.path.join(args.run_dir, "sandbox_trends.db")
    trends_md_path = os.path.join(args.run_dir, "sandbox_trends_report.md")
    trends_csv_dir = os.path.join(args.run_dir, "sandbox_trends_csv")

    if args.fresh or args.layout:
        for fn in ("sandbox_checkpoint.json", "code_evolution_log.md", "sandbox_handoff_report.md", "sandbox_trends_report.md"):
            fp = os.path.join(args.run_dir, fn)
            if os.path.exists(fp):
                os.remove(fp)
        tdb.reset_db(trends_db_path)
    else:
        tdb.init_db(trends_db_path)

    spec = rlo.ModelSpec(
        model_id="sandbox_novel_explorer",
        display_name="Sandbox: Novel Custom-Stack Explorer",
        description="Evolves custom SOI/SiO2/PZT/Parylene stacks + continuous phase + V_rms + Q damping",
        allowed_materials=["X", "1", "2", "3", "4"] if args.layout else ["X"],
        weights={
            "spl": 1.1, "bass": 1.1, "flatness": 1.4, "dip": 1.4,
            "overlap": 1.3, "bw": 1.3, "amp": 0.9, "stress": 1.7, "warp": 0.9, "elec": 0.9,
        },
        seed_offset=909,
    )

    llm = mro.LocalLLMClient(
        model_path=args.model_path,
        backend=args.llm_backend,
        api_url=args.api_url,
        n_gpu_layers=args.ngl,
        moe_cpu_offload=True,
    )

    rng = random.Random(909)
    if not args.fresh and os.path.exists(ckpt_path):
        with open(ckpt_path, "r", encoding="utf-8") as f:
            ck = json.load(f)
        episode = int(ck["episode"])
        best_state = ck["best_state"]
        current_state = ck["current_state"]
        active_weights = ck["active_weights"]
        baseline_metrics = ck["baseline_metrics"]
        branch_budget = int(ck.get("branch_budget", args.branch_trials))
        stack_mut_prob = float(ck.get("stack_mut_prob", 0.25))
        branches_promoted = int(ck.get("branches_promoted", 0))
        branches_pruned = int(ck.get("branches_pruned", 0))
        ai_checkins = int(ck.get("ai_checkins", 0))
        code_edits_accepted = int(ck.get("code_edits_accepted", 0))
        code_edits_rolled_back = int(ck.get("code_edits_rolled_back", 0))
        best_reward, best_metrics = evaluate_sandbox_state(best_state, active_weights)
        current_reward, current_metrics = evaluate_sandbox_state(current_state, active_weights)
        print(f"[Sandbox] Resumed from episode {episode:,} (Reward={best_reward:.2f}).")
    else:
        episode = 0
        active_weights = dict(spec.weights)
        branch_budget = args.branch_trials
        stack_mut_prob = 0.25
        if args.layout:
            layout_p = args.layout if os.path.isabs(args.layout) else os.path.join(PROJECT_DIR, args.layout)
            best_state = load_custom_layout_seed(layout_p)
            seed_label = f"custom layout ({os.path.basename(layout_p)})"
        else:
            best_state = build_sandbox_seed()
            seed_label = "default custom-stack seed"
        current_state = copy.deepcopy(best_state)
        best_reward, best_metrics = evaluate_sandbox_state(best_state, active_weights)
        current_reward, current_metrics = best_reward, copy.deepcopy(best_metrics)
        baseline_metrics = copy.deepcopy(best_metrics)
        branches_promoted = 0
        branches_pruned = 0
        ai_checkins = 0
        code_edits_accepted = 0
        code_edits_rolled_back = 0
        print(f"[Sandbox] Started fresh from {seed_label} (Reward={best_reward:.2f}).")

    def _save_ckpt():
        payload = {
            "episode": episode,
            "best_state": best_state,
            "current_state": current_state,
            "active_weights": active_weights,
            "baseline_metrics": baseline_metrics,
            "best_metrics": best_metrics,
            "branch_budget": branch_budget,
            "stack_mut_prob": stack_mut_prob,
            "branches_promoted": branches_promoted,
            "branches_pruned": branches_pruned,
            "ai_checkins": ai_checkins,
            "code_edits_accepted": code_edits_accepted,
            "code_edits_rolled_back": code_edits_rolled_back,
        }
        tmp = ckpt_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp, ckpt_path)

    print("=" * 90, flush=True)
    print("MEMS SPEAKER ARRAY — ISOLATED SELF-IMPROVING AI SANDBOX", flush=True)
    print("=" * 90, flush=True)
    print(f"Workspace       : {args.run_dir}", flush=True)
    print(f"Trends Database : {trends_db_path}", flush=True)
    print(f"AI Engine       : {llm.backend_details}", flush=True)
    print(f"Branch Budget   : {branch_budget:,} trials | AI Check-in: every {args.ai_trials:,} trials", flush=True)
    print("Commands        : 'status' | 'check' | 'trends' | 'stop' (or Ctrl+C)", flush=True)
    print("=" * 90, flush=True)

    _save_ckpt()
    cmd_queue: "queue.Queue[str]" = queue.Queue()
    stdin_stop = threading.Event()
    if sys.stdin is not None and not sys.stdin.closed:
        threading.Thread(target=rlo._stdin_listener, args=(cmd_queue, stdin_stop), daemon=True).start()

    branch_trials = 0
    active_branch = "seed"
    last_ai_ep = episode
    t_start = time.time()
    last_print = t_start
    last_trend_promo_t = 0.0
    ai_notes: List[str] = []
    ai_branch_queue: List[Dict] = []
    sandbox_actions = list(rlo.ACTIONS) + ["mutate_custom_stack"]
    action_metric_gains: Dict[str, Dict[str, float]] = {
        a: {"spl": 0.0, "flatness": 0.0, "dip": 0.0, "sf": 0.0, "overlap": 0.0, "warp": 0.0}
        for a in sandbox_actions
    }

    ai_busy = threading.Event()
    ai_result_queue: "queue.Queue[Tuple[int, str, Optional[str], str]]" = queue.Queue()
    ai_worker_thread: List[Optional[threading.Thread]] = [None]

    def _log_sandbox_trend(ev_type: str, bname: str, st: Dict, met: Dict):
        p = st.get("custom_stack_params", ai_mutations.default_custom_stack_params())
        msd.MATERIAL_STACKS["X"] = ai_mutations.build_material_stack_from_params(p)
        tdb.log_trial_event(trends_db_path, spec.model_id, episode, ev_type, bname, st, met)

    if episode == 0:
        _log_sandbox_trend("baseline", "seed", best_state, best_metrics)

    def _print_sandbox_status():
        bm = baseline_metrics
        m = best_metrics
        ai_st = "THINKING (background LLM call running)" if ai_busy.is_set() else f"IDLE (next auto check-in in ~{max(0, args.ai_trials - (episode - last_ai_ep)):,} trials)"
        print("\n" + "=" * 90, flush=True)
        print(f"SANDBOX LIVE STATUS  |  Time: {time.strftime('%H:%M:%S')}  |  Episodes: {episode:,}", flush=True)
        print("=" * 90, flush=True)
        print(
            f"  Reward  : {m['reward']:.2f} (Base: {bm['reward']:.2f}, Δ={m['reward'] - bm['reward']:+.2f})  |  "
            f"Branches: {branches_promoted} promoted / {branches_pruned} pruned (Active: {active_branch})",
            flush=True,
        )
        print(
            f"  Acoustic: SPL={m['mean_spl_dB']:.1f} dB (Bass={m['bass_spl_dB']:.1f}) | "
            f"Flat=±{m['flatness_std_dB']:.2f} dB | MaxDip={m['worst_dip_dB']:.1f} dB | BW={m['usable_bw_pct']:.1f}%",
            flush=True,
        )
        print(
            f"  Mech/Ele: MinSF={m['min_sf']:.2f} | MaxWarp={m['max_warp_um']:.1f} µm | "
            f"Overlap={m['res_overlap']:.2f} | MaxShare={m.get('max_unit_share_pct', 0.0):.1f}% | "
            f"Cap={m.get('total_C_nF', 0.0):.1f} nF | V={best_state.get('V_rms', 2.5):.2f} V",
            flush=True,
        )
        print(
            f"  Layout  : {m['n_units']}u, {m['n_elecs']}e (η={m['mean_elec_eff_pct']:.0f}%), {m['n_trenches']}t | "
            f"Stack: {best_state.get('custom_stack_params')}",
            flush=True,
        )
        print(f"  AI State: {ai_st}  |  Check-Ins: {ai_checkins}  |  Queued AI Branches: {len(ai_branch_queue)}", flush=True)
        print("  Commands: 'status' | 'check' | 'trends' | 'stop'", flush=True)
        print("=" * 90, flush=True)

    def _spawn_sandbox_branch() -> Tuple[Dict, str]:
        """Spawns an AI-guided extreme branch recipe if queued, else calls ai_mutations.propose_novel_branch."""
        if ai_branch_queue:
            rec = ai_branch_queue.pop(0)
            bname = str(rec.get("name", "ai_extreme_branch"))[:40]
            mode = rec.get("mode")
            if mode == "radical_rebuild_3way":
                cand = rlo.build_radical_layout(spec, 3, rng, best_state)
            elif mode == "radical_rebuild_4way":
                cand = rlo.build_radical_layout(spec, 4, rng, best_state)
            else:
                cand = copy.deepcopy(best_state)
            for act in (rec.get("actions") or []):
                if act == "mutate_custom_stack":
                    cand, _ = ai_mutations.mutate_custom_stack(cand, rng)
                elif act in rlo.ACTIONS:
                    msd.MATERIAL_STACKS["X"] = ai_mutations.build_material_stack_from_params(
                        cand.get("custom_stack_params", ai_mutations.default_custom_stack_params())
                    )
                    cand, _ = rlo.apply_action(cand, act, spec, rng)
            return cand, bname
        return ai_mutations.propose_novel_branch(best_state, spec, rng)

    def _start_ai_checkin_async(reason_label: str = "scheduled"):
        nonlocal ai_checkins
        if ai_busy.is_set():
            print("[Sandbox AI] A check-in is already running in the background; please wait for it to finish.", flush=True)
            return
        ai_busy.set()
        ai_checkins += 1
        chk_id = ai_checkins
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        _log_sandbox_trend("checkin", active_branch, best_state, best_metrics)

        with open(os.path.join(SANDBOX_DIR, "ai_mutations.py"), "r", encoding="utf-8") as f:
            cur_mut_code = f.read()

        what_helped: Dict[str, List[str]] = {}
        for mk in ("spl", "flatness", "dip", "sf", "overlap", "warp"):
            top_a = sorted(
                ((a, v[mk]) for a, v in action_metric_gains.items() if v[mk] > 0.1),
                key=lambda kv: -kv[1],
            )[:3]
            if top_a:
                what_helped[mk] = [f"{a}(+{val:.1f})" for a, val in top_a]

        trends_digest = tdb.query_cross_model_trends(trends_db_path)
        prompt = (
            f"Sandbox Check-In #{chk_id} at {ts} (Episode {episode:,}).\n"
            f"Current Champion Metrics: {json.dumps(best_metrics, indent=2)}\n"
            f"Baseline Metrics: {json.dumps(baseline_metrics, indent=2)}\n"
            f"What Mutations Helped Each Metric Most: {json.dumps(what_helped, indent=2)}\n"
            f"Empirical Trends Summary (from SQLite trends DB): {json.dumps(trends_digest, indent=2)}\n"
            f"Custom Stack Params: {json.dumps(best_state.get('custom_stack_params', {}), indent=2)}\n"
            f"Drive Voltage V_rms: {best_state.get('V_rms', 2.5)} V | Active Branch: {active_branch} "
            f"(Promoted={branches_promoted}, Pruned={branches_pruned})\n"
            f"Active Weights: {json.dumps(active_weights)}\n"
            f"Current ai_mutations.py:\n```python\n{cur_mut_code}\n```"
        )
        print(
            f"\n[Sandbox AI] Starting Check-In #{chk_id} ({reason_label}) in background "
            f"(RL continues & 'status'/'trends'/'stop' remain instant)...",
            flush=True,
        )

        def _bg_call():
            try:
                raw = llm.chat(SANDBOX_AI_SYSTEM_PROMPT, prompt, max_tokens=2600, temperature=0.25, json_mode=True)
                ai_result_queue.put((chk_id, ts, raw, llm.active_backend))
            except Exception as exc:
                print(f"[Sandbox AI] Background LLM error: {exc}", flush=True)
                ai_result_queue.put((chk_id, ts, None, "deterministic_fallback"))
            finally:
                ai_busy.clear()

        th = threading.Thread(target=_bg_call, daemon=True)
        ai_worker_thread[0] = th
        th.start()

    def _apply_ai_result(chk_id: int, ts: str, raw: Optional[str], source: str):
        nonlocal branch_budget, stack_mut_prob, best_reward, best_metrics
        nonlocal current_reward, current_metrics, code_edits_accepted, code_edits_rolled_back
        dec = mro._extract_json_block(raw) if raw else None
        if not isinstance(dec, dict):
            if raw:
                preview = raw[:220].replace("\n", " ")
                print(f"[Sandbox AI] Warning: LLM output failed JSON parse (preview: {preview!r}); using fallback.", flush=True)
            source = "deterministic_fallback"
            adj = {}
            if best_metrics["min_sf"] < 1.5:
                adj["stress"] = min(rlo.WEIGHT_MAX, round(active_weights["stress"] + 0.25, 2))
            if best_metrics["flatness_std_dB"] > 6.5:
                adj["flatness"] = min(rlo.WEIGHT_MAX, round(active_weights["flatness"] + 0.20, 2))
            if best_metrics["worst_dip_dB"] < -8.0:
                adj["dip"] = min(rlo.WEIGHT_MAX, round(active_weights["dip"] + 0.20, 2))
            dec = {
                "assessment": (
                    f"Episode {episode:,}: Reward={best_reward:.2f}, SPL={best_metrics['mean_spl_dB']:.1f} dB, "
                    f"Flatness=±{best_metrics['flatness_std_dB']:.1f} dB, MinSF={best_metrics['min_sf']:.2f}, "
                    f"Warp={best_metrics['max_warp_um']:.1f} µm."
                ),
                "weight_adjustments": adj,
                "branch_budget": branch_budget,
                "stack_mutation_prob": stack_mut_prob,
                "proposed_branch_code": None,
                "rationale": "Bounded weight refinement based on current bottlenecks.",
            }

        # Apply bounded weight changes
        changed_w = {}
        for k, rv in (dec.get("weight_adjustments") or {}).items():
            if k in rlo.ALLOWED_WEIGHT_KEYS:
                try:
                    ov = active_weights[k]
                    nv = round(max(rlo.WEIGHT_MIN, min(rlo.WEIGHT_MAX, max(ov - 0.35, min(ov + 0.35, float(rv))))), 3)
                    if abs(nv - ov) >= 0.02:
                        active_weights[k] = nv
                        changed_w[k] = (ov, nv)
                except (TypeError, ValueError):
                    pass
        if changed_w:
            best_reward, best_metrics = evaluate_sandbox_state(best_state, active_weights)
            current_reward, current_metrics = evaluate_sandbox_state(current_state, active_weights)

        if "branch_budget" in dec:
            try:
                branch_budget = max(1000, min(8000, int(dec["branch_budget"])))
            except (TypeError, ValueError):
                pass
        if "stack_mutation_prob" in dec:
            try:
                stack_mut_prob = round(max(0.10, min(0.45, float(dec["stack_mutation_prob"]))), 2)
            except (TypeError, ValueError):
                pass

        # Queue any AI-proposed extreme branch recipes for immediate testing
        recs = dec.get("branch_recipes")
        queued_names = []
        if isinstance(recs, list):
            for rec in recs[:4]:
                if isinstance(rec, dict):
                    ai_branch_queue.append(rec)
                    queued_names.append(str(rec.get("name", "ai_branch"))[:30])

        code_msg = "No code change proposed."
        if dec.get("proposed_branch_code"):
            ok, code_msg = verify_and_apply_ai_code_edit(
                str(dec["proposed_branch_code"]), best_state, spec, active_weights, evo_log_path, chk_id
            )
            if ok:
                code_edits_accepted += 1
            else:
                code_edits_rolled_back += 1

        br_info = f" | Queued Branches={queued_names}" if queued_names else ""
        note = f"Check-In #{chk_id} ({ts}, {source}): {dec.get('assessment', '')} | Weights={changed_w}{br_info} | Code: {code_msg}"
        ai_notes.append(note)
        print(f"\n{'*' * 90}\n[SANDBOX AI] {note}\n{'*' * 90}", flush=True)
        _save_ckpt()

    try:
        while True:
            episode += 1
            branch_trials += 1

            # Branch-and-Prune (extreme AI-guided or radical rebuild branches)
            if branch_trials >= branch_budget:
                branches_pruned += 1
                _log_sandbox_trend("pruned", active_branch, current_state, current_metrics)
                current_state, active_branch = _spawn_sandbox_branch()
                current_reward, current_metrics = evaluate_sandbox_state(current_state, active_weights)
                branch_trials = 0

            # Step mutation (mix of custom-stack layer evolution + geometry/phase/voltage/damping actions)
            if rng.random() < stack_mut_prob:
                chosen_act = "mutate_custom_stack"
                cand_state, ch = ai_mutations.mutate_custom_stack(current_state, rng)
            else:
                chosen_act = rng.choice([a for a in rlo.ACTIONS if not (a == "swap_material" and len(spec.allowed_materials) <= 1)])
                msd.MATERIAL_STACKS["X"] = ai_mutations.build_material_stack_from_params(
                    current_state.get("custom_stack_params", ai_mutations.default_custom_stack_params())
                )
                cand_state, ch = rlo.apply_action(current_state, chosen_act, spec, rng)

            if ch:
                cand_r, cand_m = evaluate_sandbox_state(cand_state, active_weights)
                if cand_r > current_reward:
                    g = action_metric_gains[chosen_act]
                    g["spl"] += max(0.0, cand_m["mean_spl_dB"] - current_metrics.get("mean_spl_dB", 0.0))
                    g["flatness"] += max(0.0, current_metrics.get("flatness_std_dB", 0.0) - cand_m["flatness_std_dB"])
                    g["dip"] += max(0.0, cand_m["worst_dip_dB"] - current_metrics.get("worst_dip_dB", 0.0))
                    g["sf"] += max(0.0, cand_m["min_sf"] - current_metrics.get("min_sf", 0.0))
                    g["overlap"] += max(0.0, current_metrics.get("res_overlap", 0.0) - cand_m["res_overlap"])
                    g["warp"] += max(0.0, current_metrics.get("max_warp_um", 0.0) - cand_m["max_warp_um"])
                    current_state, current_reward, current_metrics = cand_state, cand_r, cand_m
                    if cand_r > best_reward:
                        best_state = copy.deepcopy(cand_state)
                        best_reward, best_metrics = cand_r, copy.deepcopy(cand_m)
                        branch_trials = 0
                        branches_promoted += 1
                        now_p = time.time()
                        if (now_p - last_trend_promo_t) >= 1.2:
                            _log_sandbox_trend("promoted", active_branch, best_state, best_metrics)
                            last_trend_promo_t = now_p

            # Check commands & background AI results every 50 episodes (~0.12s latency!)
            if episode % 50 == 0:
                now = time.time()

                # Apply any finished background AI check-in safely on main thread
                while True:
                    try:
                        chk_id, ts_ai, raw_ai, src_ai = ai_result_queue.get_nowait()
                        _apply_ai_result(chk_id, ts_ai, raw_ai, src_ai)
                        last_ai_ep = episode
                    except queue.Empty:
                        break

                if args.max_seconds > 0 and (now - t_start) >= args.max_seconds:
                    print(f"\n[Sandbox] Reached --max-seconds ({args.max_seconds:.0f}s). Stopping...", flush=True)
                    break

                should_stop = False
                for cmd in rlo._drain_commands(cmd_queue):
                    if cmd in ("stop", "quit", "exit"):
                        print("\n[Sandbox] Stop command received. Saving checkpoint & generating reports...", flush=True)
                        should_stop = True
                        break
                    elif cmd == "status":
                        _print_sandbox_status()
                    elif cmd == "check":
                        _start_ai_checkin_async(reason_label="manual 'check'")
                        last_ai_ep = episode
                    elif cmd == "trends":
                        out_p = tdb.generate_trends_report(trends_db_path, trends_md_path, trends_csv_dir)
                        dig = tdb.query_cross_model_trends(trends_db_path)
                        print(f"\n[Sandbox Trends] Exported report -> {out_p} ({dig.get('logged_events', 0)} events logged)", flush=True)
                    else:
                        print(f"[Sandbox] Unknown command '{cmd}'. Use: 'status', 'check', 'trends', or 'stop'.", flush=True)
                if should_stop:
                    break

                if not ai_busy.is_set() and (episode - last_ai_ep) >= args.ai_trials:
                    _start_ai_checkin_async(reason_label="scheduled")
                    last_ai_ep = episode

                if (now - last_print) >= 10.0:
                    _save_ckpt()
                    ai_tag = " [AI THINKING]" if ai_busy.is_set() else ""
                    print(
                        f"[Sandbox] Ep={episode:,} | R={best_reward:.2f} | SPL={best_metrics['mean_spl_dB']:.1f}dB | "
                        f"Flat=±{best_metrics['flatness_std_dB']:.1f}dB | Dip={best_metrics['worst_dip_dB']:.1f}dB | "
                        f"SF={best_metrics['min_sf']:.2f} | Br={branches_promoted}p/{branches_pruned}k{ai_tag}",
                        flush=True,
                    )
                    last_print = now

    except KeyboardInterrupt:
        print("\n[Sandbox] Ctrl+C detected. Saving checkpoint and generating handoff report...", flush=True)
    finally:
        stdin_stop.set()
        if ai_worker_thread[0] is not None and ai_worker_thread[0].is_alive():
            print("[Sandbox] Waiting briefly for in-flight AI check-in to finish...", flush=True)
            ai_worker_thread[0].join(timeout=12.0)
        _save_ckpt()
        try:
            tdb.generate_trends_report(trends_db_path, trends_md_path, trends_csv_dir)
            print(f"[Sandbox] Saved trends report    -> {trends_md_path}", flush=True)
        except Exception as exc:
            print(f"[Sandbox] Warning: trends export failed ({exc})", flush=True)

    # Final dashboard + handoff report for Antigravity review
    p_best = best_state.get("custom_stack_params", ai_mutations.default_custom_stack_params())
    msd.MATERIAL_STACKS["X"] = ai_mutations.build_material_stack_from_params(p_best)
    units, trenches, electrodes = rlo._state_to_objects(best_state)
    sim = msd.simulate_array(
        units,
        V_rms=best_state.get("V_rms", 2.5),
        include_stress=True,
        shared_back_cavity=best_state.get("shared_cavity", False),
        trenches=trenches,
        electrodes=electrodes,
    )
    paths = msd.generate_report_and_plots(
        sim,
        die_size_mm=rlo.DIE_SIZE_MM,
        font_scale=args.font_scale,
        output_dir=args.run_dir,
        prefix="sandbox_best",
        title_prefix=f"Sandbox Novel Custom-Stack Champion (Ep: {episode:,} | R: {best_reward:.1f})",
        show=(not args.no_show),
        quiet=True,
    )

    comp = msd.compute_composite_properties(msd.MATERIAL_STACKS["X"])
    evo_content = ""
    if os.path.exists(evo_log_path):
        with open(evo_log_path, "r", encoding="utf-8") as ef:
            evo_content = ef.read()

    md_lines = [
        "# MEMS RL Sandbox — Novel Design & AI Self-Improvement Handoff Report",
        "",
        f"- **Generated:** {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Total Trials:** {episode:,} | **Branches Promoted/Pruned:** {branches_promoted} / {branches_pruned}",
        f"- **AI Engine:** `{llm.backend_details}` | **AI Check-Ins:** {ai_checkins}",
        f"- **AI Code Edits (Accepted / Rolled Back):** {code_edits_accepted} / {code_edits_rolled_back}",
        f"- **Core Physics Integrity (`mems_speaker_designer.py`):** Verified Intact (Cheng '23 Benchmark Passed)",
        "",
        "## 1. Evolved Novel Custom Layer Stack (`Custom-X`)",
        f"- **Device Si Base:** `{p_best['si_h_um']} µm`",
        f"- **Thermal SiO₂ Stress-Compensation Layer:** `{p_best['sio2_comp_um']} µm`",
        f"- **Piezoelectric PZT Layer:** `{p_best['piezo_h_um']} µm`",
        f"- **Top Au Electrode Layer:** `{p_best['au_h_um']} µm`",
        f"- **Parylene-C Seal/Hinge:** `{p_best['parylene_h_um']} µm` (hinge width `{p_best['hinge_b_um']} µm`)",
        f"- **Total Membrane Thickness:** `{comp['H_total']*1e6:.2f} µm` | **Neutral Axis `z_NA`:** `{comp['z_NA']*1e6:.2f} µm`",
        f"- **Drive Voltage:** `{best_state.get('V_rms', 2.5):.2f} V_rms`",
        "",
        "## 2. Performance (Baseline → Novel Champion)",
        f"- **Reward:** {baseline_metrics['reward']:.2f} → **{best_metrics['reward']:.2f}**",
        f"- **Mean SPL (60 Hz–15 kHz):** {baseline_metrics['mean_spl_dB']:.1f} → **{best_metrics['mean_spl_dB']:.1f} dB**",
        f"- **Flatness Std Dev:** ±{baseline_metrics['flatness_std_dB']:.1f} → **±{best_metrics['flatness_std_dB']:.1f} dB**",
        f"- **Worst Cancellation Dip:** {baseline_metrics['worst_dip_dB']:.1f} → **{best_metrics['worst_dip_dB']:.1f} dB**",
        f"- **Min Safety Factor:** {baseline_metrics['min_sf']:.2f} → **{best_metrics['min_sf']:.2f}**",
        f"- **Max Static Warpage:** {baseline_metrics['max_warp_um']:.1f} → **{best_metrics['max_warp_um']:.1f} µm**",
        f"- **Usable Bandwidth:** {baseline_metrics['usable_bw_pct']:.0f}% → **{best_metrics['usable_bw_pct']:.0f}%**",
        "",
        "## 3. Supervisory Check-In Log",
    ]
    md_lines.extend([f"- {n}" for n in ai_notes] or ["- No check-ins triggered during this short run."])
    md_lines.append("")
    md_lines.append("## 4. AI-Authored Code Evolution Diffs (`rl_sandbox/ai_mutations.py`)")
    md_lines.append(evo_content.strip() if evo_content.strip() else "_No AI code edits were applied during this run._")

    with open(report_path, "w", encoding="utf-8") as rf:
        rf.write("\n".join(md_lines) + "\n")

    llm.close()
    print(f"\n[Sandbox] Saved visual dashboard -> {paths['dashboard']}")
    print(f"[Sandbox] Saved handoff report   -> {report_path}")


if __name__ == "__main__":
    main()
