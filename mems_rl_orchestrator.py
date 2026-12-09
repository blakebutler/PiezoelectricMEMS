"""
Local GPU AI Orchestrator for MEMS Speaker Array RL Optimization
ECE 542 Final Project — Supervisory Auditor & Bounded Reward-Weight Tuner

Checks in periodically (default: every 15 minutes) on all running RL models under
rl_runs/, inspects their floorplans, unit geometries, electrode layouts, and acoustic/
mechanical metrics, and:
  1. Verifies that evolving designs are physically sensible and justifiable.
  2. Applies strictly bounded, whitelisted reward-weight adjustments via
     rl_runs/<model_id>/weights_override.json (NEVER modifies physics or .py code!).
  3. Logs every check-in to rl_runs/orchestrator_log.jsonl and orchestrator_notes.md.
  4. On stop, generates a comprehensive engineering handoff report at
     rl_runs/orchestrator_final_report.md ready to share for code/reward improvements.

Default local GGUF model:
  Configured via `file_paths.py` (auto-loads gitignored `file_paths_*.py` or `MEMS_LLM_MODEL_PATH`).

Supported GPU backends (auto-detected):
  - OpenAI-compatible local server (--api-url, e.g. llama-server / LM Studio / Ollama)
  - Auto-launched llama.cpp CUDA server (llama-server.exe with RTX 4060 8GB MoE offload)
  - llama-cpp-python (in-process CUDA GPU offload)
  - Deterministic MEMS Engineering Auditor fallback (when no LLM backend is running)
"""

import os
import re
import sys
import glob
import json
import time
import shutil
import argparse
import subprocess
import urllib.request
import urllib.error
from typing import Dict, List, Optional, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import file_paths
import mems_speaker_designer as msd
import mems_rl_optimizer as rlo
import mems_trends_db as tdb


DEFAULT_MODEL_PATH = file_paths.LLM_MODEL_PATH
MAX_WEIGHT_DELTA = 0.35
ALLOWED_KEYS = rlo.ALLOWED_WEIGHT_KEYS
WEIGHT_MIN = rlo.WEIGHT_MIN
WEIGHT_MAX = rlo.WEIGHT_MAX


# ==============================================================================
# 1. STRICT RESPECTFUL SYSTEM PROMPTS (PHYSICS-LOCKED)
# ==============================================================================
CHECKIN_SYSTEM_PROMPT = """You are a respectful, constructive, and rigorous ECE 542 MEMS engineering supervisor overseeing a local Reinforcement Learning (RL) optimizer for piezoelectric MEMS speaker arrays (8x8 mm SOI die, 20 Hz - 20 kHz).

STRICT GUARDRAILS (MUST FOLLOW AT ALL TIMES):
1. Maintain a polite, professional, academic engineering tone.
2. NEVER suggest bypassing, weakening, or editing the underlying MEMS physics equations in mems_speaker_designer.py. All physical laws (stiffness, stress, warpage, acoustic superposition, modal curvature) are fixed ground truth.
3. You may ONLY recommend bounded reward-weight adjustments for these exact whitelisted keys:
   spl, bass, flatness, dip, overlap, bw, amp, stress, warp, elec
   Each weight must stay within [0.5, 2.5], and change by at most +/-0.35 per check-in.
   You may also optionally propose a "branch_hypothesis" (a short list of 2-4 valid RL actions from:
   resize_unit, move_unit, widen_without_f0_shift, swap_topology, flip_phase, tune_phase_fine,
   tune_voltage, tune_damping, diversify_resonance, add_unit, add_symmetric_twin_pair, remove_unit,
   symmetrize_layout, pack_die_template, swap_material, add_void_trench, auto_pattern_unit_elecs)
   to spawn an experimental branch that will be tested and automatically pruned if it does not improve the champion.
4. Inspect each model's floorplan geometry (unit sizes, aspect ratios, resonant frequencies, electrodes, trenches) and metrics (SPL, Flatness Std, Max Dip, Min Safety Factor, Peak Stroke, Warpage, Electrode Efficiency eta). Flag anything physically questionable (e.g. SF < 1.2, high warpage > 60 um, clustered resonances, low eta < 45%, or stagnation).

Respond ONLY with valid JSON matching this schema (no markdown fences, no extra text outside JSON):
{
  "overall_summary": "2-3 sentence respectful engineering assessment of current progress across all models.",
  "models": {
    "<model_id>": {
      "status": "healthy | needs_tuning | stagnated | warning",
      "floorplan_assessment": "1-2 sentences evaluating whether unit arrangement, sizing, electrodes, and trenches make physical sense.",
      "weight_adjustments": {"stress": 1.8},
      "branch_hypothesis": {"name": "optional_short_name", "actions": ["tune_voltage", "diversify_resonance"]},
      "reason": "Brief justification for keeping or adjusting weights."
    }
  },
  "code_suggestions_for_human": [
    "Optional constructive suggestion for human developer to consider later (never auto-applied)."
  ]
}
"""

STAGGERED_CHECKIN_SYSTEM_PROMPT = """You are a respectful, constructive, and rigorous ECE 542 MEMS engineering supervisor overseeing ONE target Reinforcement Learning (RL) model out of 5 parallel MEMS piezoelectric speaker array models (8x8 mm SOI die, 20 Hz - 20 kHz).

STRICT GUARDRAILS (MUST FOLLOW AT ALL TIMES):
1. Maintain a polite, professional, academic engineering tone.
2. NEVER suggest bypassing, weakening, or editing the underlying MEMS physics equations in mems_speaker_designer.py. All physical laws are fixed ground truth.
3. You may ONLY recommend bounded reward-weight adjustments for these exact whitelisted keys:
   spl, bass, flatness, dip, overlap, bw, amp, stress, warp, elec
   Each weight must stay within [0.5, 2.5], and change by at most +/-0.35 per check-in.
4. CROSS-MODEL TREND TRANSFER & EXTREME BRANCHING:
   - You are given the target model's full state PLUS empirical "cross_model_trends" and a compact leaderboard from the other 4 parallel models.
   - Identify winning trends from other models (e.g., which topology/material excels in bass/mid/treble, optimal unit count, safe drive voltage, or avoiding recurring cancelling pairs) and translate them into 2-3 bold, concrete "branch_recipes" for the target model!
   - Each recipe can optionally set "mode": "radical_rebuild_3way", "radical_rebuild_4way", or "radical_rebuild_5way" (to completely rebuild a clean symmetric packed array from scratch) AND/OR a sequence of 3-6 valid RL actions from:
     resize_unit, move_unit, widen_without_f0_shift, swap_topology, flip_phase, tune_phase_fine,
     tune_voltage, tune_damping, diversify_resonance, add_unit, add_symmetric_twin_pair, remove_unit,
     symmetrize_layout, pack_die_template, swap_material, add_void_trench, auto_pattern_unit_elecs.
   - Tip: If die utilization (`area_pct`) is < 55% or `symmetry_pct` is < 70%, use `widen_without_f0_shift`, `add_symmetric_twin_pair`, `symmetrize_layout`, and `pack_die_template` to increase radiating area without shifting beam `f0`!
   - Branches that fail to beat the champion within the branch budget are automatically pruned, so be creative and bold within this model's allowed materials!

Respond ONLY with valid JSON matching this schema (no markdown fences, no extra text outside JSON):
{
  "status": "healthy | needs_tuning | stagnated | warning",
  "floorplan_assessment": "2-3 sentences evaluating unit arrangement, band specialization, electrodes, trenches, and key bottlenecks.",
  "cross_model_insight": "1-2 sentences citing a specific positive trend from the other models or trends DB that can help this model.",
  "weight_adjustments": {"flatness": 1.6},
  "branch_recipes": [
    {"name": "cross_model_3way_rebuild", "mode": "radical_rebuild_3way", "actions": ["tune_voltage", "tune_damping", "tune_phase_fine"]},
    {"name": "band_split_and_phase", "mode": null, "actions": ["swap_topology", "diversify_resonance", "tune_phase_fine", "auto_pattern_unit_elecs"]}
  ],
  "reason": "Brief justification for weight changes and branch recipes.",
  "code_suggestions_for_human": [
    "Optional constructive suggestion for human developer later (never auto-applied)."
  ]
}
"""

FINAL_REPORT_SYSTEM_PROMPT = """You are a respectful, thorough ECE 542 MEMS research advisor writing a final post-run engineering review of a parallel RL MEMS speaker array optimization session.
Your report will be handed directly to another AI coding assistant and the researcher to improve the RL optimizer, constraints, or visualization tools in the next iteration.

STRICT GUARDRAILS:
1. Keep a polite, objective, academic tone throughout.
2. Do NOT suggest cheating or weakening physics models; keep all engineering recommendations physically grounded.
3. Be specific and quantitative—cite actual model IDs, metrics (SPL, Flatness, Max Dip, Min SF, Warpage, Peak Displacement, Electrode Efficiency, Resonance Spacing), and floorplan observations.

Write a well-structured Markdown report with these exact sections:
## 1. Executive Engineering Summary
## 2. Per-Model Floorplan & Performance Critique
## 3. Impact of Supervisory Weight Adjustments
## 4. Prioritized Recommendations for Next Iteration (RL Reward, Constraints & Tooling)
"""


# ==============================================================================
# 2. LOCAL GPU LLM CLIENT (AUTO-DETECTS LLAMA.CPP CUDA / API / LLAMA-CPP-PYTHON)
# ==============================================================================
def _find_llama_server() -> Optional[str]:
    """Searches PATH, WinGet packages, and local ./bin folders for llama-server executable."""
    found = shutil.which("llama-server")
    if found:
        return found
    candidates = [
        os.path.join(SCRIPT_DIR, "bin", "llama-server.exe"),
        os.path.join(SCRIPT_DIR, "bin", "llama", "llama-server.exe"),
        os.path.join(SCRIPT_DIR, "llama.cpp", "llama-server.exe"),
        r"C:\llama.cpp\llama-server.exe",
    ]
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        winget_glob = os.path.join(local_app, "Microsoft", "WinGet", "Packages", "ggml.llamacpp*", "llama-server.exe")
        candidates.extend(glob.glob(winget_glob))
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


def _http_json(url: str, payload: Optional[Dict] = None, timeout: float = 180.0) -> Dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class LocalLLMClient:
    """
    Connects to the user's local GGUF model on GPU via:
      1. Existing OpenAI-compatible local API (--api-url, e.g. LM Studio / Ollama / llama-server)
      2. Auto-spawned llama-server.exe (CUDA GPU + MoE CPU expert offload for 8 GB RTX 4060)
      3. llama-cpp-python in-process CUDA
      4. Graceful deterministic engineering auditor fallback if no LLM runtime is installed yet
    """

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        backend: str = "auto",
        api_url: Optional[str] = None,
        api_model: str = "local-model",
        n_gpu_layers: int = 99,
        ctx_size: int = 8192,
        moe_cpu_offload: bool = True,
        server_port: int = 8089,
    ):
        self.model_path = model_path
        self.requested_backend = backend
        self.api_url = api_url.rstrip("/") if api_url else None
        self.api_model = api_model
        self.n_gpu_layers = n_gpu_layers
        self.ctx_size = ctx_size
        self.moe_cpu_offload = moe_cpu_offload
        self.server_port = server_port

        self.active_backend = "heuristic"
        self.backend_details = ""
        self._server_proc: Optional[subprocess.Popen] = None
        self._llama_py = None

        self._initialize_backend()

    def _probe_api(self, base_url: str) -> Optional[str]:
        """Checks if an OpenAI-compatible server is responding and returns a model id if listed."""
        try:
            res = _http_json(f"{base_url}/models", timeout=2.5)
            models = res.get("data", [])
            if models and isinstance(models[0], dict) and "id" in models[0]:
                return str(models[0]["id"])
            return self.api_model
        except Exception:
            return None

    def _start_llama_server(self, exe_path: str) -> bool:
        if not os.path.exists(self.model_path):
            print(f"[Orchestrator] GGUF model not found at: {self.model_path}")
            return False

        cmd = [
            exe_path,
            "--model", self.model_path,
            "--host", "127.0.0.1",
            "--port", str(self.server_port),
            "--ctx-size", str(self.ctx_size),
            "--n-gpu-layers", str(self.n_gpu_layers),
            "--flash-attn", "auto",
        ]
        # Critical for 30.8 GB MoE (Qwen4-35B-A3B) on 8 GB RTX 4060 Laptop GPU:
        # Keeps attention, shared layers & KV cache on GPU while routing sparse MoE experts via mmap RAM
        if self.moe_cpu_offload:
            cmd.extend(["-ot", ".ffn_.*_exps.=CPU"])

        print(f"[Orchestrator] Launching llama-server on GPU: {os.path.basename(self.model_path)}")
        print(f"[Orchestrator] GPU offload: ngl={self.n_gpu_layers}, moe_cpu_offload={self.moe_cpu_offload}, ctx={self.ctx_size}")
        try:
            self._server_proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        except OSError as exc:
            print(f"[Orchestrator] Failed to launch llama-server: {exc}")
            return False

        # Wait up to 90s for large 30 GB GGUF mmap load to become healthy
        health_url = f"http://127.0.0.1:{self.server_port}/health"
        deadline = time.time() + 90.0
        while time.time() < deadline:
            if self._server_proc.poll() is not None:
                print("[Orchestrator] llama-server exited prematurely (check VRAM/RAM or CUDA build).")
                return False
            try:
                res = _http_json(health_url, timeout=2.0)
                if res.get("status") == "ok":
                    self.api_url = f"http://127.0.0.1:{self.server_port}/v1"
                    self.active_backend = "llama-server"
                    self.backend_details = f"llama-server CUDA GPU ({os.path.basename(self.model_path)})"
                    print(f"[Orchestrator] GPU server ready at {self.api_url}")
                    return True
            except Exception:
                time.sleep(1.0)
        print("[Orchestrator] Timed out waiting for llama-server health check.")
        self.close()
        return False

    def _initialize_backend(self):
        b = self.requested_backend.lower()

        # 1. Explicit or auto-discovered local OpenAI-compatible API
        if b in ("auto", "api"):
            probe_urls = [self.api_url] if self.api_url else [
                f"http://127.0.0.1:{self.server_port}/v1",
                "http://127.0.0.1:8080/v1",
                "http://127.0.0.1:1234/v1",   # LM Studio default
                "http://127.0.0.1:11434/v1",  # Ollama OpenAI endpoint
            ]
            for url in probe_urls:
                if not url:
                    continue
                mid = self._probe_api(url)
                if mid is not None:
                    self.api_url = url
                    self.api_model = mid
                    self.active_backend = "api"
                    self.backend_details = f"Local OpenAI API @ {url} (model={mid})"
                    print(f"[Orchestrator] Connected to {self.backend_details}")
                    return
            if b == "api":
                print("[Orchestrator] Requested --backend api not reachable; falling back to deterministic auditor.")
                self.backend_details = "Deterministic Engineering Auditor (API unreachable)"
                return

        # 2. Auto-spawn llama-server.exe if installed
        if b in ("auto", "llama-server"):
            exe = _find_llama_server()
            if exe and self._start_llama_server(exe):
                return
            if b == "llama-server":
                print("[Orchestrator] llama-server.exe not found on PATH or ./bin/; falling back to deterministic auditor.")
                self.backend_details = "Deterministic Engineering Auditor (llama-server not installed)"
                return

        # 3. Try llama-cpp-python in-process GPU
        if b in ("auto", "llama-cpp-python"):
            try:
                from llama_cpp import Llama  # type: ignore
                if os.path.exists(self.model_path):
                    print(f"[Orchestrator] Loading {os.path.basename(self.model_path)} via llama-cpp-python (GPU)...")
                    # Conservative GPU layer offload if 30GB model on 8GB GPU
                    ngl = min(self.n_gpu_layers, 18) if self.moe_cpu_offload else self.n_gpu_layers
                    self._llama_py = Llama(
                        model_path=self.model_path,
                        n_gpu_layers=ngl,
                        n_ctx=self.ctx_size,
                        verbose=False,
                    )
                    self.active_backend = "llama-cpp-python"
                    self.backend_details = f"llama-cpp-python GPU (ngl={ngl}, {os.path.basename(self.model_path)})"
                    return
            except Exception as exc:
                if b == "llama-cpp-python":
                    print(f"[Orchestrator] llama-cpp-python unavailable ({exc}); falling back to deterministic auditor.")

        # 4. Safe fallback
        self.active_backend = "heuristic"
        self.backend_details = (
            "Deterministic MEMS Engineering Auditor "
            "(install llama.cpp CUDA or start LM Studio with Qwen4-35B-A3B to enable local LLM)"
        )
        print(f"[Orchestrator] Using {self.backend_details}")

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 2400,
        temperature: float = 0.25,
        json_mode: bool = False,
    ) -> Optional[str]:
        """Queries the active local GPU LLM and returns response text (or None if heuristic fallback)."""
        if self.active_backend in ("api", "llama-server") and self.api_url:
            payload = {
                "model": self.api_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": temperature,
                "max_tokens": max_tokens,
                # Disable lengthy <think> chains on Qwen3/4 reasoning models so JSON never truncates
                "chat_template_kwargs": {"enable_thinking": False},
            }
            if json_mode:
                payload["response_format"] = {"type": "json_object"}
            try:
                # Auto-recover llama-server overnight if the child process exited unexpectedly
                if self.active_backend == "llama-server" and self._server_proc is not None and self._server_proc.poll() is not None:
                    print("[Orchestrator] Local llama-server stopped unexpectedly; attempting auto-restart...", flush=True)
                    exe = _find_llama_server()
                    if exe:
                        self._start_llama_server(exe)
                res = _http_json(f"{self.api_url}/chat/completions", payload=payload, timeout=240.0)
                return str(res["choices"][0]["message"]["content"]).strip()
            except urllib.error.HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")[:260]
                except Exception:
                    pass
                print(f"[Orchestrator] LLM HTTP {exc.code} ({err_body}); using deterministic auditor for this check-in.", flush=True)
                return None
            except Exception as exc:
                print(f"[Orchestrator] LLM API call failed ({exc}); using deterministic auditor for this check-in.", flush=True)
                return None

        if self.active_backend == "llama-cpp-python" and self._llama_py is not None:
            try:
                res = self._llama_py.create_chat_completion(
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                return str(res["choices"][0]["message"]["content"]).strip()
            except Exception as exc:
                print(f"[Orchestrator] llama-cpp-python call failed ({exc}); using deterministic auditor.")
                return None

        return None

    def close(self):
        if self._server_proc is not None:
            try:
                self._server_proc.terminate()
                self._server_proc.wait(timeout=5.0)
            except Exception:
                try:
                    self._server_proc.kill()
                except Exception:
                    pass
            self._server_proc = None
        self._llama_py = None


# ==============================================================================
# 3. SNAPSHOT BUILDER, GUARDRAIL VALIDATOR & DETERMINISTIC FALLBACK AUDITOR
# ==============================================================================
def build_models_audit_snapshot(specs: List[rlo.ModelSpec], run_root: str) -> Dict[str, Dict]:
    """Builds a concise, physics-grounded JSON summary of every model's floorplan and metrics."""
    ckpts = rlo.load_all_checkpoints(specs, run_root)
    snapshot: Dict[str, Dict] = {}

    for sp in specs:
        ck = ckpts.get(sp.model_id)
        if not ck:
            continue
        state = ck["best_state"]
        units, trenches, electrodes = rlo._state_to_objects(state)
        sim = msd.simulate_array(
            units,
            V_rms=state.get("V_rms", 3.5),
            include_stress=state.get("include_stress", True),
            shared_back_cavity=state.get("shared_cavity", False),
            trenches=trenches,
            electrodes=electrodes,
        )
        unit_summaries = []
        for r in sim["results"]:
            u = r["unit"]
            unit_summaries.append({
                "id": f"U{u.uid}",
                "topo": msd.TOPOLOGIES[u.topology]["short"],
                "mat": r["stack"].short_name,
                "size_mm": f"{u.L*1e3:.2f}x{u.W*1e3:.2f}",
                "AR": round(u.aspect_ratio, 2),
                "pos_mm": f"({min(u.x1,u.x2):.2f},{min(u.y1,u.y2):.2f})",
                "f_loaded_Hz": round(r["f_loaded"], 0),
                "phase_deg": int(u.phase_deg),
                "w_peak_um": round(r["w_peak_um"], 1),
                "stress_MPa": round(r["sigma_total_MPa"], 1),
                "SF": round(r["safety_factor"], 2),
                "warp_um": round(r["delta_warp_um"], 1),
                "elec_eta_pct": round(100.0 * r["elec_modal_eff"], 0),
            })

        active_w = ck.get("active_weights", sp.weights)
        # Summarize which actions historically helped each metric most ("what helped what")
        amg = ck.get("action_metric_gains", {})
        what_helped: Dict[str, List[str]] = {}
        for mk in ("spl", "flatness", "dip", "sf", "overlap", "warp"):
            top_a = sorted(
                ((a, float(d.get(mk, 0.0))) for a, d in amg.items() if isinstance(d, dict) and float(d.get(mk, 0.0)) > 0.1),
                key=lambda kv: -kv[1],
            )[:3]
            if top_a:
                what_helped[mk] = [f"{a}(+{v:.1f})" for a, v in top_a]

        snapshot[sp.model_id] = {
            "display_name": sp.display_name,
            "episode": ck["episode"],
            "elapsed_sec": ck.get("elapsed_sec", 0.0),
            "V_rms": round(float(state.get("V_rms", 3.5)), 2),
            "branches_promoted": int(ck.get("branches_promoted", 0)),
            "branches_pruned": int(ck.get("branches_pruned", 0)),
            "what_helped_what": what_helped,
            "baseline_metrics": ck["baseline_metrics"],
            "best_metrics": ck["best_metrics"],
            "active_weights": {k: round(float(active_w.get(k, 1.0)), 3) for k in ALLOWED_KEYS},
            "floorplan_units": unit_summaries,
            "n_trenches": len(trenches),
            "n_electrodes": len(electrodes),
            "cavity": "SHARED" if state.get("shared_cavity", False) else "INDEPENDENT",
            "severe_interference_pairs": [
                {
                    "pair": f"U{p['pair'][0]}-U{p['pair'][1]}",
                    "freq_Hz": round(p["freq_Hz"], 0),
                    "phase_diff_deg": round(p["phase_diff_deg"], 1),
                    "gap_mm": round(p["gap_mm"], 2),
                }
                for p in sim["pairwise_interactions"][:3]
            ],
        }
    return snapshot


def _extract_json_block(text: str) -> Optional[Dict]:
    """Robustly extracts a JSON object from LLM output (handles optional code fences or think tags)."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    # Fallback: find outermost { ... }
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(cleaned[start:end + 1])
        except json.JSONDecodeError:
            return None
    return None


def deterministic_engineering_audit(snapshot: Dict[str, Dict]) -> Dict:
    """
    Safe, physics-grounded deterministic auditor used when no local LLM is reachable
    (or if LLM output fails JSON schema validation).
    """
    models_out: Dict[str, Dict] = {}
    suggestions: List[str] = []

    for mid, info in snapshot.items():
        m = info["best_metrics"]
        w = info["active_weights"]
        adj: Dict[str, float] = {}
        issues: List[str] = []
        status = "healthy"

        if m["min_sf"] < 1.2:
            issues.append(f"Low Safety Factor (SF={m['min_sf']:.2f} < 1.2); stress exceeds safe fabrication margin.")
            adj["stress"] = min(WEIGHT_MAX, round(w["stress"] + 0.25, 2))
            status = "warning"
        if m["flatness_std_dB"] > 7.5:
            issues.append(f"High response ripple (Flatness Std={m['flatness_std_dB']:.1f} dB).")
            adj["flatness"] = min(WEIGHT_MAX, round(w["flatness"] + 0.20, 2))
            status = "needs_tuning" if status == "healthy" else status
        if m["worst_dip_dB"] < -10.0:
            issues.append(f"Significant crossover phase dip ({m['worst_dip_dB']:.1f} dB).")
            adj["dip"] = min(WEIGHT_MAX, round(w["dip"] + 0.20, 2))
            status = "needs_tuning" if status == "healthy" else status
        if m["res_overlap"] > 0.45:
            issues.append(f"Resonant frequencies are clustered (overlap={m['res_overlap']:.2f}).")
            adj["overlap"] = min(WEIGHT_MAX, round(w["overlap"] + 0.25, 2))
            status = "needs_tuning" if status == "healthy" else status
        if m["max_warp_um"] > 60.0:
            issues.append(f"High static warpage ({m['max_warp_um']:.1f} um).")
            adj["warp"] = min(WEIGHT_MAX, round(w["warp"] + 0.20, 2))
        if m["mean_elec_eff_pct"] < 55.0:
            issues.append(f"Suboptimal Au electrode modal coupling (eta={m['mean_elec_eff_pct']:.0f}%).")
            adj["elec"] = min(WEIGHT_MAX, round(w["elec"] + 0.20, 2))

        if not issues:
            assessment = (
                f"Floorplan looks physically reasonable ({m['n_units']} units, {m['area_pct']:.1f}% die area, "
                f"SF={m['min_sf']:.2f}, SPL={m['mean_spl_dB']:.1f} dB, Flatness=±{m['flatness_std_dB']:.1f} dB)."
            )
            reason = "All key mechanical and acoustic metrics are within healthy ranges; keeping current weights."
        else:
            assessment = " ".join(issues)
            reason = "Gently nudged targeted reward weights within safe bounds to address flagged weaknesses."

        branch_recipes = []
        if m["min_sf"] < 1.2:
            branch_recipes.append({"name": "ai_voltage_stress_relief", "mode": None, "actions": ["tune_voltage", "tune_damping", "widen_without_f0_shift", "auto_pattern_unit_elecs"]})
            branch_recipes.append({"name": "ai_3way_safe_rebuild", "mode": "radical_rebuild_3way", "actions": ["tune_voltage", "tune_damping"]})
        elif m.get("area_pct", 50.0) < 52.0 or m.get("symmetry_pct", 80.0) < 65.0:
            branch_recipes.append({"name": "ai_sym_twin_pack", "mode": None, "actions": ["add_symmetric_twin_pair", "widen_without_f0_shift", "symmetrize_layout", "pack_die_template", "tune_phase_fine"]})
            branch_recipes.append({"name": "ai_4way_sym_rebuild", "mode": "radical_rebuild_4way", "actions": ["tune_voltage", "tune_damping", "tune_phase_fine"]})
        elif m["res_overlap"] > 0.40 or m.get("max_unit_share_pct", 0.0) > 60.0:
            branch_recipes.append({"name": "ai_3way_band_split", "mode": "radical_rebuild_3way", "actions": ["diversify_resonance", "tune_phase_fine", "tune_damping"]})
            branch_recipes.append({"name": "ai_diversify_and_swap", "mode": None, "actions": ["swap_topology", "diversify_resonance", "tune_phase_fine", "auto_pattern_unit_elecs"]})
        elif m["flatness_std_dB"] > 7.0 or m["worst_dip_dB"] < -8.0:
            branch_recipes.append({"name": "ai_damping_phase_flatten", "mode": None, "actions": ["tune_damping", "tune_phase_fine", "diversify_resonance", "add_void_trench"]})
            branch_recipes.append({"name": "ai_5way_sym_rebuild", "mode": "radical_rebuild_5way", "actions": ["tune_damping", "tune_phase_fine"]})
        else:
            branch_recipes.append({"name": "ai_4way_novel_explore", "mode": "radical_rebuild_4way", "actions": ["tune_voltage", "tune_damping", "tune_phase_fine"]})

        models_out[mid] = {
            "status": status,
            "floorplan_assessment": assessment,
            "weight_adjustments": adj,
            "branch_recipes": branch_recipes,
            "branch_hypothesis": branch_recipes[0] if branch_recipes else None,
            "reason": reason,
        }

    # Global code-level observations for the human/coding assistant
    low_sf_models = [f"{mid}(V={info.get('V_rms', 3.5)}V)" for mid, info in snapshot.items() if info["best_metrics"]["min_sf"] < 1.0]
    if low_sf_models:
        suggestions.append(
            f"Models {', '.join(low_sf_models)} still show SF < 1.0; inspect peak curvature stress or lower drive voltage."
        )
    high_overlap = [mid for mid, info in snapshot.items() if info["best_metrics"]["res_overlap"] > 0.5]
    if high_overlap:
        suggestions.append(
            f"Models {', '.join(high_overlap)} exhibit clustered resonances; consider a dedicated macro-mutation that splits one unit into a low/high frequency pair."
        )

    return {
        "overall_summary": (
            f"Audited {len(snapshot)} parallel MEMS RL models. "
            f"{sum(1 for v in models_out.values() if v['status'] == 'healthy')} model(s) healthy, "
            f"{sum(1 for v in models_out.values() if v['status'] != 'healthy')} model(s) received gentle bounded weight tuning."
        ),
        "models": models_out,
        "code_suggestions_for_human": suggestions,
    }


def sanitize_and_apply_weights(
    decision: Dict,
    snapshot: Dict[str, Dict],
    run_root: str,
    checkin_num: int,
) -> Dict[str, Dict[str, Tuple[float, float]]]:
    """
    Strictly validates and clamps every LLM weight adjustment:
      - Whitelisted keys only (ALLOWED_KEYS)
      - Max step delta +/- MAX_WEIGHT_DELTA per check-in
      - Absolute bounds [WEIGHT_MIN, WEIGHT_MAX]
    Atomically writes rl_runs/<model_id>/weights_override.json for workers to hot-reload.
    Returns applied changes: {model_id: {key: (old_val, new_val)}}.
    """
    applied_all: Dict[str, Dict[str, Tuple[float, float]]] = {}
    models_dec = decision.get("models", {})
    if not isinstance(models_dec, dict):
        return applied_all

    for mid, info in snapshot.items():
        mdec = models_dec.get(mid)
        if not isinstance(mdec, dict):
            continue
        raw_adj = mdec.get("weight_adjustments", {})
        if not isinstance(raw_adj, dict) or not raw_adj:
            continue

        cur_w = dict(info["active_weights"])
        new_w = dict(cur_w)
        changes: Dict[str, Tuple[float, float]] = {}

        for k, raw_v in raw_adj.items():
            if k not in ALLOWED_KEYS:
                continue
            try:
                target_v = float(raw_v)
            except (TypeError, ValueError):
                continue
            old_v = float(cur_w.get(k, 1.0))
            # Clamp per-step delta and global bounds
            clamped_step = max(old_v - MAX_WEIGHT_DELTA, min(old_v + MAX_WEIGHT_DELTA, target_v))
            final_v = round(max(WEIGHT_MIN, min(WEIGHT_MAX, clamped_step)), 3)
            if abs(final_v - old_v) >= 0.02:
                new_w[k] = final_v
                changes[k] = (old_v, final_v)

        if changes:
            override_path = os.path.join(run_root, mid, "weights_override.json")
            payload = {
                "checkin_num": checkin_num,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "reason": str(mdec.get("reason", "Supervisory bounded adjustment"))[:300],
                "weights": new_w,
            }
            tmp_path = override_path + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            for attempt in range(8):
                try:
                    os.replace(tmp_path, override_path)
                    break
                except PermissionError:
                    time.sleep(0.02 * (attempt + 1))
            applied_all[mid] = changes

        # Optional extreme/novel AI branch recipes -> write branch_hint.json for worker to test & prune
        bh = mdec.get("branch_hypothesis")
        recipes_raw = mdec.get("branch_recipes")
        recipes_clean: List[Dict] = []
        if isinstance(recipes_raw, list):
            for rec in recipes_raw[:4]:
                if isinstance(rec, dict):
                    acts = [a for a in (rec.get("actions") or []) if a in rlo.ACTIONS][:7]
                    mode = rec.get("mode") if rec.get("mode") in ("radical_rebuild_3way", "radical_rebuild_4way", "radical_rebuild_5way") else None
                    if acts or mode:
                        recipes_clean.append({"name": str(rec.get("name", "ai_extreme"))[:40], "actions": acts, "mode": mode})
        elif isinstance(bh, dict):
            acts = [a for a in (bh.get("actions") or []) if a in rlo.ACTIONS][:7]
            mode = bh.get("mode") if bh.get("mode") in ("radical_rebuild_3way", "radical_rebuild_4way", "radical_rebuild_5way") else None
            if acts or mode:
                recipes_clean.append({"name": str(bh.get("name", "ai_branch"))[:40], "actions": acts, "mode": mode})

        if recipes_clean:
            hint_path = os.path.join(run_root, mid, "branch_hint.json")
            hint_payload = {
                "checkin_num": checkin_num,
                "recipes": recipes_clean,
            }
            tmp_h = hint_path + ".tmp"
            with open(tmp_h, "w", encoding="utf-8") as hf:
                json.dump(hint_payload, hf, indent=2)
            for attempt in range(8):
                try:
                    os.replace(tmp_h, hint_path)
                    break
                except PermissionError:
                    time.sleep(0.02 * (attempt + 1))

    return applied_all


# ==============================================================================
# 4. ORCHESTRATOR CONTROLLER (CHECK-INS + FINAL HANDOFF REPORT)
# ==============================================================================
class RLOrchestrator:
    def __init__(
        self,
        specs: List[rlo.ModelSpec],
        run_root: str,
        model_path: str = DEFAULT_MODEL_PATH,
        backend: str = "auto",
        api_url: Optional[str] = None,
        n_gpu_layers: int = 99,
        moe_cpu_offload: bool = True,
    ):
        self.specs = specs
        self.run_root = run_root
        os.makedirs(self.run_root, exist_ok=True)
        self.log_jsonl_path = os.path.join(self.run_root, "orchestrator_log.jsonl")
        self.notes_md_path = os.path.join(self.run_root, "orchestrator_notes.md")
        self.final_report_path = os.path.join(self.run_root, "orchestrator_final_report.md")

        self.checkin_count = 0
        self.history_records: List[Dict] = []
        self._rr_index = 0
        self.llm = LocalLLMClient(
            model_path=model_path,
            backend=backend,
            api_url=api_url,
            n_gpu_layers=n_gpu_layers,
            moe_cpu_offload=moe_cpu_offload,
        )

    def run_staggered_checkin(
        self,
        target_spec: Optional[rlo.ModelSpec] = None,
        trends_db_path: Optional[str] = None,
    ) -> Dict:
        """
        Staggered round-robin supervisory check-in on ONE target model at a time.
        Avoids swarming the single GPU llama-server and feeds empirical cross-model
        winning trends from the other 4 models + trends.db so Qwen4 can transfer
        positive patterns into extreme branch recipes.
        """
        if not self.specs:
            return {}
        if target_spec is None:
            target_spec = self.specs[self._rr_index % len(self.specs)]
            self._rr_index += 1

        self.checkin_count += 1
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        mid = target_spec.model_id

        target_snap = build_models_audit_snapshot([target_spec], self.run_root)
        if mid not in target_snap:
            print(f"[Orchestrator] No checkpoint yet for {target_spec.display_name}; skipping staggered check-in.", flush=True)
            return {}

        # Log target champion state into trends.db as a 'checkin' snapshot
        if trends_db_path:
            ck_all = rlo.load_all_checkpoints([target_spec], self.run_root)
            ck_t = ck_all.get(mid)
            if ck_t:
                tdb.log_trial_event(
                    trends_db_path, mid, ck_t["episode"], "checkin",
                    ck_t.get("active_branch_name", "champion"),
                    ck_t["best_state"], ck_t["best_metrics"],
                )

        # Build compact peer leaderboard from the other models (no bloat!)
        peer_ckpts = rlo.load_all_checkpoints([s for s in self.specs if s.model_id != mid], self.run_root)
        peer_summary = {}
        for sp in self.specs:
            if sp.model_id == mid or sp.model_id not in peer_ckpts:
                continue
            pck = peer_ckpts[sp.model_id]
            pm = pck["best_metrics"]
            st = pck["best_state"]
            topos = [msd.TOPOLOGIES[u["topology"]]["short"] for u in st.get("units", [])]
            peer_summary[sp.model_id] = {
                "name": sp.display_name,
                "reward": pm["reward"],
                "spl_dB": pm["mean_spl_dB"],
                "flat_std": pm["flatness_std_dB"],
                "dip_dB": pm["worst_dip_dB"],
                "min_sf": pm["min_sf"],
                "V_rms": round(float(st.get("V_rms", 3.5)), 2),
                "units": topos,
                "n_trenches": pm["n_trenches"],
            }

        cross_trends = tdb.query_cross_model_trends(trends_db_path, exclude_model_id=mid) if trends_db_path else {}

        # Build compact, token-efficient prompt (~1,000-1,400 input tokens so it fits safely with huge headroom!)
        compact_target = {k: v for k, v in target_snap[mid].items() if k != "baseline_metrics"}
        user_prompt = (
            f"Staggered Check-In #{self.checkin_count} at {ts} — TARGET MODEL: {mid} ({target_spec.display_name})\n"
            f"Allowed Materials: {target_spec.allowed_materials} | Allowed Topologies: {target_spec.allowed_topologies or 'ALL valid'}\n\n"
            f"TARGET MODEL SNAPSHOT:\n{json.dumps(compact_target, separators=(',', ':'))}\n\n"
            f"PEER MODELS ({len(peer_summary)}):\n{json.dumps(peer_summary, separators=(',', ':'))}\n\n"
            f"CROSS-MODEL TRENDS:\n{json.dumps(cross_trends, separators=(',', ':'))}\n\n"
            f"Evaluate this model's floorplan and progress, tune bounded weights ONLY if justified, and propose "
            f"2-3 bold branch_recipes (borrowing positive cross-model trends where applicable)."
        )

        raw_resp = self.llm.chat(STAGGERED_CHECKIN_SYSTEM_PROMPT, user_prompt, max_tokens=1500, temperature=0.25, json_mode=True)
        parsed = _extract_json_block(raw_resp) if raw_resp else None
        used_source = self.llm.active_backend

        if isinstance(parsed, dict) and ("floorplan_assessment" in parsed or "weight_adjustments" in parsed or "branch_recipes" in parsed):
            decision = {
                "overall_summary": f"[{target_spec.display_name}] {parsed.get('floorplan_assessment', '')}",
                "models": {mid: parsed},
                "cross_model_insight": parsed.get("cross_model_insight", ""),
                "code_suggestions_for_human": parsed.get("code_suggestions_for_human", []),
            }
        else:
            if raw_resp:
                preview = raw_resp[:220].replace("\n", " ")
                print(f"[Orchestrator] Warning: LLM output failed JSON parse (preview: {preview!r}); using fallback.", flush=True)
            decision = deterministic_engineering_audit(target_snap)
            decision["cross_model_insight"] = (
                f"Observed {cross_trends.get('logged_events', 0)} trend events across models; applied physics-grounded recipe."
            )
            used_source = "heuristic_fallback"

        applied = sanitize_and_apply_weights(decision, target_snap, self.run_root, self.checkin_count)
        mdec = decision["models"].get(mid, {})
        queued_recipes = [r.get("name", "ai_branch") for r in (mdec.get("branch_recipes") or []) if isinstance(r, dict)]

        record = {
            "checkin_num": self.checkin_count,
            "timestamp": ts,
            "mode": "staggered_single_model",
            "target_model": mid,
            "source": used_source,
            "overall_summary": decision.get("overall_summary", ""),
            "cross_model_insight": decision.get("cross_model_insight", ""),
            "models": decision.get("models", {}),
            "queued_recipes": queued_recipes,
            "applied_weight_changes": {
                k_mid: {k: [ov, nv] for k, (ov, nv) in ch.items()}
                for k_mid, ch in applied.items()
            },
            "code_suggestions_for_human": decision.get("code_suggestions_for_human", []),
        }
        self.history_records.append(record)

        with open(self.log_jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        st = str(mdec.get("status", "ok")).upper()
        lines = [
            f"\n{'*' * 100}",
            f"STAGGERED AI CHECK-IN #{self.checkin_count}  |  {ts}  |  Target: {target_spec.display_name}  |  Engine: {used_source}",
            f"{'*' * 100}",
            f"  [{st}] {mdec.get('floorplan_assessment', '')}",
        ]
        if record["cross_model_insight"]:
            lines.append(f"  Cross-Model Trend: {record['cross_model_insight']}")
        if mid in applied:
            ch_str = ", ".join(f"{k}: {ov:.2f} -> {nv:.2f}" for k, (ov, nv) in applied[mid].items())
            lines.append(f"  Applied Weight Update: {ch_str} ({mdec.get('reason', '')})")
        if queued_recipes:
            lines.append(f"  Queued Extreme Branches: {', '.join(queued_recipes)}")
        lines.append("*" * 100)
        print("\n".join(lines), flush=True)

        with open(self.notes_md_path, "a", encoding="utf-8") as nf:
            nf.write(f"\n### Staggered Check-In #{self.checkin_count} — {target_spec.display_name} ({ts} — {used_source})\n")
            nf.write(f"- **Status (`{mdec.get('status', 'ok')}`):** {mdec.get('floorplan_assessment', '')}\n")
            if record["cross_model_insight"]:
                nf.write(f"- **Cross-Model Insight:** {record['cross_model_insight']}\n")
            if mid in applied:
                ch_str = ", ".join(f"`{k}`: {ov:.2f} → {nv:.2f}" for k, (ov, nv) in applied[mid].items())
                nf.write(f"- **Weight Update:** {ch_str} — *{mdec.get('reason', '')}*\n")
            if queued_recipes:
                nf.write(f"- **Queued Branch Recipes:** `{', '.join(queued_recipes)}`\n")

        return record

    def run_checkin(self) -> Dict:
        """Performs one supervisory check-in, logs critique, and applies bounded weight updates."""
        self.checkin_count += 1
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        snapshot = build_models_audit_snapshot(self.specs, self.run_root)
        if not snapshot:
            print("[Orchestrator] No checkpoints found yet; skipping check-in.")
            return {}

        user_prompt = (
            f"Check-in #{self.checkin_count} at {ts}.\n"
            f"Below is the current JSON snapshot of all parallel MEMS speaker RL models "
            f"(metrics, active reward weights, and floorplan unit/electrode/trench details).\n"
            f"Evaluate whether each model's floorplan and progress make engineering sense, "
            f"and propose bounded reward-weight adjustments ONLY where clearly justified.\n\n"
            f"{json.dumps(snapshot, indent=2)}"
        )

        raw_resp = self.llm.chat(CHECKIN_SYSTEM_PROMPT, user_prompt, max_tokens=2400, temperature=0.2, json_mode=True)
        decision = _extract_json_block(raw_resp) if raw_resp else None
        used_source = self.llm.active_backend
        if decision is None or "models" not in decision:
            if raw_resp:
                preview = raw_resp[:220].replace("\n", " ")
                print(f"[Orchestrator] Warning: LLM output failed JSON parse (preview: {preview!r}); using fallback.")
            decision = deterministic_engineering_audit(snapshot)
            used_source = "heuristic_fallback"

        applied = sanitize_and_apply_weights(decision, snapshot, self.run_root, self.checkin_count)

        record = {
            "checkin_num": self.checkin_count,
            "timestamp": ts,
            "source": used_source,
            "overall_summary": decision.get("overall_summary", ""),
            "models": decision.get("models", {}),
            "applied_weight_changes": {
                mid: {k: [old_v, new_v] for k, (old_v, new_v) in ch.items()}
                for mid, ch in applied.items()
            },
            "code_suggestions_for_human": decision.get("code_suggestions_for_human", []),
        }
        self.history_records.append(record)

        with open(self.log_jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        # Print concise, respectful console summary + append to orchestrator_notes.md
        lines = [
            f"\n{'*' * 100}",
            f"AI ORCHESTRATOR CHECK-IN #{self.checkin_count}  |  {ts}  |  Engine: {used_source}",
            f"{'*' * 100}",
            f"Summary: {record['overall_summary']}",
        ]
        for sp in self.specs:
            mid = sp.model_id
            mdec = record["models"].get(mid)
            if not mdec:
                continue
            st = str(mdec.get("status", "ok")).upper()
            lines.append(f"  [{st}] {sp.display_name}: {mdec.get('floorplan_assessment', '')}")
            if mid in applied:
                ch_str = ", ".join(f"{k}: {ov:.2f} -> {nv:.2f}" for k, (ov, nv) in applied[mid].items())
                lines.append(f"         Applied bounded weight update: {ch_str} ({mdec.get('reason', '')})")
        if record["code_suggestions_for_human"]:
            lines.append("  Notes logged for future human review:")
            for s in record["code_suggestions_for_human"]:
                lines.append(f"    - {s}")
        lines.append("*" * 100)
        summary_txt = "\n".join(lines)
        print(summary_txt)

        with open(self.notes_md_path, "a", encoding="utf-8") as nf:
            nf.write(f"\n### Check-In #{self.checkin_count} ({ts} — {used_source})\n")
            nf.write(f"{record['overall_summary']}\n\n")
            for sp in self.specs:
                mid = sp.model_id
                mdec = record["models"].get(mid, {})
                if mdec:
                    nf.write(f"- **{sp.display_name}** (`{mdec.get('status', 'ok')}`): {mdec.get('floorplan_assessment', '')}\n")
                    if mid in applied:
                        ch_str = ", ".join(f"`{k}`: {ov:.2f} → {nv:.2f}" for k, (ov, nv) in applied[mid].items())
                        nf.write(f"  - Weight adjustment: {ch_str} — *{mdec.get('reason', '')}*\n")
            if record["code_suggestions_for_human"]:
                nf.write("\n**Deferred code/constraint notes (not auto-applied):**\n")
                for s in record["code_suggestions_for_human"]:
                    nf.write(f"- {s}\n")

        return record

    def generate_final_handoff_report(self) -> str:
        """
        Generates rl_runs/orchestrator_final_report.md on stop so the user can hand it
        directly to Antigravity for physics-safe optimizer/UI improvements.
        """
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        snapshot = build_models_audit_snapshot(self.specs, self.run_root)

        # Load prior check-in logs if resuming across sessions
        all_checkins: List[Dict] = []
        if os.path.exists(self.log_jsonl_path):
            try:
                with open(self.log_jsonl_path, "r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            all_checkins.append(json.loads(line))
            except Exception:
                all_checkins = list(self.history_records)

        # Build quantitative markdown scorecard table first (always exact ground truth)
        header_lines = [
            "# MEMS Speaker Array RL — Final Orchestrator Handoff Report",
            "",
            f"- **Generated:** {ts}",
            f"- **Orchestrator Engine:** `{self.llm.backend_details}`",
            f"- **Total Supervisory Check-Ins Logged:** {len(all_checkins)}",
            f"- **Physics Protection:** Enforced (zero `.py` files modified; only bounded weights in `[0.5, 2.5]` adjusted).",
            "",
            "## Quantitative Final Scorecard (Baseline → Optimized)",
            "",
            "| Model | Trials | Reward | Mean SPL [dB] | Flatness Std [dB] | Max Dip [dB] | Min SF | Max Warp [µm] | Usable BW [%] | Overlap | Mean η [%] | Units / Elecs / Trenches |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
        for sp in self.specs:
            info = snapshot.get(sp.model_id)
            if not info:
                continue
            b = info["baseline_metrics"]
            m = info["best_metrics"]
            header_lines.append(
                f"| **{sp.display_name}** | {info['episode']:,} | "
                f"{b['reward']:.1f} → **{m['reward']:.1f}** | "
                f"{b['mean_spl_dB']:.1f} → **{m['mean_spl_dB']:.1f}** | "
                f"{b['flatness_std_dB']:.1f} → **{m['flatness_std_dB']:.1f}** | "
                f"{b['worst_dip_dB']:.1f} → **{m['worst_dip_dB']:.1f}** | "
                f"{b['min_sf']:.2f} → **{m['min_sf']:.2f}** | "
                f"{b['max_warp_um']:.1f} → **{m['max_warp_um']:.1f}** | "
                f"{b['usable_bw_pct']:.0f}% → **{m['usable_bw_pct']:.0f}%** | "
                f"{m['res_overlap']:.2f} | {m['mean_elec_eff_pct']:.0f}% | "
                f"{m['n_units']}u / {m['n_elecs']}e / {m['n_trenches']}t ({info['cavity']}) |"
            )

        # Ask local GPU LLM to write the deep engineering analysis & handoff recommendations (compact JSON for ctx safety)
        compact_all = {
            mid: {k: v for k, v in info.items() if k not in ("baseline_metrics", "what_helped_what")}
            for mid, info in snapshot.items()
        }
        llm_prompt = (
            f"The RL optimization run has stopped at {ts}.\n"
            f"Final snapshot of all {len(compact_all)} models:\n{json.dumps(compact_all, separators=(',', ':'))}\n\n"
            f"Recent supervisory check-ins ({len(all_checkins)} total, showing last 4):\n"
            f"{json.dumps(all_checkins[-4:], separators=(',', ':'))}\n\n"
            f"Please write a clear, respectful, actionable engineering handoff report that the researcher "
            f"can share with their coding assistant to improve the RL reward shaping, mutation operators, "
            f"or layout constraints in the next iteration (without weakening physical laws)."
        )
        llm_body = self.llm.chat(FINAL_REPORT_SYSTEM_PROMPT, llm_prompt, max_tokens=1600, temperature=0.3)

        if not llm_body:
            # Clean deterministic markdown fallback if LLM wasn't running
            det = deterministic_engineering_audit(snapshot)
            body_lines = [
                "## 1. Executive Engineering Summary",
                det["overall_summary"],
                "",
                "## 2. Per-Model Floorplan & Performance Critique",
            ]
            for sp in self.specs:
                info = snapshot.get(sp.model_id)
                mdec = det["models"].get(sp.model_id, {})
                if not info:
                    continue
                u_str = "; ".join(
                    f"{u['id']}({u['topo']}, {u['size_mm']}mm, f0={u['f_loaded_Hz']/1e3:.1f}kHz, SF={u['SF']}, w={u['w_peak_um']}µm, η={u['elec_eta_pct']:.0f}%)"
                    for u in info["floorplan_units"]
                )
                body_lines.append(f"### {sp.display_name} — `{mdec.get('status', 'ok').upper()}`")
                body_lines.append(f"- **Assessment:** {mdec.get('floorplan_assessment', '')}")
                body_lines.append(f"- **Floorplan Units:** {u_str}")
                body_lines.append(f"- **Active Weights:** `{json.dumps(info['active_weights'])}`")
                body_lines.append("")

            body_lines.append("## 3. Impact of Supervisory Weight Adjustments")
            weight_events = [c for c in all_checkins if c.get("applied_weight_changes")]
            if weight_events:
                for ev in weight_events[-10:]:
                    body_lines.append(f"- **Check-in #{ev['checkin_num']} ({ev['timestamp']}):** `{json.dumps(ev['applied_weight_changes'])}`")
            else:
                body_lines.append("- No weight adjustments were required during this run.")

            body_lines.append("")
            body_lines.append("## 4. Prioritized Recommendations for Next Iteration (RL Reward, Constraints & Tooling)")
            all_sugs = list(det.get("code_suggestions_for_human", []))
            for ev in all_checkins:
                for s in ev.get("code_suggestions_for_human", []):
                    if s not in all_sugs:
                        all_sugs.append(s)
            if not all_sugs:
                all_sugs.append("All models stayed within physical feasibility constraints; consider running longer or comparing drive voltages (1.5 V vs 3.5 V rms).")
            for idx, s in enumerate(all_sugs, 1):
                body_lines.append(f"{idx}. {s}")
            llm_body = "\n".join(body_lines)

        full_report = "\n".join(header_lines) + "\n\n---\n\n" + llm_body + "\n"
        with open(self.final_report_path, "w", encoding="utf-8") as f:
            f.write(full_report)

        print(f"\n[Orchestrator] Saved final handoff report -> {self.final_report_path}")
        return self.final_report_path

    def close(self):
        self.llm.close()


# ==============================================================================
# 5. STANDALONE CLI ENTRY POINT
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Local GPU AI Orchestrator for MEMS RL Optimization (Standalone Mode)"
    )
    parser.add_argument("--run-dir", default=os.path.join(SCRIPT_DIR, "rl_runs"))
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH,
                        help="Path to local GGUF model file")
    parser.add_argument("--backend", default="auto",
                        choices=["auto", "api", "llama-server", "llama-cpp-python", "heuristic"])
    parser.add_argument("--api-url", default=None,
                        help="Optional OpenAI-compatible local API URL (e.g. http://127.0.0.1:1234/v1)")
    parser.add_argument("--ngl", type=int, default=99,
                        help="GPU layers to offload (default: 99)")
    parser.add_argument("--no-moe-cpu-offload", action="store_true",
                        help="Disable MoE expert CPU offload (only if you have >= 36 GB VRAM)")
    parser.add_argument("--interval", type=float, default=900.0,
                        help="Check-in interval in seconds (default: 900s = 15 minutes)")
    parser.add_argument("--once", action="store_true",
                        help="Run a single check-in and generate the final handoff report immediately")
    args = parser.parse_args()

    specs = rlo.get_model_specs()
    orch = RLOrchestrator(
        specs=specs,
        run_root=args.run_dir,
        model_path=args.model_path,
        backend=args.backend,
        api_url=args.api_url,
        n_gpu_layers=args.ngl,
        moe_cpu_offload=(not args.no_moe_cpu_offload),
    )
    try:
        if args.once:
            orch.run_checkin()
            orch.generate_final_handoff_report()
            return

        print(f"[Orchestrator] Watching {args.run_dir} every {args.interval/60.0:.1f} min. Press Ctrl+C to stop & generate final report.")
        while True:
            orch.run_checkin()
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\n[Orchestrator] Stopping and generating final handoff report...")
        orch.generate_final_handoff_report()
    finally:
        orch.close()


if __name__ == "__main__":
    main()
