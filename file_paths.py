"""
Centralized Path Configuration Template
=======================================
Commit this template file to Git. It keeps personal/machine-specific paths
out of source control.

How to configure your local paths:
  Option A (Recommended): Create a gitignored `file_paths_<name>.py` (e.g.
                          `file_paths_local.py`) in the project root and
                          define `LLM_MODEL_PATH`, `RL_RUNS_DIR`, etc.
  Option B: Set environment variables (e.g. `MEMS_LLM_MODEL_PATH`).
  Option C: Pass `--model-path` directly on the CLI.
"""

import glob
import importlib.util
import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# Default public/portable values (no personal usernames or machine paths)
LLM_MODEL_PATH = os.environ.get("MEMS_LLM_MODEL_PATH", "")
RL_RUNS_DIR = os.environ.get("MEMS_RL_RUNS_DIR", os.path.join(PROJECT_ROOT, "rl_runs"))
SANDBOX_RUNS_DIR = os.environ.get(
    "MEMS_SANDBOX_RUNS_DIR", os.path.join(PROJECT_ROOT, "rl_sandbox", "sandbox_runs")
)
TREND_CHARTS_DIR = os.environ.get(
    "MEMS_TREND_CHARTS_DIR", os.path.join(RL_RUNS_DIR, "trend_charts")
)

# Auto-load any gitignored `file_paths_*.py` local override file if present
for _local_path in sorted(glob.glob(os.path.join(PROJECT_ROOT, "file_paths_*.py"))):
    _mod_name = os.path.splitext(os.path.basename(_local_path))[0]
    _spec = importlib.util.spec_from_file_location(_mod_name, _local_path)
    if _spec and _spec.loader:
        _mod = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        LLM_MODEL_PATH = getattr(_mod, "LLM_MODEL_PATH", LLM_MODEL_PATH)
        RL_RUNS_DIR = getattr(_mod, "RL_RUNS_DIR", RL_RUNS_DIR)
        SANDBOX_RUNS_DIR = getattr(_mod, "SANDBOX_RUNS_DIR", SANDBOX_RUNS_DIR)
        TREND_CHARTS_DIR = getattr(_mod, "TREND_CHARTS_DIR", TREND_CHARTS_DIR)
