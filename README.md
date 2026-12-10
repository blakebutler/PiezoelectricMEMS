# Full-Range Piezoelectric MEMS Speaker Array — Multiphysics CAD & RL Optimizer

An analytical multiphysics simulator, interactive 2D/cross-section CAD designer, 8-model parallel Reinforcement Learning (RL) + Branch-and-Prune optimizer, empirical SQLite trend analyzer, optional local GPU AI supervisory orchestrator, and interactive SPL acoustic sweep player for **monolithic $8.0 \times 8.0\text{ mm}$ piezoelectric MEMS speaker arrays (20 Hz – 20 kHz)**.

> **No AI model required to run:** All simulation, CAD design, RL optimization, trend visualization, and audio playback tools run 100% locally in pure Python. An optional local LLM (`llama-server`, LM Studio, Ollama, etc.) can be attached for supervisory reward-weight tuning; if no model is configured, the orchestrator automatically falls back to a built-in deterministic heuristic auditor.

---

## 1. System Architecture & Files

| File | Role |
| :--- | :--- |
| `mems_speaker_designer.py` | Interactive 2D floorplan & vertical cross-section CAD tool + analytical multiphysics engine (composite laminate neutral axis, 6 diaphragm topologies, 2D modal electrode curvature overlap $\eta$, brittle piezo stress, and IEC 60318-4 ear-coupler acoustics). |
| `mems_rl_optimizer.py` | Runs up to 8 parallel isolated RL + Branch-and-Prune evolutionary workers (`M1`–`M8`) with 6-regime contextual advantage bandits, anti-exploit geometry/stress guardrails, and thermal-safe overnight scheduling. |
| `mems_rl_orchestrator.py` | Optional supervisory auditor that inspects live floorplans/metrics, tunes bounded RL reward weights, and transfers winning cross-model branch recipes (via local GPU LLM or deterministic heuristic fallback). |
| `mems_trends_db.py` | WAL-mode SQLite logging and aggregation engine (`trends.db`, `trends_report.md`, and CSV exports) tracking trials, per-unit physics snapshots, and pairwise destructive interference. |
| `mems_trends_visualizer.py` | Generates 5 publication-ready empirical trend charts (`chart_1`–`chart_5`) from `trends.db`, checkpoints, and orchestrator logs, and opens an interactive tabbed viewer. |
| `mems_audio_player.py` | Interactive `20 Hz – 20 kHz` SPL-modulated acoustic sweep player with live playhead cursor to audition `M1`–`M8` champions and overlapping multi-model arrays (Windows `winsound`). |
| `file_paths.py` | Portable path-configuration template committed to Git (reads environment variables or any gitignored `file_paths_<name>.py` override). |
| `final_report_analysis.md` | Quantitative summary of the 42.0M-trial study, literature calibration, empirical trends, and before/after physics audit. |

---

## 2. How the Optimization Pipeline Works

1. **Multiphysics Evaluation (`mems_speaker_designer.py`):**
   - Models 4 peer-reviewed thin-film material stacks (`Sputt-PZT`, `Ceram-PZT`, `AlN+PDMS`, `RFC-PZT`) and 6 structural topologies (`CANT`, `BRG1`, `BRG3`, `PLAT`, `CIRC`, `RFC`).
   - Computes composite neutral axis $z_{\text{NA}}$, residual film stress/warpage, loaded resonant frequency, 2D electrode overlap integral $\eta$ over placed `Au-A/B/C/GND` pads, brittle piezo-layer Safety Factor ($\text{SF} \ge 1.5$), and coherent acoustic superposition inside a $1.26\text{ cm}^3$ IEC 711 ear simulator.
2. **8-Model Parallel RL + Branch-and-Prune (`mems_rl_optimizer.py`):**
   - **`M1`–`M4`**: Single-wafer monolithic baselines (locked to Material Stacks `1`–`4`).
   - **`M5`–`M7`**: Free multi-material hybrid explorers with escalating branch mutation randomness (`1.35×`, `1.75×`, `2.25×`).
   - **`M8`**: Circular-only `(0,1)` membrane explorer with Euclidean circle-to-circle packing and 5-pad dual-ring Au patterning.
   - Each worker spawns radical exploration branches for `--branch-trials` steps, promoting winners and pruning losers while logging snapshots to `rl_runs/trends.db`.
3. **Optional AI Supervisory Orchestration (`mems_rl_orchestrator.py`):**
   - When `--orchestrate` is enabled, staggered one-model-at-a-time check-ins audit layouts, adjust bounded reward weights (`weights_override.json`), and queue cross-model branch recipes—never modifying physics constants or source code.

---

## 3. Setup & Path Configuration

### Requirements
- Python 3.10+ (`numpy`, `matplotlib`; `scipy` optional)
- Windows `winsound` (standard library) for `mems_audio_player.py`

```powershell
pip install numpy matplotlib scipy
```

### Configuring Local Paths (Keep Personal Paths Out of Git)
`file_paths.py` is tracked in Git and contains **no** personal paths. To point the project at a local GGUF model or custom output folder:

- **Option A — Local override file (Recommended):**  
  Create a file matching `file_paths_*.py` (for example `file_paths_local.py`) in the project root. `.gitignore` automatically ignores `file_paths_*.py`, and `file_paths.py` auto-loads it:
  ```python
  import os

  PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
  LLM_MODEL_PATH = r"D:\models\your-model.gguf"
  RL_RUNS_DIR = os.path.join(PROJECT_ROOT, "rl_runs")
  ```
- **Option B — Environment variables:**  
  Set `MEMS_LLM_MODEL_PATH` (and optionally `MEMS_RL_RUNS_DIR`, `MEMS_TREND_CHARTS_DIR`):
  ```powershell
  $env:MEMS_LLM_MODEL_PATH = "D:\models\your-model.gguf"
  ```
- **Option C — CLI flag:**  
  Pass `--model-path "D:\models\your-model.gguf"` directly when running `mems_rl_optimizer.py`.

---

## 4. Adding Your Own AI / LLM Backend (Optional)

If you run `mems_rl_optimizer.py --orchestrate`, the orchestrator checks backends in this order (`--llm-backend auto`):

1. **OpenAI-Compatible Local Server (`--llm-backend api --api-url http://127.0.0.1:1234/v1`):**
   - Works out-of-the-box with **LM Studio**, **Ollama** (`/v1`), **vLLM**, or an already-running **`llama-server`**.
2. **Auto-Launched `llama-server` (`--llm-backend llama-server`):**
   - Put `llama-server.exe` on `PATH` or inside `./bin/` and set `LLM_MODEL_PATH` (via `file_paths_local.py`, `MEMS_LLM_MODEL_PATH`, or `--model-path`).
   - Supports `--ngl 99` (GPU layer offload) and MoE CPU expert offload (`--no-moe-cpu-offload` to disable).
3. **`llama-cpp-python` (`--llm-backend llama-cpp-python`):**
   - Runs GGUF models in-process if `llama-cpp-python` is installed with CUDA support.
4. **Deterministic Heuristic Fallback (`--llm-backend heuristic` or automatic fallback):**
   - Used automatically whenever no model file or API server is found—zero setup required.

---

## 5. Commands & CLI Flags Reference

### A. Interactive MEMS CAD Designer (`mems_speaker_designer.py`)
```powershell
python mems_speaker_designer.py                              # Empty 8x8 mm canvas
python mems_speaker_designer.py rl_runs/model_6_free_hybrid_quad/checkpoint.json   # Load RL champion
python mems_speaker_designer.py --load my_design.json        # Load saved layout JSON
python mems_speaker_designer.py --text                       # Terminal text-input mode
```
**Key Hotkeys:**
- `n` Place Unit | `a` Place Electrode | `t` Place Trench (`e` toggle `void`/`carve`) | `d` Delete topmost item
- `1`–`4` Material Stack | `c/b/m/p/o/r` Topology | `f` Phase (`0°`/`180°`) | `s` Stress ON/OFF | `v` Cavity Mode
- `i` / `Ctrl+O` Import JSON (`*_layout.json` or RL `checkpoint.json`) | `j` / `Ctrl+S` Save JSON
- `w` Auto-pattern mode-matched Au electrodes | `k` Load Cheng '23 3-unit preset | `Enter` Synthesize 8-panel report

---

### B. Parallel RL Optimizer (`mems_rl_optimizer.py`)
```powershell
# Standard 8-model run (pure RL, no AI)
python mems_rl_optimizer.py

# Fresh run with GPU AI orchestrator + quiet overnight thermal pacing
python mems_rl_optimizer.py --fresh --orchestrate --overnight

# Resume existing run for 1 hour without popping up final GUI windows
python mems_rl_optimizer.py --max-seconds 3600 --no-show
```

**All CLI Flags (`mems_rl_optimizer.py`):**

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--run-dir <path>` | `./rl_runs` | Output directory for checkpoints, CSVs, `trends.db`, and dashboards. |
| `--fresh` | `False` | Wipe existing checkpoints/logs in `--run-dir` and start from baseline seeds. |
| `--models <list>` | `1,2,3,4,5,6,7,8` | Comma-separated subset of models to run (e.g., `1,4,6,8`). |
| `--report-interval <sec>` | `120.0` | Seconds between live console progress tables. |
| `--max-seconds <sec>` | `0.0` (`∞`) | Auto-stop timer in seconds (`0` = run until you type `stop` or press `Ctrl+C`). |
| `--branch-trials <N>` | `3500` | Trial budget per Branch-and-Prune exploration branch before promote/prune decision. |
| `--font-scale <float>` | `0.85` | Text scale for generated dashboard PNGs. |
| `--no-show` | `False` | Save final PNG dashboards without opening Matplotlib windows. |
| `--orchestrate` | `False` | Enable staggered supervisory check-ins via `mems_rl_orchestrator.py`. |
| `--orch-trials <N>` | `40000` | Per-model trials between staggered AI check-ins (`0` = time-only). |
| `--orch-interval <sec>` | `600.0` | Max seconds between staggered AI check-ins. |
| `--orch-cooldown <sec>` | `60.0` | Global minimum seconds between consecutive AI check-ins (`180s` in `--overnight`). |
| `--model-path <path>` | `file_paths.LLM_MODEL_PATH` | Path to local `.gguf` model file. |
| `--llm-backend <mode>` | `auto` | `auto`, `api`, `llama-server`, `llama-cpp-python`, or `heuristic`. |
| `--api-url <url>` | `None` | OpenAI-compatible base URL (e.g., `http://127.0.0.1:1234/v1`). |
| `--ngl <int>` | `99` | Number of layers to offload to GPU (`llama-server` / `llama-cpp-python`). |
| `--no-moe-cpu-offload` | `False` | Disable MoE expert CPU offload (use only if GPU VRAM $\ge 36\text{ GB}$). |
| `--overnight` / `--low-power` | `False` | Quiet/cool mode: lowers worker priority, adds CPU pacing, spaces AI calls (`180s`), and enables 30-min thermal breaks. |
| `--pace-ms <ms>` | `-1.0` (`0` or `15` overnight) | Sleep in milliseconds every 6 trials per worker (`0` disables). |
| `--break-every <sec>` | `-1.0` (`0` or `1800` overnight) | Seconds between full thermal cooldown breaks (`0` disables). |
| `--break-duration <sec>` | `60.0` | Duration of each thermal cooldown break in seconds. |

**Live Console Commands (while running):**
`status` (print metrics table) | `check` / `check 1-8` (trigger AI check-in) | `trends` (refresh `trends_report.md` + CSVs) | `snapshot` (save dashboard PNGs now) | `stop` (graceful save & exit).

---

### C. Empirical Trends Visualizer (`mems_trends_visualizer.py`)
```powershell
python mems_trends_visualizer.py                  # Save 5 PNG charts + open interactive tabbed viewer
python mems_trends_visualizer.py --no-show        # Save PNGs headlessly to rl_runs/trend_charts/
python mems_trends_visualizer.py --chart 3        # Jump directly to Chart 3
```
**Flags:** `--run-dir` (default `rl_runs`), `--out-dir` (default `<run-dir>/trend_charts`), `--font-scale` (default `0.90`), `--chart` (`all`, `1`–`5`), `--no-show`.  
**Viewer Controls:** Click tabs `[1]`–`[5]` or press keys `1`–`5`, `Left`, `Right`.

---

### D. Acoustic SPL Sweep Player (`mems_audio_player.py`)
```powershell
python mems_audio_player.py                       # Audition M1–M8 champions + overlapping array
python mems_audio_player.py --duration 12         # 12-second 20 Hz–20 kHz log chirp
```
**Flags:** `--run-dir` (default `rl_runs`), `--duration` (default `10.0` s).

---

## 6. Git Hygiene & Excluded Files

`.gitignore` is pre-configured to prevent committing private or oversized files:
- `file_paths_*.py` (personal/local machine paths)
- `*.pdf` (non-public reference papers and course guides)
- `*.gguf`, `*.bin`, `*.safetensors` (local LLM weights)
- `*.zip`, `*.db*`, `*.jsonl`, raw RL logs/checkpoints, and `rl_runs_backup*/`
