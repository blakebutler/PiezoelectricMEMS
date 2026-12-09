"""
MEMS Piezoelectric Speaker Array — Multi-Environment RL Evolutionary Optimizer
ECE 542 Final Project Companion Tool

Runs multiple parallel, locally isolated Reinforcement Learning (RL) + Evolutionary
agents simultaneously—each starting from a distinct literature-grounded MEMS base
arrangement and material stack—to optimize:
  - Frequency response (Mean SPL & Bass SPL in IEC 711 coupler)
  - Response flatness (low SPL standard deviation across 60 Hz - 15 kHz)
  - Reduced destructive phase interference (minimizing crossover dips)
  - Reduced overlapping resonances (wide, evenly spaced modal coverage)
  - Maximized usable audio bandwidth
  - Healthy vibration displacement amplitude (without unrealistic nonlinear excursions)
  - Low mechanical stress & high Safety Factor (SF >= 1.5) and low static warpage
  - Optimal Au electrode patterning (A/B/C/GND) & DRIE void/carve trench placement

Usage:
  python mems_rl_optimizer.py                       # Start or automatically RESUME until 'stop'
  python mems_rl_optimizer.py --fresh               # Wipe previous runs and start from baselines
  python mems_rl_optimizer.py --report-interval 120 # Progress report every 120s (default: 2 min)
  python mems_rl_optimizer.py --font-scale 1.1      # Adjust font size on generated visual reports
  python mems_rl_optimizer.py --max-seconds 300     # Optional timed run (auto-stops after 300s)

Interactive commands while running:
  status    -> Print an immediate progress report with variable deltas
  snapshot  -> Render latest visual dashboards right now without stopping
  stop      -> Gracefully stop all models, save checkpoints, and show visual reports
"""

import os
import sys
import csv
import json
import math
import time
import copy
import shutil
import random
import signal
import queue
import argparse
import threading
import multiprocessing as mp
from dataclasses import dataclass, asdict
from typing import List, Dict, Tuple, Optional

import numpy as np

# Ensure local directory is importable in spawned Windows worker processes
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import mems_speaker_designer as msd
import mems_trends_db as tdb
from mems_speaker_designer import (
    SpeakerUnit,
    Trench,
    Electrode,
    MATERIAL_STACKS,
    TOPOLOGIES,
    ELECTRODE_TYPES,
    simulate_array,
    generate_report_and_plots,
)


# ==============================================================================
# 1. DESIGN STATE, MODEL SPECIFICATIONS & BASELINE SEEDS
# ==============================================================================
DIE_SIZE_MM = 8.0
SNAP_MM = 0.25
MIN_UNIT_MM = 0.50
MAX_UNITS = 6
MIN_UNITS = 2
MAX_TRENCHES = 5
MAX_ELECTRODES = 24

ALLOWED_WEIGHT_KEYS = (
    "spl", "bass", "flatness", "dip", "overlap",
    "bw", "amp", "stress", "warp", "elec",
)
WEIGHT_MIN = 0.5
WEIGHT_MAX = 2.5

ACTIONS = [
    "resize_unit",
    "move_unit",
    "widen_without_f0_shift",
    "swap_topology",
    "flip_phase",
    "tune_phase_fine",
    "tune_voltage",
    "tune_damping",
    "diversify_resonance",
    "add_unit",
    "add_symmetric_twin_pair",
    "remove_unit",
    "symmetrize_layout",
    "pack_die_template",
    "swap_material",
    "add_void_trench",
    "add_carve_cutout",
    "adjust_or_remove_trench",
    "auto_pattern_unit_elecs",
    "add_au_electrode",
    "flip_electrode_type",
    "resize_move_electrode",
    "remove_electrode",
    "toggle_back_cavity",
]

REGIMES = (
    "low_sf",
    "high_ripple",
    "phase_dip",
    "underpacked",
    "clustered_f0",
    "polish",
)


@dataclass
class ModelSpec:
    model_id: str
    display_name: str
    description: str
    allowed_materials: List[str]
    weights: Dict[str, float]
    seed_offset: int
    allowed_topologies: Optional[List[str]] = None
    randomness: float = 1.0


def get_model_specs() -> List[ModelSpec]:
    """Defines 8 parallel RL models (4 paper wafers, 3 free hybrid explorers, 1 circular-only)."""
    return [
        ModelSpec(
            model_id="model_1_cheng_sputt_pzt",
            display_name="M1: Sputtered PZT (Cheng '23 Base)",
            description="SOI Sputtered PZT wafer; balanced full-range SPL, flatness & phase tuning",
            allowed_materials=["1"],
            weights={
                "spl": 1.0, "bass": 0.9, "flatness": 1.2, "dip": 1.3,
                "overlap": 1.1, "bw": 1.2, "amp": 0.8, "stress": 1.5, "warp": 0.7, "elec": 0.8,
            },
            seed_offset=101,
        ),
        ModelSpec(
            model_id="model_2_rfc_parylene",
            display_name="M2: RFC PZT + Parylene-C (Zheng '25 Base)",
            description="Rigid-Flexible Coupling sealed wafer; prioritizes low stress, bass & flatness",
            allowed_materials=["4"],
            weights={
                "spl": 1.0, "bass": 1.3, "flatness": 1.3, "dip": 1.2,
                "overlap": 1.1, "bw": 1.3, "amp": 0.9, "stress": 1.8, "warp": 1.0, "elec": 0.8,
            },
            seed_offset=202,
        ),
        ModelSpec(
            model_id="model_3_ceramic_high_spl",
            display_name="M3: Ceramic PZT-5H (Wang '19 Base)",
            description="High-d31 thinned ceramic PZT wafer; prioritizes high SPL & stroke safely",
            allowed_materials=["2"],
            weights={
                "spl": 1.4, "bass": 1.1, "flatness": 1.1, "dip": 1.2,
                "overlap": 1.1, "bw": 1.1, "amp": 1.1, "stress": 1.7, "warp": 0.7, "elec": 0.8,
            },
            seed_offset=303,
        ),
        ModelSpec(
            model_id="model_4_aln_pdms_sealed",
            display_name="M4: AlN + PDMS Seal (Xu '23 Base)",
            description="Lead-free AlN/SOI + PDMS wafer; prioritizes safety factor, bandwidth & low power",
            allowed_materials=["3"],
            weights={
                "spl": 1.3, "bass": 1.2, "flatness": 1.2, "dip": 1.2,
                "overlap": 1.2, "bw": 1.4, "amp": 1.0, "stress": 1.3, "warp": 0.8, "elec": 0.9,
            },
            seed_offset=404,
        ),
        ModelSpec(
            model_id="model_5_free_hybrid",
            display_name="M5: Multi-Material Hybrid Explorer",
            description="Unconstrained hybrid explorer across all 4 stacks, topologies, trenches & electrodes",
            allowed_materials=["1", "2", "3", "4"],
            weights={
                "spl": 1.1, "bass": 1.1, "flatness": 1.3, "dip": 1.4,
                "overlap": 1.2, "bw": 1.4, "amp": 0.9, "stress": 1.6, "warp": 0.8, "elec": 0.9,
            },
            seed_offset=505,
            randomness=1.35,
        ),
        ModelSpec(
            model_id="model_6_free_hybrid_quad",
            display_name="M6: Free Hybrid (Quad Sym Packer)",
            description="Free 4-stack explorer starting from a symmetric 4-unit hybrid bass/mid/tweeter quad",
            allowed_materials=["1", "2", "3", "4"],
            weights={
                "spl": 1.2, "bass": 1.2, "flatness": 1.4, "dip": 1.3,
                "overlap": 1.3, "bw": 1.3, "amp": 1.0, "stress": 1.5, "warp": 0.9, "elec": 1.0,
            },
            seed_offset=606,
            randomness=1.75,
        ),
        ModelSpec(
            model_id="model_7_free_hybrid_dense",
            display_name="M7: Free Hybrid (5-Unit Crossband)",
            description="Free 4-stack explorer starting from a 5-unit AlN/RFC/Ceram dense multi-band array",
            allowed_materials=["1", "2", "3", "4"],
            weights={
                "spl": 1.1, "bass": 1.3, "flatness": 1.5, "dip": 1.5,
                "overlap": 1.4, "bw": 1.4, "amp": 0.9, "stress": 1.7, "warp": 1.0, "elec": 1.0,
            },
            seed_offset=707,
            randomness=2.25,
        ),
        ModelSpec(
            model_id="model_8_circular_only",
            display_name="M8: Circular-Only Array (0,1) Mode",
            description="Restricted strictly to circular membranes ('o') across all 4 stacks with radial hex packing",
            allowed_materials=["1", "2", "3", "4"],
            allowed_topologies=["o"],
            weights={
                "spl": 1.3, "bass": 1.2, "flatness": 1.3, "dip": 1.4,
                "overlap": 1.3, "bw": 1.3, "amp": 1.0, "stress": 1.6, "warp": 0.8, "elec": 1.0,
            },
            seed_offset=808,
        ),
    ]


def _snap(val: float, lo: float = 0.0, hi: float = DIE_SIZE_MM) -> float:
    clamped = max(lo, min(hi, val))
    return round(clamped / SNAP_MM) * SNAP_MM


def _auto_electrodes_for_unit(u: SpeakerUnit, start_eid: int) -> Tuple[List[Electrode], int]:
    """Generates mode-matched Au-A/Au-B/Au-C electrodes for a single unit."""
    elecs: List[Electrode] = []
    eid = start_eid
    ux1, ux2 = min(u.x1, u.x2), max(u.x1, u.x2)
    uy1, uy2 = min(u.y1, u.y2), max(u.y1, u.y2)
    dx, dy = ux2 - ux1, uy2 - uy1
    long_x = dx >= dy
    margin = 0.08

    def _add(fL1: float, fL2: float, fW1: float, fW2: float, etype: str):
        nonlocal eid
        if long_x:
            ex1, ex2 = ux1 + fL1 * dx, ux1 + fL2 * dx
            ey1, ey2 = uy1 + fW1 * dy, uy1 + fW2 * dy
        else:
            ex1, ex2 = ux1 + fW1 * dx, ux1 + fW2 * dx
            ey1, ey2 = uy1 + fL1 * dy, uy1 + fL2 * dy
        elecs.append(Electrode(eid, etype, round(ex1, 3), round(ey1, 3), round(ex2, 3), round(ey2, 3)))
        eid += 1

    if u.topology == "b":
        _add(0.03, 0.22, margin, 1.0 - margin, "A")
        _add(0.26, 0.74, margin, 1.0 - margin, "B")
        _add(0.78, 0.97, margin, 1.0 - margin, "A")
    elif u.topology == "m":
        for a, b, et in [(0.02, 0.14, "A"), (0.17, 0.34, "B"), (0.37, 0.63, "A"), (0.66, 0.83, "B"), (0.86, 0.98, "A")]:
            _add(a, b, margin, 1.0 - margin, et)
    elif u.topology == "p":
        if u.aspect_ratio >= 2.0:
            _add(0.04, 0.28, 0.12, 0.88, "A")
            _add(0.34, 0.66, 0.12, 0.88, "B")
            _add(0.72, 0.96, 0.12, 0.88, "A")
        else:
            _add(0.05, 0.95, 0.05, 0.95, "A")
            _add(0.25, 0.75, 0.25, 0.75, "B")
    elif u.topology == "c":
        _add(0.02, 0.68, margin, 1.0 - margin, "A")
    elif u.topology == "r":
        # Non-overlapping segmented outer-ring + center Au electrodes (Zheng et al. inspired)
        _add(0.04, 0.22, 0.06, 0.94, "A")
        _add(0.78, 0.96, 0.06, 0.94, "A")
        _add(0.28, 0.72, 0.22, 0.78, "B")
    else:  # "o" (dual-ring matching circular (0,1) mode curvature node at r = 0.707*R -> ~81% eta!)
        _add(0.22, 0.78, 0.22, 0.78, "A")
        _add(0.03, 0.18, 0.22, 0.78, "B")
        _add(0.82, 0.97, 0.22, 0.78, "B")
        _add(0.22, 0.78, 0.03, 0.18, "B")
        _add(0.22, 0.78, 0.82, 0.97, "B")

    return elecs, eid


def _valid_topologies_for_material(mat_key: str, spec: Optional[ModelSpec] = None) -> List[str]:
    """Valid topologies for a material stack, honoring any model-level allowed_topologies cap."""
    st = MATERIAL_STACKS[mat_key]
    base = list(TOPOLOGIES.keys()) if st.has_flex_hinge else [k for k in TOPOLOGIES.keys() if k != "r"]
    if spec is not None and spec.allowed_topologies:
        filtered = [t for t in base if t in spec.allowed_topologies]
        return filtered if filtered else list(spec.allowed_topologies)
    return base


def _ar_is_valid(topo: str, dx: float, dy: float) -> bool:
    """
    Enforces physically sound aspect-ratio bounds for every topology:
      - 1D Euler-Bernoulli beams ('m' BRG3 >= 2.0, 'b' BRG1 >= 1.5, 'c' CANT >= 1.25) so transverse
        plate/torsional modes never drop below longitudinal bending modes!
      - Circular membrane ('o') strictly square bounding box (AR <= 1.05).
      - RFC piston ('r') quasi-square (1.0 <= AR <= 2.2); clamped plate ('p') 1.0 <= AR <= 5.0.
    """
    ar = max(dx, dy) / max(min(dx, dy), 1e-9)
    if topo == "o":
        return ar <= 1.05
    if topo == "r":
        return ar <= 2.2
    if topo == "p":
        return ar <= 5.0
    if topo == "m":
        return 2.0 <= ar <= 6.0
    if topo == "b":
        return 1.5 <= ar <= 6.0
    if topo == "c":
        return 1.25 <= ar <= 6.0
    return ar <= 6.0


def _elecs_overlap(a: Electrode, b: Electrode, pad_mm: float = 0.05) -> bool:
    return not (
        a.xmax + pad_mm <= b.xmin + 1e-9
        or b.xmax + pad_mm <= a.xmin + 1e-9
        or a.ymax + pad_mm <= b.ymin + 1e-9
        or b.ymax + pad_mm <= a.ymin + 1e-9
    )


def _trench_overlaps_any_unit(t: Trench, units: List[SpeakerUnit], pad_mm: float = 0.0) -> bool:
    for u in units:
        ux1, ux2 = min(u.x1, u.x2), max(u.x1, u.x2)
        uy1, uy2 = min(u.y1, u.y2), max(u.y1, u.y2)
        if not (t.xmax + pad_mm <= ux1 + 1e-9 or ux2 + pad_mm <= t.xmin + 1e-9 or t.ymax + pad_mm <= uy1 + 1e-9 or uy2 + pad_mm <= t.ymin + 1e-9):
            return True
    return False


def _trench_isolates_any_pair(t: Trench, units: List[SpeakerUnit]) -> bool:
    for i in range(len(units)):
        for j in range(i + 1, len(units)):
            if msd.pair_isolated_by_trench(units[i], units[j], [t]):
                return True
    return False


def build_seed_state(spec: ModelSpec) -> Dict:
    """Creates a clean, physically valid baseline arrangement for each model."""
    units: List[SpeakerUnit] = []
    trenches: List[Trench] = []

    if spec.model_id == "model_1_cheng_sputt_pzt":
        # Cheng et al. (2023) 3-unit monolithic sputtered PZT array
        units = [
            SpeakerUnit(1, "m", "1", 1.0, 1.5, 2.5, 6.5, phase_deg=0.0),
            SpeakerUnit(2, "p", "1", 3.0, 1.5, 4.5, 6.5, phase_deg=0.0),
            SpeakerUnit(3, "b", "1", 5.0, 1.5, 6.5, 6.5, phase_deg=0.0),
        ]
    elif spec.model_id == "model_2_rfc_parylene":
        # Zheng et al. (2025) RFC PZT + Parylene-C multi-band array (all valid ARs)
        units = [
            SpeakerUnit(1, "r", "4", 0.75, 1.0, 3.75, 4.0, phase_deg=0.0),   # Low-freq RFC piston (3x3, AR=1.0)
            SpeakerUnit(2, "b", "4", 4.50, 1.0, 7.50, 2.75, phase_deg=0.0),  # Mid-freq bridge (3x1.75, AR=1.71)
            SpeakerUnit(3, "p", "4", 1.00, 4.75, 4.25, 6.75, phase_deg=0.0), # High-freq plate (3.25x2, AR=1.62)
        ]
    elif spec.model_id == "model_3_ceramic_high_spl":
        # Wang et al. (2019) Ceramic PZT-5H circular + bridge + plate
        units = [
            SpeakerUnit(1, "o", "2", 0.75, 0.75, 4.00, 4.00, phase_deg=0.0), # Low/mid circular membrane (3.25x3.25)
            SpeakerUnit(2, "b", "2", 4.50, 0.75, 7.50, 2.50, phase_deg=0.0), # Mid bridge (3x1.75, AR=1.71)
            SpeakerUnit(3, "p", "2", 1.00, 4.75, 4.50, 7.00, phase_deg=0.0), # High plate
        ]
    elif spec.model_id == "model_4_aln_pdms_sealed":
        # Xu et al. (2023) AlN + 15 um PDMS sealed array
        units = [
            SpeakerUnit(1, "c", "3", 0.50, 1.00, 3.75, 3.25, phase_deg=0.0), # Low cantilever (3.25x2.25, AR=1.44)
            SpeakerUnit(2, "b", "3", 4.25, 1.00, 7.50, 3.00, phase_deg=0.0), # Mid bridge (3.25x2.0, AR=1.62)
            SpeakerUnit(3, "p", "3", 1.00, 4.75, 4.50, 6.75, phase_deg=0.0), # High plate
        ]
    elif spec.model_id == "model_6_free_hybrid_quad":
        # M6 Free Hybrid #2: Symmetric 4-unit Quad (Center-Bottom RFC + Center-Top Ceram BRG3 + Twin AlN Tweeters)
        units = [
            SpeakerUnit(1, "r", "4", 1.00, 0.50, 7.00, 3.50, phase_deg=0.0),    # Wide RFC bass (6.0x3.0, AR=2.0)
            SpeakerUnit(2, "m", "2", 1.25, 3.75, 6.75, 5.50, phase_deg=180.0),  # Ceramic BRG3 mid (5.5x1.75, AR=3.14)
            SpeakerUnit(3, "b", "3", 0.75, 6.00, 3.75, 7.50, phase_deg=0.0),    # Left AlN tweeter (3.0x1.5, AR=2.0)
            SpeakerUnit(4, "b", "3", 4.25, 6.00, 7.25, 7.50, phase_deg=0.0),    # Right AlN tweeter (3.0x1.5, AR=2.0)
        ]
    elif spec.model_id == "model_7_free_hybrid_dense":
        # M7 Free Hybrid #3: 5-unit Crossband Dense Explorer (Center AlN CANT + Twin RFC Mid + Twin Sputt-PZT Tweeter)
        units = [
            SpeakerUnit(1, "c", "3", 2.50, 0.50, 5.50, 7.25, phase_deg=0.0),    # Center AlN woofer (6.75x3.0, AR=2.25)
            SpeakerUnit(2, "r", "4", 0.50, 0.75, 2.00, 3.75, phase_deg=90.0),   # Left-low RFC mid (3.0x1.5, AR=2.0)
            SpeakerUnit(3, "r", "4", 6.00, 0.75, 7.50, 3.75, phase_deg=90.0),   # Right-low RFC mid (3.0x1.5, AR=2.0)
            SpeakerUnit(4, "p", "1", 0.50, 4.75, 2.00, 7.50, phase_deg=180.0),  # Left-high Sputt-PZT tweeter
            SpeakerUnit(5, "p", "1", 6.00, 4.75, 7.50, 7.50, phase_deg=180.0),  # Right-high Sputt-PZT tweeter
        ]
        trenches = [
            Trench(1, 2.00, 1.00, 2.25, 6.00, mode="void"),
            Trench(2, 5.75, 1.00, 6.00, 6.00, mode="void"),
        ]
    elif spec.model_id == "model_8_circular_only":
        # M8 Circular-Only Explorer: Large Central Woofer Ringed by Symmetric Circular Mid/Tweeters
        units = [
            SpeakerUnit(1, "o", "3", 2.25, 2.25, 5.75, 5.75, phase_deg=0.0),    # 3.5 mm AlN center woofer
            SpeakerUnit(2, "o", "2", 0.50, 0.50, 2.50, 2.50, phase_deg=180.0),  # 2.0 mm Ceram mid-low (BL)
            SpeakerUnit(3, "o", "2", 5.50, 0.50, 7.50, 2.50, phase_deg=180.0),  # 2.0 mm Ceram mid-low (BR)
            SpeakerUnit(4, "o", "4", 0.75, 5.50, 2.50, 7.25, phase_deg=45.0),   # 1.75 mm RFC tweeter (TL)
            SpeakerUnit(5, "o", "4", 5.50, 5.50, 7.25, 7.25, phase_deg=45.0),   # 1.75 mm RFC tweeter (TR)
        ]
    else:
        # Model 5: Free Multi-Material Hybrid Explorer
        units = [
            SpeakerUnit(1, "r", "4", 0.75, 0.75, 3.75, 3.75, phase_deg=0.0), # RFC Parylene woofer (3x3, AR=1.0)
            SpeakerUnit(2, "m", "1", 4.50, 0.75, 7.50, 2.25, phase_deg=0.0), # Sputt-PZT BRG3 mid (3.0x1.5, AR=2.0)
            SpeakerUnit(3, "p", "3", 1.00, 4.50, 4.50, 6.75, phase_deg=0.0), # AlN+PDMS tweeter
        ]
        trenches = [
            Trench(1, 3.75, 0.75, 4.25, 3.75, mode="void"),
        ]

    # Auto-pattern initial mode-matched Au electrodes
    electrodes: List[Electrode] = []
    eid = 1
    for u in units:
        u_elecs, eid = _auto_electrodes_for_unit(u, eid)
        electrodes.extend(u_elecs)

    return {
        "units": [asdict(u) for u in units],
        "trenches": [asdict(t) for t in trenches],
        "electrodes": [asdict(e) for e in electrodes],
        "shared_cavity": False,
        "include_stress": True,
        "V_rms": 3.5,
        "next_uid": len(units) + 1,
        "next_tid": len(trenches) + 1,
        "next_eid": eid,
    }


def _state_to_objects(state: Dict) -> Tuple[List[SpeakerUnit], List[Trench], List[Electrode]]:
    units = [SpeakerUnit(**u) for u in state["units"]]
    trenches = [Trench(**t) for t in state["trenches"]]
    electrodes = [Electrode(**e) for e in state["electrodes"]]
    return units, trenches, electrodes


def _units_overlap(a: SpeakerUnit, b: SpeakerUnit, pad_mm: float = 0.0) -> bool:
    if a.topology == "o" and b.topology == "o":
        # True Euclidean circle-to-circle distance allows tight radial / hexagonal packing
        ra = 0.5 * min(a.dx_mm, a.dy_mm)
        rb = 0.5 * min(b.dx_mm, b.dy_mm)
        cxa, cya = a.center_mm
        cxb, cyb = b.center_mm
        return math.hypot(cxa - cxb, cya - cyb) < (ra + rb + pad_mm - 1e-9)
    ax1, ax2 = min(a.x1, a.x2), max(a.x1, a.x2)
    ay1, ay2 = min(a.y1, a.y2), max(a.y1, a.y2)
    bx1, bx2 = min(b.x1, b.x2), max(b.x1, b.x2)
    by1, by2 = min(b.y1, b.y2), max(b.y1, b.y2)
    return not (ax2 + pad_mm <= bx1 + 1e-9 or bx2 + pad_mm <= ax1 + 1e-9 or ay2 + pad_mm <= by1 + 1e-9 or by2 + pad_mm <= ay1 + 1e-9)


def _prune_orphan_electrodes(units: List[SpeakerUnit], electrodes: List[Electrode]) -> List[Electrode]:
    """Keeps only electrodes that overlap at least one active unit."""
    kept = []
    for e in electrodes:
        for u in units:
            ux1, ux2 = min(u.x1, u.x2), max(u.x1, u.x2)
            uy1, uy2 = min(u.y1, u.y2), max(u.y1, u.y2)
            if min(ux2, e.xmax) > max(ux1, e.xmin) + 1e-6 and min(uy2, e.ymax) > max(uy1, e.ymin) + 1e-6:
                kept.append(e)
                break
    return kept


# ==============================================================================
# 2. MULTI-OBJECTIVE REWARD & METRICS EVALUATION
# ==============================================================================
def _compute_symmetry_metrics(units: List[SpeakerUnit]) -> Tuple[float, float]:
    """
    Computes (mirror_symmetry [0..1], centroid_offset_mm) on the 8x8 mm die.
    Checks best-of Left-Right (X=4 mm) and Top-Bottom (Y=4 mm) mirror overlap so
    both centered units and mirrored twin pairs score high symmetry.
    """
    if not units:
        return 0.0, 0.0
    total_area = sum(max(u.dx_mm * u.dy_mm, 1e-6) for u in units)
    cx_w = sum(u.center_mm[0] * u.dx_mm * u.dy_mm for u in units) / total_area
    cy_w = sum(u.center_mm[1] * u.dx_mm * u.dy_mm for u in units) / total_area
    centroid_err = math.hypot(cx_w - 0.5 * DIE_SIZE_MM, cy_w - 0.5 * DIE_SIZE_MM)

    def _axis_mirror(axis: str) -> float:
        matched_area = 0.0
        for u in units:
            ux1, ux2 = min(u.x1, u.x2), max(u.x1, u.x2)
            uy1, uy2 = min(u.y1, u.y2), max(u.y1, u.y2)
            if axis == "x":
                mx1, mx2 = DIE_SIZE_MM - ux2, DIE_SIZE_MM - ux1
                my1, my2 = uy1, uy2
            else:
                mx1, mx2 = ux1, ux2
                my1, my2 = DIE_SIZE_MM - uy2, DIE_SIZE_MM - uy1
            best_ov = 0.0
            for v in units:
                if v.topology != u.topology or v.material != u.material:
                    continue
                vx1, vx2 = min(v.x1, v.x2), max(v.x1, v.x2)
                vy1, vy2 = min(v.y1, v.y2), max(v.y1, v.y2)
                ov_w = max(0.0, min(mx2, vx2) - max(mx1, vx1))
                ov_h = max(0.0, min(my2, vy2) - max(my1, vy1))
                best_ov = max(best_ov, ov_w * ov_h)
            matched_area += best_ov
        return min(1.0, matched_area / total_area)

    return max(_axis_mirror("x"), _axis_mirror("y")), centroid_err


def evaluate_design(state: Dict, weights: Dict[str, float]) -> Tuple[float, Dict[str, float]]:
    """
    Runs the analytical MEMS array simulator and returns (scalar_reward, metrics_dict).
    Balances SPL, bass, flatness, interference dip, resonance spacing, usable bandwidth,
    vibration amplitude, mechanical safety factor, static warpage, and electrode efficiency.
    """
    units, trenches, electrodes = _state_to_objects(state)
    if not units:
        return -100.0, {}

    sim = simulate_array(
        units,
        V_rms=state.get("V_rms", 3.5),
        include_stress=state.get("include_stress", True),
        shared_back_cavity=state.get("shared_cavity", False),
        trenches=trenches,
        electrodes=electrodes,
    )
    freqs = sim["freqs"]
    spl = sim["spl_total"]
    interf = sim["interference_dB"]
    results = sim["results"]

    # 1. Frequency response SPL & bass coverage
    mean_spl = float(sim["mean_spl_60_15k"])
    mask_bass = (freqs >= 60.0) & (freqs <= 300.0)
    bass_spl = float(np.mean(spl[mask_bass]))
    flatness_std = float(sim["flatness_std_dB"])

    # 2. Phase interference / destructive cancellation
    worst_dip = float(sim["worst_dip_dB"])  # negative value (e.g. -18.0 dB)
    mask_audio = (freqs >= 60.0) & (freqs <= 15000.0)
    mean_cancel_loss = float(np.mean(np.maximum(-interf[mask_audio], 0.0)))

    # 3. Resonance overlap, audible-band span & anti-dead-unit check
    # Only count units that resonate inside the audible band (150 Hz - 18.5 kHz) and contribute acoustically
    audible_f_res = []
    dead_unit_penalty = 0.0
    for r in results:
        f_r = float(r["f_loaded"])
        u_peak_spl = float(np.max(r["spl_unit"][mask_audio]))
        u_w_pk = float(r["w_peak_um"])
        if 150.0 <= f_r <= 18500.0 and u_peak_spl >= (mean_spl - 16.0) and u_w_pk >= 0.4:
            audible_f_res.append(f_r)
        else:
            # Penalize ultrasonic/dummy units that don't actually contribute to audio output
            dead_unit_penalty += 1.0
            if f_r > 22000.0:
                dead_unit_penalty += 0.6

    audible_f_res.sort()
    overlap_penalty = 0.0
    if len(audible_f_res) >= 2:
        for i in range(len(audible_f_res) - 1):
            ratio = audible_f_res[i + 1] / max(audible_f_res[i], 1.0)
            if ratio < 1.65:
                overlap_penalty += (1.65 - ratio) / 0.65
        res_span_decades = math.log10(audible_f_res[-1] / audible_f_res[0])
    else:
        overlap_penalty = 1.2
        res_span_decades = 0.0

    # Reward multi-band coverage across Low (<2.5 kHz), Mid (2.5-8 kHz), High (8-18.5 kHz)
    bands_covered = (
        (1 if any(f < 2500.0 for f in audible_f_res) else 0)
        + (1 if any(2500.0 <= f < 8000.0 for f in audible_f_res) else 0)
        + (1 if any(8000.0 <= f <= 18500.0 for f in audible_f_res) else 0)
    )

    # 3b. Non-Overlapping Band Specialization (Anti-Monopoly & Anti-Filler, Twin-Fair)
    # Near-tie split share credits identical symmetric twin units fairly instead of punishing Twin #2 as 0% filler!
    u_mags = np.array([np.abs(r["U_complex"][mask_audio]) for r in results])  # (N, F)
    max_u_f = np.max(u_mags, axis=0, keepdims=True)
    near_max = (u_mags >= 0.94 * np.maximum(max_u_f, 1e-30)).astype(float)
    near_cnt = np.maximum(np.sum(near_max, axis=0, keepdims=True), 1.0)
    dom_shares = [float(np.mean(near_max[i] / near_cnt[0])) for i in range(len(results))]
    max_unit_share = max(dom_shares) if dom_shares else 1.0
    min_share_req = min(0.12, 0.45 / max(len(results), 1))
    n_distinct_owners = sum(1 for sh in dom_shares if sh >= min_share_req)

    monopoly_penalty = 0.0
    filler_penalty = 0.0
    if len(results) >= 2:
        if max_unit_share > 0.58:
            monopoly_penalty = 30.0 * (max_unit_share - 0.58)
        for sh in dom_shares:
            if sh < min_share_req:
                filler_penalty += 18.0 * (min_share_req - sh)

    # Pairwise log-bandwidth overlap penalty (discourages one bar swallowing another in Panel 6)
    bw_overlap_pen = 0.0
    for i in range(len(results)):
        lo1, hi1 = math.log10(max(results[i]["bw_range"][0], 20.0)), math.log10(max(results[i]["bw_range"][1], 21.0))
        for j in range(i + 1, len(results)):
            lo2, hi2 = math.log10(max(results[j]["bw_range"][0], 20.0)), math.log10(max(results[j]["bw_range"][1], 21.0))
            ov = max(0.0, min(hi1, hi2) - max(lo1, lo2))
            min_span = max(min(hi1 - lo1, hi2 - lo2), 0.15)
            # Only penalize heavy (>55%) containment/overlap between two units' bands
            ov_frac = ov / min_span
            if ov_frac > 0.55:
                bw_overlap_pen += (ov_frac - 0.55) * 4.5

    # 4. Usable audio bandwidth (% of log-frequency 20Hz-20kHz within 12 dB of mean SPL and >= 80 dB)
    spl_floor = max(80.0, mean_spl - 12.0)
    usable_bw_pct = 100.0 * float(np.mean(spl >= spl_floor))

    # 5. Vibration amplitude (healthy stroke: reward 2-60 um; HARD penalty above 100 um nonlinear/cavity limit)
    w_peaks = [float(r["w_peak_um"]) for r in results]
    med_w_peak = float(np.median(w_peaks))
    max_w_peak = float(np.max(w_peaks))
    if med_w_peak <= 0.1:
        amp_score = -2.0
    else:
        amp_score = min(math.log10(med_w_peak + 1.0) / math.log10(45.0), 1.15)
    # Steep feasibility penalty for unrealistic excursions (> 100 um risks nonlinear snap-through / bottom-out)
    stroke_violation_penalty = 0.0
    for wp in w_peaks:
        if wp > 100.0:
            stroke_violation_penalty += 0.35 * (wp - 100.0)

    # 6. Mechanical stress, safety factor, dielectric breakdown field & static warpage
    sfs = [float(r["safety_factor"]) for r in results]
    min_sf = float(np.min(sfs))
    max_stress = float(np.max([r["sigma_total_MPa"] for r in results]))
    max_warp = float(np.max([r["delta_warp_um"] for r in results]))

    # Dielectric breakdown / depoling guardrail: E_peak = V_rms * sqrt(2) / h_piezo
    # Keep PZT <= 8 MV/m and AlN <= 30 MV/m to prevent thin-piezo + high-voltage exploits
    v_peak = float(state.get("V_rms", 3.5)) * math.sqrt(2.0)
    ebreak_penalty = 0.0
    for r in results:
        st = r["stack"]
        h_piezo = st.layers[st.piezo_idx].h
        e_field_MV_m = (v_peak / max(h_piezo, 1e-9)) * 1e-6
        e_limit = 30.0 if "aln" in st.layers[st.piezo_idx].name.lower() else 8.0
        if e_field_MV_m > e_limit:
            ebreak_penalty += 12.0 * (e_field_MV_m / e_limit - 1.0)

    # Steep safety factor penalty below 1.2 (fracture risk), saturating bonus up to SF=2.5
    if min_sf < 1.0:
        sf_score = -18.0 * (1.0 - min_sf) - 4.0
    elif min_sf < 1.5:
        sf_score = -4.0 + 8.0 * (min_sf - 1.0)  # ramps from -4 to 0
    else:
        sf_score = min(4.0, 2.5 * (min_sf - 1.5))

    # 7. Electrode coupling efficiency, anti-unpowered-unit guard, aspect-ratio guard & die utilization
    unit_effs = [float(r["elec_modal_eff"]) for r in results]
    mean_elec_eff = float(np.mean(unit_effs))
    # Prevent deleting all electrodes on a unit to steal default_cov=70% for free!
    unpowered_penalty = sum(25.0 for r in results if not r["has_custom_elec"])
    # Prevent legacy/mutated invalid aspect ratios (e.g. square 1D BRG3/BRG1 beams)
    ar_violation_penalty = sum(
        25.0 for u in units if not _ar_is_valid(u.topology, u.dx_mm, u.dy_mm)
    )
    # Prevent any single giant unit from hogging > 45% of the entire 8x8 mm die
    single_unit_hog_pen = sum(
        1.5 * max(0.0, (100.0 * float(r["net_area_mm2"]) / (DIE_SIZE_MM ** 2)) - 45.0)
        for r in results
    )
    # Prevent starving any single unit's electrodes (e.g. eta=2%) to hide crossover dips
    low_eff_penalty = sum(14.0 * max(0.0, 0.35 - eff) for eff in unit_effs)
    total_power = float(sim["total_power_1kHz_mW"])
    total_C_nF = float(sum(r["C_nF"] for r in results))
    # Cap realistic MEMS driver capacitive load (<= 150 nF prevents 400+ nF ultra-thin PZT slabs)
    cap_penalty = 0.045 * max(0.0, total_C_nF - 150.0)
    area_pct = 100.0 * float(sim["total_area_mm2"]) / (DIE_SIZE_MM ** 2)
    # Encourage healthy 40-76% die packing (clean multi-unit arrays without losing anchor margins)
    area_term = (
        -0.35 * max(0.0, 32.0 - area_pct)
        + 0.14 * min(area_pct, 76.0)
        - 0.10 * max(0.0, area_pct - 82.0)
        - single_unit_hog_pen
    )
    mirror_sym, centroid_err = _compute_symmetry_metrics(units)
    sym_term = 3.2 * mirror_sym - 0.8 * centroid_err
    # Small parsimony cost so agent only keeps trenches & extra electrodes that truly help
    clutter_penalty = 0.65 * len(trenches) + 0.15 * max(0, len(electrodes) - 4 * len(units))

    # --- Composite Multi-Objective Reward ---
    # SPL saturates softly above 118 dB so agent doesn't chase unsafe stress/stroke for extreme SPL
    spl_term = min(mean_spl - 75.0, 43.0) * 0.65
    bass_term = min(bass_spl - 65.0, 42.0) * 0.45
    flat_term = -1.65 * flatness_std
    dip_term = 0.42 * max(worst_dip, -35.0) - 1.4 * mean_cancel_loss
    overlap_term = (
        -5.5 * overlap_penalty
        + 6.5 * min(res_span_decades, 1.5)
        + 4.0 * bands_covered
        + 3.0 * n_distinct_owners
        - 8.5 * dead_unit_penalty
        - monopoly_penalty
        - filler_penalty
        - bw_overlap_pen
    )
    bw_term = 0.22 * usable_bw_pct
    amp_term = 4.5 * amp_score - stroke_violation_penalty
    stress_term = 1.6 * sf_score - ebreak_penalty
    warp_term = -0.045 * max(0.0, max_warp - 25.0) - 0.35 * max(0.0, max_warp - 110.0)
    elec_term = 6.0 * mean_elec_eff - low_eff_penalty - unpowered_penalty - 0.15 * max(0.0, total_power - 8.0) - cap_penalty

    ref_score = (
        spl_term + bass_term + flat_term + dip_term + overlap_term
        + bw_term + amp_term + stress_term + warp_term + elec_term
        + area_term + sym_term - clutter_penalty - ar_violation_penalty
    )

    reward = (
        weights.get("spl", 1.0) * spl_term
        + weights.get("bass", 1.0) * bass_term
        + weights.get("flatness", 1.0) * flat_term
        + weights.get("dip", 1.0) * dip_term
        + weights.get("overlap", 1.0) * overlap_term
        + weights.get("bw", 1.0) * bw_term
        + weights.get("amp", 1.0) * amp_term
        + weights.get("stress", 1.0) * stress_term
        + weights.get("warp", 1.0) * warp_term
        + weights.get("elec", 1.0) * elec_term
        + area_term
        + sym_term
        - clutter_penalty
        - ar_violation_penalty
    )
    if not math.isfinite(reward) or not math.isfinite(ref_score):
        return -1e6, {}

    metrics = {
        "reward": round(float(reward), 3),
        "ref_score": round(float(ref_score), 3),
        "mean_spl_dB": round(mean_spl, 2),
        "bass_spl_dB": round(bass_spl, 2),
        "flatness_std_dB": round(flatness_std, 2),
        "worst_dip_dB": round(worst_dip, 2),
        "mean_cancel_dB": round(mean_cancel_loss, 2),
        "usable_bw_pct": round(usable_bw_pct, 1),
        "res_overlap": round(overlap_penalty, 3),
        "res_span_dec": round(res_span_decades, 2),
        "med_w_peak_um": round(med_w_peak, 2),
        "min_sf": round(min_sf, 2),
        "max_stress_MPa": round(max_stress, 1),
        "max_warp_um": round(max_warp, 1),
        "mean_elec_eff_pct": round(100.0 * mean_elec_eff, 1),
        "max_unit_share_pct": round(100.0 * max_unit_share, 1),
        "total_C_nF": round(total_C_nF, 1),
        "power_mW": round(total_power, 3),
        "area_pct": round(area_pct, 1),
        "symmetry_pct": round(100.0 * mirror_sym, 1),
        "n_units": len(units),
        "n_elecs": len(electrodes),
        "n_trenches": len(trenches),
        "shared_cavity": 1 if state.get("shared_cavity", False) else 0,
    }
    return float(reward), metrics


# ==============================================================================
# 3. RL MUTATION OPERATORS & ADAPTIVE POLICY AGENT
# ==============================================================================
def apply_action(state: Dict, action: str, spec: ModelSpec, rng: random.Random) -> Tuple[Dict, bool]:
    """Applies a single structured MEMS design action to a deep-copied state. Returns (new_state, changed)."""
    s = copy.deepcopy(state)
    units, trenches, electrodes = _state_to_objects(s)
    changed = False

    if action == "resize_unit" and units:
        idx = rng.randrange(len(units))
        u = units[idx]
        ux1, ux2 = min(u.x1, u.x2), max(u.x1, u.x2)
        uy1, uy2 = min(u.y1, u.y2), max(u.y1, u.y2)
        step = rng.choice([-0.75, -0.5, -0.25, 0.25, 0.5, 0.75])
        nx1, nx2, ny1, ny2 = ux1, ux2, uy1, uy2
        if u.topology == "o":
            # Circular membranes scale radially keeping square dx == dy bounding box!
            d_cur = min(ux2 - ux1, uy2 - uy1)
            d_new = _snap(d_cur + step, MIN_UNIT_MM, 5.5)
            cx, cy = 0.5 * (ux1 + ux2), 0.5 * (uy1 + uy2)
            nx1 = _snap(cx - 0.5 * d_new, 0.25, DIE_SIZE_MM - 0.25 - d_new)
            ny1 = _snap(cy - 0.5 * d_new, 0.25, DIE_SIZE_MM - 0.25 - d_new)
            nx2, ny2 = round(nx1 + d_new, 2), round(ny1 + d_new, 2)
        else:
            edge = rng.randrange(4)
            if edge == 0:
                nx1 = _snap(ux1 + step, 0.25, ux2 - MIN_UNIT_MM)
            elif edge == 1:
                nx2 = _snap(ux2 + step, ux1 + MIN_UNIT_MM, DIE_SIZE_MM - 0.25)
            elif edge == 2:
                ny1 = _snap(uy1 + step, 0.25, uy2 - MIN_UNIT_MM)
            else:
                ny2 = _snap(uy2 + step, uy1 + MIN_UNIT_MM, DIE_SIZE_MM - 0.25)

        if (nx2 - nx1) >= MIN_UNIT_MM and (ny2 - ny1) >= MIN_UNIT_MM and (nx1, nx2, ny1, ny2) != (ux1, ux2, uy1, uy2) and _ar_is_valid(u.topology, nx2 - nx1, ny2 - ny1):
            cand = SpeakerUnit(u.uid, u.topology, u.material, nx1, ny1, nx2, ny2, u.phase_deg, u.Q_factor)
            if not any(_units_overlap(cand, other, pad_mm=0.25) for j, other in enumerate(units) if j != idx):
                units[idx] = cand
                # Rescale electrodes that belonged to this unit cleanly if they were auto-patterned
                old_dx, old_dy = max(ux2 - ux1, 1e-6), max(uy2 - uy1, 1e-6)
                new_dx, new_dy = nx2 - nx1, ny2 - ny1
                for e in electrodes:
                    if e.xmin >= ux1 - 0.05 and e.xmax <= ux2 + 0.05 and e.ymin >= uy1 - 0.05 and e.ymax <= uy2 + 0.05:
                        fx1, fx2 = (e.xmin - ux1) / old_dx, (e.xmax - ux1) / old_dx
                        fy1, fy2 = (e.ymin - uy1) / old_dy, (e.ymax - uy1) / old_dy
                        e.x1, e.x2 = round(nx1 + fx1 * new_dx, 3), round(nx1 + fx2 * new_dx, 3)
                        e.y1, e.y2 = round(ny1 + fy1 * new_dy, 3), round(ny1 + fy2 * new_dy, 3)
                changed = True

    elif action == "widen_without_f0_shift" and units:
        # Grow the shorter width W (for beams c/b/m) strictly keeping W_new <= L so f0 stays locked!
        beam_idxs = [i for i, uu in enumerate(units) if uu.topology in ("c", "b", "m") and uu.W < uu.L - 0.00024]
        if beam_idxs:
            idx = rng.choice(beam_idxs)
            u = units[idx]
            ux1, ux2 = min(u.x1, u.x2), max(u.x1, u.x2)
            uy1, uy2 = min(u.y1, u.y2), max(u.y1, u.y2)
            dx, dy = ux2 - ux1, uy2 - uy1
            step = rng.choice([0.25, 0.5, 0.75, 1.0])
            nx1, nx2, ny1, ny2 = ux1, ux2, uy1, uy2
            if dy < dx:
                # L is horizontal (dx); grow vertical width symmetrically or one side without exceeding dx
                half = _snap(0.5 * step)
                if half > 0 and (dy + 2 * half) <= dx + 1e-6:
                    ny1 = _snap(uy1 - half, 0.25, uy1)
                    ny2 = _snap(uy2 + half, uy2, DIE_SIZE_MM - 0.25)
                elif (dy + step) <= dx + 1e-6:
                    if rng.random() < 0.5:
                        ny1 = _snap(uy1 - step, 0.25, uy1)
                    else:
                        ny2 = _snap(uy2 + step, uy2, DIE_SIZE_MM - 0.25)
                if (ny2 - ny1) > dx:
                    ny2 = round(ny1 + dx, 2)
            else:
                half = _snap(0.5 * step)
                if half > 0 and (dx + 2 * half) <= dy + 1e-6:
                    nx1 = _snap(ux1 - half, 0.25, ux1)
                    nx2 = _snap(ux2 + half, ux2, DIE_SIZE_MM - 0.25)
                elif (dx + step) <= dy + 1e-6:
                    if rng.random() < 0.5:
                        nx1 = _snap(ux1 - step, 0.25, ux1)
                    else:
                        nx2 = _snap(ux2 + step, ux2, DIE_SIZE_MM - 0.25)
                if (nx2 - nx1) > dy:
                    nx2 = round(nx1 + dy, 2)
            nw, nh = nx2 - nx1, ny2 - ny1
            if (nx1, nx2, ny1, ny2) != (ux1, ux2, uy1, uy2) and _ar_is_valid(u.topology, nw, nh):
                cand = SpeakerUnit(u.uid, u.topology, u.material, nx1, ny1, nx2, ny2, u.phase_deg, u.Q_factor)
                if not any(_units_overlap(cand, other, pad_mm=0.25) for j, other in enumerate(units) if j != idx):
                    units[idx] = cand
                    old_dx, old_dy = max(dx, 1e-6), max(dy, 1e-6)
                    for e in electrodes:
                        if e.xmin >= ux1 - 0.05 and e.xmax <= ux2 + 0.05 and e.ymin >= uy1 - 0.05 and e.ymax <= uy2 + 0.05:
                            fx1, fx2 = (e.xmin - ux1) / old_dx, (e.xmax - ux1) / old_dx
                            fy1, fy2 = (e.ymin - uy1) / old_dy, (e.ymax - uy1) / old_dy
                            e.x1, e.x2 = round(nx1 + fx1 * nw, 3), round(nx1 + fx2 * nw, 3)
                            e.y1, e.y2 = round(ny1 + fy1 * nh, 3), round(ny1 + fy2 * nh, 3)
                    changed = True

    elif action == "add_symmetric_twin_pair" and len(units) + 1 <= MAX_UNITS:
        # Either mirror an existing non-centered unit across X=4mm, OR add a symmetric mid/treble pair
        candidates = []
        for u in units:
            ux1, ux2 = min(u.x1, u.x2), max(u.x1, u.x2)
            uy1, uy2 = min(u.y1, u.y2), max(u.y1, u.y2)
            if ux2 <= 3.9 or ux1 >= 4.1:
                mx1, mx2 = round(DIE_SIZE_MM - ux2, 2), round(DIE_SIZE_MM - ux1, 2)
                twin = SpeakerUnit(s["next_uid"], u.topology, u.material, mx1, uy1, mx2, uy2, u.phase_deg, u.Q_factor)
                if not any(_units_overlap(twin, other, pad_mm=0.25) for other in units):
                    candidates.append(twin)
        if candidates and len(units) + 1 <= MAX_UNITS:
            twin = rng.choice(candidates)
            units.append(twin)
            s["next_uid"] += 1
            if len(electrodes) + 5 <= MAX_ELECTRODES:
                new_e, s["next_eid"] = _auto_electrodes_for_unit(twin, s["next_eid"])
                electrodes.extend(new_e)
            changed = True
        elif len(units) + 2 <= MAX_UNITS:
            # Place a brand-new symmetric twin tweeter/mid pair mirrored at X=4mm
            w = rng.choice([1.0, 1.25, 1.5, 1.75, 2.0])
            h = w if (spec.allowed_topologies == ["o"]) else rng.choice([0.75, 1.0, 1.25, 1.5, 2.0])
            x1 = _snap(rng.uniform(0.25, 3.75 - w), 0.25, 3.75 - w)
            x2 = round(x1 + w, 2)
            mx1, mx2 = round(DIE_SIZE_MM - x2, 2), round(DIE_SIZE_MM - x1, 2)
            mat = rng.choice(spec.allowed_materials)
            valid_t = [t for t in _valid_topologies_for_material(mat, spec) if _ar_is_valid(t, w, h)]
            if valid_t and mx1 >= x2 + 0.25:
                topo = rng.choice(valid_t)
                phase = float(rng.choice([0.0, 45.0, 90.0, 180.0, 270.0]))
                for _ in range(10):
                    y1 = _snap(rng.uniform(0.25, DIE_SIZE_MM - 0.25 - h))
                    y2 = round(y1 + h, 2)
                    uL = SpeakerUnit(s["next_uid"], topo, mat, x1, y1, x2, y2, phase_deg=phase)
                    uR = SpeakerUnit(s["next_uid"] + 1, topo, mat, mx1, y1, mx2, y2, phase_deg=phase)
                    if (
                        not any(_units_overlap(uL, other, pad_mm=0.25) for other in units)
                        and not any(_units_overlap(uR, other, pad_mm=0.25) for other in units)
                    ):
                        units.extend([uL, uR])
                        s["next_uid"] += 2
                        for uu in (uL, uR):
                            if len(electrodes) + 5 <= MAX_ELECTRODES:
                                ne, s["next_eid"] = _auto_electrodes_for_unit(uu, s["next_eid"])
                                electrodes.extend(ne)
                        changed = True
                        break

    elif action == "symmetrize_layout" and units:
        # Center a wide/largest unit on X=4.0 mm OR align one unit to mirror a partner across X=4.0 mm
        idx = rng.randrange(len(units))
        u = units[idx]
        ux1, ux2 = min(u.x1, u.x2), max(u.x1, u.x2)
        uy1, uy2 = min(u.y1, u.y2), max(u.y1, u.y2)
        dx, dy = ux2 - ux1, uy2 - uy1
        dx_m = 0.0
        dy_m = 0.0
        # 50% chance center on X=4.0; 50% chance match Y row / X mirror of another unit
        if len(units) >= 2 and rng.random() < 0.55:
            partner = rng.choice([units[j] for j in range(len(units)) if j != idx])
            px1, px2 = min(partner.x1, partner.x2), max(partner.x1, partner.x2)
            py1, py2 = min(partner.y1, partner.y2), max(partner.y1, partner.y2)
            # Reflect partner center across X=4.0
            target_cx = _snap(DIE_SIZE_MM - 0.5 * (px1 + px2), 0.25 + 0.5 * dx, DIE_SIZE_MM - 0.25 - 0.5 * dx)
            target_cy = _snap(0.5 * (py1 + py2), 0.25 + 0.5 * dy, DIE_SIZE_MM - 0.25 - 0.5 * dy)
            nx1 = _snap(target_cx - 0.5 * dx, 0.25, DIE_SIZE_MM - 0.25 - dx)
            ny1 = _snap(target_cy - 0.5 * dy, 0.25, DIE_SIZE_MM - 0.25 - dy)
        else:
            nx1 = _snap(0.5 * DIE_SIZE_MM - 0.5 * dx, 0.25, DIE_SIZE_MM - 0.25 - dx)
            ny1 = uy1
        nx2, ny2 = round(nx1 + dx, 2), round(ny1 + dy, 2)
        dx_m, dy_m = nx1 - ux1, ny1 - uy1
        if abs(dx_m) > 1e-6 or abs(dy_m) > 1e-6:
            cand = SpeakerUnit(u.uid, u.topology, u.material, nx1, ny1, nx2, ny2, u.phase_deg, u.Q_factor)
            if not any(_units_overlap(cand, other, pad_mm=0.25) for j, other in enumerate(units) if j != idx):
                units[idx] = cand
                for e in electrodes:
                    if e.xmin >= ux1 - 0.05 and e.xmax <= ux2 + 0.05 and e.ymin >= uy1 - 0.05 and e.ymax <= uy2 + 0.05:
                        e.x1 = round(e.x1 + dx_m, 3)
                        e.x2 = round(e.x2 + dx_m, 3)
                        e.y1 = round(e.y1 + dy_m, 3)
                        e.y2 = round(e.y2 + dy_m, 3)
                changed = True

    elif action == "pack_die_template" and units:
        # Greedily expand short-width W across multiple beam units (preserving f0) + gently pack margins
        for idx, u in enumerate(units):
            if u.topology not in ("c", "b", "m"):
                continue
            ux1, ux2 = min(u.x1, u.x2), max(u.x1, u.x2)
            uy1, uy2 = min(u.y1, u.y2), max(u.y1, u.y2)
            dx, dy = ux2 - ux1, uy2 - uy1
            nx1, nx2, ny1, ny2 = ux1, ux2, uy1, uy2
            # Try growing the shorter side by 0.5 mm while keeping it <= longer side
            for step in (0.75, 0.5, 0.25):
                if dy + step <= dx + 1e-6:
                    c1, c2 = _snap(uy1 - 0.5 * step, 0.25, uy1), _snap(uy2 + 0.5 * step, uy2, DIE_SIZE_MM - 0.25)
                    cand = SpeakerUnit(u.uid, u.topology, u.material, ux1, c1, ux2, c2, u.phase_deg, u.Q_factor)
                    if (c2 - c1) <= dx + 1e-6 and _ar_is_valid(u.topology, dx, c2 - c1) and not any(_units_overlap(cand, other, pad_mm=0.25) for j, other in enumerate(units) if j != idx):
                        ny1, ny2 = c1, c2
                        break
                elif dx + step <= dy + 1e-6:
                    c1, c2 = _snap(ux1 - 0.5 * step, 0.25, ux1), _snap(ux2 + 0.5 * step, ux2, DIE_SIZE_MM - 0.25)
                    cand = SpeakerUnit(u.uid, u.topology, u.material, c1, uy1, c2, uy2, u.phase_deg, u.Q_factor)
                    if (c2 - c1) <= dy + 1e-6 and _ar_is_valid(u.topology, c2 - c1, dy) and not any(_units_overlap(cand, other, pad_mm=0.25) for j, other in enumerate(units) if j != idx):
                        nx1, nx2 = c1, c2
                        break
            if (nx1, nx2, ny1, ny2) != (ux1, ux2, uy1, uy2):
                nw, nh = nx2 - nx1, ny2 - ny1
                units[idx] = SpeakerUnit(u.uid, u.topology, u.material, nx1, ny1, nx2, ny2, u.phase_deg, u.Q_factor)
                old_dx, old_dy = max(dx, 1e-6), max(dy, 1e-6)
                for e in electrodes:
                    if e.xmin >= ux1 - 0.05 and e.xmax <= ux2 + 0.05 and e.ymin >= uy1 - 0.05 and e.ymax <= uy2 + 0.05:
                        fx1, fx2 = (e.xmin - ux1) / old_dx, (e.xmax - ux1) / old_dx
                        fy1, fy2 = (e.ymin - uy1) / old_dy, (e.ymax - uy1) / old_dy
                        e.x1, e.x2 = round(nx1 + fx1 * nw, 3), round(nx1 + fx2 * nw, 3)
                        e.y1, e.y2 = round(ny1 + fy1 * nh, 3), round(ny1 + fy2 * nh, 3)
                changed = True

    elif action == "move_unit" and units:
        idx = rng.randrange(len(units))
        u = units[idx]
        dx_m = rng.choice([-0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75])
        dy_m = rng.choice([-0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75])
        if dx_m != 0.0 or dy_m != 0.0:
            ux1, ux2 = min(u.x1, u.x2), max(u.x1, u.x2)
            uy1, uy2 = min(u.y1, u.y2), max(u.y1, u.y2)
            nx1, nx2 = ux1 + dx_m, ux2 + dx_m
            ny1, ny2 = uy1 + dy_m, uy2 + dy_m
            if nx1 >= 0.25 and nx2 <= DIE_SIZE_MM - 0.25 and ny1 >= 0.25 and ny2 <= DIE_SIZE_MM - 0.25:
                cand = SpeakerUnit(u.uid, u.topology, u.material, nx1, ny1, nx2, ny2, u.phase_deg, u.Q_factor)
                if not any(_units_overlap(cand, other, pad_mm=0.25) for j, other in enumerate(units) if j != idx):
                    units[idx] = cand
                    # Move attached electrodes along with the unit
                    for e in electrodes:
                        if e.xmin >= ux1 - 0.05 and e.xmax <= ux2 + 0.05 and e.ymin >= uy1 - 0.05 and e.ymax <= uy2 + 0.05:
                            e.x1 = round(e.x1 + dx_m, 3)
                            e.x2 = round(e.x2 + dx_m, 3)
                            e.y1 = round(e.y1 + dy_m, 3)
                            e.y2 = round(e.y2 + dy_m, 3)
                    changed = True

    elif action == "swap_topology" and units:
        idx = rng.randrange(len(units))
        u = units[idx]
        valid_topos = [t for t in _valid_topologies_for_material(u.material, spec) if t != u.topology and _ar_is_valid(t, u.dx_mm, u.dy_mm)]
        if valid_topos:
            u.topology = rng.choice(valid_topos)
            # Re-pattern electrodes on this unit so topology change gets fair evaluation
            ux1, ux2 = min(u.x1, u.x2), max(u.x1, u.x2)
            uy1, uy2 = min(u.y1, u.y2), max(u.y1, u.y2)
            electrodes = [
                e for e in electrodes
                if not (e.xmin >= ux1 - 0.05 and e.xmax <= ux2 + 0.05 and e.ymin >= uy1 - 0.05 and e.ymax <= uy2 + 0.05)
            ]
            if len(electrodes) + 5 <= MAX_ELECTRODES:
                new_e, s["next_eid"] = _auto_electrodes_for_unit(u, s["next_eid"])
                electrodes.extend(new_e)
            changed = True

    elif action == "flip_phase" and units:
        idx = rng.randrange(len(units))
        units[idx].phase_deg = 180.0 if units[idx].phase_deg == 0.0 else 0.0
        changed = True

    elif action == "swap_material" and units and len(spec.allowed_materials) > 1:
        idx = rng.randrange(len(units))
        u = units[idx]
        choices = [
            m for m in spec.allowed_materials
            if m != u.material and u.topology in _valid_topologies_for_material(m, spec)
        ]
        if choices:
            u.material = rng.choice(choices)
            changed = True

    elif action == "add_unit" and len(units) < MAX_UNITS:
        for _ in range(16):
            w = rng.choice([0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5])
            h = w if (spec.allowed_topologies == ["o"]) else rng.choice([0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 3.5])
            x1 = _snap(rng.uniform(0.25, DIE_SIZE_MM - 0.25 - w))
            y1 = _snap(rng.uniform(0.25, DIE_SIZE_MM - 0.25 - h))
            x2, y2 = round(x1 + w, 2), round(y1 + h, 2)
            if x2 <= DIE_SIZE_MM - 0.25 and y2 <= DIE_SIZE_MM - 0.25:
                mat = rng.choice(spec.allowed_materials)
                valid_t = [t for t in _valid_topologies_for_material(mat, spec) if _ar_is_valid(t, w, h)]
                if not valid_t:
                    continue
                topo = rng.choice(valid_t)
                phase = rng.choice([0.0, 180.0])
                cand = SpeakerUnit(s["next_uid"], topo, mat, x1, y1, x2, y2, phase)
                if not any(_units_overlap(cand, other, pad_mm=0.25) for other in units):
                    units.append(cand)
                    s["next_uid"] += 1
                    if len(electrodes) + 5 <= MAX_ELECTRODES:
                        new_e, s["next_eid"] = _auto_electrodes_for_unit(cand, s["next_eid"])
                        electrodes.extend(new_e)
                    changed = True
                    break

    elif action == "remove_unit" and len(units) > MIN_UNITS:
        idx = rng.randrange(len(units))
        units.pop(idx)
        electrodes = _prune_orphan_electrodes(units, electrodes)
        changed = True

    elif action == "add_void_trench" and len(trenches) < MAX_TRENCHES and len(units) >= 2:
        # Place an isolation void trench strictly in the open gap between two units (never floating or overlapping units)
        u1, u2 = rng.sample(units, 2)
        cx = _snap(0.5 * (u1.center_mm[0] + u2.center_mm[0]))
        cy = _snap(0.5 * (u1.center_mm[1] + u2.center_mm[1]))
        if abs(u1.center_mm[0] - u2.center_mm[0]) >= abs(u1.center_mm[1] - u2.center_mm[1]):
            tw, th = 0.25, rng.choice([1.5, 2.5, 3.5, 4.5])
        else:
            tw, th = rng.choice([1.5, 2.5, 3.5, 4.5]), 0.25
        tx1 = _snap(cx - 0.5 * tw, 0.25, DIE_SIZE_MM - 0.5)
        ty1 = _snap(cy - 0.5 * th, 0.25, DIE_SIZE_MM - 0.5)
        tx2 = _snap(tx1 + tw, tx1 + 0.25, DIE_SIZE_MM - 0.25)
        ty2 = _snap(ty1 + th, ty1 + 0.25, DIE_SIZE_MM - 0.25)
        if tx2 > tx1 and ty2 > ty1:
            cand_t = Trench(s["next_tid"], tx1, ty1, tx2, ty2, mode="void")
            if not _trench_overlaps_any_unit(cand_t, units) and _trench_isolates_any_pair(cand_t, units):
                trenches.append(cand_t)
                s["next_tid"] += 1
                changed = True

    elif action == "add_carve_cutout" and len(trenches) < MAX_TRENCHES and units:
        u = rng.choice(units)
        ux1, ux2 = min(u.x1, u.x2), max(u.x1, u.x2)
        uy1, uy2 = min(u.y1, u.y2), max(u.y1, u.y2)
        # Allow at most 1 carve cutout per unit and <= 20% of unit area
        existing_cuts = sum(
            1 for t in trenches
            if t.mode == "carve" and min(ux2, t.xmax) > max(ux1, t.xmin) and min(uy2, t.ymax) > max(uy1, t.ymin)
        )
        if existing_cuts == 0 and (ux2 - ux1) >= 1.25 and (uy2 - uy1) >= 1.25:
            cw = rng.choice([0.25, 0.5])
            ch = rng.choice([0.25, 0.5])
            if (cw * ch) <= 0.20 * (ux2 - ux1) * (uy2 - uy1):
                tx1 = _snap(rng.uniform(ux1, ux2 - cw), ux1, ux2 - cw)
                ty1 = _snap(rng.uniform(uy1, uy2 - ch), uy1, uy2 - ch)
                trenches.append(Trench(s["next_tid"], tx1, ty1, tx1 + cw, ty1 + ch, mode="carve"))
                s["next_tid"] += 1
                changed = True

    elif action == "adjust_or_remove_trench" and trenches:
        idx = rng.randrange(len(trenches))
        if rng.random() < 0.65:
            trenches.pop(idx)
            changed = True
        else:
            t = trenches[idx]
            dx_m = rng.choice([-0.5, -0.25, 0.25, 0.5])
            dy_m = rng.choice([-0.5, -0.25, 0.25, 0.5])
            nx1, nx2 = t.xmin + dx_m, t.xmax + dx_m
            ny1, ny2 = t.ymin + dy_m, t.ymax + dy_m
            if nx1 >= 0.25 and nx2 <= DIE_SIZE_MM - 0.25 and ny1 >= 0.25 and ny2 <= DIE_SIZE_MM - 0.25:
                cand_t = Trench(t.tid, nx1, ny1, nx2, ny2, mode=t.mode)
                if t.mode == "carve" or (not _trench_overlaps_any_unit(cand_t, units) and _trench_isolates_any_pair(cand_t, units)):
                    t.x1, t.x2, t.y1, t.y2 = nx1, nx2, ny1, ny2
                    changed = True

    elif action == "auto_pattern_unit_elecs" and units:
        u = rng.choice(units)
        ux1, ux2 = min(u.x1, u.x2), max(u.x1, u.x2)
        uy1, uy2 = min(u.y1, u.y2), max(u.y1, u.y2)
        electrodes = [
            e for e in electrodes
            if not (e.xmin >= ux1 - 0.05 and e.xmax <= ux2 + 0.05 and e.ymin >= uy1 - 0.05 and e.ymax <= uy2 + 0.05)
        ]
        new_e, s["next_eid"] = _auto_electrodes_for_unit(u, s["next_eid"])
        if len(electrodes) + len(new_e) <= MAX_ELECTRODES:
            electrodes.extend(new_e)
            changed = True

    elif action == "add_au_electrode" and units and len(electrodes) < MAX_ELECTRODES:
        u = rng.choice(units)
        ux1, ux2 = min(u.x1, u.x2), max(u.x1, u.x2)
        uy1, uy2 = min(u.y1, u.y2), max(u.y1, u.y2)
        for _ in range(8):
            f1, f2 = sorted([rng.uniform(0.03, 0.97), rng.uniform(0.03, 0.97)])
            g1, g2 = sorted([rng.uniform(0.05, 0.95), rng.uniform(0.05, 0.95)])
            if (f2 - f1) >= 0.14 and (g2 - g1) >= 0.18:
                ex1, ex2 = ux1 + f1 * (ux2 - ux1), ux1 + f2 * (ux2 - ux1)
                ey1, ey2 = uy1 + g1 * (uy2 - uy1), uy1 + g2 * (uy2 - uy1)
                etype = rng.choice(["A", "B", "C", "G"])
                cand_e = Electrode(s["next_eid"], etype, round(ex1, 3), round(ey1, 3), round(ex2, 3), round(ey2, 3))
                if not any(_elecs_overlap(cand_e, other, pad_mm=0.05) for other in electrodes):
                    electrodes.append(cand_e)
                    s["next_eid"] += 1
                    changed = True
                    break

    elif action == "flip_electrode_type" and electrodes:
        e = rng.choice(electrodes)
        choices = [k for k in ELECTRODE_TYPES.keys() if k != e.etype]
        e.etype = rng.choice(choices)
        changed = True

    elif action == "resize_move_electrode" and electrodes:
        e_idx = rng.randrange(len(electrodes))
        e = electrodes[e_idx]
        # Find host unit
        host = None
        for u in units:
            ux1, ux2 = min(u.x1, u.x2), max(u.x1, u.x2)
            uy1, uy2 = min(u.y1, u.y2), max(u.y1, u.y2)
            if ux1 - 0.05 <= e.center_mm[0] <= ux2 + 0.05 and uy1 - 0.05 <= e.center_mm[1] <= uy2 + 0.05:
                host = (ux1, ux2, uy1, uy2)
                break
        if host is not None:
            ux1, ux2, uy1, uy2 = host
            delta = rng.uniform(-0.18, 0.18)
            edge = rng.randrange(4)
            nx1, nx2, ny1, ny2 = e.xmin, e.xmax, e.ymin, e.ymax
            if edge == 0:
                nx1 = max(ux1 + 0.03, min(nx2 - 0.15, nx1 + delta * (ux2 - ux1)))
            elif edge == 1:
                nx2 = min(ux2 - 0.03, max(nx1 + 0.15, nx2 + delta * (ux2 - ux1)))
            elif edge == 2:
                ny1 = max(uy1 + 0.03, min(ny2 - 0.15, ny1 + delta * (uy2 - uy1)))
            else:
                ny2 = min(uy2 - 0.03, max(ny1 + 0.15, ny2 + delta * (uy2 - uy1)))
            cand_e = Electrode(e.eid, e.etype, round(nx1, 3), round(ny1, 3), round(nx2, 3), round(ny2, 3))
            if not any(_elecs_overlap(cand_e, other, pad_mm=0.05) for j, other in enumerate(electrodes) if j != e_idx):
                electrodes[e_idx] = cand_e
                changed = True

    elif action == "remove_electrode" and electrodes:
        # Never allow deleting the last electrode covering any unit (prevents unpowered default_cov exploit)
        idx_del = rng.randrange(len(electrodes))
        rem_elecs = [e for j, e in enumerate(electrodes) if j != idx_del]
        all_covered = True
        for u in units:
            ux1, ux2 = min(u.x1, u.x2), max(u.x1, u.x2)
            uy1, uy2 = min(u.y1, u.y2), max(u.y1, u.y2)
            if not any(min(ux2, e.xmax) > max(ux1, e.xmin) + 1e-6 and min(uy2, e.ymax) > max(uy1, e.ymin) + 1e-6 for e in rem_elecs):
                all_covered = False
                break
        if all_covered:
            electrodes = rem_elecs
            changed = True

    elif action == "toggle_back_cavity":
        s["shared_cavity"] = not s.get("shared_cavity", False)
        changed = True

    elif action == "tune_phase_fine" and units:
        # Continuous 15-degree phase tuning (0..345 deg) for finer crossover phase alignment
        idx = rng.randrange(len(units))
        step = rng.choice([-45.0, -30.0, -15.0, 15.0, 30.0, 45.0])
        units[idx].phase_deg = float((units[idx].phase_deg + step) % 360.0)
        changed = True

    elif action == "tune_voltage":
        # Tune drive voltage V_rms [0.75..4.5 V] — lets high-d31 stacks (PZT-5H, Sputt-PZT) achieve SF >= 1.5
        cur_v = float(s.get("V_rms", 3.5))
        step = rng.choice([-0.5, -0.25, 0.25, 0.5])
        new_v = round(max(0.75, min(4.5, cur_v + step)), 2)
        if abs(new_v - cur_v) > 1e-6:
            s["V_rms"] = new_v
            changed = True

    elif action == "tune_damping" and units:
        # Tune mechanical Q-factor [5.0..16.0] (realistic MEMS acoustic mesh / squeeze-film damping)
        idx = rng.randrange(len(units))
        cur_q = float(units[idx].Q_factor)
        step = rng.choice([-2.5, -1.5, -1.0, 1.0, 1.5, 2.5])
        new_q = round(max(5.0, min(16.0, cur_q + step)), 1)
        if abs(new_q - cur_q) > 1e-6:
            units[idx].Q_factor = new_q
            changed = True

    elif action == "diversify_resonance" and len(units) >= 2:
        # Macro-mutation: pick a unit and scale it significantly (grow or shrink) to break resonance clustering
        idx = rng.randrange(len(units))
        u = units[idx]
        ux1, ux2 = min(u.x1, u.x2), max(u.x1, u.x2)
        uy1, uy2 = min(u.y1, u.y2), max(u.y1, u.y2)
        cx, cy = 0.5 * (ux1 + ux2), 0.5 * (uy1 + uy2)
        scale = rng.choice([0.65, 0.75, 1.35, 1.55])
        nw = max(MIN_UNIT_MM, _snap((ux2 - ux1) * scale, MIN_UNIT_MM, 5.5))
        nh = nw if u.topology == "o" else max(MIN_UNIT_MM, _snap((uy2 - uy1) * scale, MIN_UNIT_MM, 5.5))
        nx1 = _snap(cx - 0.5 * nw, 0.25, DIE_SIZE_MM - 0.25 - nw)
        ny1 = _snap(cy - 0.5 * nh, 0.25, DIE_SIZE_MM - 0.25 - nh)
        nx2, ny2 = round(nx1 + nw, 2), round(ny1 + nh, 2)
        if (nx1, nx2, ny1, ny2) != (ux1, ux2, uy1, uy2) and _ar_is_valid(u.topology, nw, nh):
            cand = SpeakerUnit(u.uid, u.topology, u.material, nx1, ny1, nx2, ny2, u.phase_deg, u.Q_factor)
            if not any(_units_overlap(cand, other, pad_mm=0.25) for j, other in enumerate(units) if j != idx):
                units[idx] = cand
                # Cleanly re-pattern electrodes on the resized unit
                electrodes = [
                    e for e in electrodes
                    if not (e.xmin >= ux1 - 0.05 and e.xmax <= ux2 + 0.05 and e.ymin >= uy1 - 0.05 and e.ymax <= uy2 + 0.05)
                ]
                if len(electrodes) + 5 <= MAX_ELECTRODES:
                    new_e, s["next_eid"] = _auto_electrodes_for_unit(cand, s["next_eid"])
                    electrodes.extend(new_e)
                changed = True

    s["units"] = [asdict(u) for u in units]
    s["trenches"] = [asdict(t) for t in trenches]
    s["electrodes"] = [asdict(e) for e in electrodes]
    return s, changed


def _precondition_candidate(cand_state: Dict, weights: Dict[str, float]) -> Dict:
    """
    Fast analytical pre-conditioner run ONLY when spawning radical/AI branches (~once per 3,500 trials):
      1. Sweeps V_rms across [1.5, 2.25, 3.0, 3.75] so new builds do not die immediately from SF < 1.0.
      2. Tests quick 180-deg phase flips per unit to resolve initial crossover cancellation dips.
    Takes ~6-10 evaluations (<15 ms total) and raises rebuild branch survival dramatically.
    """
    best_s = copy.deepcopy(cand_state)
    best_r, _ = evaluate_design(best_s, weights)
    for v_try in (0.85, 1.15, 1.5, 2.0, 2.75, 3.5):
        st_try = copy.deepcopy(best_s)
        st_try["V_rms"] = v_try
        r_try, _ = evaluate_design(st_try, weights)
        if r_try > best_r:
            best_r = r_try
            best_s = st_try
    n_u = len(best_s.get("units", []))
    for i in range(n_u):
        st_flip = copy.deepcopy(best_s)
        cur_p = float(st_flip["units"][i].get("phase_deg", 0.0))
        st_flip["units"][i]["phase_deg"] = float((cur_p + 180.0) % 360.0)
        r_flip, _ = evaluate_design(st_flip, weights)
        if r_flip > best_r + 0.25:
            best_r = r_flip
            best_s = st_flip
    return best_s


def build_radical_layout(spec: ModelSpec, n_units: int, rng: random.Random, base_state: Dict) -> Dict:
    """
    Generates a clean, well-packed (60-78% die area), symmetric 3- or 4/5-unit arrangement
    with complementary topologies, band-separated lengths, and mode-matched Au electrodes.
    """
    n_u = max(3, min(5, n_units))
    s = copy.deepcopy(base_state)
    units: List[SpeakerUnit] = []
    electrodes: List[Electrode] = []
    uid = int(s.get("next_uid", 1))
    eid = int(s.get("next_eid", 1))

    # Symmetric, high-utilization templates on the 8x8 mm die (with >= 0.25-0.5 mm anchor streets)
    if spec.allowed_topologies == ["o"]:
        # Radial / hexagonal circle packing templates (valid circle-to-circle gaps >= 0.25 mm)
        circ_sets = [
            # 5-circle: 3.5 mm central woofer ringed by 4 smaller corner circles
            [(2.25, 2.25, 5.75, 5.75), (0.50, 0.50, 2.50, 2.50), (5.50, 0.50, 7.50, 2.50), (0.75, 5.50, 2.50, 7.25), (5.50, 5.50, 7.25, 7.25)],
            # 4-circle: 3.75 mm large woofer + 2.5 mm mid + two 1.75 mm tweeters
            [(0.50, 0.50, 4.25, 4.25), (4.50, 0.75, 7.00, 3.25), (1.00, 5.00, 2.75, 6.75), (4.75, 4.50, 7.25, 7.00)],
            # 3-circle Bass / Mid / Treble triangle
            [(0.50, 0.50, 4.50, 4.50), (4.75, 0.75, 7.50, 3.50), (2.75, 4.75, 5.25, 7.25)],
        ]
        boxes = rng.choice(circ_sets)
    elif n_u == 3:
        box_sets = [
            # Mirror-symmetric Left/Right flanking a large horizontal Woofer (~70% die area)
            [(0.5, 0.5, 7.5, 3.75), (0.5, 4.25, 3.75, 7.5), (4.25, 4.25, 7.5, 7.5)],
            # Classic Cheng-inspired 3-stripe symmetric array (~73% die area)
            [(0.5, 0.5, 2.5, 7.5), (3.0, 0.5, 5.0, 7.5), (5.5, 0.5, 7.5, 7.5)],
            # Center horizontal strip + top/bottom symmetric bands (~72% die area)
            [(0.5, 0.5, 7.5, 2.5), (0.5, 3.0, 7.5, 5.0), (0.5, 5.5, 7.5, 7.5)],
        ]
        boxes = rng.choice(box_sets)
    elif n_u == 4:
        box_sets = [
            # Clean 2x2 symmetric quadrant layout (~74% die area)
            [(0.5, 0.5, 3.75, 3.75), (4.25, 0.5, 7.5, 3.75), (0.5, 4.25, 3.75, 7.5), (4.25, 4.25, 7.5, 7.5)],
            # Wide Woofer + Wide Mid + Twin Tweeters (~70% die area, left-right symmetric)
            [(0.5, 0.5, 7.5, 3.25), (1.0, 3.75, 7.0, 5.5), (0.75, 6.0, 3.75, 7.5), (4.25, 6.0, 7.25, 7.5)],
        ]
        boxes = rng.choice(box_sets)
    else:
        box_sets = [
            # 5-unit Symmetric Center Woofer + Twin Mids + Twin Tweeters (~72% die area)
            [(2.5, 0.5, 5.5, 7.5), (0.5, 0.5, 2.0, 4.25), (6.0, 0.5, 7.5, 4.25), (0.5, 4.75, 2.0, 7.5), (6.0, 4.75, 7.5, 7.5)],
        ]
        boxes = rng.choice(box_sets)

    # Sort boxes largest-to-smallest so biggest box naturally gets low-freq topology (c/r/b) and smallest gets high-freq (b/p/m)
    boxes_sorted = sorted(boxes, key=lambda b: -((b[2] - b[0]) * (b[3] - b[1])))
    for b_idx, (x1, y1, x2, y2) in enumerate(boxes_sorted):
        dx, dy = x2 - x1, y2 - y1
        mat = rng.choice(spec.allowed_materials)
        valid_t = [t for t in _valid_topologies_for_material(mat, spec) if _ar_is_valid(t, dx, dy)]
        if b_idx == 0:
            pref = [t for t in ("c", "r", "b") if t in valid_t]
            topo = rng.choice(pref) if pref else (rng.choice(valid_t) if valid_t else "p")
        elif b_idx == len(boxes_sorted) - 1:
            pref = [t for t in ("b", "p", "m") if t in valid_t]
            topo = rng.choice(pref) if pref else (rng.choice(valid_t) if valid_t else "p")
        else:
            topo = rng.choice(valid_t) if valid_t else "p"
        phase = float(rng.choice([0.0, 45.0, 90.0, 180.0, 270.0]))
        qf = round(rng.uniform(6.0, 12.0), 1)
        u = SpeakerUnit(uid, topo, mat, x1, y1, x2, y2, phase_deg=phase, Q_factor=qf)
        units.append(u)
        uid += 1
        ue, eid = _auto_electrodes_for_unit(u, eid)
        if len(electrodes) + len(ue) <= MAX_ELECTRODES:
            electrodes.extend(ue)

    s["units"] = [asdict(u) for u in units]
    s["trenches"] = []
    s["electrodes"] = [asdict(e) for e in electrodes]
    s["V_rms"] = round(rng.choice([2.0, 2.5, 3.0, 3.5]), 2)
    s["shared_cavity"] = False
    s["next_uid"] = uid
    s["next_eid"] = eid
    return s


class MEMSRLAgent:
    """
    Adaptive RL-guided evolutionary optimizer for a single isolated model environment.
    Learns an action-value Q-table with UCB/softmax exploration over 16 MEMS design mutations,
    evaluates each candidate via the analytical physics engine, updates Q(a) based on
    beneficial vs detrimental reward deltas, and persists atomic checkpoints for seamless resume.
    """

    def __init__(
        self,
        spec: ModelSpec,
        work_dir: str,
        fresh: bool = False,
        branch_budget: int = 3500,
        trends_db_path: Optional[str] = None,
    ):
        self.spec = spec
        self.work_dir = work_dir
        os.makedirs(self.work_dir, exist_ok=True)
        self.ckpt_path = os.path.join(self.work_dir, "checkpoint.json")
        self.hist_path = os.path.join(self.work_dir, "history.csv")
        self.weights_override_path = os.path.join(self.work_dir, "weights_override.json")
        self.branch_hint_path = os.path.join(self.work_dir, "branch_hint.json")
        self.trends_db_path = trends_db_path
        self._last_trend_promo_t = 0.0
        self._last_trend_prune_t = 0.0
        self._last_weights_mtime = 0.0
        self._last_hint_mtime = 0.0
        self.active_weights: Dict[str, float] = {
            k: float(spec.weights.get(k, 1.0)) for k in ALLOWED_WEIGHT_KEYS
        }
        self.weight_update_count = 0

        # Branch-and-Prune evolutionary speciation state
        self.branch_budget = max(250, int(branch_budget))
        self.active_branch_name = "champion_baseline"
        self.branch_trials = 0
        self.branches_spawned = 0
        self.branches_promoted = 0
        self.branches_pruned = 0

        self.rng = random.Random(spec.seed_offset)
        self.episode = 0
        self.accepted_count = 0
        self.beneficial_count = 0
        self.stagnation = 0
        self.temperature = 1.2
        self.lr = 0.12

        # RL Contextual Advantage Bandit Table & Per-Metric Attribution Ledger
        self.q_values: Dict[str, float] = {a: 0.4 for a in ACTIONS}
        self.context_q: Dict[str, Dict[str, float]] = {
            reg: {a: 0.4 for a in ACTIONS} for reg in REGIMES
        }
        self.action_counts: Dict[str, int] = {a: 0 for a in ACTIONS}
        self.action_wins: Dict[str, int] = {a: 0 for a in ACTIONS}
        self.action_metric_gains: Dict[str, Dict[str, float]] = {
            a: {"spl": 0.0, "flatness": 0.0, "dip": 0.0, "sf": 0.0, "overlap": 0.0, "warp": 0.0}
            for a in ACTIONS
        }
        self.ai_branch_queue: List[Dict] = []

        if not fresh and os.path.exists(self.ckpt_path):
            self._load_checkpoint()
        else:
            self._init_fresh()
        self.check_and_apply_weight_override(force=False)

    def _init_fresh(self):
        seed_state = build_seed_state(self.spec)
        r0, m0 = evaluate_design(seed_state, self.active_weights)
        self.baseline_metrics = copy.deepcopy(m0)
        self.current_state = copy.deepcopy(seed_state)
        self.current_reward = r0
        self.current_metrics = copy.deepcopy(m0)
        self.best_state = copy.deepcopy(seed_state)
        self.best_reward = r0
        self.best_metrics = copy.deepcopy(m0)
        self.elapsed_sec = 0.0

        # Initialize fresh CSV history log (includes weight-invariant ref_score & symmetry)
        cols = ["episode", "elapsed_sec", "reward", "ref_score", "mean_spl_dB", "bass_spl_dB",
                "flatness_std_dB", "worst_dip_dB", "usable_bw_pct", "res_overlap",
                "med_w_peak_um", "min_sf", "max_warp_um", "mean_elec_eff_pct",
                "area_pct", "symmetry_pct", "n_units", "n_elecs", "n_trenches"]
        with open(self.hist_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(cols)
            writer.writerow([0, 0.0] + [m0.get(k, 0.0) for k in cols[2:]])
        if self.trends_db_path:
            tdb.log_trial_event(
                self.trends_db_path, self.spec.model_id, 0, "baseline",
                "seed_baseline", seed_state, m0,
            )
        self.save_checkpoint()

    def _load_checkpoint(self):
        with open(self.ckpt_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.episode = int(data["episode"])
        self.accepted_count = int(data["accepted_count"])
        self.beneficial_count = int(data["beneficial_count"])
        self.stagnation = int(data.get("stagnation", 0))
        self.temperature = float(data.get("temperature", 1.0))
        self.elapsed_sec = float(data.get("elapsed_sec", 0.0))
        saved_w = data.get("active_weights")
        if isinstance(saved_w, dict):
            for k in ALLOWED_WEIGHT_KEYS:
                if k in saved_w:
                    self.active_weights[k] = max(WEIGHT_MIN, min(WEIGHT_MAX, float(saved_w[k])))
        self.weight_update_count = int(data.get("weight_update_count", 0))
        self.active_branch_name = str(data.get("active_branch_name", "champion_baseline"))
        self.branch_trials = int(data.get("branch_trials", 0))
        self.branches_spawned = int(data.get("branches_spawned", 0))
        self.branches_promoted = int(data.get("branches_promoted", 0))
        self.branches_pruned = int(data.get("branches_pruned", 0))
        # Reset old negative-saturated Q-values cleanly if resuming from pre-advantage checkpoint
        raw_q = data.get("q_values", {})
        self.q_values = {
            a: (max(-0.5, float(raw_q.get(a, 0.4))) if isinstance(raw_q, dict) else 0.4)
            for a in ACTIONS
        }
        raw_cq = data.get("context_q", {})
        for reg in REGIMES:
            rdict = raw_cq.get(reg, {}) if isinstance(raw_cq, dict) else {}
            self.context_q[reg] = {a: float(rdict.get(a, self.q_values[a])) for a in ACTIONS}
        self.action_counts = {a: int(data.get("action_counts", {}).get(a, 0)) for a in ACTIONS}
        self.action_wins = {a: int(data.get("action_wins", {}).get(a, 0)) for a in ACTIONS}
        saved_amg = data.get("action_metric_gains", {})
        if isinstance(saved_amg, dict):
            for a in ACTIONS:
                if a in saved_amg and isinstance(saved_amg[a], dict):
                    for mk in ("spl", "flatness", "dip", "sf", "overlap", "warp"):
                        self.action_metric_gains[a][mk] = float(saved_amg[a].get(mk, 0.0))
        self.baseline_metrics = data["baseline_metrics"]
        self.current_state = data["current_state"]
        self.current_reward = float(data["current_reward"])
        self.current_metrics = data["current_metrics"]
        self.best_state = data["best_state"]
        self.best_reward = float(data["best_reward"])
        self.best_metrics = data["best_metrics"]
        self.rng = random.Random(self.spec.seed_offset + self.episode + 17)

    def check_and_apply_weight_override(self, force: bool = False) -> bool:
        """
        Safely hot-reloads bounded reward weights from weights_override.json (written by the AI
        orchestrator) and re-scores current/best states so reward comparisons stay consistent.
        Never touches physics equations.
        """
        if not os.path.exists(self.weights_override_path):
            return False
        try:
            mtime = os.path.getmtime(self.weights_override_path)
            if not force and mtime <= self._last_weights_mtime:
                return False
            with open(self.weights_override_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            return False

        raw_w = data.get("weights", data) if isinstance(data, dict) else {}
        if not isinstance(raw_w, dict):
            self._last_weights_mtime = mtime
            return False

        updated = False
        for k in ALLOWED_WEIGHT_KEYS:
            if k in raw_w:
                try:
                    val = round(max(WEIGHT_MIN, min(WEIGHT_MAX, float(raw_w[k]))), 3)
                except (TypeError, ValueError):
                    continue
                if abs(val - self.active_weights.get(k, 1.0)) > 1e-6:
                    self.active_weights[k] = val
                    updated = True

        self._last_weights_mtime = mtime
        if updated:
            self.weight_update_count += 1
            # Re-score current and best designs under the updated weights to avoid stale comparisons
            self.current_reward, self.current_metrics = evaluate_design(self.current_state, self.active_weights)
            self.best_reward, self.best_metrics = evaluate_design(self.best_state, self.active_weights)
            # Lightly warm exploration so the agent adapts to the new priority balance
            self.temperature = max(self.temperature, 1.0)
            self.stagnation = 0
            self.save_checkpoint()
        return updated

    def save_checkpoint(self):
        """Atomically writes checkpoint.json so interrupts never corrupt state."""
        payload = {
            "model_id": self.spec.model_id,
            "display_name": self.spec.display_name,
            "episode": self.episode,
            "accepted_count": self.accepted_count,
            "beneficial_count": self.beneficial_count,
            "stagnation": self.stagnation,
            "temperature": self.temperature,
            "elapsed_sec": round(self.elapsed_sec, 2),
            "active_weights": self.active_weights,
            "weight_update_count": self.weight_update_count,
            "active_branch_name": self.active_branch_name,
            "branch_trials": self.branch_trials,
            "branches_spawned": self.branches_spawned,
            "branches_promoted": self.branches_promoted,
            "branches_pruned": self.branches_pruned,
            "q_values": {a: round(v, 4) for a, v in self.q_values.items()},
            "context_q": {reg: {a: round(v, 4) for a, v in qd.items()} for reg, qd in self.context_q.items()},
            "action_counts": self.action_counts,
            "action_wins": self.action_wins,
            "action_metric_gains": {
                a: {mk: round(v, 2) for mk, v in d.items()} for a, d in self.action_metric_gains.items()
            },
            "baseline_metrics": self.baseline_metrics,
            "current_state": self.current_state,
            "current_reward": self.current_reward,
            "current_metrics": self.current_metrics,
            "best_state": self.best_state,
            "best_reward": self.best_reward,
            "best_metrics": self.best_metrics,
            "updated_at": time.time(),
        }
        tmp_path = self.ckpt_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        for attempt in range(10):
            try:
                os.replace(tmp_path, self.ckpt_path)
                break
            except PermissionError:
                time.sleep(0.015 * (attempt + 1))

    def _append_history(self):
        cols = ["reward", "ref_score", "mean_spl_dB", "bass_spl_dB",
                "flatness_std_dB", "worst_dip_dB", "usable_bw_pct", "res_overlap",
                "med_w_peak_um", "min_sf", "max_warp_um", "mean_elec_eff_pct",
                "area_pct", "symmetry_pct", "n_units", "n_elecs", "n_trenches"]
        with open(self.hist_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([self.episode, round(self.elapsed_sec, 2)] + [self.best_metrics.get(k, 0.0) for k in cols])

    def _detect_regime(self, m: Dict[str, float]) -> str:
        """Identifies the current active engineering bottleneck for contextual bandit selection."""
        if m.get("min_sf", 2.0) < 1.35:
            return "low_sf"
        if m.get("res_overlap", 0.0) > 0.30 or m.get("max_unit_share_pct", 0.0) > 60.0:
            return "clustered_f0"
        if m.get("worst_dip_dB", 0.0) < -7.5:
            return "phase_dip"
        if m.get("area_pct", 50.0) < 56.0 or m.get("symmetry_pct", 80.0) < 65.0:
            return "underpacked"
        if m.get("flatness_std_dB", 0.0) > 6.5:
            return "high_ripple"
        return "polish"

    def _select_action(self) -> Tuple[str, str]:
        """Contextual Advantage Bandit + UCB exploration conditioned on active bottleneck."""
        valid_actions = [a for a in ACTIONS if not (a == "swap_material" and len(self.spec.allowed_materials) <= 1)]
        regime = self._detect_regime(self.current_metrics)
        cq = self.context_q[regime]
        total_n = max(1, sum(self.action_counts[a] for a in valid_actions))
        tau = max(0.35, min(2.2, self.temperature * (0.85 + 0.15 * self.spec.randomness)))

        # Targeted domain prior nudges so bottleneck-fixing actions get tested promptly
        prior_map = {
            "low_sf": {"tune_voltage": 0.6, "tune_damping": 0.45, "resize_unit": 0.3, "swap_topology": 0.25},
            "high_ripple": {"tune_damping": 0.55, "tune_phase_fine": 0.55, "diversify_resonance": 0.35, "add_symmetric_twin_pair": 0.25},
            "phase_dip": {"tune_phase_fine": 0.6, "flip_phase": 0.45, "add_void_trench": 0.35, "tune_damping": 0.3},
            "underpacked": {"widen_without_f0_shift": 0.7, "pack_die_template": 0.65, "add_symmetric_twin_pair": 0.6, "symmetrize_layout": 0.55},
            "clustered_f0": {"diversify_resonance": 0.65, "swap_topology": 0.45, "resize_unit": 0.35},
            "polish": {"tune_phase_fine": 0.35, "tune_damping": 0.3, "widen_without_f0_shift": 0.3, "symmetrize_layout": 0.25, "auto_pattern_unit_elecs": 0.25},
        }
        priors = prior_map.get(regime, {})

        scores = []
        for a in valid_actions:
            ucb = 0.70 * math.sqrt(math.log(total_n + 1.0) / (self.action_counts[a] + 1.0))
            mixed_q = 0.60 * cq.get(a, 0.4) + 0.40 * self.q_values.get(a, 0.4)
            scores.append((mixed_q + ucb + priors.get(a, 0.0)) / tau)
        max_s = max(scores)
        probs = [math.exp(max(-20.0, s - max_s)) for s in scores]
        p_sum = sum(probs)
        r = self.rng.random() * p_sum
        acc = 0.0
        for a, p in zip(valid_actions, probs):
            acc += p
            if r <= acc:
                return a, regime
        return valid_actions[-1], regime

    def _top_actions_for_weakest_metric(self) -> List[str]:
        """Picks actions that historically improved the Champion's currently weakest engineering metric."""
        m = self.best_metrics
        if m.get("min_sf", 2.0) < 1.3:
            target = "sf"
        elif m.get("flatness_std_dB", 0.0) > 6.0:
            target = "flatness"
        elif m.get("worst_dip_dB", 0.0) < -7.0:
            target = "dip"
        elif m.get("res_overlap", 0.0) > 0.35:
            target = "overlap"
        elif m.get("max_warp_um", 0.0) > 40.0:
            target = "warp"
        else:
            target = "spl"

        valid = [a for a in ACTIONS if not (a == "swap_material" and len(self.spec.allowed_materials) <= 1)]
        ranked = sorted(valid, key=lambda a: -self.action_metric_gains[a].get(target, 0.0))
        top = [a for a in ranked[:5] if self.action_metric_gains[a].get(target, 0.0) > 0.1]
        if len(top) >= 2:
            return [self.rng.choice(top) for _ in range(self.rng.choice([4, 5]))]
        return ["swap_topology", "diversify_resonance", "tune_voltage", "tune_damping", "tune_phase_fine"]

    def spawn_novel_branch(self, hint_actions: Optional[List[str]] = None, branch_name: Optional[str] = None, extreme_mode: Optional[str] = None):
        """
        Forks an EXTREME experimental branch from the Champion (or a radical rebuild) using:
          1. AI-queued branch recipes from branch_hint.json
          2. Radical 3-way / 4-way layout rebuilds (completely escaping local layout basins)
          3. Multi-step (4-6 action) mutations guided by per-metric gain attribution
        If the branch fails to beat the Champion within branch_budget trials, it is killed/pruned.
        """
        if hint_actions is None and self.ai_branch_queue:
            rec = self.ai_branch_queue.pop(0)
            hint_actions = rec.get("actions")
            branch_name = rec.get("name", "ai_extreme_branch")
            extreme_mode = rec.get("mode")

        rand_lvl = float(getattr(self.spec, "randomness", 1.0))
        if extreme_mode == "radical_rebuild_3way":
            cand = _precondition_candidate(build_radical_layout(self.spec, 3, self.rng, self.best_state), self.active_weights)
            bname = branch_name or "radical_rebuild_3way"
        elif extreme_mode == "radical_rebuild_4way":
            cand = _precondition_candidate(build_radical_layout(self.spec, 4, self.rng, self.best_state), self.active_weights)
            bname = branch_name or "radical_rebuild_4way"
        elif extreme_mode == "radical_rebuild_5way":
            cand = _precondition_candidate(build_radical_layout(self.spec, 5, self.rng, self.best_state), self.active_weights)
            bname = branch_name or "radical_rebuild_5way"
        elif hint_actions:
            actions_seq = [a for a in hint_actions if a in ACTIONS]
            bname = branch_name or "ai_guided_extreme"
            cand = copy.deepcopy(self.best_state)
            for act in actions_seq:
                nxt, ch = apply_action(cand, act, self.spec, self.rng)
                if ch:
                    cand = nxt
            cand = _precondition_candidate(cand, self.active_weights)
        else:
            roll = self.rng.random()
            rad_prob = min(0.48, 0.22 * rand_lvl)
            chaos_prob = rad_prob + (0.28 if rand_lvl > 1.1 else 0.0)
            if roll < rad_prob:
                cand = _precondition_candidate(
                    build_radical_layout(self.spec, self.rng.choice([3, 4, 5]), self.rng, self.best_state),
                    self.active_weights,
                )
                bname = f"radical_sym_r{rand_lvl:.2f}"
            elif roll < chaos_prob:
                # High-randomness multi-action burst branch (5-9 chained wild mutations across materials/topologies/geometry)
                n_burst = max(5, min(10, int(round(4.0 * rand_lvl))))
                valid_a = [a for a in ACTIONS if not (a == "swap_material" and len(self.spec.allowed_materials) <= 1)]
                cand = copy.deepcopy(self.best_state)
                for _ in range(n_burst):
                    act = self.rng.choice(valid_a)
                    nxt, ch = apply_action(cand, act, self.spec, self.rng)
                    if ch:
                        cand = nxt
                cand = _precondition_candidate(cand, self.active_weights)
                bname = f"extreme_burst_{n_burst}step_r{rand_lvl:.2f}"
            elif roll < 0.72:
                # Attribution-guided extreme multi-step branch targeting the Champion's weakest metric
                actions_seq = self._top_actions_for_weakest_metric()
                if rand_lvl > 1.3:
                    extra_valid = [a for a in ACTIONS if not (a == "swap_material" and len(self.spec.allowed_materials) <= 1)]
                    actions_seq = list(actions_seq) + [self.rng.choice(extra_valid) for _ in range(int(round(rand_lvl)))]
                bname = f"attribution_r{rand_lvl:.2f}"
                cand = copy.deepcopy(self.best_state)
                for act in actions_seq:
                    nxt, ch = apply_action(cand, act, self.spec, self.rng)
                    if ch:
                        cand = nxt
            else:
                extreme_templates = [
                    ("extreme_sym_twin_packing", ["add_symmetric_twin_pair", "widen_without_f0_shift", "pack_die_template", "symmetrize_layout", "tune_phase_fine"]),
                    ("extreme_topo_overhaul", ["swap_topology", "swap_topology", "diversify_resonance", "tune_phase_fine", "tune_damping"]),
                    ("extreme_voltage_damping_phase", ["tune_voltage", "tune_voltage", "tune_damping", "tune_damping", "tune_phase_fine"]),
                    ("extreme_4unit_expansion", ["add_symmetric_twin_pair", "diversify_resonance", "tune_phase_fine", "auto_pattern_unit_elecs", "tune_damping"]),
                    ("extreme_hybrid_shakeup", ["swap_material", "swap_topology", "diversify_resonance", "symmetrize_layout", "tune_phase_fine"]),
                ]
                bname, actions_seq = self.rng.choice(extreme_templates)
                if len(self.spec.allowed_materials) <= 1 and "swap_material" in actions_seq:
                    actions_seq = ["swap_topology", "widen_without_f0_shift", "diversify_resonance", "tune_voltage", "tune_phase_fine"]
                cand = copy.deepcopy(self.best_state)
                for act in actions_seq:
                    nxt, ch = apply_action(cand, act, self.spec, self.rng)
                    if ch:
                        cand = nxt
                cand = _precondition_candidate(cand, self.active_weights)

        r_b, m_b = evaluate_design(cand, self.active_weights)
        self.current_state = cand
        self.current_reward = r_b
        self.current_metrics = m_b
        self.active_branch_name = bname
        self.branch_trials = 0
        self.stagnation = 0
        self.temperature = min(2.2, 1.35 * rand_lvl)
        self.branches_spawned += 1

    def check_branch_hint(self) -> bool:
        """Checks if the AI orchestrator wrote a new branch_hint.json (supports single hint or recipe queue)."""
        if not os.path.exists(self.branch_hint_path):
            return False
        try:
            mtime = os.path.getmtime(self.branch_hint_path)
            if mtime <= self._last_hint_mtime:
                return False
            with open(self.branch_hint_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self._last_hint_mtime = mtime
            recipes = data.get("recipes")
            if isinstance(recipes, list) and recipes:
                self.ai_branch_queue = [r for r in recipes if isinstance(r, dict)][:5]
                self.spawn_novel_branch()
                return True
            acts = data.get("actions", [])
            bname = str(data.get("name", "ai_branch"))[:40]
            mode = data.get("mode")
            if (isinstance(acts, list) and acts) or mode:
                self.spawn_novel_branch(hint_actions=acts, branch_name=bname, extreme_mode=mode)
                return True
        except (OSError, json.JSONDecodeError):
            pass
        return False

    def step(self) -> bool:
        """Performs one RL trial with Branch-and-Prune survival-of-the-fittest management."""
        self.episode += 1
        self.branch_trials += 1

        rand_lvl = float(getattr(self.spec, "randomness", 1.0))
        nudge_thresh = max(35, int(round(90.0 / rand_lvl)))
        # Branch-and-Prune: if current experimental branch fails to beat Champion within branch_budget -> KILL & respawn!
        if self.branch_trials >= self.branch_budget:
            self.branches_pruned += 1
            now_pr = time.time()
            if self.trends_db_path and (now_pr - self._last_trend_prune_t) >= 10.0:
                tdb.log_trial_event(
                    self.trends_db_path, self.spec.model_id, self.episode, "pruned",
                    self.active_branch_name, self.current_state, self.current_metrics,
                )
                self._last_trend_prune_t = now_pr
            self.spawn_novel_branch()
        elif self.stagnation >= nudge_thresh:
            # Local-optimum nudge within the current branch (stronger for higher randomness models)
            self.stagnation = 0
            self.temperature = min(2.0, 1.30 * rand_lvl)

        if rand_lvl >= 2.0:
            n_mutations = self.rng.choices([1, 2, 3, 4], weights=[20, 35, 30, 15], k=1)[0]
        elif rand_lvl >= 1.5:
            n_mutations = self.rng.choices([1, 2, 3], weights=[35, 45, 20], k=1)[0]
        elif rand_lvl >= 1.2:
            n_mutations = self.rng.choices([1, 2, 3], weights=[55, 35, 10], k=1)[0]
        else:
            n_mutations = 1 if self.rng.random() < 0.70 else 2

        cand_state = self.current_state
        chosen_pairs: List[Tuple[str, str]] = []
        for _ in range(n_mutations):
            act, reg = self._select_action()
            next_state, changed = apply_action(cand_state, act, self.spec, self.rng)
            if changed:
                cand_state = next_state
                chosen_pairs.append((act, reg))

        if not chosen_pairs:
            return False

        cand_reward, cand_metrics = evaluate_design(cand_state, self.active_weights)
        delta_r = cand_reward - self.current_reward

        # Asymmetric Advantage Update + Contextual Q-Table ("green = helpful, avoid -8.0 saturation")
        old_m = self.current_metrics
        bonus = 2.5 if cand_reward > self.best_reward else 0.0
        if delta_r > 0.0:
            adv_signal = min(12.0, delta_r * 3.0 + bonus)
        elif delta_r > -1.0:
            adv_signal = -0.04  # mild near-neutral miss cost
        else:
            adv_signal = -0.15  # capped exploration penalty so Q(a) preserves high-upside actions

        for act, reg in chosen_pairs:
            self.action_counts[act] += 1
            if delta_r > 0.0:
                self.action_wins[act] += 1
                g = self.action_metric_gains[act]
                g["spl"] += max(0.0, cand_metrics["mean_spl_dB"] - old_m.get("mean_spl_dB", 0.0))
                g["flatness"] += max(0.0, old_m.get("flatness_std_dB", 0.0) - cand_metrics["flatness_std_dB"])
                g["dip"] += max(0.0, cand_metrics["worst_dip_dB"] - old_m.get("worst_dip_dB", 0.0))
                g["sf"] += max(0.0, cand_metrics["min_sf"] - old_m.get("min_sf", 0.0))
                g["overlap"] += max(0.0, old_m.get("res_overlap", 0.0) - cand_metrics["res_overlap"])
                g["warp"] += max(0.0, old_m.get("max_warp_um", 0.0) - cand_metrics["max_warp_um"])
            self.q_values[act] = (1.0 - self.lr) * self.q_values[act] + self.lr * adv_signal
            cq = self.context_q[reg]
            cq[act] = (1.0 - 0.18) * cq[act] + 0.18 * adv_signal

        new_best = False
        if delta_r > 0.0:
            self.beneficial_count += 1
            self.accepted_count += 1
            self.current_state = cand_state
            self.current_reward = cand_reward
            self.current_metrics = cand_metrics
            if cand_reward > self.best_reward:
                # Branch beat Champion -> PROMOTE!
                self.best_state = copy.deepcopy(cand_state)
                self.best_reward = cand_reward
                self.best_metrics = copy.deepcopy(cand_metrics)
                self.stagnation = 0
                self.branch_trials = 0
                self.branches_promoted += 1
                new_best = True
                now_t = time.time()
                if self.trends_db_path and (now_t - self._last_trend_promo_t) >= 2.5:
                    tdb.log_trial_event(
                        self.trends_db_path, self.spec.model_id, self.episode, "promoted",
                        self.active_branch_name, self.best_state, self.best_metrics,
                    )
                    self._last_trend_promo_t = now_t
            else:
                self.stagnation += 1
        else:
            self.stagnation += 1
            if delta_r > -2.5 and self.rng.random() < math.exp(delta_r / max(self.temperature, 0.25)) * 0.15:
                self.accepted_count += 1
                self.current_state = cand_state
                self.current_reward = cand_reward
                self.current_metrics = cand_metrics

        self.temperature = max(0.35, self.temperature * 0.9992)
        for a in ACTIONS:
            self.q_values[a] *= 0.9995
        return new_best


# ==============================================================================
# 4. ISOLATED WORKER PROCESS LOOP
# ==============================================================================
def _set_low_process_priority():
    """Sets Windows process priority to BELOW_NORMAL so background overnight runs stay cool & responsive."""
    if sys.platform == "win32":
        try:
            import ctypes
            BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetPriorityClass(handle, BELOW_NORMAL_PRIORITY_CLASS)
        except Exception:
            pass


def worker_process_main(
    spec: ModelSpec,
    run_root: str,
    fresh: bool,
    stop_event: mp.Event,
    branch_budget: int = 3500,
    trends_db_path: Optional[str] = None,
    pace_ms: float = 0.0,
    low_power: bool = False,
    pause_event: Optional[mp.Event] = None,
):
    """Runs one RL model continuously in its own isolated OS process until stop_event is set."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if low_power or pace_ms > 0.0:
        _set_low_process_priority()

    work_dir = os.path.join(run_root, spec.model_id)
    agent = MEMSRLAgent(
        spec, work_dir, fresh=fresh, branch_budget=branch_budget, trends_db_path=trends_db_path
    )

    t_start = time.time()
    base_elapsed = agent.elapsed_sec
    last_save = time.time()
    last_hist = time.time()
    last_weight_poll = time.time()
    save_best_min = 1.2 if low_power else 0.4
    save_per_min = 4.0 if low_power else 1.5
    pace_sec = max(0.0, float(pace_ms)) * 1e-3
    local_steps = 0

    try:
        while not stop_event.is_set():
            # Long thermal cooldown break: save checkpoint & sleep completely idle until resumed or stopped
            if pause_event is not None and pause_event.is_set():
                agent.save_checkpoint()
                while pause_event.is_set() and not stop_event.is_set():
                    time.sleep(0.5)
                t_start = time.time()
                base_elapsed = agent.elapsed_sec
                last_save = time.time()
                last_hist = time.time()
                continue

            new_best = agent.step()
            local_steps += 1
            now = time.time()
            agent.elapsed_sec = base_elapsed + (now - t_start)

            if (now - last_weight_poll) >= 2.5:
                agent.check_and_apply_weight_override(force=False)
                agent.check_branch_hint()
                last_weight_poll = now

            if new_best:
                agent._append_history()
                last_hist = now
                if (now - last_save) >= save_best_min:
                    agent.save_checkpoint()
                    last_save = now
            else:
                if (now - last_hist) >= 15.0:
                    agent._append_history()
                    last_hist = now
                if (now - last_save) >= save_per_min:
                    agent.save_checkpoint()
                    last_save = now

            if pace_sec > 0.0 and (local_steps % 6) == 0:
                time.sleep(pace_sec)
    finally:
        agent.elapsed_sec = base_elapsed + (time.time() - t_start)
        agent._append_history()
        agent.save_checkpoint()


# ==============================================================================
# 5. PROGRESS REPORTING & MASTER VISUAL DASHBOARD GENERATOR
# ==============================================================================
def load_all_checkpoints(specs: List[ModelSpec], run_root: str) -> Dict[str, Dict]:
    out: Dict[str, Dict] = {}
    for sp in specs:
        p = os.path.join(run_root, sp.model_id, "checkpoint.json")
        if os.path.exists(p):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    out[sp.model_id] = json.load(f)
            except (json.JSONDecodeError, OSError):
                pass
    return out


def _fmt_delta(curr: float, prev: float, unit: str = "", higher_is_better: bool = True, decimals: int = 1) -> str:
    d = curr - prev
    if abs(d) < (0.5 * 10 ** (-decimals)):
        return f"{curr:.{decimals}f}{unit} (  0.0)"
    sign = "+" if d > 0 else ""
    improved = (d > 0) if higher_is_better else (d < 0)
    tag = "▲" if improved else "▼"
    return f"{curr:.{decimals}f}{unit} ({sign}{d:.{decimals}f}{tag})"


def format_progress_report(
    specs: List[ModelSpec],
    ckpts: Dict[str, Dict],
    prev_metrics: Dict[str, Dict[str, float]],
    report_num: int,
) -> str:
    ts = time.strftime("%H:%M:%S")
    lines = []
    bar = "=" * 106
    lines.append("\n" + bar)
    lines.append(f"RL OPTIMIZER PROGRESS REPORT #{report_num}  |  Time: {ts}  |  Legend: ▲=Improved, ▼=Weakened (since last report)")
    lines.append(bar)

    for sp in specs:
        ck = ckpts.get(sp.model_id)
        if not ck:
            lines.append(f"[{sp.display_name}] Initializing...")
            continue
        m = ck["best_metrics"]
        b = ck["baseline_metrics"]
        p = prev_metrics.get(sp.model_id, b)

        ep = ck["episode"]
        rate = 100.0 * ck["beneficial_count"] / max(ep, 1)
        tot_r_delta = m["reward"] - b["reward"]

        # Top 3 learned actions by Q-value (among actions actually executed)
        counts = ck.get("action_counts", {})
        tried = [(a, v) for a, v in ck["q_values"].items() if counts.get(a, 0) > 0]
        q_items = sorted(tried, key=lambda kv: -kv[1])[:3]
        top_acts = ", ".join(f"{a}({v:+.2f})" for a, v in q_items) if q_items else "exploring..."

        rand_str = f" | Rand: {sp.randomness:.2f}x" if getattr(sp, "randomness", 1.0) != 1.0 else ""
        lines.append(
            f"{sp.display_name}  |  Trials: {ep:,} (Helpful: {rate:.1f}%){rand_str}  |  "
            f"Reward: {_fmt_delta(m['reward'], p['reward'], '', True, 2)}  [Total vs Base: {tot_r_delta:+.2f}]"
        )
        lines.append(
            f"   SPL: {_fmt_delta(m['mean_spl_dB'], p['mean_spl_dB'], 'dB', True, 1):<22} "
            f"Bass: {_fmt_delta(m['bass_spl_dB'], p['bass_spl_dB'], 'dB', True, 1):<22} "
            f"FlatStd: {_fmt_delta(m['flatness_std_dB'], p['flatness_std_dB'], 'dB', False, 2):<22} "
            f"MaxDip: {_fmt_delta(m['worst_dip_dB'], p['worst_dip_dB'], 'dB', True, 1)}"
        )
        lines.append(
            f"   MinSF: {_fmt_delta(m['min_sf'], p['min_sf'], '', True, 2):<20} "
            f"BW: {_fmt_delta(m['usable_bw_pct'], p['usable_bw_pct'], '%', True, 1):<20} "
            f"Overlap: {_fmt_delta(m['res_overlap'], p['res_overlap'], '', False, 2):<20} "
            f"Disp: {_fmt_delta(m['med_w_peak_um'], p['med_w_peak_um'], 'µm', True, 1):<18} "
            f"Warp: {_fmt_delta(m['max_warp_um'], p['max_warp_um'], 'µm', False, 1)}"
        )
        cav_str = "SHARED" if m["shared_cavity"] else "INDEP"
        v_best = float(ck.get("best_state", {}).get("V_rms", 3.5))
        br_p, br_k = ck.get("branches_promoted", 0), ck.get("branches_pruned", 0)
        area_s = f"{m.get('area_pct', 0.0):.0f}% die"
        sym_s = f"Sym={m.get('symmetry_pct', 0.0):.0f}%"
        lines.append(
            f"   Layout: {m['n_units']}u ({area_s}, {sym_s}), {m['n_elecs']}e (η={m['mean_elec_eff_pct']:.0f}%), "
            f"{m['n_trenches']}t, {cav_str}, V={v_best:.2f}V | Br: {br_p}p/{br_k}k | Top: {top_acts}"
        )
        lines.append("-" * 106)

    lines.append("Commands: 'status' (report now) | 'check' (AI check-in now) | 'trends' (export trends DB) | 'snapshot' (PNGs) | 'stop'")
    return "\n".join(lines)


def render_all_visual_reports(
    specs: List[ModelSpec],
    run_root: str,
    font_scale: float = 1.0,
    show: bool = True,
) -> Dict[str, str]:
    """
    Generates each model's full 8-panel synthesis dashboard inside its own local folder,
    plus a Master Multi-Model Comparison Dashboard across all models.
    """
    import matplotlib
    if not show:
        matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    ckpts = load_all_checkpoints(specs, run_root)
    saved_paths: Dict[str, str] = {}
    sims_by_model: Dict[str, Dict] = {}

    print("\nGenerating individual 8-panel visual reports for each model...")
    for sp in specs:
        ck = ckpts.get(sp.model_id)
        if not ck:
            continue
        work_dir = os.path.join(run_root, sp.model_id)
        state = ck["best_state"]
        units, trenches, electrodes = _state_to_objects(state)
        sim = simulate_array(
            units,
            V_rms=state.get("V_rms", 3.5),
            include_stress=state.get("include_stress", True),
            shared_back_cavity=state.get("shared_cavity", False),
            trenches=trenches,
            electrodes=electrodes,
        )
        sims_by_model[sp.model_id] = sim
        res_paths = generate_report_and_plots(
            sim,
            die_size_mm=DIE_SIZE_MM,
            font_scale=font_scale,
            output_dir=work_dir,
            prefix="best_model",
            title_prefix=f"{sp.display_name} (Trials: {ck['episode']:,} | Reward: {ck['best_reward']:.1f})",
            show=show,
            quiet=True,
        )
        saved_paths[sp.model_id] = res_paths["dashboard"]
        print(f"  -> {sp.display_name}: {res_paths['dashboard']}")

    # ---- Build Master Multi-Model Comparison Dashboard (sized cleanly for laptop screens) ----
    fs = max(0.5, min(1.8, float(font_scale))) * 0.84
    fig = plt.figure(figsize=(12.2, 7.6))
    if getattr(fig.canvas, "manager", None) is not None:
        fig.canvas.manager.set_window_title("MEMS RL Optimizer — Multi-Model Comparison Dashboard")
    gs = GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.28)
    colors = ["#2563eb", "#7c3aed", "#d97706", "#059669", "#dc2626", "#0891b2", "#db2777", "#4f46e5"]

    # Panel A: Fixed Weight-Invariant Engineering Score Convergence Curves
    ax_a = fig.add_subplot(gs[0, 0])
    for idx, sp in enumerate(specs):
        hpath = os.path.join(run_root, sp.model_id, "history.csv")
        if not os.path.exists(hpath):
            continue
        eps, scores_a = [], []
        with open(hpath, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                eps.append(int(row["episode"]))
                val = row.get("ref_score")
                scores_a.append(float(val) if val not in (None, "") else float(row["reward"]))
        if eps:
            ax_a.plot(eps, scores_a, linewidth=2.0, color=colors[idx % len(colors)], label=sp.display_name)
    ax_a.set_title("A. Fixed Engineering Score Convergence (Weight-Invariant)", fontweight="bold", fontsize=10.5 * fs)
    ax_a.set_xlabel("Optimization Trials (Episodes)", fontsize=9.0 * fs)
    ax_a.set_ylabel("Reference Multi-Objective Score", fontsize=9.0 * fs)
    ax_a.tick_params(labelsize=8.2 * fs)
    ax_a.grid(True, linestyle=":", alpha=0.55)
    ax_a.legend(fontsize=7.5 * fs, loc="lower right")

    # Panel B: Overlaid Coherent SPL Responses of Best Designs
    ax_b = fig.add_subplot(gs[0, 1])
    for idx, sp in enumerate(specs):
        sim = sims_by_model.get(sp.model_id)
        if not sim:
            continue
        ax_b.semilogx(
            sim["freqs"], sim["spl_total"], linewidth=2.0, color=colors[idx % len(colors)],
            label=f"{sp.display_name.split(':')[0]} (Mean {sim['mean_spl_60_15k']:.1f} dB, ±{sim['flatness_std_dB']:.1f})"
        )
    ax_b.set_title("B. Best Coherent SPL Frequency Response (All Models)", fontweight="bold", fontsize=10.5 * fs)
    ax_b.set_xlabel("Frequency [Hz]", fontsize=9.0 * fs)
    ax_b.set_ylabel("SPL [dB] (711 Coupler)", fontsize=9.0 * fs)
    ax_b.set_xlim(20, 20000)
    ax_b.tick_params(labelsize=8.2 * fs)
    ax_b.grid(True, which="both", linestyle=":", alpha=0.55)
    ax_b.legend(fontsize=7.5 * fs, loc="lower right")

    # Panel C: Key Engineering Metrics Comparison (Baseline vs Optimized)
    ax_c = fig.add_subplot(gs[1, 0])
    active_specs = [sp for sp in specs if sp.model_id in ckpts]
    x = np.arange(len(active_specs))
    short_names = [sp.display_name.split(":")[0] for sp in active_specs]
    w = 0.20
    spl_vals = [ckpts[sp.model_id]["best_metrics"]["mean_spl_dB"] for sp in active_specs]
    bw_vals = [ckpts[sp.model_id]["best_metrics"]["usable_bw_pct"] for sp in active_specs]
    sf_vals = [min(ckpts[sp.model_id]["best_metrics"]["min_sf"], 5.0) * 20.0 for sp in active_specs]  # scaled x20
    flat_vals = [max(0.0, 100.0 - ckpts[sp.model_id]["best_metrics"]["flatness_std_dB"] * 6.0) for sp in active_specs]

    ax_c.bar(x - 1.5 * w, spl_vals, w, color="#2563eb", label="Mean SPL [dB]")
    ax_c.bar(x - 0.5 * w, bw_vals, w, color="#059669", label="Usable BW [%]")
    ax_c.bar(x + 0.5 * w, sf_vals, w, color="#d97706", label="Min SF (×20, cap 5)")
    ax_c.bar(x + 1.5 * w, flat_vals, w, color="#7c3aed", label="Flatness Score (100-6σ)")
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(short_names, fontsize=8.5 * fs, fontweight="bold")
    ax_c.set_ylabel("Score / dB / %", fontsize=9.0 * fs)
    ax_c.tick_params(axis="y", labelsize=8.2 * fs)
    ax_c.set_title("C. Multi-Objective Scorecard Across Models (Higher = Better)", fontweight="bold", fontsize=10.5 * fs)
    ax_c.grid(True, axis="y", linestyle=":", alpha=0.55)
    ax_c.legend(fontsize=7.2 * fs, loc="lower right", ncol=2)

    # Panel D: Learned RL Action Policy Advantage Heatmap (High-Contrast Positive Advantage vs Misses)
    ax_d = fig.add_subplot(gs[1, 1])
    if active_specs:
        mat_q = np.zeros((len(active_specs), len(ACTIONS)), dtype=float)
        for r_i, sp in enumerate(active_specs):
            ck = ckpts[sp.model_id]
            cnts = ck.get("action_counts", {})
            wins = ck.get("action_wins", {})
            qv = ck.get("q_values", {})
            for c_i, a in enumerate(ACTIONS):
                n_a = int(cnts.get(a, 0))
                if n_a <= 0:
                    mat_q[r_i, c_i] = 0.0
                else:
                    q_val = float(qv.get(a, 0.0))
                    # For legacy negative-saturated checkpoints (< -0.6), blend win-rate utility so signal stays visible
                    if q_val < -0.6:
                        wr = float(wins.get(a, 0)) / max(n_a, 1)
                        mat_q[r_i, c_i] = wr * 12.0 - 0.35
                    else:
                        mat_q[r_i, c_i] = q_val
        v_pos = max(1.0, float(np.percentile(mat_q, 96)))
        v_neg = max(0.35, min(1.0, float(-np.min(mat_q))))
        v_lim = max(v_pos, v_neg)
        im = ax_d.imshow(mat_q, cmap="RdYlGn", aspect="auto", vmin=-0.55 * v_lim, vmax=v_lim)
        ax_d.set_yticks(np.arange(len(active_specs)))
        ax_d.set_yticklabels(short_names, fontsize=8.5 * fs, fontweight="bold")
        short_act_labels = {
            "widen_without_f0_shift": "widen_keep_f0",
            "add_symmetric_twin_pair": "add_sym_twin",
            "symmetrize_layout": "symmetrize",
            "pack_die_template": "pack_die",
            "diversify_resonance": "diversify_f0",
            "adjust_or_remove_trench": "edit_trench",
            "auto_pattern_unit_elecs": "auto_elecs",
            "add_au_electrode": "add_elec",
            "flip_electrode_type": "flip_elec",
            "resize_move_electrode": "move_elec",
            "remove_electrode": "del_elec",
            "toggle_back_cavity": "back_cavity",
        }
        ax_d.set_xticks(np.arange(len(ACTIONS)))
        ax_d.set_xticklabels(
            [short_act_labels.get(a, a) for a in ACTIONS],
            fontsize=6.7 * fs, rotation=45, ha="right",
        )
        cbar = fig.colorbar(im, ax=ax_d, fraction=0.04, pad=0.02)
        cbar.set_label("Advantage Score", fontsize=8.0 * fs)
    ax_d.set_title("D. Learned RL Mutation Advantage Policy (Green = High Yield)", fontweight="bold", fontsize=10.5 * fs)

    fig.suptitle(
        "MEMS Speaker Array — Parallel RL Evolutionary Optimization Comparison",
        fontsize=12.5 * fs, fontweight="bold"
    )
    comp_path = os.path.join(run_root, "comparison_dashboard.png")
    fig.savefig(comp_path, dpi=200, bbox_inches="tight")
    saved_paths["comparison"] = comp_path
    print(f"  -> Master Comparison Dashboard: {comp_path}")

    if show:
        print("\nDisplaying all visual reports... Close the plot windows to exit.")
        plt.show()
    else:
        plt.close(fig)

    return saved_paths


# ==============================================================================
# 6. COORDINATOR MAIN LOOP (PARALLEL LAUNCH, PROGRESS REPORTS, STOP & RESUME)
# ==============================================================================
def _stdin_listener(cmd_queue, stop_flag: threading.Event):
    """
    Thread-safe background console command reader.
    Supports both queue.Queue and list for compatibility, and prints immediate
    confirmation on Enter so Windows PowerShell users always get instant feedback.
    """
    while not stop_flag.is_set():
        try:
            line = sys.stdin.readline()
            if not line:
                # EOF (e.g. non-interactive or closed pipe)
                time.sleep(0.25)
                continue
            cmd = line.strip().lower()
            if cmd:
                if hasattr(cmd_queue, "put"):
                    cmd_queue.put(cmd)
                else:
                    cmd_queue.append(cmd)
                if cmd in ("stop", "quit", "exit"):
                    break
        except Exception:
            break


def _drain_commands(cmd_queue) -> List[str]:
    out: List[str] = []
    if hasattr(cmd_queue, "get_nowait"):
        while True:
            try:
                out.append(cmd_queue.get_nowait())
            except queue.Empty:
                break
    else:
        while cmd_queue:
            out.append(cmd_queue.pop(0))
    return out


def main():
    # Ensure immediate line-buffered stdout on Windows PowerShell / terminals
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(line_buffering=True)
        except Exception:
            pass

    parser = argparse.ArgumentParser(
        description="Parallel Local RL Evolutionary Optimizer for MEMS Piezoelectric Speaker Arrays"
    )
    parser.add_argument("--run-dir", default=os.path.join(SCRIPT_DIR, "rl_runs"),
                        help="Root directory for isolated per-model local environments (default: ./rl_runs)")
    parser.add_argument("--fresh", action="store_true",
                        help="Reset all checkpoints and start fresh from baseline arrangements")
    parser.add_argument("--report-interval", type=float, default=120.0,
                        help="Seconds between automatic progress reports (default: 120s = 2 minutes)")
    parser.add_argument("--max-seconds", type=float, default=0.0,
                        help="Optional auto-stop duration in seconds (0 = run until 'stop' command)")
    parser.add_argument("--font-scale", type=float, default=0.85,
                        help="Font scale for generated report diagrams (0.6 - 1.8, default: 0.85)")
    parser.add_argument("--models", default="1,2,3,4,5,6,7,8",
                        help="Comma-separated model indices to run (e.g. '1,2,3,4,5,6,7,8')")
    parser.add_argument("--no-show", action="store_true",
                        help="Save visual dashboards to PNG without popping up interactive windows")
    # Integrated Local GPU AI Orchestrator & Branch-and-Prune flags
    parser.add_argument("--branch-trials", type=int, default=3500,
                        help="Trials per experimental branch before pruning if no improvement (default: 3500)")
    parser.add_argument("--orchestrate", action="store_true",
                        help="Enable the local GPU AI orchestrator (staggered 1-model-at-a-time check-ins with cross-model trend transfer)")
    parser.add_argument("--orch-trials", type=int, default=40000,
                        help="Per-model trials between staggered AI check-ins (default: 40000; 0=time only)")
    parser.add_argument("--orch-interval", type=float, default=600.0,
                        help="Fallback max seconds between staggered AI check-ins (default: 600s = 10 minutes)")
    parser.add_argument("--orch-cooldown", type=float, default=60.0,
                        help="Minimum seconds between consecutive AI check-ins across all models (default: 60s)")
    import file_paths
    parser.add_argument("--model-path",
                        default=file_paths.LLM_MODEL_PATH,
                        help="Path to local GGUF model for the GPU AI orchestrator (defaults to file_paths.LLM_MODEL_PATH)")
    parser.add_argument("--llm-backend", default="auto",
                        choices=["auto", "api", "llama-server", "llama-cpp-python", "heuristic"],
                        help="Local LLM backend for orchestrator (default: auto)")
    parser.add_argument("--api-url", default=None,
                        help="Optional local OpenAI-compatible API URL (e.g. http://127.0.0.1:1234/v1)")
    parser.add_argument("--ngl", type=int, default=99,
                        help="GPU layers to offload in llama-server/llama-cpp (default: 99)")
    parser.add_argument("--no-moe-cpu-offload", action="store_true",
                        help="Disable MoE expert CPU offload (only for GPUs with >= 36 GB VRAM)")
    parser.add_argument("--overnight", "--low-power", dest="overnight", action="store_true",
                        help="Long-runtime quiet/cool mode: lowers worker priority, paces CPU (~40%% duty) to cut fan noise, and spaces GPU AI calls")
    parser.add_argument("--pace-ms", type=float, default=-1.0,
                        help="Optional sleep in ms every 6 trials per worker (default: 0, or 15 ms when --overnight is set)")
    parser.add_argument("--break-every", type=float, default=-1.0,
                        help="Seconds between thermal cooldown breaks (default: 1800s=30min with --overnight, else 0=off)")
    parser.add_argument("--break-duration", type=float, default=60.0,
                        help="Length of each thermal cooldown break in seconds (default: 60s)")
    args = parser.parse_args()

    if args.pace_ms < 0.0:
        args.pace_ms = 15.0 if args.overnight else 0.0
    if args.break_every < 0.0:
        args.break_every = 1800.0 if args.overnight else 0.0
    if args.overnight:
        _set_low_process_priority()
        if args.orch_trials == 40000:
            args.orch_trials = 80000
        if args.orch_cooldown == 60.0:
            args.orch_cooldown = 180.0
        if args.orch_interval == 600.0:
            args.orch_interval = 900.0

    all_specs = get_model_specs()
    chosen_idx = [int(x.strip()) - 1 for x in args.models.split(",") if x.strip().isdigit()]
    specs = [all_specs[i] for i in chosen_idx if 0 <= i < len(all_specs)]
    if not specs:
        specs = all_specs

    os.makedirs(args.run_dir, exist_ok=True)
    log_path = os.path.join(args.run_dir, "progress_log.txt")
    trends_db_path = os.path.join(args.run_dir, "trends.db")
    trends_md_path = os.path.join(args.run_dir, "trends_report.md")
    trends_csv_dir = os.path.join(args.run_dir, "trends_csv")

    if args.fresh:
        for sp in specs:
            wdir = os.path.join(args.run_dir, sp.model_id)
            if os.path.exists(wdir):
                shutil.rmtree(wdir)
        for old_log in ("orchestrator_log.jsonl", "orchestrator_notes.md", "orchestrator_final_report.md", "trends_report.md"):
            p_old = os.path.join(args.run_dir, old_log)
            if os.path.exists(p_old):
                try:
                    os.remove(p_old)
                except OSError:
                    pass
        tdb.reset_db(trends_db_path)
        print("Fresh mode enabled: cleared previous checkpoints & SQLite trends DB for selected models.", flush=True)
    else:
        tdb.init_db(trends_db_path)

    # Optional Local GPU AI Orchestrator
    orchestrator = None
    if args.orchestrate:
        import mems_rl_orchestrator as mro
        orchestrator = mro.RLOrchestrator(
            specs=specs,
            run_root=args.run_dir,
            model_path=args.model_path,
            backend=args.llm_backend,
            api_url=args.api_url,
            n_gpu_layers=args.ngl,
            moe_cpu_offload=(not args.no_moe_cpu_offload),
        )

    # Detect resume vs fresh status
    resuming = any(os.path.exists(os.path.join(args.run_dir, sp.model_id, "checkpoint.json")) for sp in specs)
    print("=" * 94, flush=True)
    print("MEMS SPEAKER ARRAY — PARALLEL RL EVOLUTIONARY OPTIMIZER", flush=True)
    print("=" * 94, flush=True)
    print(f"Mode            : {'RESUMING FROM CHECKPOINTS' if resuming else 'STARTING FRESH FROM BASELINES'}", flush=True)
    print(f"Local Workspace : {args.run_dir}", flush=True)
    print(f"Trends Database : {trends_db_path} (auto-exports report + CSVs on stop or 'trends')", flush=True)
    print(f"Active Models   : {len(specs)} parallel isolated worker processes", flush=True)
    if args.overnight or args.pace_ms > 0.0:
        print(f"Thermal Pacing  : QUIET OVERNIGHT MODE (below-normal priority, {args.pace_ms:.1f} ms pause / 6 trials)", flush=True)
    if args.break_every > 0.0 and args.break_duration > 0.0:
        print(f"Thermal Breaks  : Pause ALL workers & AI for {args.break_duration:.0f}s every {args.break_every/60.0:.1f} min", flush=True)
    for sp in specs:
        print(f"   - {sp.display_name}: {sp.description}", flush=True)
    if orchestrator is not None:
        trig = f"staggered 1 model at a time, every {args.orch_trials:,} trials/model (fallback {args.orch_interval/60.0:.1f} min)" if args.orch_trials > 0 else f"every {args.orch_interval/60.0:.1f} min"
        print(f"AI Orchestrator : ENABLED — {trig}", flush=True)
        print(f"                  Engine: {orchestrator.llm.backend_details}", flush=True)
        print(f"Branch-and-Prune: Kill stagnant branches after {args.branch_trials:,} trials", flush=True)
        print(f"Progress Report : Every {args.report_interval:.0f}s  |  Commands: 'status', 'check' (or 'check 1-5'), 'trends', 'snapshot', 'stop'", flush=True)
    else:
        print(f"Branch-and-Prune: Kill stagnant branches after {args.branch_trials:,} trials", flush=True)
        print(f"Progress Report : Every {args.report_interval:.0f}s  |  Commands: 'status', 'trends', 'snapshot', 'stop'", flush=True)
    print("=" * 94, flush=True)

    stop_event = mp.Event()
    pause_event = mp.Event()
    procs: List[mp.Process] = []
    for sp in specs:
        p = mp.Process(
            target=worker_process_main,
            args=(sp, args.run_dir, args.fresh, stop_event, args.branch_trials, trends_db_path, args.pace_ms, args.overnight, pause_event),
            name=sp.model_id,
        )
        p.start()
        procs.append(p)

    # Wait briefly for initial checkpoints to exist
    time.sleep(1.0)
    ckpts = load_all_checkpoints(specs, args.run_dir)
    prev_metrics: Dict[str, Dict[str, float]] = {
        mid: copy.deepcopy(ck["best_metrics"]) for mid, ck in ckpts.items()
    }

    # Staggered per-model check-in thresholds so the 5 models NEVER swarm the single GPU llama-server!
    n_models = max(len(specs), 1)
    next_orch_trial: Dict[str, int] = {}
    for idx, sp in enumerate(specs):
        base_ep = int(ckpts.get(sp.model_id, {}).get("episode", 0))
        stagger_offset = max(1000, int(round((idx + 1) * args.orch_trials / n_models))) if args.orch_trials > 0 else 0
        next_orch_trial[sp.model_id] = base_ep + stagger_offset

    # Non-blocking background thread state for AI check-ins (keeps 'status'/'trends'/'stop' instant!)
    orch_lock = threading.Lock()
    orch_busy = threading.Event()
    orch_state: Dict[str, object] = {"active_model": None, "thread": None, "last_done_time": time.time()}

    def _launch_staggered_checkin(target_spec: ModelSpec, reason_label: str = "scheduled") -> bool:
        if orchestrator is None:
            return False
        if orch_busy.is_set():
            return False
        orch_busy.set()
        orch_state["active_model"] = target_spec.display_name
        print(
            f"\n[Orchestrator] Starting staggered AI check-in ({reason_label}) on {target_spec.display_name} "
            f"in background (commands 'status'/'trends'/'stop' stay live)...",
            flush=True,
        )

        def _worker():
            try:
                with orch_lock:
                    orchestrator.run_staggered_checkin(target_spec=target_spec, trends_db_path=trends_db_path)
            except Exception as exc:
                print(f"[Orchestrator] Check-in error on {target_spec.display_name}: {exc}", flush=True)
            finally:
                cur_c = load_all_checkpoints([target_spec], args.run_dir).get(target_spec.model_id)
                if cur_c and args.orch_trials > 0:
                    next_orch_trial[target_spec.model_id] = int(cur_c["episode"]) + args.orch_trials
                orch_state["last_done_time"] = time.time()
                orch_state["active_model"] = None
                orch_busy.clear()

        th = threading.Thread(target=_worker, daemon=True)
        orch_state["thread"] = th
        th.start()
        return True

    # Start background stdin command reader (thread-safe queue.Queue)
    cmd_queue: "queue.Queue[str]" = queue.Queue()
    stdin_stop = threading.Event()
    if sys.stdin is not None and not sys.stdin.closed:
        t_in = threading.Thread(target=_stdin_listener, args=(cmd_queue, stdin_stop), daemon=True)
        t_in.start()

    t_run_start = time.time()
    last_report_time = t_run_start
    last_orch_poll_time = t_run_start
    last_trends_auto_export = t_run_start
    last_watchdog_time = t_run_start
    last_break_time = t_run_start
    break_until = 0.0
    rr_cursor = 0
    report_num = 0

    try:
        while True:
            time.sleep(0.15)
            now = time.time()

            # Periodic long thermal cooldown break (pauses ALL workers & AI check-ins)
            if args.break_every > 0.0 and args.break_duration > 0.0:
                if pause_event.is_set():
                    if now >= break_until:
                        pause_event.clear()
                        last_break_time = now
                        print(f"\n[Thermal Break] {time.strftime('%H:%M:%S')} — Cooldown complete. Resuming all {len(specs)} workers!", flush=True)
                elif not orch_busy.is_set() and (now - last_break_time) >= args.break_every:
                    pause_event.set()
                    break_until = now + args.break_duration
                    print(
                        f"\n[Thermal Break] {time.strftime('%H:%M:%S')} — Pausing all {len(specs)} workers & AI for "
                        f"{args.break_duration:.0f}s to let CPU/GPU cool down...",
                        flush=True,
                    )

            # Worker crash watchdog for overnight reliability (restarts any worker that exits unexpectedly)
            if (now - last_watchdog_time) >= 15.0:
                last_watchdog_time = now
                for idx_p, (sp_w, p_w) in enumerate(zip(specs, procs)):
                    if not p_w.is_alive() and not stop_event.is_set():
                        print(f"\n[Watchdog] Worker {sp_w.display_name} exited unexpectedly (code={p_w.exitcode}); restarting from checkpoint...", flush=True)
                        p_new = mp.Process(
                            target=worker_process_main,
                            args=(sp_w, args.run_dir, False, stop_event, args.branch_trials, trends_db_path, args.pace_ms, args.overnight, pause_event),
                            name=sp_w.model_id,
                        )
                        p_new.start()
                        procs[idx_p] = p_new

            # Periodic trends report auto-backup every 15 minutes overnight
            if (now - last_trends_auto_export) >= 900.0:
                last_trends_auto_export = now
                try:
                    tdb.generate_trends_report(trends_db_path, trends_md_path, trends_csv_dir)
                except Exception:
                    pass

            # Check timed auto-stop
            if args.max_seconds > 0 and (now - t_run_start) >= args.max_seconds:
                print(f"\nReached --max-seconds ({args.max_seconds:.0f}s). Stopping all models...", flush=True)
                break

            # Process any user command IMMEDIATELY (never blocked by AI check-in!)
            should_stop = False
            for cmd in _drain_commands(cmd_queue):
                parts = cmd.split()
                verb = parts[0] if parts else ""
                if verb in ("stop", "quit", "exit"):
                    print("\nStop command received. Halting all parallel models cleanly...", flush=True)
                    should_stop = True
                    break
                elif verb == "status":
                    report_num += 1
                    ckpts = load_all_checkpoints(specs, args.run_dir)
                    rep = format_progress_report(specs, ckpts, prev_metrics, report_num)
                    if orchestrator is not None:
                        if orch_busy.is_set():
                            rep += f"\n[AI Orchestrator Status: ACTIVE check-in running on {orch_state['active_model']}]"
                        else:
                            nxt_sp = min(specs, key=lambda s: next_orch_trial.get(s.model_id, 0) - ckpts.get(s.model_id, {}).get("episode", 0))
                            rem = max(0, next_orch_trial.get(nxt_sp.model_id, 0) - ckpts.get(nxt_sp.model_id, {}).get("episode", 0))
                            rep += f"\n[AI Orchestrator Status: IDLE | Next staggered check-in: {nxt_sp.display_name} in ~{rem:,} trials]"
                    print(rep, flush=True)
                    with open(log_path, "a", encoding="utf-8") as lf:
                        lf.write(rep + "\n")
                    prev_metrics = {mid: copy.deepcopy(ck["best_metrics"]) for mid, ck in ckpts.items()}
                    last_report_time = now
                elif verb == "check":
                    if orchestrator is None:
                        print("AI orchestrator is not enabled. Restart with '--orchestrate' to enable it.", flush=True)
                    elif orch_busy.is_set():
                        print(f"[Orchestrator] A check-in is already running on {orch_state['active_model']}. Please wait for it to finish.", flush=True)
                    else:
                        target_sp = None
                        if len(parts) >= 2 and parts[1].isdigit():
                            req_i = int(parts[1]) - 1
                            if 0 <= req_i < len(all_specs) and all_specs[req_i] in specs:
                                target_sp = all_specs[req_i]
                        if target_sp is None:
                            target_sp = specs[rr_cursor % len(specs)]
                            rr_cursor += 1
                        _launch_staggered_checkin(target_sp, reason_label="manual 'check'")
                elif verb == "trends":
                    out_p = tdb.generate_trends_report(trends_db_path, trends_md_path, trends_csv_dir)
                    digest = tdb.query_cross_model_trends(trends_db_path)
                    print(f"\n[Trends] Exported report -> {out_p}  ({digest.get('logged_events', 0)} events logged)", flush=True)
                    if digest.get("performance_by_unit_count"):
                        uc_str = " | ".join(
                            f"{d['n_units']}u: R={d['avg_reward']}, SPL={d['avg_spl_dB']}dB, Flat=±{d['avg_flat_std']}"
                            for d in digest["performance_by_unit_count"]
                        )
                        print(f"[Trends] By Unit Count : {uc_str}", flush=True)
                    if digest.get("recurring_cancelling_pairs"):
                        cp_str = ", ".join(
                            f"{d['pair']}({d['count']}x @{d['avg_freq_Hz']}Hz)"
                            for d in digest["recurring_cancelling_pairs"][:3]
                        )
                        print(f"[Trends] Cancelling    : {cp_str}", flush=True)
                elif verb == "snapshot":
                    print("\nRendering mid-run snapshot dashboards (workers keep running)...", flush=True)
                    render_all_visual_reports(specs, args.run_dir, font_scale=args.font_scale, show=False)
                else:
                    print(f"Unknown command '{cmd}'. Use: 'status', 'check' (or 'check 1-5'), 'trends', 'snapshot', or 'stop'.", flush=True)
            if should_stop:
                break

            # Periodic automatic progress report
            if (now - last_report_time) >= args.report_interval:
                report_num += 1
                ckpts = load_all_checkpoints(specs, args.run_dir)
                rep = format_progress_report(specs, ckpts, prev_metrics, report_num)
                print(rep, flush=True)
                with open(log_path, "a", encoding="utf-8") as lf:
                    lf.write(rep + "\n")
                prev_metrics = {mid: copy.deepcopy(ck["best_metrics"]) for mid, ck in ckpts.items()}
                last_report_time = now

            # Staggered round-robin AI orchestrator check-in (1 model at a time, skipped during thermal break!)
            if (
                orchestrator is not None
                and not pause_event.is_set()
                and not orch_busy.is_set()
                and (now - last_orch_poll_time) >= 5.0
                and (now - float(orch_state["last_done_time"])) >= max(5.0, args.orch_cooldown)
            ):
                last_orch_poll_time = now
                cur_ck = load_all_checkpoints(specs, args.run_dir)
                due_spec = None
                if args.orch_trials > 0 and cur_ck:
                    # Pick the most overdue model first
                    overdue = [
                        (int(cur_ck[sp.model_id]["episode"]) - next_orch_trial[sp.model_id], sp)
                        for sp in specs
                        if sp.model_id in cur_ck and int(cur_ck[sp.model_id]["episode"]) >= next_orch_trial[sp.model_id]
                    ]
                    if overdue:
                        overdue.sort(key=lambda pair: -pair[0])
                        due_spec = overdue[0][1]
                if due_spec is None and (now - float(orch_state["last_done_time"])) >= args.orch_interval:
                    due_spec = specs[rr_cursor % len(specs)]
                    rr_cursor += 1
                if due_spec is not None:
                    _launch_staggered_checkin(due_spec, reason_label="staggered round-robin")

    except KeyboardInterrupt:
        print("\nCtrl+C detected. Stopping all models and saving checkpoints...", flush=True)
    finally:
        stdin_stop.set()
        pause_event.clear()
        stop_event.set()
        for p in procs:
            p.join(timeout=8.0)
            if p.is_alive():
                p.terminate()
        active_th = orch_state.get("thread")
        if isinstance(active_th, threading.Thread) and active_th.is_alive():
            print("[Orchestrator] Waiting briefly for in-flight AI check-in to finish...", flush=True)
            active_th.join(timeout=15.0)

    # Final progress report
    report_num += 1
    final_ckpts = load_all_checkpoints(specs, args.run_dir)
    final_rep = format_progress_report(specs, final_ckpts, prev_metrics, report_num)
    print(final_rep, flush=True)
    with open(log_path, "a", encoding="utf-8") as lf:
        lf.write(final_rep + "\n")

    # Export SQLite Trends Analysis Report + CSVs
    try:
        tdb.generate_trends_report(trends_db_path, trends_md_path, trends_csv_dir)
        print(f"\n[Trends] Saved empirical trends report -> {trends_md_path}", flush=True)
        print(f"[Trends] Saved raw CSV tables         -> {trends_csv_dir}", flush=True)
    except Exception as exc:
        print(f"[Trends] Warning: could not export trends report ({exc})", flush=True)

    # Generate AI Orchestrator Final Handoff Report BEFORE blocking plt.show() so it is always saved!
    if orchestrator is not None:
        try:
            orchestrator.generate_final_handoff_report()
        finally:
            orchestrator.close()

    # Generate & display visual reports for the latest best version of every model
    render_all_visual_reports(specs, args.run_dir, font_scale=args.font_scale, show=(not args.no_show))
    print(f"\nAll checkpoints saved cleanly under: {args.run_dir}", flush=True)
    print("Run 'python mems_rl_optimizer.py --orchestrate' again anytime to RESUME learning from this exact point.", flush=True)


if __name__ == "__main__":
    mp.freeze_support()
    main()
