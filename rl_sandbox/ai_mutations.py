"""
Sandboxed AI-Evolvable Mutation Module (rl_sandbox/ai_mutations.py)

The local GPU AI orchestrator is allowed to inspect and propose improvements to
the novel mutation operators in THIS file ONLY. Every proposed edit is automatically
syntax-checked, smoke-tested, and verified against the untouched physics benchmark
in mems_speaker_designer.py before acceptance (with automatic rollback on failure).
"""

import copy
import random
from dataclasses import asdict
from typing import Dict, List, Tuple

import mems_speaker_designer as msd
import mems_rl_optimizer as rlo


def default_custom_stack_params() -> Dict[str, float]:
    """Initial evolvable thin-film stack parameters (all within realistic MEMS fab bounds)."""
    return {
        "si_h_um": 3.0,          # SOI Device Si base thickness [1.5 .. 12.0 um]
        "sio2_comp_um": 0.4,     # Optional thermal SiO2 stress-compensation layer [0.0 .. 2.0 um]
        "piezo_h_um": 2.2,       # Sputtered PZT thickness [0.6 .. 5.5 um]
        "au_h_um": 0.40,         # Top Au electrode thickness [0.20 .. 0.60 um]
        "parylene_h_um": 2.0,    # Parylene-C seal/hinge thickness [0.0 .. 5.0 um]
        "hinge_b_um": 175.0,     # Flexible hinge width [80 .. 350 um]
    }


def build_material_stack_from_params(params: Dict[str, float]) -> msd.MaterialStack:
    """Constructs a physically valid MaterialStack from evolvable layer thicknesses."""
    si_h = max(1.5, min(12.0, float(params.get("si_h_um", 3.0)))) * 1e-6
    sio2_h = max(0.0, min(2.0, float(params.get("sio2_comp_um", 0.0)))) * 1e-6
    pzt_h = max(0.6, min(5.5, float(params.get("piezo_h_um", 2.2)))) * 1e-6
    au_h = max(0.20, min(0.60, float(params.get("au_h_um", 0.40)))) * 1e-6
    par_h = max(0.0, min(5.0, float(params.get("parylene_h_um", 2.0)))) * 1e-6
    hinge_b = max(80.0, min(350.0, float(params.get("hinge_b_um", 175.0)))) * 1e-6

    layers = [msd.Layer("Si", si_h, 169e9, 2330, 0.25, 0e6)]
    if sio2_h >= 0.05e-6:
        # Thermal SiO2 compressive layer (-200 MPa) can balance tensile Cr/Au to cut static warpage
        layers.append(msd.Layer("SiO2-Comp", sio2_h, 70e9, 2200, 0.17, -200e6))
    piezo_idx = len(layers)
    layers.append(msd.Layer("PZT-Custom", pzt_h, 65e9, 7500, 0.30, -18e6))
    layers.append(msd.Layer("Au", au_h, 79e9, 19300, 0.42, +85e6))
    has_seal = par_h >= 0.4e-6
    if has_seal:
        layers.append(msd.Layer("Parylene-C", par_h, 2.8e9, 1289, 0.40, +5e6))

    return msd.MaterialStack(
        key="X",
        name="Sandbox Custom Evolved Stack",
        short_name="Custom-X",
        color="#0d9488",
        layers=layers,
        piezo_idx=piezo_idx,
        d31=-95e-12,
        eps_r=1100,
        fracture_stress=135e6,
        sealed=has_seal,
        has_flex_hinge=has_seal,
        hinge_E=2.8e9,
        hinge_h=max(par_h, 1.0e-6),
        hinge_b=hinge_b,
    )


def mutate_custom_stack(state: Dict, rng: random.Random) -> Tuple[Dict, bool]:
    """Mutates one thin-film layer thickness or hinge parameter within realistic MEMS fab bounds."""
    s = copy.deepcopy(state)
    p = dict(s.get("custom_stack_params", default_custom_stack_params()))
    bounds = {
        "si_h_um": (1.5, 12.0, [-1.0, -0.5, 0.5, 1.0]),
        "sio2_comp_um": (0.0, 2.0, [-0.3, -0.15, 0.15, 0.3]),
        "piezo_h_um": (0.6, 5.5, [-0.5, -0.25, 0.25, 0.5]),
        "au_h_um": (0.20, 0.60, [-0.08, -0.04, 0.04, 0.08]),
        "parylene_h_um": (0.0, 5.0, [-0.6, -0.3, 0.3, 0.6]),
        "hinge_b_um": (80.0, 350.0, [-40.0, -20.0, 20.0, 40.0]),
    }
    key = rng.choice(list(bounds.keys()))
    lo, hi, steps = bounds[key]
    # Guardrail: keep Parylene-C >= 0.5 um whenever an RFC Piston unit exists on the die
    if key == "parylene_h_um" and any(u.get("topology") == "r" for u in s.get("units", [])):
        lo = 0.5
    old_v = float(p.get(key, lo))
    new_v = round(max(lo, min(hi, old_v + rng.choice(steps))), 3)
    if abs(new_v - old_v) < 1e-6:
        return s, False
    p[key] = new_v
    s["custom_stack_params"] = p
    return s, True


def propose_novel_branch(state: Dict, spec: rlo.ModelSpec, rng: random.Random) -> Tuple[Dict, str]:
    """
    Generates an EXTREME, bold experimental branch hypothesis beyond the 4 paper baselines:
      - Radical 3-way or 4-way full-die layout rebuilds (completely escaping local basins)
      - Large simultaneous custom thin-film stack jumps (Si, SiO2, PZT, Parylene, hinge)
      - Multi-unit topology + material + phase + damping overhauls
    This is the primary function the local GPU AI can refine in the sandbox.
    """
    s = copy.deepcopy(state)
    choice = rng.choice([
        "radical_fresh_3way_rebuild",
        "radical_fresh_4way_rebuild",
        "extreme_custom_stack_jump",
        "extreme_topology_material_overhaul",
        "extreme_phase_damping_overhaul",
        "extreme_voltage_stress_rebalance",
    ])

    if choice == "radical_fresh_3way_rebuild":
        s = rlo.build_radical_layout(spec, 3, rng, s)
        for _ in range(2):
            s, _ = mutate_custom_stack(s, rng)
    elif choice == "radical_fresh_4way_rebuild":
        s = rlo.build_radical_layout(spec, 4, rng, s)
        for _ in range(2):
            s, _ = mutate_custom_stack(s, rng)
    elif choice == "extreme_custom_stack_jump":
        # Big coordinated jump in layer thicknesses + voltage + damping
        for _ in range(4):
            s, _ = mutate_custom_stack(s, rng)
        for act in ("tune_voltage", "tune_voltage", "tune_damping", "diversify_resonance"):
            s, _ = rlo.apply_action(s, act, spec, rng)
    elif choice == "extreme_topology_material_overhaul":
        for act in ("swap_topology", "swap_topology", "swap_material", "diversify_resonance", "auto_pattern_unit_elecs", "tune_phase_fine"):
            s, _ = rlo.apply_action(s, act, spec, rng)
    elif choice == "extreme_phase_damping_overhaul":
        for _ in range(3):
            s, _ = rlo.apply_action(s, "tune_phase_fine", spec, rng)
            s, _ = rlo.apply_action(s, "tune_damping", spec, rng)
        s, _ = rlo.apply_action(s, "diversify_resonance", spec, rng)
    else:
        for _ in range(2):
            s, _ = mutate_custom_stack(s, rng)
            s, _ = rlo.apply_action(s, "tune_voltage", spec, rng)
        for act in ("swap_topology", "auto_pattern_unit_elecs", "tune_damping"):
            s, _ = rlo.apply_action(s, act, spec, rng)

    return s, choice
