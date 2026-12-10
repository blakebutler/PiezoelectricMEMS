"""
MEMS Piezoelectric Speaker Array Designer & Analytical Simulator
ECE 542 Final Project Tool

Implements:
- Multilayer composite beam/plate mechanics (neutral axis, EI_eff, D_eff, areal mass)
- Topology-dependent stiffness, modal resonance (Cantilever, Bridge M1/M3, Clamped Plate, Circle, RFC Piston)
- Residual stress frequency stiffening (Rayleigh approximation) & static warpage/curling
- Slit acoustic short-circuit roll-off vs. stretchable/Parylene sealing
- Complex acoustic superposition in an IEC 60318-4 (711) ear coupler
- Inter-unit crossover phase cancellation, near-field spatial sloshing, and shared vs. independent back cavities
"""

import os
import sys
import json
import math
from dataclasses import dataclass, asdict
from typing import List, Dict, Tuple, Optional

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec

# Disable conflicting default matplotlib keyboard shortcuts so canvas hotkeys work cleanly
for _k in [
    "keymap.save", "keymap.fullscreen", "keymap.home", "keymap.back",
    "keymap.forward", "keymap.pan", "keymap.zoom", "keymap.xscale",
    "keymap.yscale", "keymap.grid", "keymap.grid_minor"
]:
    if _k in plt.rcParams:
        plt.rcParams[_k] = []

# ==============================================================================
# 1. PHYSICAL CONSTANTS & MATERIAL STACK DEFINITIONS
# ==============================================================================
RHO_AIR = 1.225          # kg/m^3
C_AIR = 343.0            # m/s
P_REF = 20e-6            # Pa (0 dB SPL reference)
V_EAR_COUPLER = 1.26e-6  # m^3 (IEC 60318-4 / 711 ear simulator volume)
EPS_0 = 8.854e-12        # F/m

@dataclass
class Layer:
    name: str
    h: float       # thickness [m]
    E: float       # Young's modulus [Pa]
    rho: float     # density [kg/m^3]
    nu: float      # Poisson's ratio
    sigma: float   # residual stress [Pa] (+ tensile, - compressive)

@dataclass
class MaterialStack:
    key: str
    name: str
    short_name: str
    color: str
    layers: List[Layer]
    piezo_idx: int          # index of active piezoelectric layer in layers
    d31: float              # transverse piezo coefficient [C/N or m/V]
    eps_r: float            # relative permittivity of piezo layer
    fracture_stress: float  # mechanical yield/rupture stress [Pa]
    sealed: bool            # True if polymer/closed sealing blocks slit acoustic short-circuit
    has_flex_hinge: bool    # True if rigid-flexible polymer hinge reduces stiffness & slit stress
    hinge_E: float = 2.8e9  # Parylene-C / elastomer modulus [Pa]
    hinge_h: float = 2.3e-6 # hinge thickness [m]
    hinge_b: float = 175e-6 # optimal flexible hinge width [m]

MATERIAL_STACKS: Dict[str, MaterialStack] = {
    # 1: Cheng et al. (IEEE MEMS 2023) baseline sputtered PZT on SOI
    "1": MaterialStack(
        key="1",
        name="Sputtered PZT / SOI (Cheng '23)",
        short_name="Sputt-PZT",
        color="#2563eb",
        layers=[
            Layer("Si",     2.0e-6, 169e9,  2330, 0.25,   0e6),
            Layer("PZT",    2.0e-6,  65e9,  7500, 0.30, -20e6),
            Layer("Cr/Au",  0.46e-6, 79e9, 19300, 0.42, +100e6),
        ],
        piezo_idx=1, d31=-39.8e-12, eps_r=1000, fracture_stress=120e6,
        sealed=False, has_flex_hinge=False
    ),
    # 2: Wang et al. (Transducers 2019) thinned ceramic PZT on SOI
    "2": MaterialStack(
        key="2",
        name="Ceramic PZT-5H / SOI (Wang '19)",
        short_name="Ceram-PZT",
        color="#d97706",
        layers=[
            Layer("Si",     3.0e-6, 169e9,  2330, 0.25,   0e6),
            Layer("PZT-5H", 5.0e-6,  62e9,  7500, 0.31, -15e6),
            Layer("Au",     0.45e-6, 79e9, 19300, 0.42, +60e6),
        ],
        piezo_idx=1, d31=-220e-12, eps_r=1800, fracture_stress=80e6,
        sealed=True, has_flex_hinge=False
    ),
    # 3: Xu et al. (IEEE MEMS 2023) AlN on SOI sealed with 15 um stretchable PDMS
    "3": MaterialStack(
        key="3",
        name="AlN / SOI + 15um PDMS Seal (Xu '23)",
        short_name="AlN+PDMS",
        color="#059669",
        layers=[
            Layer("Si",    10.0e-6, 169e9,  2330, 0.25,   0e6),
            Layer("AlN",    0.25e-6,310e9,  3260, 0.24, +30e6),
            Layer("Mo",     0.20e-6,329e9, 10280, 0.31, +50e6),
            Layer("PDMS",  15.0e-6, 1.5e6,   965, 0.49,   0e6),
        ],
        piezo_idx=1, d31=-2.6e-12, eps_r=10.5, fracture_stress=250e6,
        sealed=True, has_flex_hinge=False
    ),
    # 4: Zheng et al. (IEEE TED 2025) / Wang et al. (2022) RFC Sputtered PZT + Parylene-C
    "4": MaterialStack(
        key="4",
        name="RFC PZT + Parylene-C Hinge (Zheng '25)",
        short_name="RFC-PZT",
        color="#7c3aed",
        layers=[
            Layer("Si",         2.2e-6, 169e9,  2330, 0.25,   0e6),
            Layer("PZT",        2.7e-6,  65e9,  7500, 0.30, -15e6),
            Layer("Au/Pt",      0.45e-6, 79e9, 19300, 0.42, +70e6),
            Layer("Parylene-C", 2.3e-6,  2.8e9, 1289, 0.40,  +5e6),
        ],
        piezo_idx=1, d31=-110e-12, eps_r=1100, fracture_stress=140e6,
        sealed=True, has_flex_hinge=True, hinge_E=2.8e9, hinge_h=2.3e-6, hinge_b=175e-6
    ),
}

TOPOLOGIES = {
    "c": {"name": "Cantilever (Clamped-Free)",      "short": "CANT", "hatch": "//"},
    "b": {"name": "Bridge 1st Mode (Low-Freq)",     "short": "BRG1", "hatch": ""},
    "m": {"name": "Bridge 3rd Mode (Mid-Freq)",     "short": "BRG3", "hatch": "++"},
    "p": {"name": "Clamped Plate (High-Freq)",      "short": "PLAT", "hatch": "xx"},
    "o": {"name": "Circular Clamped Membrane",      "short": "CIRC", "hatch": ".."},
    "r": {"name": "Rigid-Flexible Piston (RFC)",    "short": "RFC",  "hatch": "\\\\"},
}

@dataclass
class SpeakerUnit:
    uid: int
    topology: str        # key in TOPOLOGIES
    material: str        # key in MATERIAL_STACKS
    x1: float            # mm
    y1: float            # mm
    x2: float            # mm
    y2: float            # mm
    phase_deg: float = 0.0
    Q_factor: float = 12.0

    @property
    def dx_mm(self) -> float:
        return abs(self.x2 - self.x1)

    @property
    def dy_mm(self) -> float:
        return abs(self.y2 - self.y1)

    @property
    def L(self) -> float:
        """Primary long dimension [m]"""
        return max(self.dx_mm, self.dy_mm) * 1e-3

    @property
    def W(self) -> float:
        """Secondary short dimension [m]"""
        return min(self.dx_mm, self.dy_mm) * 1e-3

    @property
    def aspect_ratio(self) -> float:
        return self.L / max(self.W, 1e-9)

    @property
    def center_mm(self) -> Tuple[float, float]:
        return (0.5 * (self.x1 + self.x2), 0.5 * (self.y1 + self.y2))

    @property
    def area(self) -> float:
        """Footprint area [m^2]"""
        if self.topology == "o":
            r = 0.5 * min(self.L, self.W)
            return math.pi * r * r
        return self.L * self.W


@dataclass
class Trench:
    tid: int
    x1: float            # mm
    y1: float            # mm
    x2: float            # mm
    y2: float            # mm
    mode: str = "void"   # "void" (no-material etched trench) or "carve" (material cutout)

    @property
    def xmin(self) -> float:
        return min(self.x1, self.x2)

    @property
    def xmax(self) -> float:
        return max(self.x1, self.x2)

    @property
    def ymin(self) -> float:
        return min(self.y1, self.y2)

    @property
    def ymax(self) -> float:
        return max(self.y1, self.y2)

    @property
    def dx_mm(self) -> float:
        return abs(self.x2 - self.x1)

    @property
    def dy_mm(self) -> float:
        return abs(self.y2 - self.y1)

    @property
    def center_mm(self) -> Tuple[float, float]:
        return (0.5 * (self.x1 + self.x2), 0.5 * (self.y1 + self.y2))

    @property
    def area_mm2(self) -> float:
        return self.dx_mm * self.dy_mm


ELECTRODE_TYPES: Dict[str, Dict] = {
    "A": {
        "name": "Au Electrode A / I (+V, 0°)",
        "short": "Au-A",
        "color": "#06b6d4",   # Cyan (Cheng et al. Driving Electrode A)
        "edge": "#0e7490",
        "drive_sign": +1.0,
        "active": True,
    },
    "B": {
        "name": "Au Electrode B / II (-V, 180°)",
        "short": "Au-B",
        "color": "#facc15",   # Gold/Yellow (Cheng et al. Driving Electrode B)
        "edge": "#a16207",
        "drive_sign": -1.0,
        "active": True,
    },
    "C": {
        "name": "Au Electrode C / III (+V Aux)",
        "short": "Au-C",
        "color": "#fb923c",   # Copper/Orange (Zheng et al. Electrode III)
        "edge": "#9a3412",
        "drive_sign": +1.0,
        "active": True,
    },
    "G": {
        "name": "Au Passive / GND Pad (0V)",
        "short": "Au-GND",
        "color": "#d97706",   # Deep Gold (passive mass / ground pad)
        "edge": "#78350f",
        "drive_sign": 0.0,
        "active": False,
    },
}


@dataclass
class Electrode:
    eid: int
    etype: str           # key in ELECTRODE_TYPES ("A", "B", "C", "G")
    x1: float            # mm
    y1: float            # mm
    x2: float            # mm
    y2: float            # mm

    @property
    def xmin(self) -> float:
        return min(self.x1, self.x2)

    @property
    def xmax(self) -> float:
        return max(self.x1, self.x2)

    @property
    def ymin(self) -> float:
        return min(self.y1, self.y2)

    @property
    def ymax(self) -> float:
        return max(self.y1, self.y2)

    @property
    def dx_mm(self) -> float:
        return abs(self.x2 - self.x1)

    @property
    def dy_mm(self) -> float:
        return abs(self.y2 - self.y1)

    @property
    def center_mm(self) -> Tuple[float, float]:
        return (0.5 * (self.x1 + self.x2), 0.5 * (self.y1 + self.y2))

    @property
    def area_mm2(self) -> float:
        return self.dx_mm * self.dy_mm


def compute_unit_electrode_coupling(
    unit: SpeakerUnit,
    electrodes: Optional[List[Electrode]],
    trenches: Optional[List[Trench]] = None,
) -> Dict[str, float]:
    """
    Evaluates the 2D modal curvature overlap integral for placed Au electrodes on a unit:
      eta = integral(drive_sign(x,y) * kappa_mode(x,y) dA) / integral(|kappa_mode(x,y)| dA)
    Matching electrode polarity (+V/-V) to the mode's curvature sign maximizes stroke;
    uniform single-phase electrodes across opposite-curvature lobes cancel out.
    """
    if not electrodes:
        return {
            "has_custom": False,
            "modal_eff": 0.0,
            "polarity_flip_deg": 0.0,
            "active_cov": 0.0,
            "metal_cov": 1.0,
            "elec_count": 0,
        }

    ux1, ux2 = min(unit.x1, unit.x2), max(unit.x1, unit.x2)
    uy1, uy2 = min(unit.y1, unit.y2), max(unit.y1, unit.y2)
    overlapping = [
        e for e in electrodes
        if min(ux2, e.xmax) > max(ux1, e.xmin) + 1e-9
        and min(uy2, e.ymax) > max(uy1, e.ymin) + 1e-9
    ]
    if not overlapping:
        return {
            "has_custom": False,
            "modal_eff": 0.0,
            "polarity_flip_deg": 0.0,
            "active_cov": 0.0,
            "metal_cov": 1.0,
            "elec_count": 0,
        }

    n = 32
    gx = np.linspace(ux1 + 0.5 * (ux2 - ux1) / n, ux2 - 0.5 * (ux2 - ux1) / n, n)
    gy = np.linspace(uy1 + 0.5 * (uy2 - uy1) / n, uy2 - 0.5 * (uy2 - uy1) / n, n)
    xx, yy = np.meshgrid(gx, gy)

    # Valid interior mask (circle or rect minus trenches)
    if unit.topology == "o":
        cx, cy = unit.center_mm
        rad = 0.5 * min(unit.dx_mm, unit.dy_mm)
        valid = ((xx - cx) ** 2 + (yy - cy) ** 2) <= rad ** 2
    else:
        valid = np.ones_like(xx, dtype=bool)

    if trenches:
        for t in trenches:
            in_t = (xx >= t.xmin) & (xx <= t.xmax) & (yy >= t.ymin) & (yy <= t.ymax)
            valid &= ~in_t

    n_valid = int(np.sum(valid))
    if n_valid == 0:
        return {
            "has_custom": False,
            "modal_eff": 0.0,
            "polarity_flip_deg": 0.0,
            "active_cov": 0.0,
            "metal_cov": 1.0,
            "elec_count": 0,
        }

    # Normalized coordinates (uL along long axis, uW along short axis) in [0, 1]
    u_x = (xx - ux1) / max(ux2 - ux1, 1e-9)
    u_y = (yy - uy1) / max(uy2 - uy1, 1e-9)
    if unit.dx_mm >= unit.dy_mm:
        uL, uW = u_x, u_y
    else:
        uL, uW = u_y, u_x

    # Analytical mode curvature kappa(uL, uW) for each topology
    topo = unit.topology
    if topo == "c":
        kappa = (1.0 - uL) ** 2
    elif topo == "b":
        # Bridge 1st mode: positive curvature near clamped ends, negative in center
        kappa = np.cos(2.0 * np.pi * uL)
    elif topo == "m":
        # Bridge 3rd mode: 5 alternating curvature lobes along L (zeros near 0.13, 0.36, 0.64, 0.87)
        kappa = np.cos(4.0 * np.pi * uL)
    elif topo == "p":
        if unit.aspect_ratio >= 2.0:
            # Clamped plate (1,3) mode: 3 zones along L (outer thirds vs center)
            kappa = np.cos(2.0 * np.pi * uL) * np.sin(np.pi * uW)
        else:
            kappa = np.cos(2.0 * np.pi * uL) + np.cos(2.0 * np.pi * uW)
    elif topo == "o":
        cx, cy = unit.center_mm
        rad = max(0.5 * min(unit.dx_mm, unit.dy_mm), 1e-9)
        r_norm = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / rad
        kappa = 1.0 - 2.0 * (r_norm ** 2)
    elif topo == "r":
        # RFC piston (Zheng et al.): concentric outer ring vs inner bending ring
        rho = np.maximum(np.abs(2.0 * uL - 1.0), np.abs(2.0 * uW - 1.0))
        kappa = 1.0 - 2.0 * (rho ** 2)
    else:
        kappa = np.ones_like(xx)

    # Map placed electrodes onto the unit grid (later placed overrides earlier)
    drive_map = np.zeros_like(xx, dtype=float)
    active_mask = np.zeros_like(xx, dtype=bool)
    metal_mask = np.zeros_like(xx, dtype=bool)
    for e in overlapping:
        in_e = (xx >= e.xmin) & (xx <= e.xmax) & (yy >= e.ymin) & (yy <= e.ymax) & valid
        if np.any(in_e):
            et = ELECTRODE_TYPES[e.etype]
            metal_mask |= in_e
            if et["active"]:
                active_mask |= in_e
                drive_map[in_e] = et["drive_sign"]
            else:
                active_mask &= ~in_e
                drive_map[in_e] = 0.0

    denom = float(np.sum(np.abs(kappa[valid])))
    numer = float(np.sum(drive_map[valid] * kappa[valid]))
    signed_eff = numer / max(denom, 1e-12)
    modal_eff = abs(signed_eff)
    polarity_flip_deg = 180.0 if signed_eff < -1e-6 else 0.0
    active_cov = float(np.sum(active_mask)) / n_valid
    metal_cov = float(np.sum(metal_mask)) / n_valid

    return {
        "has_custom": True,
        "modal_eff": modal_eff,
        "polarity_flip_deg": polarity_flip_deg,
        "active_cov": active_cov,
        "metal_cov": metal_cov,
        "elec_count": len(overlapping),
    }


def get_layer_color(layer_name: str) -> str:
    """Consistent schematic color for thin-film layers in vertical cross-section views."""
    n = layer_name.lower()
    if "si" in n and "sio" not in n:
        return "#64748b"  # Slate gray — SOI Device Si base layer
    if "pzt" in n:
        return "#2563eb"  # Blue — PZT piezoelectric
    if "aln" in n:
        return "#0ea5e9"  # Sky blue — AlN piezoelectric
    if "au" in n or "cr" in n or "pt" in n:
        return "#eab308"  # Gold — Metal electrode
    if "mo" in n:
        return "#94a3b8"  # Silver — Mo electrode
    if "pdms" in n:
        return "#10b981"  # Emerald — PDMS elastomer seal
    if "parylene" in n:
        return "#8b5cf6"  # Violet — Parylene-C hinge/seal
    return "#9ca3af"


def _rect_union_area(rects: List[Tuple[float, float, float, float]]) -> float:
    """Exact union area of axis-aligned rectangles [(x1, y1, x2, y2), ...]."""
    if not rects:
        return 0.0
    xs = sorted({x for r in rects for x in (r[0], r[2])})
    total = 0.0
    for i in range(len(xs) - 1):
        xa, xb = xs[i], xs[i + 1]
        if xb <= xa:
            continue
        intervals = sorted((r[1], r[3]) for r in rects if r[0] <= xa and r[2] >= xb)
        if not intervals:
            continue
        cur_y1, cur_y2 = intervals[0]
        y_len = 0.0
        for y1, y2 in intervals[1:]:
            if y1 <= cur_y2:
                cur_y2 = max(cur_y2, y2)
            else:
                y_len += cur_y2 - cur_y1
                cur_y1, cur_y2 = y1, y2
        y_len += cur_y2 - cur_y1
        total += (xb - xa) * y_len
    return total


def compute_unit_cutout_area_mm2(unit: SpeakerUnit, trenches: Optional[List[Trench]]) -> Tuple[float, bool]:
    """Returns (exact removed area in mm^2, whether any trench intersects the unit)."""
    if not trenches:
        return 0.0, False
    ux1, ux2 = min(unit.x1, unit.x2), max(unit.x1, unit.x2)
    uy1, uy2 = min(unit.y1, unit.y2), max(unit.y1, unit.y2)
    clips: List[Tuple[float, float, float, float]] = []
    for t in trenches:
        ix1 = max(ux1, t.xmin)
        ix2 = min(ux2, t.xmax)
        iy1 = max(uy1, t.ymin)
        iy2 = min(uy2, t.ymax)
        if ix2 > ix1 + 1e-9 and iy2 > iy1 + 1e-9:
            clips.append((ix1, iy1, ix2, iy2))
    if not clips:
        return 0.0, False

    if unit.topology == "o":
        # Sample circle interior on a 40x40 grid for accurate circle-rectangle union
        cx, cy = unit.center_mm
        rad = 0.5 * min(unit.dx_mm, unit.dy_mm)
        n = 40
        gx = np.linspace(cx - rad, cx + rad, n)
        gy = np.linspace(cy - rad, cy + rad, n)
        xx, yy = np.meshgrid(gx, gy)
        in_circle = ((xx - cx) ** 2 + (yy - cy) ** 2) <= rad ** 2
        in_cut = np.zeros_like(in_circle, dtype=bool)
        for ix1, iy1, ix2, iy2 in clips:
            in_cut |= (xx >= ix1) & (xx <= ix2) & (yy >= iy1) & (yy <= iy2)
        hit = in_circle & in_cut
        if not np.any(hit):
            return 0.0, False
        frac = float(np.sum(hit)) / max(float(np.sum(in_circle)), 1.0)
        return frac * (math.pi * rad * rad), True

    return _rect_union_area(clips), True


def carve_units_with_rect(
    units: List[SpeakerUnit],
    x1: float, y1: float, x2: float, y2: float,
    next_uid: int,
    min_dim_mm: float = 0.25,
) -> Tuple[List[SpeakerUnit], int, bool, bool]:
    """
    Removes material overlapped by rect (x1,y1)-(x2,y2) from existing units.
    Full-span cuts cleanly trim or split rectangular units; partial notches/holes
    keep the unit and request a persistent carve-trench cutout.
    Returns (new_units, new_next_uid, any_modified, needs_carve_trench).
    """
    tx1, tx2 = min(x1, x2), max(x1, x2)
    ty1, ty2 = min(y1, y2), max(y1, y2)
    new_units: List[SpeakerUnit] = []
    any_modified = False
    needs_carve_trench = False

    for u in units:
        ux1, ux2 = min(u.x1, u.x2), max(u.x1, u.x2)
        uy1, uy2 = min(u.y1, u.y2), max(u.y1, u.y2)
        ix1, ix2 = max(ux1, tx1), min(ux2, tx2)
        iy1, iy2 = max(uy1, ty1), min(uy2, ty2)
        if ix2 <= ix1 + 1e-9 or iy2 <= iy1 + 1e-9:
            new_units.append(u)
            continue

        any_modified = True
        # Completely covered -> remove unit
        if tx1 <= ux1 + 1e-9 and tx2 >= ux2 - 1e-9 and ty1 <= uy1 + 1e-9 and ty2 >= uy2 - 1e-9:
            continue

        if u.topology != "o":
            # Full vertical slice (spans full Y height of unit)
            if ty1 <= uy1 + 1e-9 and ty2 >= uy2 - 1e-9:
                pieces = []
                if tx1 - ux1 >= min_dim_mm - 1e-9:
                    pieces.append((ux1, uy1, tx1, uy2))
                if ux2 - tx2 >= min_dim_mm - 1e-9:
                    pieces.append((tx2, uy1, ux2, uy2))
                for idx, (px1, py1, px2, py2) in enumerate(pieces):
                    uid = u.uid if idx == 0 else next_uid
                    if idx > 0:
                        next_uid += 1
                    new_units.append(SpeakerUnit(uid, u.topology, u.material, px1, py1, px2, py2, u.phase_deg, u.Q_factor))
                continue
            # Full horizontal slice (spans full X width of unit)
            if tx1 <= ux1 + 1e-9 and tx2 >= ux2 - 1e-9:
                pieces = []
                if ty1 - uy1 >= min_dim_mm - 1e-9:
                    pieces.append((ux1, uy1, ux2, ty1))
                if uy2 - ty2 >= min_dim_mm - 1e-9:
                    pieces.append((ux1, ty2, ux2, uy2))
                for idx, (px1, py1, px2, py2) in enumerate(pieces):
                    uid = u.uid if idx == 0 else next_uid
                    if idx > 0:
                        next_uid += 1
                    new_units.append(SpeakerUnit(uid, u.topology, u.material, px1, py1, px2, py2, u.phase_deg, u.Q_factor))
                continue

        # Partial notch or interior cutout (or partial circle cut) -> keep unit and record cutout trench
        new_units.append(u)
        needs_carve_trench = True

    return new_units, next_uid, any_modified, needs_carve_trench


def _segment_intersects_rect(
    ax: float, ay: float, bx: float, by: float,
    rx1: float, ry1: float, rx2: float, ry2: float,
) -> bool:
    """Liang-Barsky test: returns True if line segment AB intersects axis-aligned rect."""
    dx, dy = bx - ax, by - ay
    t0, t1 = 0.0, 1.0
    for p, q in [(-dx, ax - rx1), (dx, rx2 - ax), (-dy, ay - ry1), (dy, ry2 - ay)]:
        if abs(p) < 1e-12:
            if q < 0:
                return False
        else:
            r = q / p
            if p < 0:
                if r > t1:
                    return False
                t0 = max(t0, r)
            else:
                if r < t0:
                    return False
                t1 = min(t1, r)
    return t0 <= t1


def pair_isolated_by_trench(u1: SpeakerUnit, u2: SpeakerUnit, trenches: Optional[List[Trench]]) -> bool:
    """Returns True if any void isolation trench lies between unit centers."""
    if not trenches:
        return False
    ax, ay = u1.center_mm
    bx, by = u2.center_mm
    for t in trenches:
        if t.mode == "void" and _segment_intersects_rect(ax, ay, bx, by, t.xmin, t.ymin, t.xmax, t.ymax):
            return True
    return False


# ==============================================================================
# 2. MULTILAYER COMPOSITE & MEMS MECHANICS ENGINE
# ==============================================================================
def compute_composite_properties(stack: MaterialStack, metal_cov_scale: float = 1.0) -> Dict[str, float]:
    """Derives neutral axis z_NA, EI_per_width, plate rigidity D_eff, areal mass mu, and residual stress terms."""
    metal_idx = stack.piezo_idx + 1 if (stack.piezo_idx + 1) < len(stack.layers) else -1
    eff_layers: List[Layer] = []
    for idx, lyr in enumerate(stack.layers):
        if idx == metal_idx and abs(metal_cov_scale - 1.0) > 1e-6:
            s = max(0.0, min(1.0, metal_cov_scale))
            eff_layers.append(Layer(lyr.name, lyr.h, lyr.E * s, lyr.rho * s, lyr.nu, lyr.sigma * s))
        else:
            eff_layers.append(lyr)

    z_curr = 0.0
    z_centers = []
    for lyr in eff_layers:
        z_centers.append(z_curr + 0.5 * lyr.h)
        z_curr += lyr.h
    H_total = z_curr

    # Neutral axis z_NA
    sum_Eh = sum(lyr.E * lyr.h for lyr in eff_layers)
    z_NA = sum(lyr.E * lyr.h * zc for lyr, zc in zip(eff_layers, z_centers)) / max(sum_Eh, 1e-12)

    # Effective flexural rigidity per unit width (EI/W) and 2D plate rigidity D_eff
    EI_per_W = 0.0
    D_eff = 0.0
    mu = 0.0
    N0 = 0.0        # Net in-plane residual force per unit width [N/m]
    M_res = 0.0     # Net residual bending moment per unit width [N]
    for lyr, zc in zip(eff_layers, z_centers):
        dz = zc - z_NA
        I_local = (lyr.h ** 3) / 12.0 + lyr.h * (dz ** 2)
        EI_per_W += lyr.E * I_local
        D_eff += (lyr.E / (1.0 - lyr.nu ** 2)) * I_local
        mu += lyr.rho * lyr.h
        N0 += lyr.sigma * lyr.h
        M_res += lyr.sigma * lyr.h * dz

    piezo = eff_layers[stack.piezo_idx]
    z_piezo = z_centers[stack.piezo_idx]
    e31_eff = stack.d31 * piezo.E / (1.0 - piezo.nu)  # [C/m^2]
    lever_arm = z_piezo - z_NA                        # [m]

    # Exact layer-by-layer brittle stress geometry (prevents computing ceramic stress in soft PDMS or ductile Au!)
    z_p_bot = z_piezo - 0.5 * piezo.h
    z_p_top = z_piezo + 0.5 * piezo.h
    dz_piezo = max(abs(z_p_top - z_NA), abs(z_p_bot - z_NA))
    sig_ax_piezo = piezo.E * (N0 / max(sum_Eh, 1e-12))
    sigma_res_piezo = abs(piezo.sigma + sig_ax_piezo)

    base = eff_layers[0]
    dz_base = max(abs(0.0 - z_NA), abs(base.h - z_NA))

    # Effective average modulus & density
    E_eff = sum_Eh / H_total
    nu_eff = sum(lyr.nu * lyr.h for lyr in eff_layers) / H_total

    return {
        "H_total": H_total,
        "z_NA": z_NA,
        "EI_per_W": EI_per_W,
        "D_eff": D_eff,
        "mu": mu,
        "N0": N0,
        "M_res": M_res,
        "e31_eff": e31_eff,
        "lever_arm": lever_arm,
        "E_eff": E_eff,
        "nu_eff": nu_eff,
        "h_piezo": piezo.h,
        "E_piezo": piezo.E,
        "dz_piezo": dz_piezo,
        "sigma_res_piezo": sigma_res_piezo,
        "E_base": base.E,
        "dz_base": dz_base,
        "z_top_dist": max(abs(H_total - z_NA), abs(z_NA)),
    }


def analyze_unit(
    unit: SpeakerUnit,
    freqs: np.ndarray,
    V_rms: float = 3.5,
    include_stress: bool = True,
    back_cav_k_add: float = 0.0,
    trenches: Optional[List[Trench]] = None,
    electrodes: Optional[List[Electrode]] = None,
) -> Dict:
    """
    Computes mechanics, modal resonances, warpage, stress, power, displacement,
    and complex volume velocity U(w) for a single MEMS speaker unit.
    """
    stack = MATERIAL_STACKS[unit.material]
    elec_info = compute_unit_electrode_coupling(unit, electrodes, trenches)
    c = compute_composite_properties(
        stack, metal_cov_scale=elec_info["metal_cov"] if elec_info["has_custom"] else 1.0
    )
    L, W, A_gross = unit.L, unit.W, unit.area
    cutout_mm2, has_cut = compute_unit_cutout_area_mm2(unit, trenches)
    A = max(A_gross - cutout_mm2 * 1e-6, 0.05 * A_gross)
    topo = unit.topology

    # Effective mass fraction, area mode factor, electrode coverage, and stress concentration
    # Derived from Euler-Bernoulli / Kirchhoff-Love plate mode shapes
    M_total = c["mu"] * A
    N0_pos = max(c["N0"], 0.0) if include_stress else 0.0

    if topo == "c":  # Cantilever (Clamped-Free, 1st mode)
        lam = 1.8751
        f_flex = (lam ** 2) / (2.0 * math.pi * L ** 2) * math.sqrt(c["EI_per_W"] / c["mu"])
        # Free end relieves net uniaxial membrane tension; only stress gradient curls it
        f_tens = 0.0
        M_eff = 0.243 * M_total
        area_mode_factor = 0.391   # integral of normalized mode shape / L
        elec_moment_factor = 0.50  # w_tip = m_p * L^2 / (2 * EI/W)
        curv_factor = 3.5          # kappa_max ~ 3.5 * w / L^2
        Kt_slit = 1.8
        warp_factor = 0.5          # delta = M_res * L^2 / (2 * EI/W)
        is_sealed = stack.sealed
        leak_fc = 45.0 if is_sealed else 350.0
        stress_phase_shift_deg = 0.0

    elif topo == "b":  # Bridge 1st Mode (Clamped-Clamped, Low-Freq)
        lam = 4.7300
        f_flex = (lam ** 2) / (2.0 * math.pi * L ** 2) * math.sqrt(c["EI_per_W"] / c["mu"])
        f_tens = (1.0 / (2.0 * L)) * math.sqrt(N0_pos / c["mu"])
        M_eff = 0.396 * M_total
        area_mode_factor = 0.523
        # Dual-electrode opposite bending (Cheng et al.) avoids zero-net-moment cancellation
        elec_moment_factor = 0.0625  # 1/16 for dual-electrode bridge
        curv_factor = 22.0
        Kt_slit = 3.0 if not stack.sealed else 1.5
        warp_factor = 0.125
        is_sealed = stack.sealed
        leak_fc = 35.0 if is_sealed else 280.0
        stress_phase_shift_deg = 12.0 if include_stress else 0.0

    elif topo == "m":  # Bridge 3rd Mode (Dual-Electrode Mode-Activated Mid-Freq)
        lam = 10.9956
        f_flex = (lam ** 2) / (2.0 * math.pi * L ** 2) * math.sqrt(c["EI_per_W"] / c["mu"])
        f_tens = (3.0 / (2.0 * L)) * math.sqrt(N0_pos / c["mu"])
        # Exact Euler-Bernoulli 3rd symmetric mode integrals (lam=10.9956):
        # int(phi^2)=0.4371, |int(phi)|=0.2405 (outer vs center lobe cancellation), int(|phi''|)/(lam^4*int(phi^2))=0.01114
        M_eff = 0.437 * M_total
        area_mode_factor = 0.2405
        elec_moment_factor = 0.01114
        curv_factor = 48.0
        Kt_slit = 3.0 if not stack.sealed else 1.5
        warp_factor = 0.125
        is_sealed = stack.sealed
        leak_fc = 35.0 if is_sealed else 280.0
        # Residual stress induces phase shift between low and mid bridge units (Cheng et al. Fig 2c)
        stress_phase_shift_deg = 25.0 if include_stress else 0.0

    elif topo == "p":  # Clamped Rectangular Plate (High-Freq, (1,3) or (1,1) mode)
        # Warburton / Leissa formula for fully clamped rectangular plate
        # If aspect ratio >= 2.0, electrode patterning activates (1,3) mode like Cheng et al.
        m_idx, n_idx = (1, 3) if unit.aspect_ratio >= 2.0 else (1, 1)
        Gx = 1.506 if m_idx == 1 else (m_idx + 0.5)
        Gy = 1.506 if n_idx == 1 else (n_idx + 0.5)
        Hx = 1.248 if m_idx == 1 else (Gx ** 2) * (1.0 - 2.0 / (Gx * math.pi))
        Hy = 1.248 if n_idx == 1 else (Gy ** 2) * (1.0 - 2.0 / (Gy * math.pi))

        geom_term = math.sqrt((Gx ** 4) / (W ** 4) + (Gy ** 4) / (L ** 4) + 2.0 * Hx * Hy / ((W ** 2) * (L ** 2)))
        f_flex = (math.pi / 2.0) * math.sqrt(c["D_eff"] / c["mu"]) * geom_term
        # Biaxial clamping locks in residual tension across both axes (highest stress sensitivity)
        biaxial_N = (N0_pos / (1.0 - c["nu_eff"])) * 2.2
        f_tens = 0.5 * math.sqrt((biaxial_N / c["mu"]) * ((m_idx / W) ** 2 + (n_idx / L) ** 2))
        M_eff = 0.173 * M_total if n_idx == 3 else 0.157 * M_total
        # Exact clamped-plate modal integrals: (1,3) has 3 alternating lobes along L (net volume = 0.126)
        area_mode_factor = 0.126 if n_idx == 3 else 0.274
        elec_moment_factor = 0.025 if n_idx == 3 else 0.045
        curv_factor = 28.0
        Kt_slit = 1.2
        warp_factor = 0.04
        is_sealed = True  # No release slits on clamped diaphragm
        leak_fc = 18.0
        stress_phase_shift_deg = 8.0 if include_stress else 0.0

    elif topo == "o":  # Circular Clamped Membrane (0,1) mode (Wang et al. 2019)
        R = 0.5 * min(L, W)
        lam01_sq = 10.2158
        f_flex = (lam01_sq / (2.0 * math.pi * R ** 2)) * math.sqrt(c["D_eff"] / c["mu"])
        biaxial_N = N0_pos / (1.0 - c["nu_eff"])
        f_tens = (2.4048 / (2.0 * math.pi * R)) * math.sqrt(biaxial_N / c["mu"])
        M_eff = 0.27 * M_total
        area_mode_factor = 0.333
        # Concentric electrode covering 70% diameter maximizes center deflection
        elec_moment_factor = 0.085
        curv_factor = 16.0
        Kt_slit = 1.1
        warp_factor = 0.06
        is_sealed = True
        leak_fc = 18.0
        stress_phase_shift_deg = 5.0 if include_stress else 0.0

    elif topo == "r":  # Rigid-Flexible Coupling (RFC) Piston (Zheng et al. 2025 / Wang et al. 2022)
        perim = 2.0 * (L + W)
        # Zheng et al. (2025) Table I: segmented actuator cantilever length L_act = (c+d) ~ 0.29 * min(L,W)
        L_act = 0.29 * min(L, W)
        k_act = (6.0 * c["EI_per_W"] * (0.60 * perim)) / (L_act ** 3)
        if stack.has_flex_hinge:
            # Polymer hinge (Parylene-C) acts as compliant perimeter suspension around rigid central mass
            E_h = stack.hinge_E
            h_h = stack.hinge_h
            b_h = min(stack.hinge_b, 0.25 * W)
            I_hinge = perim * (h_h ** 3) / 12.0
            k_hinge = (12.0 * E_h * I_hinge) / (b_h ** 3)
            k_rfc = 1.0 / (1.0 / max(2.5 * k_hinge, 1e-6) + 1.0 / max(k_act, 1e-6))
            f_tens_scale = 0.35
            Kt_slit = 0.15   # Parylene-C reduces slit-end stress concentration (Zheng et al. Fig 4)
            is_sealed = True
            leak_fc = 15.0
        else:
            # Non-polymer stack lacks compliant Parylene-C hinge -> stiffer slits, higher stress
            k_rfc = k_act
            f_tens_scale = 0.65
            Kt_slit = 1.6
            is_sealed = stack.sealed
            leak_fc = 45.0 if is_sealed else 260.0
        M_eff = 0.48 * M_total  # Central rigid piston mass + 4 cantilever actuator arms
        f_flex = (1.0 / (2.0 * math.pi)) * math.sqrt(k_rfc / M_eff)
        f_tens = f_tens_scale * (1.0 / (2.0 * max(W, 1e-6))) * math.sqrt(N0_pos / c["mu"])
        area_mode_factor = 0.65   # Piston + segmented perimeter arm effective area
        elec_moment_factor = 0.032 # Cantilever arm L_act=0.29*W: 0.5*(0.29)^2*coupling ~ 0.032 wrt W^2
        curv_factor = 6.0
        warp_factor = 0.08
        stress_phase_shift_deg = 3.0 if include_stress else 0.0
    else:
        raise ValueError(f"Unknown topology: {topo}")

    # If a trench/void cuts into an otherwise sealed diaphragm (>5% area), it opens an acoustic vent/slit
    if has_cut and (cutout_mm2 * 1e-6) > 0.05 * A_gross:
        if is_sealed:
            leak_fc = max(leak_fc, 140.0)
            is_sealed = False

    # Combined stressed resonant frequency (Rayleigh)
    f0_stressed = math.sqrt(f_flex ** 2 + f_tens ** 2)

    # Effective modal stiffness [N/m]
    k_mech = ((2.0 * math.pi * f0_stressed) ** 2) * M_eff
    k_total = k_mech + back_cav_k_add
    f0_loaded = (1.0 / (2.0 * math.pi)) * math.sqrt(k_total / M_eff)
    w0 = 2.0 * math.pi * f0_loaded

    # Quasi-static piezoelectric displacement w_dc [m] at V_rms
    # Unimorph moment per unit width: m_p = |e31 * V * lever_arm|
    m_p = abs(c["e31_eff"] * V_rms * c["lever_arm"])
    L_bend = (0.5 * min(L, W)) if topo == "o" else (W if topo in ("p", "r") else L)
    # Reduce static stroke by stiffening ratio (f_flex / f0_loaded)^2
    stiff_ratio = (f_flex / max(f0_loaded, 1.0)) ** 2
    default_cov = 0.65 if topo in ("b", "m", "p", "r") else (0.70 if topo == "o" else 0.80)
    if elec_info["has_custom"]:
        # Custom placed Au electrodes: modal curvature overlap governs actuation efficiency
        elec_drive_factor = max(elec_info["modal_eff"], 0.02)
        cap_coverage = max(elec_info["active_cov"], 0.01)
        elec_polarity_flip = elec_info["polarity_flip_deg"]
    else:
        elec_drive_factor = default_cov
        cap_coverage = default_cov
        elec_polarity_flip = 0.0
    w_static = elec_drive_factor * elec_moment_factor * (m_p * (L_bend ** 2) / c["EI_per_W"]) * stiff_ratio

    # Static residual warpage / curling [m]
    delta_warp = abs(c["M_res"]) * (L_bend ** 2) * warp_factor / c["EI_per_W"] if include_stress else 0.0

    # Frequency-dependent 2nd-order complex displacement w(f)
    omega = 2.0 * np.pi * freqs
    r = omega / w0
    H_mech = 1.0 / ((1.0 - r ** 2) + 1j * (r / unit.Q_factor))
    drive_phasor = np.exp(1j * np.deg2rad(unit.phase_deg + elec_polarity_flip + stress_phase_shift_deg))
    w_complex = w_static * H_mech * drive_phasor  # [m]

    # Acoustic short-circuit high-pass roll-off for unsealed slits
    H_leak = (1j * freqs / leak_fc) / (1.0 + 1j * freqs / leak_fc)
    # Volume displacement dV(f) and volume velocity U(f) = j * omega * A_eff * w(f)
    A_eff = area_mode_factor * A
    dV_complex = A_eff * w_complex * H_leak
    U_complex = 1j * omega * dV_complex

    # Peak dynamic bending stress [Pa] inside the brittle piezo layer (+ check structural Si against 1.0 GPa)
    w_peak = np.max(np.abs(w_complex))
    L_curv = (0.29 * min(L, W)) if topo == "r" else L_bend
    kappa_peak = curv_factor * w_peak / (L_curv ** 2)
    sigma_dyn_peak = Kt_slit * c["E_piezo"] * c["dz_piezo"] * kappa_peak
    sigma_res_pz = c["sigma_res_piezo"] if include_stress else 0.0
    sigma_total_peak = sigma_dyn_peak + (0.25 * sigma_res_pz if topo in ("c", "r") else sigma_res_pz)
    sf_piezo = stack.fracture_stress / max(sigma_total_peak, 1.0)
    sigma_si_peak = Kt_slit * c["E_base"] * c["dz_base"] * kappa_peak
    sf_si = 1.0e9 / max(sigma_si_peak, 1.0)
    safety_factor_val = min(sf_piezo, sf_si)

    # Individual unit SPL in ear coupler [dB]
    Z_ear = (RHO_AIR * C_AIR ** 2) / (1j * omega * V_EAR_COUPLER)
    p_unit = Z_ear * U_complex
    spl_unit = 20.0 * np.log10(np.maximum(np.abs(p_unit), 1e-12) / P_REF)

    # Useful bandwidth: frequencies within 12 dB of unit's mid-band or peak (capped realistically)
    # Define effective contribution band where unit is within 10 dB of its own plateau/resonance
    peak_spl = np.max(spl_unit)
    in_band = freqs[spl_unit >= (peak_spl - 15.0)]
    bw_low = float(in_band[0]) if len(in_band) else 20.0
    bw_high = float(in_band[-1]) if len(in_band) else 20000.0

    # Active capacitive power at 1 kHz: P = V_rms^2 * omega * C (Zheng et al. Eq. 1)
    C_elec = EPS_0 * stack.eps_r * (cap_coverage * A) / c["h_piezo"]
    power_1kHz_mW = (V_rms ** 2) * (2.0 * math.pi * 1000.0) * C_elec * 1e3

    return {
        "unit": unit,
        "stack": stack,
        "f_flex": f_flex,
        "f_stressed": f0_stressed,
        "f_loaded": f0_loaded,
        "k_mech": k_mech,
        "k_total": k_total,
        "M_eff_ug": M_eff * 1e9,
        "A_eff_mm2": A_eff * 1e6,
        "w_static_um": w_static * 1e6,
        "w_peak_um": w_peak * 1e6,
        "w_complex": w_complex,
        "U_complex": U_complex,
        "spl_unit": spl_unit,
        "delta_warp_um": delta_warp * 1e6,
        "sigma_dyn_MPa": sigma_dyn_peak * 1e-6,
        "sigma_total_MPa": sigma_total_peak * 1e-6,
        "safety_factor": safety_factor_val,
        "bw_range": (bw_low, bw_high),
        "C_nF": C_elec * 1e9,
        "power_1kHz_mW": power_1kHz_mW,
        "is_sealed": is_sealed,
        "cutout_area_mm2": cutout_mm2,
        "net_area_mm2": A * 1e6,
        "has_custom_elec": elec_info["has_custom"],
        "elec_modal_eff": elec_info["modal_eff"] if elec_info["has_custom"] else default_cov,
        "elec_active_cov": cap_coverage,
        "elec_metal_cov": elec_info["metal_cov"] if elec_info["has_custom"] else 1.0,
    }


def edge_gap_mm(u1: SpeakerUnit, u2: SpeakerUnit) -> float:
    """Minimum edge-to-edge gap between two bounding boxes [mm]. 0 if touching/overlapping."""
    dx = max(0.0, max(min(u1.x1, u1.x2) - max(u2.x1, u2.x2), min(u2.x1, u2.x2) - max(u1.x1, u1.x2)))
    dy = max(0.0, max(min(u1.y1, u1.y2) - max(u2.y1, u2.y2), min(u2.y1, u2.y2) - max(u1.y1, u1.y2)))
    return math.hypot(dx, dy)


def simulate_array(
    units: List[SpeakerUnit],
    V_rms: float = 3.5,
    include_stress: bool = True,
    shared_back_cavity: bool = False,
    back_cavity_depth_mm: float = 0.5,
    trenches: Optional[List[Trench]] = None,
    electrodes: Optional[List[Electrode]] = None,
) -> Dict:
    """Simulates full multi-unit array, spatial/phase interference, and shared back-cavity effects."""
    trenches = trenches or []
    electrodes = electrodes or []
    freqs = np.logspace(np.log10(20.0), np.log10(20000.0), 600)
    omega = 2.0 * np.pi * freqs
    k_acoust = omega / C_AIR

    # Compute net active area after subtracting any overlapping trenches/cutouts
    unit_net_areas = []
    for u in units:
        cut_mm2, _ = compute_unit_cutout_area_mm2(u, trenches)
        unit_net_areas.append(max(u.area - cut_mm2 * 1e-6, 0.05 * u.area))

    # Compute shared back-cavity air stiffness penalty if enabled
    total_area = sum(unit_net_areas)
    V_back = max(total_area * (back_cavity_depth_mm * 1e-3), 1e-10)
    k_air_shared_total = (RHO_AIR * C_AIR ** 2) * (total_area ** 2) / V_back

    # First pass: independent chambers
    ind_results = [analyze_unit(u, freqs, V_rms, include_stress, 0.0, trenches, electrodes) for u in units]

    # Second pass: shared chamber (distribute air stiffness proportional to unit area)
    shared_results = []
    for u, net_a in zip(units, unit_net_areas):
        k_add = k_air_shared_total * (net_a / max(total_area, 1e-12)) if shared_back_cavity else 0.0
        shared_results.append(analyze_unit(u, freqs, V_rms, include_stress, k_add, trenches, electrodes))

    results = shared_results if shared_back_cavity else ind_results

    # Spatial propagation phase relative to array centroid (matters at high frequencies)
    cx = np.mean([u.center_mm[0] for u in units])
    cy = np.mean([u.center_mm[1] for u in units])

    U_coherent = np.zeros_like(freqs, dtype=complex)
    U_incoherent = np.zeros_like(freqs, dtype=float)
    U_ind_coherent = np.zeros_like(freqs, dtype=complex)

    for res, ind_res in zip(results, ind_results):
        u = res["unit"]
        dist_m = math.hypot(u.center_mm[0] - cx, u.center_mm[1] - cy) * 1e-3
        spatial_phase = np.exp(-1j * k_acoust * dist_m)
        U_coherent += res["U_complex"] * spatial_phase
        U_incoherent += np.abs(res["U_complex"])
        U_ind_coherent += ind_res["U_complex"] * spatial_phase

    # Near-field lateral sloshing penalty for close, out-of-phase, unsealed neighbors
    sloshing_loss_factor = np.ones_like(freqs)
    pairwise_interactions = []

    for i in range(len(results)):
        for j in range(i + 1, len(results)):
            r1, r2 = results[i], results[j]
            u1, u2 = r1["unit"], r2["unit"]
            gap = edge_gap_mm(u1, u2)
            # Phase difference across frequency
            dphi = np.angle(r1["U_complex"] * np.conj(r2["U_complex"]))  # radians [-pi, pi]
            # Magnitude balance (interference is worst when |U1| ~ |U2|)
            m1, m2 = np.abs(r1["U_complex"]), np.abs(r2["U_complex"])
            balance = (2.0 * m1 * m2) / np.maximum(m1 ** 2 + m2 ** 2, 1e-30)
            # Destructive score when cos(dphi) < 0
            destruct_metric = np.maximum(-np.cos(dphi), 0.0) * balance

            # Near-field sloshing increases if both/either unsealed and gap < 1.5 mm
            # A DRIE void/isolation trench between units attenuates lateral sloshing by 50%
            isolated = pair_isolated_by_trench(u1, u2, trenches)
            if (not r1["is_sealed"] or not r2["is_sealed"]) and gap < 1.5:
                proximity = math.exp(-gap / 0.6)
                iso_atten = 0.5 if isolated else 1.0
                sloshing_loss_factor *= (1.0 - 0.30 * iso_atten * proximity * destruct_metric)

            peak_idx = int(np.argmax(destruct_metric))
            if destruct_metric[peak_idx] > 0.25:
                pairwise_interactions.append({
                    "pair": (u1.uid, u2.uid),
                    "freq_Hz": float(freqs[peak_idx]),
                    "phase_diff_deg": float(abs(np.rad2deg(dphi[peak_idx]))),
                    "severity": float(destruct_metric[peak_idx]),
                    "gap_mm": gap,
                    "trench_isolated": isolated,
                })

    U_coherent_eff = U_coherent * sloshing_loss_factor

    # Ear coupler pressure and SPL
    Z_ear = (RHO_AIR * C_AIR ** 2) / (1j * omega * V_EAR_COUPLER)
    spl_total = 20.0 * np.log10(np.maximum(np.abs(Z_ear * U_coherent_eff), 1e-12) / P_REF)
    spl_incoherent = 20.0 * np.log10(np.maximum(np.abs(Z_ear) * U_incoherent, 1e-12) / P_REF)
    spl_independent = 20.0 * np.log10(np.maximum(np.abs(Z_ear * U_ind_coherent), 1e-12) / P_REF)

    # Interference gain/loss in dB (negative values = destructive cancellation)
    interference_dB = spl_total - spl_incoherent

    # Also compute what shared-cavity SPL looks like for direct comparison
    if not shared_back_cavity:
        U_sh = np.zeros_like(freqs, dtype=complex)
        for u, net_a in zip(units, unit_net_areas):
            k_add = k_air_shared_total * (net_a / max(total_area, 1e-12))
            sh_res = analyze_unit(u, freqs, V_rms, include_stress, k_add, trenches, electrodes)
            dist_m = math.hypot(u.center_mm[0] - cx, u.center_mm[1] - cy) * 1e-3
            U_sh += sh_res["U_complex"] * np.exp(-1j * k_acoust * dist_m)
        spl_shared_comp = 20.0 * np.log10(np.maximum(np.abs(Z_ear * U_sh * sloshing_loss_factor), 1e-12) / P_REF)
    else:
        spl_shared_comp = spl_total

    # Summary audio metrics
    mask_audio = (freqs >= 60.0) & (freqs <= 15000.0)
    mean_spl = float(np.mean(spl_total[mask_audio]))
    std_spl = float(np.std(spl_total[mask_audio]))
    worst_dip_idx = int(np.argmin(interference_dB))
    worst_dip_dB = float(interference_dB[worst_dip_idx])
    worst_dip_freq = float(freqs[worst_dip_idx])

    return {
        "freqs": freqs,
        "results": results,
        "spl_total": spl_total,
        "spl_incoherent": spl_incoherent,
        "spl_independent": spl_independent,
        "spl_shared_comp": spl_shared_comp,
        "interference_dB": interference_dB,
        "pairwise_interactions": sorted(pairwise_interactions, key=lambda x: -x["severity"]),
        "mean_spl_60_15k": mean_spl,
        "flatness_std_dB": std_spl,
        "worst_dip_dB": worst_dip_dB,
        "worst_dip_freq": worst_dip_freq,
        "total_area_mm2": total_area * 1e6,
        "total_power_1kHz_mW": sum(r["power_1kHz_mW"] for r in results),
        "V_rms": V_rms,
        "include_stress": include_stress,
        "shared_back_cavity": shared_back_cavity,
        "trenches": list(trenches),
        "electrodes": list(electrodes),
        "total_trench_area_mm2": _rect_union_area([(t.xmin, t.ymin, t.xmax, t.ymax) for t in trenches]),
    }


# ==============================================================================
# 3. VERTICAL CROSS-SECTION & MATERIAL STACK RENDERERS
# ==============================================================================
def _unit_x_span_at_y(u: SpeakerUnit, y_cut: float) -> Optional[Tuple[float, float]]:
    """Returns (x_left, x_right) where unit intersects horizontal cutline y=y_cut, or None."""
    uy1, uy2 = min(u.y1, u.y2), max(u.y1, u.y2)
    if y_cut < uy1 - 1e-9 or y_cut > uy2 + 1e-9:
        return None
    if u.topology == "o":
        cx, cy = u.center_mm
        rad = 0.5 * min(u.dx_mm, u.dy_mm)
        dy = abs(y_cut - cy)
        if dy > rad:
            return None
        half_w = math.sqrt(max(rad * rad - dy * dy, 0.0))
        return (cx - half_w, cx + half_w)
    return (min(u.x1, u.x2), max(u.x1, u.x2))


def draw_vertical_cross_section(
    ax,
    units: List[SpeakerUnit],
    trenches: List[Trench],
    die_size_mm: float = 8.0,
    y_cut_mm: float = 4.0,
    shared_cavity: bool = False,
    title: Optional[str] = None,
    electrodes: Optional[List[Electrode]] = None,
    font_scale: float = 1.0,
):
    """
    Draws a schematic X-Z vertical wafer cross-section along Y = y_cut_mm:
    - Bottom: 500 um Handle Si wafer base (DRIE-etched under active units to form Independent/Shared back cavity)
    - Middle: ~1 um BOX SiO2 etch-stop layer (on un-etched Handle Si frame)
    - Top: SOI Device Si base layer + active Piezo + patterned Au Electrodes + optional Seal/Hinge stack
    - Trenches: VOID trenches cut through the entire wafer; CARVE cutouts remove diaphragm material
    """
    electrodes = electrodes or []
    fs = font_scale
    ax.clear()
    ax.set_xlim(0.0, die_size_mm)
    ax.set_ylim(-0.6, 8.6)

    # Schematic Z coordinates (not to scale so 500 um substrate and 0.2-15 um films are both legible)
    z_sub_bot, z_sub_top = 0.0, 2.8
    z_box_bot, z_box_top = 2.8, 3.2
    z_dev_bot, z_dev_max = 3.2, 6.8

    # 1. Base Handle Si Substrate (500 um) across full die
    ax.add_patch(patches.Rectangle(
        (0.0, z_sub_bot), die_size_mm, z_sub_top - z_sub_bot,
        facecolor="#334155", edgecolor="#0f172a", linewidth=0.9, zorder=1
    ))
    # 2. BOX SiO2 (~1 um) etch-stop across full die
    ax.add_patch(patches.Rectangle(
        (0.0, z_box_bot), die_size_mm, z_box_top - z_box_bot,
        facecolor="#f59e0b", edgecolor="#92400e", linewidth=0.6, zorder=2
    ))
    # 3. Unpatterned SOI Device Si frame across full die (base structural silicon)
    ax.add_patch(patches.Rectangle(
        (0.0, z_dev_bot), die_size_mm, 1.0,
        facecolor="#64748b", edgecolor="#334155", linewidth=0.7, zorder=2
    ))

    # Find units intersecting y_cut
    cut_units: List[Tuple[SpeakerUnit, float, float]] = []
    for u in units:
        span = _unit_x_span_at_y(u, y_cut_mm)
        if span is not None and span[1] - span[0] > 1e-6:
            cut_units.append((u, span[0], span[1]))

    # 4. DRIE Back Cavity etching under units (Independent vs Shared)
    if cut_units:
        if shared_cavity:
            cav_x1 = min(s[1] for s in cut_units)
            cav_x2 = max(s[2] for s in cut_units)
            ax.add_patch(patches.Rectangle(
                (cav_x1, z_sub_bot), cav_x2 - cav_x1, z_box_top - z_sub_bot,
                facecolor="#f8fafc", edgecolor="#64748b", linestyle="--",
                linewidth=0.9, hatch="...", zorder=3
            ))
            ax.text(
                0.5 * (cav_x1 + cav_x2), 0.5 * (z_sub_bot + z_sub_top),
                "SHARED DRIE Back Cavity (500 µm air, coupled k_air)",
                ha="center", va="center", fontsize=7.2, color="#334155",
                fontweight="bold", zorder=4,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", alpha=0.85, ec="none")
            )
        else:
            for u, x1, x2 in cut_units:
                ax.add_patch(patches.Rectangle(
                    (x1, z_sub_bot), x2 - x1, z_box_top - z_sub_bot,
                    facecolor="#f8fafc", edgecolor="#94a3b8", linestyle="--",
                    linewidth=0.8, hatch="...", zorder=3
                ))
                if (x2 - x1) >= 0.75:
                    ax.text(
                        0.5 * (x1 + x2), 0.5 * (z_sub_bot + z_sub_top),
                        f"DRIE Cavity\n(U{u.uid})",
                        ha="center", va="center", fontsize=6.6, color="#334155",
                        fontweight="bold", zorder=4,
                        bbox=dict(boxstyle="round,pad=0.14", fc="white", alpha=0.92, ec="none")
                    )

    # 5. Draw each intersecting unit's full vertical thin-film stack above the cavity
    for u, x1, x2 in cut_units:
        stack = MATERIAL_STACKS[u.material]
        c = compute_composite_properties(stack)
        # Clear the blank Device Si frame in this span first
        ax.add_patch(patches.Rectangle(
            (x1, z_dev_bot), x2 - x1, z_dev_max - z_dev_bot,
            facecolor="white", edgecolor="none", zorder=3
        ))

        # Compute schematic heights (proportional to sqrt(h) with min height so thin electrodes stay visible)
        weights = [max(math.sqrt(lyr.h * 1e6), 0.55) for lyr in stack.layers]
        w_sum = sum(weights)
        usable_h = z_dev_max - z_dev_bot - 0.15
        z_cursor = z_dev_bot
        z_cum_phys = 0.0
        z_na_plot = z_dev_bot

        for l_idx, (lyr, wt) in enumerate(zip(stack.layers, weights)):
            dh_plot = usable_h * (wt / w_sum)
            col = get_layer_color(lyr.name)
            is_metal_layer = (l_idx == stack.piezo_idx + 1)
            unit_cut_elecs = [
                e for e in electrodes
                if e.ymin - 1e-9 <= y_cut_mm <= e.ymax + 1e-9
                and min(x2, e.xmax) > max(x1, e.xmin) + 1e-9
            ] if is_metal_layer else []

            if is_metal_layer and unit_cut_elecs:
                # Draw explicitly patterned Au electrodes along the cutline
                for e in unit_cut_elecs:
                    ex1, ex2 = max(x1, e.xmin), min(x2, e.xmax)
                    et = ELECTRODE_TYPES[e.etype]
                    ax.add_patch(patches.Rectangle(
                        (ex1, z_cursor), ex2 - ex1, dh_plot,
                        facecolor=et["color"], edgecolor=et["edge"], linewidth=0.9, alpha=0.96, zorder=5
                    ))
                    if (ex2 - ex1) >= 0.45:
                        ax.text(
                            0.5 * (ex1 + ex2), z_cursor + 0.5 * dh_plot,
                            et["short"], ha="center", va="center",
                            fontsize=5.8 * fs, color="#0f172a", fontweight="bold", zorder=6
                        )
            else:
                ax.add_patch(patches.Rectangle(
                    (x1, z_cursor), x2 - x1, dh_plot,
                    facecolor=col, edgecolor="#0f172a", linewidth=0.7, alpha=0.92, zorder=5
                ))
                # Label wide-enough layers directly
                if (x2 - x1) >= 1.1 and dh_plot >= 0.55:
                    txt_col = "white" if col in ("#2563eb", "#334155", "#64748b", "#8b5cf6") else "#0f172a"
                    ax.text(
                        0.5 * (x1 + x2), z_cursor + 0.5 * dh_plot,
                        f"{lyr.name} ({lyr.h*1e6:.2g}µm)",
                        ha="center", va="center", fontsize=6.1 * fs, color=txt_col, fontweight="bold", zorder=6
                    )
            # Map physical z_NA into schematic z coordinate
            if z_cum_phys <= c["z_NA"] <= z_cum_phys + lyr.h:
                frac = (c["z_NA"] - z_cum_phys) / max(lyr.h, 1e-12)
                z_na_plot = z_cursor + frac * dh_plot
            z_cursor += dh_plot
            z_cum_phys += lyr.h

        # Draw neutral axis z_NA dashed red line
        ax.plot([x1, x2], [z_na_plot, z_na_plot], color="#dc2626", linestyle="--", linewidth=1.1, zorder=7)
        # Unit header above stack
        ax.text(
            0.5 * (x1 + x2), z_cursor + 0.25,
            f"U{u.uid}:{TOPOLOGIES[u.topology]['short']} ({c['H_total']*1e6:.1f}µm)",
            ha="center", va="bottom", fontsize=6.9 * fs, fontweight="bold", color="#0f172a", zorder=7
        )

    # 6. Draw Trenches / Voids intersecting y_cut
    for t in trenches:
        if t.ymin - 1e-9 <= y_cut_mm <= t.ymax + 1e-9:
            if t.mode == "void":
                # Full-depth etched void/trench (no material anywhere in Z)
                ax.add_patch(patches.Rectangle(
                    (t.xmin, z_sub_bot), t.dx_mm, z_dev_max - z_sub_bot,
                    facecolor="#ffffff", edgecolor="#dc2626", linestyle="--",
                    linewidth=1.3, hatch="///", zorder=8
                ))
                ax.text(
                    0.5 * (t.xmin + t.xmax), 0.5 * (z_sub_bot + z_dev_max),
                    f"T{t.tid}\nVOID", ha="center", va="center", fontsize=6.8,
                    fontweight="bold", color="#b91c1c", zorder=9,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", alpha=0.9, ec="#dc2626", lw=0.6)
                )
            else:
                # Carve cutout removes diaphragm layers down to cavity
                ax.add_patch(patches.Rectangle(
                    (t.xmin, z_dev_bot), t.dx_mm, z_dev_max - z_dev_bot,
                    facecolor="#ffffff", edgecolor="#ea580c", linestyle="--",
                    linewidth=1.2, hatch="xxx", zorder=8
                ))
                ax.text(
                    0.5 * (t.xmin + t.xmax), 0.5 * (z_dev_bot + z_dev_max),
                    f"T{t.tid} CUT", ha="center", va="center", fontsize=6.5,
                    fontweight="bold", color="#c2410c", zorder=9,
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", alpha=0.9, ec="none")
                )

    # Helpful substrate annotations when empty or on left edge
    if not cut_units:
        ax.text(
            0.5 * die_size_mm, 1.4,
            "Solid SOI Wafer Base: Handle Si (500 µm) + BOX SiO₂ (1 µm) + Device Si\n"
            "(DRIE back cavity & active thin-film stack appear automatically under placed units)",
            ha="center", va="center", fontsize=7.5, color="white", fontweight="bold", zorder=6
        )

    # Left-side Z-level schematic ticks
    ax.set_yticks([1.4, 3.0, 4.9])
    ax.set_yticklabels(["Handle Si\n(500 µm)", "BOX\n(1 µm)", "Membrane\nStack"], fontsize=7.2 * fs)
    ax.set_xticks(np.arange(0, die_size_mm + 0.5, 1.0))
    ax.tick_params(axis="x", labelsize=8.0 * fs)
    ax.set_xlabel("Chip X Coordinate [mm]  (Schematic Z — not to scale)", fontsize=8.5 * fs)
    ax.set_title(
        title or f"Vertical Wafer Cross-Section (Cut A–A' at Y = {y_cut_mm:.2f} mm) — Red dashed = Neutral Axis z_NA",
        fontsize=8.8 * fs, fontweight="bold", loc="left", pad=5
    )

    # Compact color legend along top-right
    legend_handles = [
        patches.Patch(fc="#334155", ec="#0f172a", label="Handle Si"),
        patches.Patch(fc="#f59e0b", ec="#92400e", label="BOX SiO₂"),
        patches.Patch(fc="#64748b", ec="#334155", label="Device Si (Base)"),
        patches.Patch(fc="#2563eb", ec="#0f172a", label="Piezo"),
        patches.Patch(fc="#eab308", ec="#0f172a", label="Electrode"),
        patches.Patch(fc="#8b5cf6", ec="#0f172a", label="Seal/Hinge"),
        patches.Patch(fc="#ffffff", ec="#dc2626", ls="--", hatch="///", label="Void/Trench"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", ncol=7, fontsize=6.2 * fs, framealpha=0.92, handlelength=1.1, columnspacing=0.7)


def draw_material_stack_diagram(ax, mat_keys: List[str], include_stress: bool = True, font_scale: float = 1.0):
    """Draws zoomed-in vertical layer stack columns with exact um thicknesses, residual stress, and z_NA."""
    fs = font_scale
    ax.clear()
    unique_keys = []
    for k in mat_keys:
        if k in MATERIAL_STACKS and k not in unique_keys:
            unique_keys.append(k)
    if not unique_keys:
        unique_keys = ["1"]

    n = len(unique_keys)
    ax.set_xlim(0.0, n)
    ax.set_ylim(-1.2, 6.2)

    for idx, k in enumerate(unique_keys):
        stack = MATERIAL_STACKS[k]
        c = compute_composite_properties(stack)
        x_left = idx + 0.14
        width = 0.72

        # Dashed box underneath representing the automatically etched 500 um DRIE back cavity
        ax.add_patch(patches.Rectangle(
            (x_left, -0.95), width, 0.85,
            facecolor="#f8fafc", edgecolor="#94a3b8", linestyle="--", linewidth=0.9, hatch="..."
        ))
        ax.text(
            x_left + 0.5 * width, -0.52,
            "DRIE Back Cavity\n(500 µm air under unit)",
            ha="center", va="center", fontsize=6.5 * fs, color="#334155", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", alpha=0.92, ec="none")
        )

        # Stacked thin-film layers (bottom to top)
        weights = [max(math.sqrt(lyr.h * 1e6), 1.35) for lyr in stack.layers]
        w_sum = sum(weights)
        usable_h = 4.6
        z_cur = 0.0
        z_phys = 0.0
        z_na_y = 0.0

        for l_idx, (lyr, wt) in enumerate(zip(stack.layers, weights)):
            dh = usable_h * (wt / w_sum)
            col = get_layer_color(lyr.name)
            ax.add_patch(patches.Rectangle(
                (x_left, z_cur), width, dh,
                facecolor=col, edgecolor="#0f172a", linewidth=0.9, alpha=0.92
            ))
            if z_phys <= c["z_NA"] <= z_phys + lyr.h:
                z_na_y = z_cur + ((c["z_NA"] - z_phys) / max(lyr.h, 1e-12)) * dh
            txt_col = "white" if col in ("#2563eb", "#334155", "#64748b", "#8b5cf6") else "#0f172a"
            base_tag = " [BASE]" if l_idx == 0 else (" [PIEZO]" if l_idx == stack.piezo_idx else "")
            sig_str = f" | {lyr.sigma*1e-6:+.0f} MPa" if include_stress and lyr.sigma != 0 else ""
            ax.text(
                x_left + 0.5 * width, z_cur + 0.5 * dh,
                f"{lyr.name}{base_tag}\n{lyr.h*1e6:.2g} µm{sig_str}",
                ha="center", va="center", fontsize=6.6 * fs, color=txt_col, fontweight="bold"
            )
            z_cur += dh
            z_phys += lyr.h

        # Neutral Axis z_NA
        ax.plot([x_left - 0.04, x_left + width + 0.04], [z_na_y, z_na_y], color="#dc2626", linestyle="--", linewidth=1.4)
        ax.text(
            x_left + width + 0.05, z_na_y, f"z_NA\n{c['z_NA']*1e6:.2f}µm",
            ha="left", va="center", fontsize=6.2 * fs, color="#dc2626", fontweight="bold"
        )

        # Column header
        ax.text(
            x_left + 0.5 * width, z_cur + 0.35,
            f"[{k}] {stack.short_name}\nTotal H = {c['H_total']*1e6:.2f} µm",
            ha="center", va="bottom", fontsize=7.5 * fs, fontweight="bold", color="#0f172a"
        )

    ax.axis("off")
    ax.set_title("8. Vertical Material Stack & Neutral Axis", fontweight="bold", fontsize=9.5 * fs)


# ==============================================================================
# 4. REPORT GENERATOR & 8-PANEL VISUALIZATION DASHBOARD
# ==============================================================================
def generate_report_and_plots(
    sim: Dict,
    die_size_mm: float = 8.0,
    y_cut_mm: Optional[float] = None,
    font_scale: float = 1.0,
    output_dir: str = ".",
    prefix: str = "mems_array",
    title_prefix: str = "MEMS Speaker Array Synthesis",
    show: bool = True,
    quiet: bool = False,
):
    """Writes a structured text engineering report and plots an 8-panel comparative dashboard."""
    os.makedirs(output_dir, exist_ok=True)
    trenches: List[Trench] = sim.get("trenches", [])
    electrodes: List[Electrode] = sim.get("electrodes", [])
    units: List[SpeakerUnit] = [r["unit"] for r in sim["results"]]
    fs = max(0.5, min(2.0, float(font_scale))) * 0.82
    if y_cut_mm is None:
        if units:
            # Choose the unit center Y that intersects the maximum number of units for the clearest cross-section
            cand_ys = [u.center_mm[1] for u in units]
            y_cut_mm = max(
                cand_ys,
                key=lambda yc: (
                    sum(1 for u in units if _unit_x_span_at_y(u, yc) is not None),
                    sum(1 for t in trenches if t.ymin <= yc <= t.ymax),
                ),
            )
        else:
            y_cut_mm = 0.5 * die_size_mm

    lines = []
    sep = "=" * 86
    lines.append(sep)
    lines.append("MEMS PIEZOELECTRIC SPEAKER ARRAY — ANALYTICAL SYNTHESIS REPORT")
    lines.append(sep)
    lines.append(
        f"Drive Voltage: {sim['V_rms']:.2f} V_rms | Residual Stress: {'ON' if sim['include_stress'] else 'OFF'} | "
        f"Back Cavity: {'SHARED' if sim['shared_back_cavity'] else 'INDEPENDENT'}"
    )
    lines.append(
        f"Total Active Area: {sim['total_area_mm2']:.2f} mm^2 ({100*sim['total_area_mm2']/(die_size_mm**2):.1f}% of {die_size_mm}x{die_size_mm} mm die) | "
        f"Trench/Void Area: {sim.get('total_trench_area_mm2', 0.0):.2f} mm^2 | "
        f"Total Power @ 1 kHz: {sim['total_power_1kHz_mW']:.3f} mW"
    )
    lines.append(
        f"Mean SPL (60 Hz-15 kHz): {sim['mean_spl_60_15k']:.1f} dB | "
        f"Flatness (Std Dev): {sim['flatness_std_dB']:.2f} dB | "
        f"Max Destructive Interference Dip: {sim['worst_dip_dB']:.1f} dB @ {sim['worst_dip_freq']:.0f} Hz"
    )
    lines.append("-" * 86)
    lines.append(
        f"{'ID':<3} {'Topo':<5} {'Mat':<9} {'L x W (mm)':<11} {'AR':<4} "
        f"{'f_flex':<8} {'f_real':<8} {'k(N/m)':<8} {'w_pk(um)':<8} "
        f"{'Warp(um)':<8} {'Stress(MPa)':<11} {'SF':<5}"
    )
    lines.append("-" * 86)

    for r in sim["results"]:
        u = r["unit"]
        lines.append(
            f"U{u.uid:<2} {TOPOLOGIES[u.topology]['short']:<5} {r['stack'].short_name:<9} "
            f"{u.L*1e3:>4.2f}x{u.W*1e3:<5.2f} {u.aspect_ratio:<4.1f} "
            f"{r['f_flex']/1e3:>5.2f}k   {r['f_loaded']/1e3:>5.2f}k   "
            f"{r['k_total']:<8.1f} {r['w_peak_um']:<8.2f} {r['delta_warp_um']:<8.2f} "
            f"{r['sigma_total_MPa']:<11.1f} {r['safety_factor']:<5.1f}"
        )

    lines.append("-" * 86)
    lines.append("UNIT FREQUENCY COVERAGE & INTER-UNIT INTERFERENCE AUDIT:")
    for r in sim["results"]:
        u = r["unit"]
        elec_tag = (
            f"Custom Au (eta={100*r['elec_modal_eff']:.0f}%, cov={100*r['elec_active_cov']:.0f}%)"
            if r.get("has_custom_elec") else "Auto Optimal"
        )
        lines.append(
            f"  U{u.uid} ({TOPOLOGIES[u.topology]['name']}, Phase {u.phase_deg:.0f} deg, Elec: {elec_tag}): "
            f"Effective Band ~ {r['bw_range'][0]:.0f} Hz - {r['bw_range'][1]:.0f} Hz | "
            f"Peak Resonance = {r['f_loaded']:.0f} Hz | Static Stroke = {r['w_static_um']:.2f} um | "
            f"Cap = {r['C_nF']:.2f} nF"
        )

    lines.append("-" * 86)
    lines.append("VERTICAL MATERIAL STACKS (BOTTOM-TO-TOP ABOVE 500 um DRIE BACK CAVITY):")
    used_mats = sorted({r["unit"].material for r in sim["results"]})
    for mk in used_mats:
        st = MATERIAL_STACKS[mk]
        comp = compute_composite_properties(st)
        lyr_desc = " -> ".join(f"{ly.name} ({ly.h*1e6:.2g} um, {ly.sigma*1e-6:+.0f} MPa)" for ly in st.layers)
        lines.append(
            f"  [{mk}] {st.name}: Total H = {comp['H_total']*1e6:.2f} um | z_NA = {comp['z_NA']*1e6:.2f} um\n"
            f"       Stack: [500 um Handle Si (DRIE Etched)] -> {lyr_desc}"
        )

    if trenches:
        lines.append("\nTRENCHES & NEGATIVE CUTOUTS:")
        for t in trenches:
            lines.append(
                f"  T{t.tid} ({t.mode.upper()}): ({t.xmin:.2f}, {t.ymin:.2f}) to ({t.xmax:.2f}, {t.ymax:.2f}) mm "
                f"| Size = {t.dx_mm:.2f} x {t.dy_mm:.2f} mm ({t.area_mm2:.2f} mm^2)"
            )

    if electrodes:
        lines.append("\nPLACED TOP AU ELECTRODES:")
        for e in electrodes:
            et = ELECTRODE_TYPES[e.etype]
            lines.append(
                f"  E{e.eid} ({et['name']}): ({e.xmin:.2f}, {e.ymin:.2f}) to ({e.xmax:.2f}, {e.ymax:.2f}) mm "
                f"| Size = {e.dx_mm:.2f} x {e.dy_mm:.2f} mm ({e.area_mm2:.2f} mm^2)"
            )

    if sim["pairwise_interactions"]:
        lines.append("\nDETECTED CROSSOVER / PHASE INTERFERENCE PAIRS:")
        for p in sim["pairwise_interactions"]:
            iso_note = " [Trench Isolated]" if p.get("trench_isolated") else ""
            lines.append(
                f"  [!] U{p['pair'][0]} <-> U{p['pair'][1]}: Cancellation peak @ {p['freq_Hz']:.0f} Hz | "
                f"Phase Diff = {p['phase_diff_deg']:.1f} deg | Edge Gap = {p['gap_mm']:.2f} mm | "
                f"Severity = {p['severity']:.2f}{iso_note}"
            )
    else:
        lines.append("\nNo severe inter-unit destructive interference pairs detected.")
    lines.append(sep)

    report_text = "\n".join(lines)
    report_path = os.path.join(output_dir, f"{prefix}_report.txt")
    layout_path = os.path.join(output_dir, f"{prefix}_layout.json")
    dashboard_path = os.path.join(output_dir, f"{prefix}_dashboard.png")
    if not quiet:
        print("\n" + report_text)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    # Save layout JSON for repeatability (units + trenches + electrodes)
    layout_data = {
        "units": [asdict(r["unit"]) for r in sim["results"]],
        "trenches": [asdict(t) for t in trenches],
        "electrodes": [asdict(e) for e in electrodes],
    }
    with open(layout_path, "w", encoding="utf-8") as f:
        json.dump(layout_data, f, indent=2)

    # ---- Build 8-Panel Visual Report (compact laptop-friendly window size) ----
    fig = plt.figure(figsize=(12.2, 7.6))
    if getattr(fig.canvas, "manager", None) is not None:
        fig.canvas.manager.set_window_title(f"{title_prefix} (Font {int(round(fs*100))}%)")
    gs = GridSpec(3, 3, figure=fig, height_ratios=[1.0, 1.0, 0.85], hspace=0.44, wspace=0.36)
    freqs = sim["freqs"]

    # Panel 1: 2D Chip Floorplan & Spatial Interference Map
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_xlim(0, die_size_mm)
    ax1.set_ylim(0, die_size_mm)
    ax1.set_aspect("equal")
    ax1.set_title("1. Chip Floorplan & Spatial Coupling", fontweight="bold", fontsize=10.5 * fs)
    ax1.set_xlabel("X [mm]", fontsize=9.0 * fs)
    ax1.set_ylabel("Y [mm]", fontsize=9.0 * fs)
    ax1.tick_params(labelsize=8.2 * fs)
    ax1.grid(True, linestyle=":", alpha=0.5)

    for r in sim["results"]:
        u = r["unit"]
        x0, y0 = min(u.x1, u.x2), min(u.y1, u.y2)
        if u.topology == "o":
            rad = 0.5 * min(u.dx_mm, u.dy_mm)
            patch = patches.Circle(
                u.center_mm, rad, facecolor=r["stack"].color, alpha=0.40,
                edgecolor="black", linewidth=1.6, hatch=TOPOLOGIES[u.topology]["hatch"], zorder=2
            )
        else:
            patch = patches.Rectangle(
                (x0, y0), u.dx_mm, u.dy_mm, facecolor=r["stack"].color, alpha=0.40,
                edgecolor="black", linewidth=1.6, hatch=TOPOLOGIES[u.topology]["hatch"], zorder=2
            )
        ax1.add_patch(patch)
        cx, cy = u.center_mm
        ax1.text(
            cx, cy,
            f"U{u.uid} ({TOPOLOGIES[u.topology]['short']})\n{r['f_loaded']/1e3:.1f} kHz\n{u.phase_deg:.0f}°",
            ha="center", va="center", fontsize=7.8 * fs, fontweight="bold", zorder=6,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", alpha=0.78, ec="none")
        )

    # Draw placed Au electrodes on floorplan
    for e in electrodes:
        et = ELECTRODE_TYPES[e.etype]
        ax1.add_patch(patches.Rectangle(
            (e.xmin, e.ymin), e.dx_mm, e.dy_mm,
            facecolor=et["color"], alpha=0.72, edgecolor=et["edge"],
            linewidth=1.1, zorder=3
        ))
        ax1.text(
            e.center_mm[0], e.center_mm[1], et["short"],
            ha="center", va="center", fontsize=6.0 * fs, fontweight="bold",
            color="#0f172a", zorder=4
        )

    # Draw trenches / negative cutouts on floorplan
    for t in trenches:
        is_void = (t.mode == "void")
        ax1.add_patch(patches.Rectangle(
            (t.xmin, t.ymin), t.dx_mm, t.dy_mm,
            facecolor="white", alpha=0.92,
            edgecolor="#dc2626" if is_void else "#ea580c",
            linestyle="--", linewidth=1.4,
            hatch="///" if is_void else "xxx", zorder=5
        ))
        ax1.text(
            t.center_mm[0], t.center_mm[1],
            f"T{t.tid}\n{'VOID' if is_void else 'CUT'}",
            ha="center", va="center", fontsize=6.6 * fs, fontweight="bold",
            color="#b91c1c" if is_void else "#c2410c", zorder=6
        )

    # Draw horizontal cross-section cutline A-A'
    ax1.axhline(y_cut_mm, color="#0d9488", linestyle="-.", linewidth=1.2, alpha=0.85, zorder=7)
    ax1.text(0.12, y_cut_mm + 0.12, "A", color="#0f766e", fontsize=8.0 * fs, fontweight="bold", zorder=7)
    ax1.text(die_size_mm - 0.35, y_cut_mm + 0.12, "A'", color="#0f766e", fontsize=8.0 * fs, fontweight="bold", zorder=7)

    # Draw red dashed coupling lines for interfering unit pairs
    u_map = {r["unit"].uid: r["unit"] for r in sim["results"]}
    for p in sim["pairwise_interactions"][:4]:
        uA, uB = u_map[p["pair"][0]], u_map[p["pair"][1]]
        ax1.plot(
            [uA.center_mm[0], uB.center_mm[0]], [uA.center_mm[1], uB.center_mm[1]],
            "r--", linewidth=1.5, alpha=0.8, zorder=7
        )
        mx = 0.5 * (uA.center_mm[0] + uB.center_mm[0])
        my = 0.5 * (uA.center_mm[1] + uB.center_mm[1])
        ax1.text(mx, my, f"Dip@{p['freq_Hz']/1e3:.1f}k", color="red", fontsize=6.8 * fs, fontweight="bold", zorder=8)

    # Panel 2: Frequency vs SPL (Individual + Total + Shared Cavity Comparison)
    ax2 = fig.add_subplot(gs[0, 1])
    for r in sim["results"]:
        u = r["unit"]
        ax2.semilogx(
            freqs, r["spl_unit"], linestyle="--", linewidth=1.1, alpha=0.75,
            label=f"U{u.uid} {TOPOLOGIES[u.topology]['short']} ({r['f_loaded']/1e3:.1f}k)"
        )
    ax2.semilogx(freqs, sim["spl_incoherent"], color="gray", linestyle=":", linewidth=1.3, label="Ideal Incoherent Sum")
    ax2.semilogx(freqs, sim["spl_total"], color="black", linewidth=2.2, label="Total Array (Coherent)")
    ax2.semilogx(freqs, sim["spl_shared_comp"], color="#dc2626", linestyle="-.", linewidth=1.3, alpha=0.85, label="Shared Back-Cavity")
    # Shade destructive interference loss
    ax2.fill_between(
        freqs, sim["spl_total"], sim["spl_incoherent"],
        where=(sim["spl_total"] < sim["spl_incoherent"] - 1.5),
        color="red", alpha=0.18, label="Phase Cancellation Loss"
    )
    ax2.set_title(f"2. SPL Frequency Response ({sim['V_rms']:.1f} V_rms)", fontweight="bold", fontsize=10.5 * fs)
    ax2.set_xlabel("Frequency [Hz]", fontsize=9.0 * fs)
    ax2.set_ylabel("SPL [dB] (711 Coupler)", fontsize=9.0 * fs)
    ax2.tick_params(labelsize=8.2 * fs)
    ax2.set_xlim(20, 20000)
    ax2.set_ylim(max(40, np.min(sim["spl_total"]) - 10), np.max(sim["spl_incoherent"]) + 8)
    ax2.grid(True, which="both", linestyle=":", alpha=0.5)
    ax2.legend(fontsize=7.0 * fs, loc="lower right", ncol=2)

    # Panel 3: Phase Response & Inter-Unit Interference Gain/Loss
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.semilogx(freqs, sim["interference_dB"], color="#b91c1c", linewidth=2.0, label="Array Interference (dB)")
    ax3.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax3.fill_between(freqs, sim["interference_dB"], 0, where=(sim["interference_dB"] < 0), color="red", alpha=0.2)
    ax3.set_title("3. Inter-Unit Phase Interference", fontweight="bold", fontsize=10.5 * fs)
    ax3.set_xlabel("Frequency [Hz]", fontsize=9.0 * fs)
    ax3.set_ylabel("Coherent vs. Incoherent [dB]", color="#b91c1c", fontsize=9.0 * fs)
    ax3.tick_params(labelsize=8.2 * fs)
    ax3.set_xlim(20, 20000)
    y3_lo = min(sim["worst_dip_dB"] - 5.0, -6.0)
    y3_hi = max(2.0, float(np.max(sim["interference_dB"])) + 1.5)
    ax3.set_ylim(y3_lo, y3_hi)
    ax3.grid(True, which="both", linestyle=":", alpha=0.5)

    ax3_r = ax3.twinx()
    for r in sim["results"]:
        u = r["unit"]
        phase_deg = np.rad2deg(np.angle(r["U_complex"]))
        ax3_r.semilogx(freqs, phase_deg, alpha=0.55, linewidth=1.0, label=f"U{u.uid} Phase")
    ax3_r.set_ylabel("Unit Velocity Phase [deg]", color="#1d4ed8", fontsize=9.0 * fs)
    ax3_r.tick_params(labelsize=8.2 * fs)
    ax3_r.set_ylim(-195, 195)
    ax3.annotate(
        f"Max Dip: {sim['worst_dip_dB']:.1f} dB\n@ {sim['worst_dip_freq']:.0f} Hz",
        xy=(sim["worst_dip_freq"], sim["worst_dip_dB"]),
        xytext=(0.06, 0.14), textcoords="axes fraction",
        arrowprops=dict(arrowstyle="->", color="red"), fontsize=8.0 * fs, fontweight="bold", color="red",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.85, ec="#fca5a5")
    )

    # Panel 4: Expected Vibration Amplitude (Displacement) vs Frequency
    ax4 = fig.add_subplot(gs[1, 0])
    for r in sim["results"]:
        u = r["unit"]
        ax4.loglog(
            freqs, np.abs(r["w_complex"]) * 1e6, linewidth=1.6,
            label=f"U{u.uid} (Peak: {r['w_peak_um']:.1f} µm)"
        )
    ax4.set_title("4. Expected Displacement Amplitude", fontweight="bold", fontsize=10.5 * fs)
    ax4.set_xlabel("Frequency [Hz]", fontsize=9.0 * fs)
    ax4.set_ylabel("Out-of-Plane Displacement [µm]", fontsize=9.0 * fs)
    ax4.tick_params(labelsize=8.2 * fs)
    ax4.set_xlim(20, 20000)
    ax4.grid(True, which="both", linestyle=":", alpha=0.5)
    ax4.legend(fontsize=7.5 * fs)

    # Panel 5: Stress & Static Residual Warpage Comparison
    ax5 = fig.add_subplot(gs[1, 1])
    x_idx = np.arange(len(sim["results"]))
    labels = [f"U{r['unit'].uid}\n{TOPOLOGIES[r['unit'].topology]['short']}" for r in sim["results"]]
    stresses = [r["sigma_total_MPa"] for r in sim["results"]]
    warps = [r["delta_warp_um"] for r in sim["results"]]
    limits = [r["stack"].fracture_stress * 1e-6 for r in sim["results"]]

    w_bar = 0.36
    ax5.bar(x_idx - w_bar / 2, stresses, w_bar, color="#ef4444", alpha=0.85, label="Peak Stress [MPa]")
    ax5.plot(x_idx - w_bar / 2, limits, "k_", markersize=14, markeredgewidth=2, label="Fracture Limit [MPa]")
    ax5.set_ylabel("Stress [MPa]", color="#b91c1c", fontsize=9.0 * fs)
    ax5.set_xticks(x_idx)
    ax5.set_xticklabels(labels, fontsize=8.0 * fs)
    ax5.tick_params(axis="y", labelsize=8.2 * fs)
    ax5.set_title("5. Peak Stress vs. Static Warpage", fontweight="bold", fontsize=10.5 * fs)
    ax5.grid(True, axis="y", linestyle=":", alpha=0.5)

    ax5_r = ax5.twinx()
    ax5_r.bar(x_idx + w_bar / 2, warps, w_bar, color="#3b82f6", alpha=0.8, label="Residual Warpage [µm]")
    ax5_r.set_ylabel("Static Warpage [µm]", color="#1d4ed8", fontsize=9.0 * fs)
    ax5_r.tick_params(labelsize=8.2 * fs)
    h1, l1 = ax5.get_legend_handles_labels()
    h2, l2 = ax5_r.get_legend_handles_labels()
    ax5.legend(h1 + h2, l1 + l2, fontsize=7.0 * fs, loc="upper right")

    # Panel 6: Unit Frequency Ranges & Residual Stress Shift Map
    ax6 = fig.add_subplot(gs[1, 2])
    y_pos = np.arange(len(sim["results"]))
    for idx, r in enumerate(sim["results"]):
        bw_lo, bw_hi = r["bw_range"]
        ax6.barh(
            idx, bw_hi - bw_lo, left=bw_lo, height=0.45,
            color=r["stack"].color, alpha=0.4, edgecolor="black"
        )
        ax6.scatter([r["f_flex"]], [idx], color="white", edgecolor="black", s=55, zorder=5,
                    label="Unstressed f0" if idx == 0 else "")
        ax6.scatter([r["f_loaded"]], [idx], color="red", marker="D", s=50, zorder=6,
                    label="Stressed/Loaded f0" if idx == 0 else "")
        ax6.plot([r["f_flex"], r["f_loaded"]], [idx, idx], "k-", linewidth=1.2, zorder=4)

    ax6.set_xscale("log")
    ax6.set_xlim(20, 25000)
    ax6.set_yticks(y_pos)
    ax6.set_yticklabels([f"U{r['unit'].uid} ({TOPOLOGIES[r['unit'].topology]['short']})" for r in sim["results"]], fontsize=8.0 * fs)
    ax6.tick_params(axis="x", labelsize=8.2 * fs)
    ax6.set_xlabel("Frequency [Hz]", fontsize=9.0 * fs)
    ax6.set_title("6. Unit Frequency Ranges & Stress Shift", fontweight="bold", fontsize=10.5 * fs)
    ax6.grid(True, which="both", linestyle=":", alpha=0.5)
    ax6.legend(fontsize=7.5 * fs, loc="lower right")

    # Panel 7: Vertical Wafer Cross-Section (A-A')
    ax7 = fig.add_subplot(gs[2, 0:2])
    draw_vertical_cross_section(
        ax7, units, trenches, die_size_mm=die_size_mm,
        y_cut_mm=y_cut_mm, shared_cavity=sim["shared_back_cavity"],
        title=f"7. Vertical Wafer Cross-Section (Cut A–A' at Y = {y_cut_mm:.2f} mm)",
        electrodes=electrodes, font_scale=fs,
    )

    # Panel 8: Vertical Material Stack Breakdown & Neutral Axis
    ax8 = fig.add_subplot(gs[2, 2])
    draw_material_stack_diagram(ax8, used_mats, include_stress=sim["include_stress"], font_scale=fs)

    fig.suptitle(
        f"{title_prefix} | Mean SPL: {sim['mean_spl_60_15k']:.1f} dB | "
        f"Flatness: ±{sim['flatness_std_dB']:.1f} dB | Area: {sim['total_area_mm2']:.1f} mm²",
        fontsize=12.0 * fs, fontweight="bold"
    )
    fig.savefig(dashboard_path, dpi=200, bbox_inches="tight")
    if not quiet:
        print(f"\nSaved high-res dashboard -> {dashboard_path}")
        print(f"Saved text report        -> {report_path}")
        print(f"Saved layout JSON        -> {layout_path}")
    if show:
        plt.show(block=False)
    else:
        plt.close(fig)
    return {"dashboard": dashboard_path, "report": report_path, "layout": layout_path}


# ==============================================================================
# 5. INTERACTIVE DRAG-AND-DROP CANVAS UI (WITH RIGHT-SIDE TOOLBAR & Z-VIEW)
# ==============================================================================
class InteractiveChipCanvas:
    def __init__(self, die_size_mm: float = 8.0, snap_mm: float = 0.25, show: bool = True,
                 initial_layout_path: Optional[str] = None):
        self.die_size = die_size_mm
        self.snap = snap_mm
        self.units: List[SpeakerUnit] = []
        self.trenches: List[Trench] = []
        self.electrodes: List[Electrode] = []
        self.next_uid = 1
        self.next_tid = 1
        self.next_eid = 1
        self.history: List[Tuple[List[SpeakerUnit], List[Trench], List[Electrode], int, int, int]] = []

        self.tool_mode = "unit"       # "unit", "electrode", or "trench"
        self.trench_mode = "void"     # "void" (no material) or "carve" (remove/trim material)
        self.cur_elec_type = "A"      # "A", "B", "C", "G"
        self.cur_mat = "1"
        self.cur_topo = "b"
        self.cur_phase = 0.0
        self.include_stress = True
        self.shared_cavity = False
        self.y_cut = 0.5 * die_size_mm
        self.report_font_scale = 1.0
        self.V_rms = 3.5

        self.dragging = False
        self.start_xy = None
        self.preview_patch = None
        self.preview_text = None
        self._panel_buttons: List[Tuple[float, float, float, float, callable]] = []

        self.fig = plt.figure(figsize=(13.8, 9.0))
        self.fig.canvas.manager.set_window_title(
            "MEMS Speaker Array Designer — 2D Layout, Au Electrodes, Vertical Stack & Trenches"
        )
        gs = GridSpec(
            2, 2, figure=self.fig,
            width_ratios=[2.22, 1.15], height_ratios=[2.25, 1.05],
            left=0.055, right=0.985, top=0.955, bottom=0.065,
            wspace=0.14, hspace=0.28
        )
        self.ax = self.fig.add_subplot(gs[0, 0])
        self.ax_cross = self.fig.add_subplot(gs[1, 0])
        self.ax_panel = self.fig.add_subplot(gs[:, 1])

        self.fig.canvas.mpl_connect("button_press_event", self.on_press)
        self.fig.canvas.mpl_connect("motion_notify_event", self.on_motion)
        self.fig.canvas.mpl_connect("button_release_event", self.on_release)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)

        if initial_layout_path:
            self.load_design_from_path(initial_layout_path, push_history=False)

        self.redraw()
        if show:
            plt.show()

    def _push_history(self):
        snap_units = [SpeakerUnit(**asdict(u)) for u in self.units]
        snap_trenches = [Trench(**asdict(t)) for t in self.trenches]
        snap_elecs = [Electrode(**asdict(e)) for e in self.electrodes]
        self.history.append((snap_units, snap_trenches, snap_elecs, self.next_uid, self.next_tid, self.next_eid))
        if len(self.history) > 40:
            self.history.pop(0)

    def _undo(self):
        if self.history:
            self.units, self.trenches, self.electrodes, self.next_uid, self.next_tid, self.next_eid = self.history.pop()
            self.redraw()

    def _clear_all(self):
        if self.units or self.trenches or self.electrodes:
            self._push_history()
        self.units.clear()
        self.trenches.clear()
        self.electrodes.clear()
        self.next_uid = 1
        self.next_tid = 1
        self.next_eid = 1
        self.redraw()

    def _snap(self, val: float) -> float:
        clamped = max(0.0, min(self.die_size, val))
        return round(clamped / self.snap) * self.snap

    def _draw_panel_button(
        self, x: float, y: float, w: float, h: float, label: str,
        callback, active: bool = False, accent: str = "#2563eb",
        swatch: Optional[str] = None, center: bool = False, fontsize: float = 7.4
    ):
        fc = accent if active else "#f8fafc"
        ec = accent if active else "#cbd5e1"
        dark_accents = {"#facc15", "#06b6d4", "#fb923c"}
        tc = ("#0f172a" if accent in dark_accents else "white") if active else "#1e293b"
        lw = 1.5 if active else 0.8
        self.ax_panel.add_patch(patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.003,rounding_size=0.010",
            facecolor=fc, edgecolor=ec, linewidth=lw
        ))
        if center:
            self.ax_panel.text(
                x + 0.5 * w, y + 0.5 * h, label,
                ha="center", va="center", fontsize=fontsize,
                fontweight="bold" if active else "normal", color=tc
            )
        else:
            tx = x + 0.022
            if swatch is not None:
                self.ax_panel.add_patch(patches.Rectangle(
                    (x + 0.018, y + 0.22 * h), 0.038, 0.56 * h,
                    facecolor=swatch, edgecolor="white" if active else "#334155", linewidth=0.7
                ))
                tx = x + 0.072
            self.ax_panel.text(
                tx, y + 0.5 * h, label,
                ha="left", va="center", fontsize=fontsize,
                fontweight="bold" if active else "normal", color=tc
            )
        self._panel_buttons.append((x, y, x + w, y + h, callback))

    def _draw_sidebar(self):
        """Renders the vertically stacked active tools, Au electrodes, options, and zoomed layer stack on the right."""
        axp = self.ax_panel
        axp.clear()
        axp.set_xlim(0.0, 1.0)
        axp.set_ylim(0.0, 1.0)
        axp.axis("off")
        self._panel_buttons = []

        # Background card
        axp.add_patch(patches.FancyBboxPatch(
            (0.005, 0.002), 0.99, 0.994, boxstyle="round,pad=0.004,rounding_size=0.015",
            facecolor="#f1f5f9", edgecolor="#94a3b8", linewidth=1.0
        ))
        axp.text(
            0.5, 0.979, "ACTIVE TOOLS & OPTIONS", ha="center", va="center",
            fontsize=9.0, fontweight="bold", color="#0f172a"
        )
        axp.text(
            0.5, 0.960, f"Units: {len(self.units)} | Au Elecs: {len(self.electrodes)} | Trenches: {len(self.trenches)}",
            ha="center", va="center", fontsize=6.9, color="#475569"
        )

        # 1. TOOL MODE (4 tabs)
        self._draw_panel_button(
            0.03, 0.918, 0.223, 0.029, "[n] Unit",
            lambda: self._set_tool("unit"), active=(self.tool_mode == "unit"),
            accent="#2563eb", center=True, fontsize=7.0
        )
        self._draw_panel_button(
            0.269, 0.918, 0.223, 0.029, "[a] Elec",
            lambda: self._set_tool("electrode"), active=(self.tool_mode == "electrode"),
            accent="#d97706", center=True, fontsize=7.0
        )
        self._draw_panel_button(
            0.508, 0.918, 0.223, 0.029, "[t] Trench",
            lambda: self._set_tool("trench"), active=(self.tool_mode == "trench"),
            accent="#dc2626", center=True, fontsize=7.0
        )
        self._draw_panel_button(
            0.747, 0.918, 0.223, 0.029, "[d] Delete",
            lambda: self._set_tool("delete"), active=(self.tool_mode == "delete"),
            accent="#991b1b", center=True, fontsize=7.0
        )

        # 1b. AU ELECTRODE CHANNELS (A / B / C / GND)
        elec_keys = [("A", "Au-A 0°"), ("B", "Au-B 180°"), ("C", "Au-C +V"), ("G", "Au-GND")]
        ex = 0.03
        ew = 0.223
        for ek, elbl in elec_keys:
            et = ELECTRODE_TYPES[ek]
            self._draw_panel_button(
                ex, 0.882, ew, 0.026, elbl,
                lambda k=ek: self._set_electrode_type(k),
                active=(self.cur_elec_type == ek and self.tool_mode == "electrode"),
                accent=et["color"], center=True, fontsize=6.8
            )
            ex += ew + 0.016

        # 1c. TRENCH SUB-MODE
        t_lbl = (
            "[e] Trench: VOID (No-Material Cut)"
            if self.trench_mode == "void"
            else "[e] Trench: CARVE (Remove/Split Material)"
        )
        self._draw_panel_button(
            0.03, 0.848, 0.94, 0.025, t_lbl,
            self._toggle_trench_mode, active=(self.tool_mode == "trench"),
            accent="#b91c1c" if self.trench_mode == "void" else "#ea580c", fontsize=7.1
        )

        # 2. MATERIAL STACKS (1-4)
        axp.text(0.035, 0.830, "MATERIAL STACK [1–4]", ha="left", va="center", fontsize=7.4, fontweight="bold", color="#334155")
        y_mat = 0.790
        for mk, st in MATERIAL_STACKS.items():
            self._draw_panel_button(
                0.03, y_mat, 0.94, 0.026, f"[{mk}] {st.name}",
                lambda k=mk: self._set_material(k),
                active=(self.cur_mat == mk), accent=st.color, swatch=st.color, fontsize=7.2
            )
            y_mat -= 0.031

        # 3. ZOOMED ACTIVE LAYER STACK (VERTICAL Z-PREVIEW)
        stack = MATERIAL_STACKS[self.cur_mat]
        comp = compute_composite_properties(stack)
        axp.text(
            0.035, 0.678, f"ACTIVE Z-STACK: {stack.short_name} (H={comp['H_total']*1e6:.2f} µm)",
            ha="left", va="center", fontsize=7.1, fontweight="bold", color="#0f172a"
        )
        box_x, box_y, box_w, box_h = 0.03, 0.534, 0.94, 0.134
        axp.add_patch(patches.Rectangle(
            (box_x, box_y), box_w, box_h, facecolor="white", edgecolor="#cbd5e1", linewidth=0.9
        ))
        cav_h = 0.028
        axp.add_patch(patches.Rectangle(
            (box_x + 0.02, box_y + 0.007), box_w - 0.04, cav_h,
            facecolor="#f8fafc", edgecolor="#94a3b8", linestyle="--", linewidth=0.8, hatch="..."
        ))
        axp.text(
            box_x + 0.5 * box_w, box_y + 0.007 + 0.5 * cav_h,
            "Under unit: 500 µm Handle Si DRIE-etched (Back Cavity)",
            ha="center", va="center", fontsize=5.9, color="#334155", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.09", fc="white", alpha=0.92, ec="none")
        )
        weights = [max(math.sqrt(ly.h * 1e6), 0.70) for ly in stack.layers]
        w_sum = sum(weights)
        usable_h = box_h - cav_h - 0.018
        z_cur = box_y + 0.007 + cav_h + 0.004
        z_phys = 0.0
        z_na_y = z_cur
        for l_idx, (ly, wt) in enumerate(zip(stack.layers, weights)):
            dh = usable_h * (wt / w_sum)
            col = get_layer_color(ly.name)
            axp.add_patch(patches.Rectangle(
                (box_x + 0.02, z_cur), box_w - 0.22, dh,
                facecolor=col, edgecolor="#0f172a", linewidth=0.65, alpha=0.92
            ))
            if z_phys <= comp["z_NA"] <= z_phys + ly.h:
                z_na_y = z_cur + ((comp["z_NA"] - z_phys) / max(ly.h, 1e-12)) * dh
            txt_col = "white" if col in ("#2563eb", "#334155", "#64748b", "#8b5cf6") else "#0f172a"
            tag = " (BASE)" if l_idx == 0 else (" (PIEZO)" if l_idx == stack.piezo_idx else "")
            sig = f", {ly.sigma*1e-6:+.0f}MPa" if self.include_stress and ly.sigma != 0 else ""
            axp.text(
                box_x + 0.02 + 0.5 * (box_w - 0.22), z_cur + 0.5 * dh,
                f"{ly.name}{tag}: {ly.h*1e6:.2g}µm{sig}",
                ha="center", va="center", fontsize=6.0, color=txt_col, fontweight="bold"
            )
            z_cur += dh
            z_phys += ly.h
        axp.plot([box_x + 0.015, box_x + box_w - 0.19], [z_na_y, z_na_y], color="#dc2626", linestyle="--", linewidth=1.2)
        axp.text(
            box_x + box_w - 0.18, z_na_y, f"z_NA\n{comp['z_NA']*1e6:.2f}µm",
            ha="left", va="center", fontsize=5.8, color="#dc2626", fontweight="bold"
        )

        # 4. STRUCTURE TOPOLOGIES (c/b/m/p/o/r)
        axp.text(0.035, 0.514, "STRUCTURE TOPOLOGY [c/b/m/p/o/r]", ha="left", va="center", fontsize=7.4, fontweight="bold", color="#334155")
        y_topo = 0.478
        for tk, tv in TOPOLOGIES.items():
            self._draw_panel_button(
                0.03, y_topo, 0.94, 0.024, f"[{tk}] {tv['name']}",
                lambda k=tk: self._set_topology(k),
                active=(self.cur_topo == tk and self.tool_mode == "unit"), accent="#0f766e", fontsize=7.2
            )
            y_topo -= 0.029

        # 5. SIMULATION & REPORT OPTIONS
        axp.text(0.035, 0.313, "SIMULATION & REPORT OPTIONS", ha="left", va="center", fontsize=7.4, fontweight="bold", color="#334155")
        self._draw_panel_button(
            0.03, 0.276, 0.455, 0.026, f"[f] Phase: {self.cur_phase:.0f}°",
            self._toggle_phase, active=(self.cur_phase != 0.0), accent="#7c3aed", center=True, fontsize=7.1
        )
        self._draw_panel_button(
            0.515, 0.276, 0.455, 0.026, f"[s] Stress: {'ON' if self.include_stress else 'OFF'}",
            self._toggle_stress, active=self.include_stress, accent="#0369a1", center=True, fontsize=7.1
        )
        self._draw_panel_button(
            0.03, 0.244, 0.94, 0.026, f"[v] Back Cavity: {'SHARED' if self.shared_cavity else 'INDEPENDENT'}",
            self._toggle_cavity, active=self.shared_cavity, accent="#b45309", fontsize=7.2
        )
        self._draw_panel_button(
            0.03, 0.212, 0.94, 0.026, f"[[ / ]] Cutline A–A': Y = {self.y_cut:.2f} mm (R-Click)",
            self._cycle_cutline, active=False, accent="#0d9488", fontsize=7.2
        )
        # Report Font Size [-] [+] controls
        self._draw_panel_button(
            0.03, 0.180, 0.21, 0.026, "[-] A-",
            lambda: self._adjust_font(-0.1), active=False, accent="#475569", center=True, fontsize=7.2
        )
        axp.text(
            0.50, 0.193, f"Report Font: {int(round(self.report_font_scale * 100))}%",
            ha="center", va="center", fontsize=7.3, fontweight="bold", color="#0f172a"
        )
        self._draw_panel_button(
            0.76, 0.180, 0.21, 0.026, "[+] A+",
            lambda: self._adjust_font(+0.1), active=False, accent="#475569", center=True, fontsize=7.2
        )

        # 6. ACTIONS
        axp.text(0.035, 0.158, "ACTIONS", ha="left", va="center", fontsize=7.4, fontweight="bold", color="#334155")
        self._draw_panel_button(
            0.03, 0.128, 0.455, 0.023, "[i] Import JSON",
            self.import_design_dialog, active=False, accent="#2563EB", center=True, fontsize=7.1
        )
        self._draw_panel_button(
            0.515, 0.128, 0.455, 0.023, "[j] Save JSON",
            self.save_design_dialog, active=False, accent="#0284C7", center=True, fontsize=7.1
        )
        self._draw_panel_button(
            0.03, 0.100, 0.94, 0.023, "[k] Load Cheng '23 3-Unit Preset",
            self.load_cheng_preset, active=False, accent="#334155", fontsize=7.1
        )
        self._draw_panel_button(
            0.03, 0.072, 0.94, 0.023, "[w] Auto-Pattern Au Electrodes (Mode-Matched)",
            self.auto_pattern_electrodes, active=False, accent="#d97706", fontsize=7.0
        )
        self._draw_panel_button(
            0.03, 0.044, 0.455, 0.023, "[u] Undo",
            self._undo, active=False, accent="#475569", center=True, fontsize=7.1
        )
        self._draw_panel_button(
            0.515, 0.044, 0.455, 0.023, "[x] Clear All",
            self._clear_all, active=False, accent="#dc2626", center=True, fontsize=7.1
        )
        self._draw_panel_button(
            0.03, 0.008, 0.94, 0.028, "[Enter] SYNTHESIZE & GENERATE REPORT",
            self._synthesize, active=True, accent="#059669", center=True, fontsize=7.5
        )

    def _set_tool(self, mode: str):
        self.tool_mode = mode
        self.redraw()

    def _set_electrode_type(self, etype: str):
        self.cur_elec_type = etype
        self.tool_mode = "electrode"
        self.redraw()

    def _toggle_trench_mode(self):
        self.trench_mode = "carve" if self.trench_mode == "void" else "void"
        self.tool_mode = "trench"
        self.redraw()

    def _set_material(self, key: str):
        self.cur_mat = key
        self.tool_mode = "unit"
        self.redraw()

    def _set_topology(self, key: str):
        self.cur_topo = key
        self.tool_mode = "unit"
        self.redraw()

    def _toggle_phase(self):
        self.cur_phase = 180.0 if self.cur_phase == 0.0 else 0.0
        self.redraw()

    def _toggle_stress(self):
        self.include_stress = not self.include_stress
        self.redraw()

    def _toggle_cavity(self):
        self.shared_cavity = not self.shared_cavity
        self.redraw()

    def _cycle_cutline(self):
        self.y_cut = self._snap((self.y_cut + 0.5) % (self.die_size + 0.25))
        self.redraw()

    def _adjust_font(self, delta: float):
        self.report_font_scale = round(max(0.6, min(1.8, self.report_font_scale + delta)), 2)
        self.redraw()

    def auto_pattern_electrodes(self):
        """Auto-patterns paper-accurate Au-A / Au-B / Au-C electrodes onto all placed units."""
        if not self.units:
            print("Place at least one unit before auto-patterning Au electrodes.")
            return
        self._push_history()
        self.electrodes.clear()
        self.next_eid = 1
        margin = 0.08
        for u in self.units:
            ux1, ux2 = min(u.x1, u.x2), max(u.x1, u.x2)
            uy1, uy2 = min(u.y1, u.y2), max(u.y1, u.y2)
            dx, dy = ux2 - ux1, uy2 - uy1
            long_x = dx >= dy

            def _add_frac(fL1, fL2, fW1, fW2, etype):
                if long_x:
                    ex1, ex2 = ux1 + fL1 * dx, ux1 + fL2 * dx
                    ey1, ey2 = uy1 + fW1 * dy, uy1 + fW2 * dy
                else:
                    ex1, ex2 = ux1 + fW1 * dx, ux1 + fW2 * dx
                    ey1, ey2 = uy1 + fL1 * dy, uy1 + fL2 * dy
                self.electrodes.append(Electrode(self.next_eid, etype, ex1, ey1, ex2, ey2))
                self.next_eid += 1

            if u.topology == "b":
                # Bridge 1st mode: outer Au-A (+V), center Au-B (-V) (Cheng et al.)
                _add_frac(0.03, 0.22, margin, 1.0 - margin, "A")
                _add_frac(0.26, 0.74, margin, 1.0 - margin, "B")
                _add_frac(0.78, 0.97, margin, 1.0 - margin, "A")
            elif u.topology == "m":
                # Bridge 3rd mode: 5 alternating lobes Au-A / Au-B (Cheng et al.)
                lobes = [(0.02, 0.14, "A"), (0.17, 0.34, "B"), (0.37, 0.63, "A"), (0.66, 0.83, "B"), (0.86, 0.98, "A")]
                for a, b, et in lobes:
                    _add_frac(a, b, margin, 1.0 - margin, et)
            elif u.topology == "p":
                # Clamped plate (1,3) mode: outer thirds Au-A, center third Au-B (Cheng et al.)
                _add_frac(0.04, 0.28, 0.12, 0.88, "A")
                _add_frac(0.34, 0.66, 0.12, 0.88, "B")
                _add_frac(0.72, 0.96, 0.12, 0.88, "A")
            elif u.topology == "c":
                # Cantilever: Au-A near clamped root (65% coverage)
                _add_frac(0.02, 0.68, margin, 1.0 - margin, "A")
            elif u.topology == "r":
                # RFC Piston (Zheng et al.): outer perimeter Au-A, inner ring Au-B, center Au-C
                _add_frac(0.04, 0.96, 0.04, 0.96, "A")
                _add_frac(0.18, 0.82, 0.18, 0.82, "B")
                _add_frac(0.36, 0.64, 0.36, 0.64, "C")
            else:
                # Circular membrane (0,1) mode: inner Au-A + 4 outer-rim Au-B pads at r ≈ 0.707R
                _add_frac(0.22, 0.78, 0.22, 0.78, "A")
                _add_frac(0.03, 0.18, 0.22, 0.78, "B")
                _add_frac(0.82, 0.97, 0.22, 0.78, "B")
                _add_frac(0.22, 0.78, 0.03, 0.18, "B")
                _add_frac(0.22, 0.78, 0.82, 0.97, "B")
        print(f"Auto-patterned {len(self.electrodes)} mode-matched Au electrodes across {len(self.units)} unit(s).")
        self.redraw()

    def _synthesize(self):
        if not self.units:
            print("Place at least one unit (or press 'k' for preset) before synthesizing.")
            return
        print("\nSynthesizing MEMS speaker array...")
        sim = simulate_array(
            self.units, V_rms=self.V_rms,
            include_stress=self.include_stress,
            shared_back_cavity=self.shared_cavity,
            trenches=self.trenches,
            electrodes=self.electrodes,
        )
        generate_report_and_plots(
            sim, die_size_mm=self.die_size, y_cut_mm=self.y_cut,
            font_scale=self.report_font_scale
        )

    def redraw(self):
        # 1. Redraw 2D Chip Canvas
        self.ax.clear()
        self.ax.set_xlim(0, self.die_size)
        self.ax.set_ylim(0, self.die_size)
        self.ax.set_aspect("equal")
        self.ax.set_xticks(np.arange(0, self.die_size + 0.5, 0.5))
        self.ax.set_yticks(np.arange(0, self.die_size + 0.5, 0.5))
        self.ax.grid(True, linestyle=":", alpha=0.55)
        self.ax.set_xlabel("Chip X Coordinate [mm]", fontsize=8.5)
        self.ax.set_ylabel("Chip Y Coordinate [mm]", fontsize=8.5)

        if self.tool_mode == "unit":
            mode_banner = f"DRAG TO PLACE: {TOPOLOGIES[self.cur_topo]['short']} ({MATERIAL_STACKS[self.cur_mat].short_name}, {self.cur_phase:.0f}°)"
        elif self.tool_mode == "electrode":
            mode_banner = f"DRAG TO PLACE ELECTRODE: {ELECTRODE_TYPES[self.cur_elec_type]['name']}"
        elif self.tool_mode == "delete":
            mode_banner = "CLICK TO DELETE TOPMOST ELEMENT (Trench → Au Electrode → Unit)"
        else:
            mode_banner = f"DRAG TO {'ETCH VOID TRENCH' if self.trench_mode == 'void' else 'CARVE / REMOVE MATERIAL'}"

        self.ax.set_title(
            f"2D Chip Floorplan ({self.die_size:.0f}×{self.die_size:.0f} mm SOI Die)  —  {mode_banner}",
            fontsize=9.3, fontweight="bold", loc="left", pad=6
        )

        # Draw all placed units with instant resonant frequency & electrode coupling readout
        dummy_f = np.array([1000.0])
        for u in self.units:
            res = analyze_unit(u, dummy_f, self.V_rms, self.include_stress, 0.0, self.trenches, self.electrodes)
            x0, y0 = min(u.x1, u.x2), min(u.y1, u.y2)
            if u.topology == "o":
                patch = patches.Circle(
                    u.center_mm, 0.5 * min(u.dx_mm, u.dy_mm),
                    facecolor=res["stack"].color, alpha=0.42, edgecolor="black",
                    linewidth=1.7, hatch=TOPOLOGIES[u.topology]["hatch"], zorder=2
                )
            else:
                patch = patches.Rectangle(
                    (x0, y0), u.dx_mm, u.dy_mm,
                    facecolor=res["stack"].color, alpha=0.42, edgecolor="black",
                    linewidth=1.7, hatch=TOPOLOGIES[u.topology]["hatch"], zorder=2
                )
            self.ax.add_patch(patch)
            cx, cy = u.center_mm
            extra = []
            if res["has_custom_elec"]:
                extra.append(f"η={100*res['elec_modal_eff']:.0f}%")
            if res["cutout_area_mm2"] > 0.01:
                extra.append(f"-{res['cutout_area_mm2']:.1f}mm²")
            extra_str = ("\n" + " | ".join(extra)) if extra else ""
            self.ax.text(
                cx, cy,
                f"U{u.uid}: {TOPOLOGIES[u.topology]['short']} ({res['stack'].short_name})\n"
                f"{u.L*1e3:.2f}×{u.W*1e3:.2f}mm\n"
                f"f0={res['f_loaded']/1e3:.2f}kHz | {u.phase_deg:.0f}°{extra_str}",
                ha="center", va="center", fontsize=7.0, fontweight="bold", zorder=6,
                bbox=dict(boxstyle="round,pad=0.16", fc="white", alpha=0.84, ec="none")
            )

        # Draw placed Au electrodes on top of units
        for e in self.electrodes:
            et = ELECTRODE_TYPES[e.etype]
            self.ax.add_patch(patches.Rectangle(
                (e.xmin, e.ymin), e.dx_mm, e.dy_mm,
                facecolor=et["color"], alpha=0.72, edgecolor=et["edge"],
                linewidth=1.2, zorder=3
            ))
            if e.dx_mm >= 0.45 and e.dy_mm >= 0.35:
                self.ax.text(
                    e.center_mm[0], e.center_mm[1], et["short"],
                    ha="center", va="center", fontsize=6.4, fontweight="bold",
                    color="#0f172a", zorder=4
                )

        # Draw trenches / negative voids on top of units & electrodes
        for t in self.trenches:
            is_void = (t.mode == "void")
            self.ax.add_patch(patches.Rectangle(
                (t.xmin, t.ymin), t.dx_mm, t.dy_mm,
                facecolor="white", alpha=0.92,
                edgecolor="#dc2626" if is_void else "#ea580c",
                linestyle="--", linewidth=1.6,
                hatch="///" if is_void else "xxx", zorder=5
            ))
            self.ax.text(
                t.center_mm[0], t.center_mm[1],
                f"T{t.tid} {'VOID' if is_void else 'CUT'}\n{t.dx_mm:.2f}×{t.dy_mm:.2f}mm",
                ha="center", va="center", fontsize=6.8, fontweight="bold",
                color="#b91c1c" if is_void else "#c2410c", zorder=7,
                bbox=dict(boxstyle="round,pad=0.14", fc="white", alpha=0.88, ec="none")
            )

        # Draw horizontal cross-section cutline A - A'
        self.ax.axhline(self.y_cut, color="#0d9488", linestyle="-.", linewidth=1.3, alpha=0.9, zorder=7)
        self.ax.text(
            0.12, min(self.y_cut + 0.14, self.die_size - 0.25), "A",
            color="#0f766e", fontsize=8.5, fontweight="bold", zorder=7,
            bbox=dict(boxstyle="round,pad=0.1", fc="white", alpha=0.8, ec="none")
        )
        self.ax.text(
            self.die_size - 0.35, min(self.y_cut + 0.14, self.die_size - 0.25), "A'",
            color="#0f766e", fontsize=8.5, fontweight="bold", zorder=7,
            bbox=dict(boxstyle="round,pad=0.1", fc="white", alpha=0.8, ec="none")
        )

        # 2. Redraw Vertical Wafer Cross-Section (A - A')
        draw_vertical_cross_section(
            self.ax_cross, self.units, self.trenches,
            die_size_mm=self.die_size, y_cut_mm=self.y_cut,
            shared_cavity=self.shared_cavity, electrodes=self.electrodes
        )

        # 3. Redraw Right-Side Vertical Tool & Options Sidebar
        self._draw_sidebar()
        self.fig.canvas.draw_idle()

    def _delete_topmost_at(self, x: float, y: float) -> bool:
        """Deletes only the topmost element at (x, y) following visual Z-order: Trench -> Au Electrode -> Unit."""
        # 1. Topmost layer: Trenches / Voids
        for i in range(len(self.trenches) - 1, -1, -1):
            t = self.trenches[i]
            if t.xmin <= x <= t.xmax and t.ymin <= y <= t.ymax:
                self._push_history()
                removed = self.trenches.pop(i)
                print(f"Deleted trench T{removed.tid} ({removed.mode.upper()}).")
                self.redraw()
                return True

        # 2. Middle layer: Au Electrodes
        for i in range(len(self.electrodes) - 1, -1, -1):
            e = self.electrodes[i]
            if e.xmin <= x <= e.xmax and e.ymin <= y <= e.ymax:
                self._push_history()
                removed = self.electrodes.pop(i)
                print(f"Deleted electrode E{removed.eid} ({ELECTRODE_TYPES[removed.etype]['short']}).")
                self.redraw()
                return True

        # 3. Bottom layer: Speaker Units
        for i in range(len(self.units) - 1, -1, -1):
            u = self.units[i]
            hit = False
            if u.topology == "o":
                cx, cy = u.center_mm
                rad = 0.5 * min(u.dx_mm, u.dy_mm)
                hit = math.hypot(x - cx, y - cy) <= rad
            else:
                hit = (min(u.x1, u.x2) <= x <= max(u.x1, u.x2)) and (min(u.y1, u.y2) <= y <= max(u.y1, u.y2))
            if hit:
                self._push_history()
                removed = self.units.pop(i)
                print(f"Deleted unit U{removed.uid} ({TOPOLOGIES[removed.topology]['short']}).")
                self.redraw()
                return True

        return False

    def on_press(self, event):
        # Handle clicks on the right-side vertical toolbar
        if event.inaxes == self.ax_panel and event.button == 1 and event.xdata is not None and event.ydata is not None:
            for x1, y1, x2, y2, cb in self._panel_buttons:
                if x1 <= event.xdata <= x2 and y1 <= event.ydata <= y2:
                    cb()
                    return
            return

        if event.inaxes != self.ax or event.xdata is None or event.ydata is None:
            return

        # Right-click on 2D canvas moves the A-A' vertical cross-section cutline
        if event.button == 3:
            self.y_cut = self._snap(event.ydata)
            self.redraw()
            return

        if event.button == 1:
            if self.tool_mode == "delete":
                self._delete_topmost_at(event.xdata, event.ydata)
                return
            self.dragging = True
            self.start_xy = (self._snap(event.xdata), self._snap(event.ydata))

    def on_motion(self, event):
        if not self.dragging or event.inaxes != self.ax or event.xdata is None or event.ydata is None:
            return
        x1, y1 = self.start_xy
        x2, y2 = self._snap(event.xdata), self._snap(event.ydata)
        if self.preview_patch is not None:
            self.preview_patch.remove()
        if self.preview_text is not None:
            self.preview_text.remove()

        dx, dy = abs(x2 - x1), abs(y2 - y1)
        x0, y0 = min(x1, x2), min(y1, y2)

        if self.tool_mode == "trench":
            is_void = (self.trench_mode == "void")
            self.preview_patch = patches.Rectangle(
                (x0, y0), dx, dy, facecolor="white", alpha=0.75,
                edgecolor="#dc2626" if is_void else "#ea580c",
                linestyle="--", linewidth=1.8, hatch="///" if is_void else "xxx", zorder=7
            )
            self.ax.add_patch(self.preview_patch)
            label = f"{'VOID TRENCH' if is_void else 'CARVE CUT'}\n{dx:.2f}×{dy:.2f} mm"
            self.preview_text = self.ax.text(
                0.5 * (x1 + x2), 0.5 * (y1 + y2), label,
                ha="center", va="center", fontsize=8,
                color="#b91c1c" if is_void else "#c2410c", fontweight="bold", zorder=8
            )
        elif self.tool_mode == "electrode":
            et = ELECTRODE_TYPES[self.cur_elec_type]
            self.preview_patch = patches.Rectangle(
                (x0, y0), dx, dy, facecolor=et["color"], alpha=0.55,
                edgecolor=et["edge"], linestyle="--", linewidth=1.6, zorder=7
            )
            self.ax.add_patch(self.preview_patch)
            self.preview_text = self.ax.text(
                0.5 * (x1 + x2), 0.5 * (y1 + y2), f"{et['short']}\n{dx:.2f}×{dy:.2f} mm",
                ha="center", va="center", fontsize=8, color="#0f172a", fontweight="bold", zorder=8
            )
        else:
            color = MATERIAL_STACKS[self.cur_mat].color
            if self.cur_topo == "o":
                self.preview_patch = patches.Circle(
                    (0.5 * (x1 + x2), 0.5 * (y1 + y2)), 0.5 * min(dx, dy),
                    facecolor=color, alpha=0.25, edgecolor="red", linestyle="--", linewidth=1.5, zorder=7
                )
            else:
                self.preview_patch = patches.Rectangle(
                    (x0, y0), dx, dy, facecolor=color, alpha=0.25,
                    edgecolor="red", linestyle="--", linewidth=1.5, zorder=7
                )
            self.ax.add_patch(self.preview_patch)

            label = f"{dx:.2f}×{dy:.2f} mm"
            if dx >= 0.25 and dy >= 0.25:
                tmp_u = SpeakerUnit(0, self.cur_topo, self.cur_mat, x1, y1, x2, y2, self.cur_phase)
                tmp_r = analyze_unit(tmp_u, np.array([1000.0]), self.V_rms, self.include_stress, 0.0, self.trenches, self.electrodes)
                label += f"\nf0 ≈ {tmp_r['f_loaded']/1e3:.2f} kHz"
            self.preview_text = self.ax.text(
                0.5 * (x1 + x2), 0.5 * (y1 + y2), label,
                ha="center", va="center", fontsize=8, color="darkred", fontweight="bold", zorder=8
            )
        self.fig.canvas.draw_idle()

    def on_release(self, event):
        if not self.dragging:
            return
        self.dragging = False
        if self.preview_patch is not None:
            self.preview_patch.remove()
            self.preview_patch = None
        if self.preview_text is not None:
            self.preview_text.remove()
            self.preview_text = None

        if event.inaxes != self.ax or event.xdata is None or event.ydata is None:
            self.fig.canvas.draw_idle()
            return
        x1, y1 = self.start_xy
        x2, y2 = self._snap(event.xdata), self._snap(event.ydata)
        if abs(x2 - x1) < 0.25 or abs(y2 - y1) < 0.25:
            print("Region too small (< 0.25 mm). Drag a larger box.")
            self.fig.canvas.draw_idle()
            return

        self._push_history()
        if self.tool_mode == "trench":
            if self.trench_mode == "carve":
                new_units, new_uid, modified, needs_cut = carve_units_with_rect(
                    self.units, x1, y1, x2, y2, self.next_uid, min_dim_mm=self.snap
                )
                self.units = new_units
                self.next_uid = new_uid
                if needs_cut:
                    self.trenches.append(Trench(self.next_tid, x1, y1, x2, y2, mode="carve"))
                    self.next_tid += 1
                    print(f"Carved cutout T{self.next_tid - 1} ({abs(x2-x1):.2f}x{abs(y2-y1):.2f} mm).")
                elif modified:
                    print(f"Carved/trimmed existing material ({abs(x2-x1):.2f}x{abs(y2-y1):.2f} mm).")
                else:
                    # Dragged carve on empty wafer -> create a void trench so user gets visible feedback
                    self.trenches.append(Trench(self.next_tid, x1, y1, x2, y2, mode="void"))
                    self.next_tid += 1
                    print(f"No unit overlapped; placed void trench T{self.next_tid - 1}.")
            else:
                self.trenches.append(Trench(self.next_tid, x1, y1, x2, y2, mode="void"))
                self.next_tid += 1
                print(f"Placed etched void trench T{self.next_tid - 1} ({abs(x2-x1):.2f}x{abs(y2-y1):.2f} mm).")
        elif self.tool_mode == "electrode":
            self.electrodes.append(Electrode(self.next_eid, self.cur_elec_type, x1, y1, x2, y2))
            self.next_eid += 1
            print(f"Placed {ELECTRODE_TYPES[self.cur_elec_type]['name']} E{self.next_eid - 1} ({abs(x2-x1):.2f}x{abs(y2-y1):.2f} mm).")
        else:
            new_u = SpeakerUnit(
                uid=self.next_uid, topology=self.cur_topo, material=self.cur_mat,
                x1=x1, y1=y1, x2=x2, y2=y2, phase_deg=self.cur_phase
            )
            self.units.append(new_u)
            self.next_uid += 1
        self.redraw()

    @staticmethod
    def _pick_json_file(mode: str = "open") -> Optional[str]:
        """Opens a native OS file picker for importing or saving a design JSON."""
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk()
            root.withdraw()
            try:
                root.attributes("-topmost", True)
            except Exception:
                pass
            if mode == "save":
                path = filedialog.asksaveasfilename(
                    title="Save MEMS Array Design JSON",
                    defaultextension=".json",
                    initialfile="my_mems_design.json",
                    filetypes=[("MEMS Design JSON", "*.json"), ("All Files", "*.*")],
                )
            else:
                path = filedialog.askopenfilename(
                    title="Import MEMS Design or RL Checkpoint JSON",
                    filetypes=[("MEMS Design / Checkpoint JSON", "*.json"), ("All Files", "*.*")],
                )
            root.destroy()
            return path or None
        except Exception as exc:
            print(f"[File Dialog] Unavailable ({exc}). Pass path via CLI: python mems_speaker_designer.py <file.json>")
            return None

    def save_design_to_path(self, path: str) -> str:
        """Saves current canvas units, trenches, electrodes, and drive settings to JSON."""
        payload = {
            "units": [asdict(u) for u in self.units],
            "trenches": [asdict(t) for t in self.trenches],
            "electrodes": [asdict(e) for e in self.electrodes],
            "V_rms": float(self.V_rms),
            "shared_cavity": bool(self.shared_cavity),
            "include_stress": bool(self.include_stress),
            "y_cut": float(self.y_cut),
        }
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"[Saved Design] {len(self.units)} units, {len(self.electrodes)} electrodes, "
              f"{len(self.trenches)} trenches -> {path}")
        return path

    def load_design_from_path(self, path: str, push_history: bool = True) -> bool:
        """
        Loads a design from either a saved `*_layout.json` OR an RL `checkpoint.json`
        (automatically extracting `best_state` / `current_state` if present).
        """
        if not os.path.isfile(path):
            print(f"[Import Error] File not found: {path}")
            return False
        try:
            with open(path, "r", encoding="utf-8") as f:
                raw = json.load(f)
        except Exception as exc:
            print(f"[Import Error] Could not parse JSON ({path}): {exc}")
            return False

        # Auto-detect RL checkpoint.json vs standard layout JSON
        state = raw
        source_label = "layout"
        if "units" not in raw:
            if isinstance(raw.get("best_state"), dict) and "units" in raw["best_state"]:
                state = raw["best_state"]
                source_label = f"RL champion ({raw.get('model_id', 'checkpoint')})"
            elif isinstance(raw.get("current_state"), dict) and "units" in raw["current_state"]:
                state = raw["current_state"]
                source_label = f"RL state ({raw.get('model_id', 'checkpoint')})"
            else:
                print(f"[Import Error] JSON has no 'units' or 'best_state' field: {path}")
                return False

        if push_history:
            self._push_history()

        units: List[SpeakerUnit] = []
        for idx, ud in enumerate(state.get("units", []), start=1):
            units.append(SpeakerUnit(
                uid=int(ud.get("uid", idx)),
                topology=str(ud["topology"]),
                material=str(ud["material"]),
                x1=float(ud["x1"]),
                y1=float(ud["y1"]),
                x2=float(ud["x2"]),
                y2=float(ud["y2"]),
                phase_deg=float(ud.get("phase_deg", 0.0)),
                Q_factor=float(ud["Q_factor"]) if ud.get("Q_factor") is not None else None,
            ))

        trenches: List[Trench] = []
        for idx, td in enumerate(state.get("trenches", []), start=1):
            trenches.append(Trench(
                tid=int(td.get("tid", idx)),
                x1=float(td["x1"]),
                y1=float(td["y1"]),
                x2=float(td["x2"]),
                y2=float(td["y2"]),
                mode=str(td.get("mode", "void")),
            ))

        electrodes: List[Electrode] = []
        for idx, ed in enumerate(state.get("electrodes", []), start=1):
            electrodes.append(Electrode(
                eid=int(ed.get("eid", idx)),
                etype=str(ed.get("etype", "A")),
                x1=float(ed["x1"]),
                y1=float(ed["y1"]),
                x2=float(ed["x2"]),
                y2=float(ed["y2"]),
            ))

        self.units = units
        self.trenches = trenches
        self.electrodes = electrodes
        self.next_uid = max((u.uid for u in units), default=0) + 1
        self.next_tid = max((t.tid for t in trenches), default=0) + 1
        self.next_eid = max((e.eid for e in electrodes), default=0) + 1

        if "V_rms" in state:
            self.V_rms = float(state["V_rms"])
        if "shared_cavity" in state:
            self.shared_cavity = bool(state["shared_cavity"])
        if "include_stress" in state:
            self.include_stress = bool(state["include_stress"])
        if "y_cut" in state:
            self.y_cut = float(state["y_cut"])
        elif units:
            # Place cross-section cutline through the largest unit's vertical center
            main_u = max(units, key=lambda u: abs((u.x2 - u.x1) * (u.y2 - u.y1)))
            self.y_cut = self._snap(0.5 * (main_u.y1 + main_u.y2))

        print(f"[Imported {source_label}] {len(units)} units, {len(electrodes)} electrodes, "
              f"{len(trenches)} trenches (V_rms={self.V_rms:.2f}V) <- {path}")
        self.redraw()
        return True

    def import_design_dialog(self):
        path = self._pick_json_file(mode="open")
        if path:
            self.load_design_from_path(path, push_history=True)

    def save_design_dialog(self):
        path = self._pick_json_file(mode="save")
        if path:
            self.save_design_to_path(path)

    def load_cheng_preset(self):
        """Loads Cheng et al. (2023) 3-unit monolithic array: three 5.0 x 1.5 mm diaphragms."""
        self._push_history()
        self.units = [
            SpeakerUnit(1, "m", "1", 1.0, 1.5, 2.5, 6.5, phase_deg=0.0),   # Mid-freq bridge (3rd mode)
            SpeakerUnit(2, "p", "1", 3.0, 1.5, 4.5, 6.5, phase_deg=0.0),   # High-freq clamped plate
            SpeakerUnit(3, "b", "1", 5.0, 1.5, 6.5, 6.5, phase_deg=0.0),   # Low-freq bridge (1st mode)
        ]
        self.trenches = []
        self.electrodes = []
        self.next_uid = 4
        self.next_tid = 1
        self.next_eid = 1
        self.y_cut = 4.0
        print("Loaded Cheng et al. (2023) 3-unit reference array (5.0 x 1.5 mm each). Press [w] to auto-pattern Au electrodes.")
        self.redraw()

    def on_key(self, event):
        key = (event.key or "").lower()
        if key in MATERIAL_STACKS:
            self._set_material(key)
        elif key in TOPOLOGIES:
            self._set_topology(key)
        elif key == "n":
            self._set_tool("unit")
        elif key == "d":
            self._set_tool("delete")
        elif key == "a":
            self._set_tool("electrode")
        elif key == "q":
            order = ["A", "B", "C", "G"]
            self._set_electrode_type(order[(order.index(self.cur_elec_type) + 1) % len(order)])
        elif key == "t":
            self._set_tool("trench")
        elif key == "e":
            self._toggle_trench_mode()
        elif key == "f":
            self._toggle_phase()
        elif key == "s":
            self._toggle_stress()
        elif key == "v":
            self._toggle_cavity()
        elif key == "[":
            self.y_cut = self._snap(self.y_cut - self.snap)
            self.redraw()
        elif key == "]":
            self.y_cut = self._snap(self.y_cut + self.snap)
            self.redraw()
        elif key in ("+", "="):
            self._adjust_font(+0.1)
        elif key == "-":
            self._adjust_font(-0.1)
        elif key == "w":
            self.auto_pattern_electrodes()
        elif key in ("u", "backspace"):
            self._undo()
        elif key == "x":
            self._clear_all()
        elif key in ("i", "ctrl+o"):
            self.import_design_dialog()
        elif key in ("j", "ctrl+s"):
            self.save_design_dialog()
        elif key == "k":
            self.load_cheng_preset()
        elif key == "enter":
            self._synthesize()


# ==============================================================================
# 6. TEXT-INPUT MODE (OPTION 1 FALLBACK)
# ==============================================================================
def run_text_mode():
    print("\n=== MEMS SPEAKER ARRAY — TEXT COORDINATE BUILDER ===")
    print("Structures:", ", ".join(f"[{k}] {v['name']}" for k, v in TOPOLOGIES.items()))
    print("Materials :", ", ".join(f"[{k}] {v.short_name}" for k, v in MATERIAL_STACKS.items()))
    print("Type 'trench' to add a void/carve trench, 'preset' to load Cheng et al. (2023), or 'done' to synthesize.\n")

    units: List[SpeakerUnit] = []
    trenches: List[Trench] = []
    uid = 1
    tid = 1
    while True:
        cmd = input(f"Unit {uid} structure (c/b/m/p/o/r, 'trench', 'preset', or 'done'): ").strip().lower()
        if cmd == "done":
            break
        if cmd == "preset":
            units = [
                SpeakerUnit(1, "m", "1", 1.0, 1.5, 2.5, 6.5, 0.0),
                SpeakerUnit(2, "p", "1", 3.0, 1.5, 4.5, 6.5, 0.0),
                SpeakerUnit(3, "b", "1", 5.0, 1.5, 6.5, 6.5, 0.0),
            ]
            print("Loaded Cheng et al. 3-unit preset.")
            break
        if cmd == "trench":
            tmode = input("  Trench type ('void' or 'carve', default 'void'): ").strip().lower() or "void"
            if tmode not in ("void", "carve"):
                tmode = "void"
            try:
                x1, y1 = map(float, input("  Start corner x1,y1 [mm]: ").split(","))
                x2, y2 = map(float, input("  End corner   x2,y2 [mm]: ").split(","))
            except ValueError:
                print("Invalid numeric input; try again.")
                continue
            if tmode == "carve":
                units, uid, _, needs_cut = carve_units_with_rect(units, x1, y1, x2, y2, uid)
                if needs_cut:
                    trenches.append(Trench(tid, x1, y1, x2, y2, mode="carve"))
                    tid += 1
            else:
                trenches.append(Trench(tid, x1, y1, x2, y2, mode="void"))
                tid += 1
            continue
        if cmd not in TOPOLOGIES:
            print("Invalid structure key.")
            continue
        mat = input("  Material stack (1/2/3/4): ").strip()
        if mat not in MATERIAL_STACKS:
            print("Invalid material key.")
            continue
        try:
            x1, y1 = map(float, input("  Start corner x1,y1 [mm] (e.g. 1.0,1.5): ").split(","))
            x2, y2 = map(float, input("  End corner   x2,y2 [mm] (e.g. 2.5,6.5): ").split(","))
            phase = float(input("  Drive phase [deg] (0 or 180, default 0): ").strip() or "0")
        except ValueError:
            print("Invalid numeric input; try again.")
            continue
        units.append(SpeakerUnit(uid, cmd, mat, x1, y1, x2, y2, phase))
        uid += 1

    if not units:
        print("No units entered. Exiting.")
        return

    stress = input("Include residual stress? [Y/n]: ").strip().lower() != "n"
    shared = input("Use shared back cavity instead of independent chambers? [y/N]: ").strip().lower() == "y"
    v_rms = float(input("Drive voltage V_rms [default 3.5]: ").strip() or "3.5")
    font_scale = float(input("Report diagram font scale [default 1.0, range 0.6-1.8]: ").strip() or "1.0")

    sim = simulate_array(units, V_rms=v_rms, include_stress=stress, shared_back_cavity=shared, trenches=trenches)
    generate_report_and_plots(sim, die_size_mm=8.0, font_scale=font_scale)
    plt.show()


if __name__ == "__main__":
    if "--text" in sys.argv:
        run_text_mode()
    else:
        load_path = None
        for idx, arg in enumerate(sys.argv[1:], start=1):
            if arg == "--load" and idx + 1 < len(sys.argv):
                load_path = sys.argv[idx + 1]
                break
            elif not arg.startswith("-") and arg.lower().endswith(".json"):
                load_path = arg
                break
        InteractiveChipCanvas(die_size_mm=8.0, snap_mm=0.25, initial_layout_path=load_path)