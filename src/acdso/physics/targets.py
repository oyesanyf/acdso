"""MINERvA Detector Region Separation, Passive Nuclear Targets & CH Sideband Subtraction.

Implements the official MINERvA longitudinal Z-plane, hexagonal apothem, and
transverse sector/seam geometry separating:
- Downstream active CH scintillator tracker (``5980 <= vtx_z <= 8422`` mm,
  Modules 27-79, hexagonal apothem <= 850 mm).
- Upstream passive nuclear targets: Targets 1-5 (Fe, Pb, C composite planes
  with 25 mm transverse seam dead-zone buffers) and passive Water Target (H2O).
- Upstream (US) and downstream (DS) active CH plastic scintillator sidebands
  immediately adjacent to each passive target for background subtraction.
- MC ``reco_region x true_region`` and ``mc_targetZ`` bleed-through diagnostics.

Geometry definitions and constants are synchronized 1:1 with the native C++17
ROOT6/MAT harvester (``cpp/root6_minerva_harvester/minerva_multiplicity_harvester.cpp``)
and official MINERvA-101-Cross-Section (``CVUniverse.h`` / ``TargetUtils``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

# Official MINERvA constants (event/CVUniverse.h, runEventLoop.cpp, minerva_multiplicity_harvester.cpp)
MINERVA_APOTHEM_MM: float = 850.0
MINERVA_SEAM_BUFFER_MM: float = 25.0
MINERVA_TARGET125_SEAM_OFFSET_MM: float = 205.0
MINERVA_TRACKER_Z_MIN_MM: float = 5980.0
MINERVA_TRACKER_Z_MAX_MM: float = 8422.0
MINERVA_UPSTREAM_Z_MIN_MM: float = 4300.0

# Canonical region order matching C++ kRegionNames (with US/DS plastic sidebands split)
CANONICAL_DETECTOR_REGIONS: Tuple[str, ...] = (
    "Tracker_CH",
    "Target1_Fe",
    "Target1_Pb",
    "Target2_Fe",
    "Target2_Pb",
    "Target3_C",
    "Target3_Fe",
    "Target3_Pb",
    "WaterTarget_H2O",
    "Target4_Pb",
    "Target5_Fe",
    "Target5_Pb",
    "PlasticSideband_US",
    "PlasticSideband_DS",
    "OutOfFiducial",
)

# Standard MINERvA nucleus atomic numbers for mc_targetZ diagnostics
MINERVA_TARGET_Z_NAMES: Dict[int, str] = {
    1: "H",
    6: "C",
    8: "O",
    26: "Fe",
    82: "Pb",
}

_SQRT3_HALF: float = math.sqrt(3.0) * 0.5

# Disjoint US and DS active CH plastic sideband Z windows partitioning [4300, 5980) \ passive targets
_PLASTIC_SIDEBAND_US_WINDOWS: Tuple[Tuple[float, float], ...] = (
    (4300.0, 4450.0),   # Upstream of Target 1
    (4595.0, 4670.0),   # Upstream of Target 2 (midpoint of 4520..4670)
    (4815.0, 4890.0),   # Upstream of Target 3 (midpoint of 4740..4890)
    (5080.0, 5170.0),   # Upstream of Water Target (midpoint of 4990..5170)
    (5515.0, 5610.0),   # Upstream of Target 4 (midpoint of 5420..5610)
    (5712.5, 5745.0),   # Upstream of Target 5 (midpoint of 5680..5745)
)

_PLASTIC_SIDEBAND_DS_WINDOWS: Tuple[Tuple[float, float], ...] = (
    (4520.0, 4595.0),   # Downstream of Target 1
    (4740.0, 4815.0),   # Downstream of Target 2
    (4990.0, 5080.0),   # Downstream of Target 3 (midpoint of 4990..5170)
    (5420.0, 5515.0),   # Downstream of Water Target
    (5680.0, 5712.5),   # Downstream of Target 4
    (5815.0, 5980.0),   # Downstream of Target 5
)


@dataclass(frozen=True)
class TargetRegion:
    """Immutable specification of a MINERvA detector or passive nuclear-target region."""

    name: str
    z_min_mm: float
    z_max_mm: float
    apothem_mm: float = MINERVA_APOTHEM_MM
    material: str = "CH"
    target_z: Optional[int] = None
    allowed_target_zs: Tuple[int, ...] = ()
    x_min_mm: Optional[float] = None
    x_max_mm: Optional[float] = None
    y_min_mm: Optional[float] = None
    y_max_mm: Optional[float] = None
    sector_rule: str = "full"
    seam_buffer_mm: float = MINERVA_SEAM_BUFFER_MM
    seam_offset_mm: float = 0.0
    us_sideband_z_bounds: Optional[Tuple[float, float]] = None
    ds_sideband_z_bounds: Optional[Tuple[float, float]] = None
    subregions: Tuple[str, ...] = ()
    canonical_cpp_name: str = ""
    description: str = ""

    @property
    def is_composite(self) -> bool:
        return len(self.subregions) > 0

    @property
    def is_passive_target(self) -> bool:
        return self.name.startswith("target_") or self.name == "water_target"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "z_min_mm": float(self.z_min_mm),
            "z_max_mm": float(self.z_max_mm),
            "apothem_mm": float(self.apothem_mm),
            "material": self.material,
            "target_z": int(self.target_z) if self.target_z is not None else None,
            "allowed_target_zs": [int(z) for z in self.allowed_target_zs],
            "x_min_mm": float(self.x_min_mm) if self.x_min_mm is not None else None,
            "x_max_mm": float(self.x_max_mm) if self.x_max_mm is not None else None,
            "y_min_mm": float(self.y_min_mm) if self.y_min_mm is not None else None,
            "y_max_mm": float(self.y_max_mm) if self.y_max_mm is not None else None,
            "sector_rule": self.sector_rule,
            "seam_buffer_mm": float(self.seam_buffer_mm),
            "seam_offset_mm": float(self.seam_offset_mm),
            "us_sideband_z_bounds": (
                [float(self.us_sideband_z_bounds[0]), float(self.us_sideband_z_bounds[1])]
                if self.us_sideband_z_bounds is not None
                else None
            ),
            "ds_sideband_z_bounds": (
                [float(self.ds_sideband_z_bounds[0]), float(self.ds_sideband_z_bounds[1])]
                if self.ds_sideband_z_bounds is not None
                else None
            ),
            "subregions": list(self.subregions),
            "canonical_cpp_name": self.canonical_cpp_name,
            "description": self.description,
        }


MINERVA_TARGET_REGIONS: Dict[str, TargetRegion] = {
    "tracker_ch": TargetRegion(
        name="tracker_ch",
        z_min_mm=MINERVA_TRACKER_Z_MIN_MM,
        z_max_mm=MINERVA_TRACKER_Z_MAX_MM,
        apothem_mm=MINERVA_APOTHEM_MM,
        material="CH",
        target_z=6,
        allowed_target_zs=(1, 6),
        sector_rule="full",
        seam_buffer_mm=0.0,
        canonical_cpp_name="Tracker_CH",
        description="Downstream active CH scintillator tracker (Modules 27-79)",
    ),
    "target_1": TargetRegion(
        name="target_1",
        z_min_mm=4450.0,
        z_max_mm=4520.0,
        apothem_mm=MINERVA_APOTHEM_MM,
        material="Fe/Pb",
        target_z=None,
        allowed_target_zs=(26, 82),
        sector_rule="composite_u150_seam",
        seam_buffer_mm=MINERVA_SEAM_BUFFER_MM,
        seam_offset_mm=MINERVA_TARGET125_SEAM_OFFSET_MM,
        us_sideband_z_bounds=(4300.0, 4450.0),
        ds_sideband_z_bounds=(4520.0, 4595.0),
        subregions=("target_1_fe", "target_1_pb"),
        canonical_cpp_name="Target1",
        description="Upstream passive Target 1 (~4481 mm): Fe/Pb split along -sqrt(3)/2*x + 0.5*y = 205 mm",
    ),
    "target_1_fe": TargetRegion(
        name="target_1_fe",
        z_min_mm=4450.0,
        z_max_mm=4520.0,
        apothem_mm=MINERVA_APOTHEM_MM,
        material="Fe",
        target_z=26,
        allowed_target_zs=(26,),
        sector_rule="u150_le",
        seam_buffer_mm=MINERVA_SEAM_BUFFER_MM,
        seam_offset_mm=MINERVA_TARGET125_SEAM_OFFSET_MM,
        us_sideband_z_bounds=(4300.0, 4450.0),
        ds_sideband_z_bounds=(4520.0, 4595.0),
        canonical_cpp_name="Target1_Fe",
        description="Target 1 Iron (Fe, -sqrt(3)/2*x + 0.5*y <= 180 mm)",
    ),
    "target_1_pb": TargetRegion(
        name="target_1_pb",
        z_min_mm=4450.0,
        z_max_mm=4520.0,
        apothem_mm=MINERVA_APOTHEM_MM,
        material="Pb",
        target_z=82,
        allowed_target_zs=(82,),
        sector_rule="u150_ge",
        seam_buffer_mm=MINERVA_SEAM_BUFFER_MM,
        seam_offset_mm=MINERVA_TARGET125_SEAM_OFFSET_MM,
        us_sideband_z_bounds=(4300.0, 4450.0),
        ds_sideband_z_bounds=(4520.0, 4595.0),
        canonical_cpp_name="Target1_Pb",
        description="Target 1 Lead (Pb, -sqrt(3)/2*x + 0.5*y >= 230 mm)",
    ),
    "target_2": TargetRegion(
        name="target_2",
        z_min_mm=4670.0,
        z_max_mm=4740.0,
        apothem_mm=MINERVA_APOTHEM_MM,
        material="Fe/Pb",
        target_z=None,
        allowed_target_zs=(26, 82),
        sector_rule="composite_u30_seam",
        seam_buffer_mm=MINERVA_SEAM_BUFFER_MM,
        seam_offset_mm=MINERVA_TARGET125_SEAM_OFFSET_MM,
        us_sideband_z_bounds=(4595.0, 4670.0),
        ds_sideband_z_bounds=(4740.0, 4815.0),
        subregions=("target_2_fe", "target_2_pb"),
        canonical_cpp_name="Target2",
        description="Upstream passive Target 2 (~4702 mm): Fe/Pb split along +sqrt(3)/2*x + 0.5*y = 205 mm",
    ),
    "target_2_fe": TargetRegion(
        name="target_2_fe",
        z_min_mm=4670.0,
        z_max_mm=4740.0,
        apothem_mm=MINERVA_APOTHEM_MM,
        material="Fe",
        target_z=26,
        allowed_target_zs=(26,),
        sector_rule="u30_le",
        seam_buffer_mm=MINERVA_SEAM_BUFFER_MM,
        seam_offset_mm=MINERVA_TARGET125_SEAM_OFFSET_MM,
        us_sideband_z_bounds=(4595.0, 4670.0),
        ds_sideband_z_bounds=(4740.0, 4815.0),
        canonical_cpp_name="Target2_Fe",
        description="Target 2 Iron (Fe, +sqrt(3)/2*x + 0.5*y <= 180 mm)",
    ),
    "target_2_pb": TargetRegion(
        name="target_2_pb",
        z_min_mm=4670.0,
        z_max_mm=4740.0,
        apothem_mm=MINERVA_APOTHEM_MM,
        material="Pb",
        target_z=82,
        allowed_target_zs=(82,),
        sector_rule="u30_ge",
        seam_buffer_mm=MINERVA_SEAM_BUFFER_MM,
        seam_offset_mm=MINERVA_TARGET125_SEAM_OFFSET_MM,
        us_sideband_z_bounds=(4595.0, 4670.0),
        ds_sideband_z_bounds=(4740.0, 4815.0),
        canonical_cpp_name="Target2_Pb",
        description="Target 2 Lead (Pb, +sqrt(3)/2*x + 0.5*y >= 230 mm)",
    ),
    "target_3": TargetRegion(
        name="target_3",
        z_min_mm=4890.0,
        z_max_mm=4990.0,
        apothem_mm=MINERVA_APOTHEM_MM,
        material="C/Fe/Pb",
        target_z=None,
        allowed_target_zs=(6, 26, 82),
        sector_rule="composite_t3_3sector",
        seam_buffer_mm=MINERVA_SEAM_BUFFER_MM,
        us_sideband_z_bounds=(4815.0, 4890.0),
        ds_sideband_z_bounds=(4990.0, 5080.0),
        subregions=("target_3_c", "target_3_fe", "target_3_pb"),
        canonical_cpp_name="Target3",
        description="Upstream passive Target 3 (4890..4990 mm): 1/2 C (u60>=25), 1/3 Fe (u60<=-25,x<=-25), 1/6 Pb (u60<=-25,x>=25)",
    ),
    "target_3_c": TargetRegion(
        name="target_3_c",
        z_min_mm=4890.0,
        z_max_mm=4990.0,
        apothem_mm=MINERVA_APOTHEM_MM,
        material="C",
        target_z=6,
        allowed_target_zs=(6,),
        sector_rule="u60_ge",
        seam_buffer_mm=MINERVA_SEAM_BUFFER_MM,
        us_sideband_z_bounds=(4815.0, 4890.0),
        ds_sideband_z_bounds=(4990.0, 5080.0),
        canonical_cpp_name="Target3_C",
        description="Target 3 Carbon (C, 0.5*x + sqrt(3)/2*y >= +25 mm, 4890..4990 mm)",
    ),
    "target_3_fe": TargetRegion(
        name="target_3_fe",
        z_min_mm=4890.0,
        z_max_mm=4990.0,
        apothem_mm=MINERVA_APOTHEM_MM,
        material="Fe",
        target_z=26,
        allowed_target_zs=(26,),
        x_max_mm=-MINERVA_SEAM_BUFFER_MM,
        sector_rule="u60_le_x_neg",
        seam_buffer_mm=MINERVA_SEAM_BUFFER_MM,
        us_sideband_z_bounds=(4815.0, 4890.0),
        ds_sideband_z_bounds=(4990.0, 5080.0),
        canonical_cpp_name="Target3_Fe",
        description="Target 3 Iron (Fe, 0.5*x + sqrt(3)/2*y <= -25 mm and x <= -25 mm, 4890..4990 mm)",
    ),
    "target_3_pb": TargetRegion(
        name="target_3_pb",
        z_min_mm=4890.0,
        z_max_mm=4990.0,
        apothem_mm=MINERVA_APOTHEM_MM,
        material="Pb",
        target_z=82,
        allowed_target_zs=(82,),
        x_min_mm=MINERVA_SEAM_BUFFER_MM,
        sector_rule="u60_le_x_pos",
        seam_buffer_mm=MINERVA_SEAM_BUFFER_MM,
        us_sideband_z_bounds=(4815.0, 4890.0),
        ds_sideband_z_bounds=(4990.0, 5080.0),
        canonical_cpp_name="Target3_Pb",
        description="Target 3 Lead (Pb, 0.5*x + sqrt(3)/2*y <= -25 mm and x >= +25 mm, 4890..4990 mm)",
    ),
    "water_target": TargetRegion(
        name="water_target",
        z_min_mm=5170.0,
        z_max_mm=5420.0,
        apothem_mm=MINERVA_APOTHEM_MM,
        material="H2O",
        target_z=8,
        allowed_target_zs=(1, 8),
        sector_rule="full",
        seam_buffer_mm=0.0,
        us_sideband_z_bounds=(5080.0, 5170.0),
        ds_sideband_z_bounds=(5420.0, 5515.0),
        canonical_cpp_name="WaterTarget_H2O",
        description="Upstream passive Water Target (H2O, 5170..5420 mm)",
    ),
    "target_4": TargetRegion(
        name="target_4",
        z_min_mm=5610.0,
        z_max_mm=5680.0,
        apothem_mm=MINERVA_APOTHEM_MM,
        material="Pb",
        target_z=82,
        allowed_target_zs=(82,),
        sector_rule="full",
        seam_buffer_mm=0.0,
        us_sideband_z_bounds=(5515.0, 5610.0),
        ds_sideband_z_bounds=(5680.0, 5712.5),
        canonical_cpp_name="Target4_Pb",
        description="Upstream passive Target 4 (~5645 mm, full-plane Pb)",
    ),
    "target_4_pb": TargetRegion(
        name="target_4_pb",
        z_min_mm=5610.0,
        z_max_mm=5680.0,
        apothem_mm=MINERVA_APOTHEM_MM,
        material="Pb",
        target_z=82,
        allowed_target_zs=(82,),
        sector_rule="full",
        seam_buffer_mm=0.0,
        us_sideband_z_bounds=(5515.0, 5610.0),
        ds_sideband_z_bounds=(5680.0, 5712.5),
        canonical_cpp_name="Target4_Pb",
        description="Upstream passive Target 4 (~5645 mm, full-plane Pb)",
    ),
    "target_5": TargetRegion(
        name="target_5",
        z_min_mm=5745.0,
        z_max_mm=5815.0,
        apothem_mm=MINERVA_APOTHEM_MM,
        material="Fe/Pb",
        target_z=None,
        allowed_target_zs=(26, 82),
        sector_rule="composite_u150_seam",
        seam_buffer_mm=MINERVA_SEAM_BUFFER_MM,
        seam_offset_mm=MINERVA_TARGET125_SEAM_OFFSET_MM,
        us_sideband_z_bounds=(5712.5, 5745.0),
        ds_sideband_z_bounds=(5815.0, 5980.0),
        subregions=("target_5_fe", "target_5_pb"),
        canonical_cpp_name="Target5",
        description="Upstream passive Target 5 (~5778 mm): Fe/Pb split along -sqrt(3)/2*x + 0.5*y = 205 mm",
    ),
    "target_5_fe": TargetRegion(
        name="target_5_fe",
        z_min_mm=5745.0,
        z_max_mm=5815.0,
        apothem_mm=MINERVA_APOTHEM_MM,
        material="Fe",
        target_z=26,
        allowed_target_zs=(26,),
        sector_rule="u150_le",
        seam_buffer_mm=MINERVA_SEAM_BUFFER_MM,
        seam_offset_mm=MINERVA_TARGET125_SEAM_OFFSET_MM,
        us_sideband_z_bounds=(5712.5, 5745.0),
        ds_sideband_z_bounds=(5815.0, 5980.0),
        canonical_cpp_name="Target5_Fe",
        description="Target 5 Iron (Fe, -sqrt(3)/2*x + 0.5*y <= 180 mm)",
    ),
    "target_5_pb": TargetRegion(
        name="target_5_pb",
        z_min_mm=5745.0,
        z_max_mm=5815.0,
        apothem_mm=MINERVA_APOTHEM_MM,
        material="Pb",
        target_z=82,
        allowed_target_zs=(82,),
        sector_rule="u150_ge",
        seam_buffer_mm=MINERVA_SEAM_BUFFER_MM,
        seam_offset_mm=MINERVA_TARGET125_SEAM_OFFSET_MM,
        us_sideband_z_bounds=(5712.5, 5745.0),
        ds_sideband_z_bounds=(5815.0, 5980.0),
        canonical_cpp_name="Target5_Pb",
        description="Target 5 Lead (Pb, -sqrt(3)/2*x + 0.5*y >= 230 mm)",
    ),
    "plastic_sideband_us": TargetRegion(
        name="plastic_sideband_us",
        z_min_mm=MINERVA_UPSTREAM_Z_MIN_MM,
        z_max_mm=5745.0,
        apothem_mm=MINERVA_APOTHEM_MM,
        material="CH",
        target_z=6,
        allowed_target_zs=(1, 6),
        sector_rule="sideband_us",
        seam_buffer_mm=0.0,
        canonical_cpp_name="PlasticSideband_US",
        description="Upstream active CH scintillator sidebands immediately preceding Targets 1-5 and Water",
    ),
    "plastic_sideband_ds": TargetRegion(
        name="plastic_sideband_ds",
        z_min_mm=4520.0,
        z_max_mm=MINERVA_TRACKER_Z_MIN_MM,
        apothem_mm=MINERVA_APOTHEM_MM,
        material="CH",
        target_z=6,
        allowed_target_zs=(1, 6),
        sector_rule="sideband_ds",
        seam_buffer_mm=0.0,
        canonical_cpp_name="PlasticSideband_DS",
        description="Downstream active CH scintillator sidebands immediately following Targets 1-5 and Water",
    ),
}

_REGION_ALIASES: Dict[str, str] = {
    **{k.lower(): k for k in MINERVA_TARGET_REGIONS},
    **{
        reg.canonical_cpp_name.lower(): k
        for k, reg in MINERVA_TARGET_REGIONS.items()
        if reg.canonical_cpp_name
    },
    "water": "water_target",
    "watertarget": "water_target",
    "h2o": "water_target",
    "tracker": "tracker_ch",
    "ch": "tracker_ch",
}

_CANONICAL_TO_SPEC_KEY: Dict[str, str] = {
    "Tracker_CH": "tracker_ch",
    "Target1_Fe": "target_1_fe",
    "Target1_Pb": "target_1_pb",
    "Target2_Fe": "target_2_fe",
    "Target2_Pb": "target_2_pb",
    "Target3_C": "target_3_c",
    "Target3_Fe": "target_3_fe",
    "Target3_Pb": "target_3_pb",
    "WaterTarget_H2O": "water_target",
    "Target4_Pb": "target_4_pb",
    "Target5_Fe": "target_5_fe",
    "Target5_Pb": "target_5_pb",
    "PlasticSideband_US": "plastic_sideband_us",
    "PlasticSideband_DS": "plastic_sideband_ds",
}


def resolve_target_region(region: Union[str, TargetRegion]) -> TargetRegion:
    """Resolve a region name, C++ canonical name, or ``TargetRegion`` instance."""
    if isinstance(region, TargetRegion):
        return region
    key = str(region).strip().lower()
    if key in _REGION_ALIASES:
        return MINERVA_TARGET_REGIONS[_REGION_ALIASES[key]]
    raise KeyError(
        f"Unknown MINERvA target region {region!r}. "
        f"Valid regions: {sorted(MINERVA_TARGET_REGIONS.keys())}"
    )


def compute_hexagonal_apothem(
    vx: Union[float, Sequence[float], np.ndarray[Any, Any]],
    vy: Union[float, Sequence[float], np.ndarray[Any, Any]],
) -> np.ndarray[Any, Any]:
    """Compute MINERvA hexagonal apothem distance in mm.

    Uses the exact official MINERvA formula:
    ``max(|x|, |0.5*x + (sqrt(3)/2)*y|, |0.5*x - (sqrt(3)/2)*y|)``
    matching ``MINERvA-101-Cross-Section``, ``cli_runner.py``, and
    ``minerva_multiplicity_harvester.cpp``.
    """
    x_arr = np.asarray(vx, dtype=np.float64)
    y_arr = np.asarray(vy, dtype=np.float64)
    d0 = np.abs(x_arr)
    d1 = np.abs(0.5 * x_arr + _SQRT3_HALF * y_arr)
    d2 = np.abs(0.5 * x_arr - _SQRT3_HALF * y_arr)
    return np.asarray(np.maximum(d0, np.maximum(d1, d2)), dtype=np.float64)


def _transverse_sector_mask(
    x_arr: np.ndarray[Any, Any],
    y_arr: np.ndarray[Any, Any],
    spec: TargetRegion,
    seam_mm: float,
) -> np.ndarray[Any, Any]:
    rule = spec.sector_rule
    offset = float(spec.seam_offset_mm)
    if rule in ("full", "sideband_us", "sideband_ds"):
        return np.ones(x_arr.shape, dtype=bool)
    if rule == "u150_le":
        u150 = -_SQRT3_HALF * x_arr + 0.5 * y_arr
        return np.asarray(u150 <= (offset - seam_mm), dtype=bool)
    if rule == "u150_ge":
        u150 = -_SQRT3_HALF * x_arr + 0.5 * y_arr
        return np.asarray(u150 >= (offset + seam_mm), dtype=bool)
    if rule == "composite_u150_seam":
        u150 = -_SQRT3_HALF * x_arr + 0.5 * y_arr
        return np.asarray(np.abs(u150 - offset) >= seam_mm, dtype=bool)
    if rule == "u30_le":
        u30 = _SQRT3_HALF * x_arr + 0.5 * y_arr
        return np.asarray(u30 <= (offset - seam_mm), dtype=bool)
    if rule == "u30_ge":
        u30 = _SQRT3_HALF * x_arr + 0.5 * y_arr
        return np.asarray(u30 >= (offset + seam_mm), dtype=bool)
    if rule == "composite_u30_seam":
        u30 = _SQRT3_HALF * x_arr + 0.5 * y_arr
        return np.asarray(np.abs(u30 - offset) >= seam_mm, dtype=bool)
    if rule == "u60_ge":
        u60 = 0.5 * x_arr + _SQRT3_HALF * y_arr
        return np.asarray(u60 >= seam_mm, dtype=bool)
    if rule == "u60_le_x_neg":
        u60 = 0.5 * x_arr + _SQRT3_HALF * y_arr
        return np.asarray((u60 <= -seam_mm) & (x_arr <= -seam_mm), dtype=bool)
    if rule == "u60_le_x_pos":
        u60 = 0.5 * x_arr + _SQRT3_HALF * y_arr
        return np.asarray((u60 <= -seam_mm) & (x_arr >= seam_mm), dtype=bool)
    if rule == "composite_t3_3sector":
        u60 = 0.5 * x_arr + _SQRT3_HALF * y_arr
        return np.asarray((u60 >= seam_mm) | ((u60 <= -seam_mm) & (np.abs(x_arr) >= seam_mm)), dtype=bool)
    if rule == "x_pos":
        return np.asarray(x_arr >= seam_mm, dtype=bool)
    if rule == "x_neg":
        return np.asarray(x_arr <= -seam_mm, dtype=bool)
    if rule == "x_neg_y_pos":
        return np.asarray((x_arr <= -seam_mm) & (y_arr >= seam_mm), dtype=bool)
    if rule == "x_neg_y_neg":
        return np.asarray((x_arr <= -seam_mm) & (y_arr <= -seam_mm), dtype=bool)
    if rule == "composite_x_seam":
        return np.asarray(np.abs(x_arr) >= seam_mm, dtype=bool)
    if rule == "composite_3_sector":
        in_c = x_arr >= seam_mm
        in_fe_pb = (x_arr <= -seam_mm) & (np.abs(y_arr) >= seam_mm)
        return np.asarray(in_c | in_fe_pb, dtype=bool)
    raise ValueError(f"Unsupported TargetRegion.sector_rule {rule!r} for {spec.name!r}.")


def _prepare_xyz_arrays(
    vx: Union[Sequence[float], np.ndarray[Any, Any]],
    vy: Union[Sequence[float], np.ndarray[Any, Any]],
    vz: Union[Sequence[float], np.ndarray[Any, Any]],
) -> Tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    x_arr = np.asarray(vx, dtype=np.float64).ravel()
    y_arr = np.asarray(vy, dtype=np.float64).ravel()
    z_arr = np.asarray(vz, dtype=np.float64).ravel()
    if not (x_arr.size == y_arr.size == z_arr.size):
        raise ValueError(
            f"vx ({x_arr.size}), vy ({y_arr.size}), and vz ({z_arr.size}) lengths must match."
        )
    return x_arr, y_arr, z_arr


def target_region_mask(
    vx: Union[Sequence[float], np.ndarray[Any, Any]],
    vy: Union[Sequence[float], np.ndarray[Any, Any]],
    vz: Union[Sequence[float], np.ndarray[Any, Any]],
    region: Union[str, TargetRegion],
    *,
    apothem_mm: Optional[float] = None,
    seam_buffer_mm: Optional[float] = None,
) -> np.ndarray[Any, Any]:
    """Return vectorized boolean mask selecting vertices inside ``region``.

    Enforces finite coordinates, hexagonal apothem ``<= apothem_mm`` (850.0 mm
    by default), longitudinal ``z_min_mm <= vz <= z_max_mm`` bounds (or the
    disjoint US/DS sideband Z windows), and transverse sector + 25 mm seam
    buffer cuts for composite passive targets.
    """
    x_arr, y_arr, z_arr = _prepare_xyz_arrays(vx, vy, vz)
    if x_arr.size == 0:
        return np.zeros(0, dtype=bool)

    if isinstance(region, str) and region.strip().lower() == "plasticsideband_us_ds":
        return np.asarray(
            target_region_mask(
                x_arr, y_arr, z_arr, "plastic_sideband_us", apothem_mm=apothem_mm, seam_buffer_mm=seam_buffer_mm
            )
            | target_region_mask(
                x_arr, y_arr, z_arr, "plastic_sideband_ds", apothem_mm=apothem_mm, seam_buffer_mm=seam_buffer_mm
            ),
            dtype=bool,
        )

    spec = resolve_target_region(region)
    eff_ap = float(spec.apothem_mm if apothem_mm is None else apothem_mm)
    eff_seam = float(spec.seam_buffer_mm if seam_buffer_mm is None else seam_buffer_mm)

    finite = np.isfinite(x_arr) & np.isfinite(y_arr) & np.isfinite(z_arr)
    ap = compute_hexagonal_apothem(
        np.where(finite, x_arr, 0.0),
        np.where(finite, y_arr, 0.0),
    )
    in_ap = finite & (ap <= eff_ap)

    if spec.sector_rule == "sideband_us":
        in_z = np.zeros(x_arr.shape, dtype=bool)
        for z_lo, z_hi in _PLASTIC_SIDEBAND_US_WINDOWS:
            in_z = in_z | ((z_arr >= z_lo) & (z_arr < z_hi))
        return np.asarray(in_ap & in_z, dtype=bool)

    if spec.sector_rule == "sideband_ds":
        in_z = np.zeros(x_arr.shape, dtype=bool)
        for z_lo, z_hi in _PLASTIC_SIDEBAND_DS_WINDOWS:
            in_z = in_z | ((z_arr > z_lo) & (z_arr < z_hi))
        return np.asarray(in_ap & in_z, dtype=bool)

    in_z = (z_arr >= spec.z_min_mm) & (z_arr <= spec.z_max_mm)
    in_sector = _transverse_sector_mask(x_arr, y_arr, spec, eff_seam)
    return np.asarray(in_ap & in_z & in_sector, dtype=bool)


def plastic_sideband_masks(
    vx: Union[Sequence[float], np.ndarray[Any, Any]],
    vy: Union[Sequence[float], np.ndarray[Any, Any]],
    vz: Union[Sequence[float], np.ndarray[Any, Any]],
    region: Union[str, TargetRegion],
    *,
    apothem_mm: Optional[float] = None,
    seam_buffer_mm: Optional[float] = None,
    apply_transverse_sector: bool = True,
) -> Tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Return ``(us_mask, ds_mask)`` for active CH scintillator sidebands flanking ``region``.

    For each passive target (``target_1``..``target_5``, their material subregions,
    or ``water_target``), selects events in the immediately adjacent upstream (US)
    and downstream (DS) active CH planes within the 850 mm hexagonal apothem.
    When ``apply_transverse_sector=True`` (default), the passive target's transverse
    sector + 25 mm seam cut is also applied to the sideband masks so acceptance and
    MINOS matching geometry match the target foil.
    """
    x_arr, y_arr, z_arr = _prepare_xyz_arrays(vx, vy, vz)
    spec = resolve_target_region(region)
    if spec.us_sideband_z_bounds is None or spec.ds_sideband_z_bounds is None:
        raise ValueError(
            f"Region {spec.name!r} does not define upstream/downstream CH plastic sideband bounds."
        )
    if x_arr.size == 0:
        empty = np.zeros(0, dtype=bool)
        return empty, empty.copy()

    eff_ap = float(spec.apothem_mm if apothem_mm is None else apothem_mm)
    eff_seam = float(spec.seam_buffer_mm if seam_buffer_mm is None else seam_buffer_mm)

    finite = np.isfinite(x_arr) & np.isfinite(y_arr) & np.isfinite(z_arr)
    ap = compute_hexagonal_apothem(
        np.where(finite, x_arr, 0.0),
        np.where(finite, y_arr, 0.0),
    )
    base = finite & (ap <= eff_ap)
    if apply_transverse_sector:
        base = base & _transverse_sector_mask(x_arr, y_arr, spec, eff_seam)

    us_lo, us_hi = spec.us_sideband_z_bounds
    ds_lo, ds_hi = spec.ds_sideband_z_bounds
    us_mask = np.asarray(base & (z_arr >= us_lo) & (z_arr < us_hi), dtype=bool)
    ds_mask = np.asarray(base & (z_arr > ds_lo) & (z_arr < ds_hi), dtype=bool)
    return us_mask, ds_mask


def subtract_plastic_sideband(
    target_counts: Union[float, Sequence[float], np.ndarray[Any, Any]],
    us_sideband_counts: Union[float, Sequence[float], np.ndarray[Any, Any]],
    ds_sideband_counts: Union[float, Sequence[float], np.ndarray[Any, Any]],
    *,
    us_scale: float = 0.5,
    ds_scale: float = 0.5,
    us_scale_err: float = 0.0,
    ds_scale_err: float = 0.0,
    target_sumw2: Optional[Union[float, Sequence[float], np.ndarray[Any, Any]]] = None,
    us_sumw2: Optional[Union[float, Sequence[float], np.ndarray[Any, Any]]] = None,
    ds_sumw2: Optional[Union[float, Sequence[float], np.ndarray[Any, Any]]] = None,
    region_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Subtract upstream/downstream CH plastic sideband background from passive target yields.

    Computes ``N_net = N_target - (alpha_US * N_US + alpha_DS * N_DS)`` with
    exact quadrature propagation of statistical variance (``sumw2`` or Poisson)
    and sideband-scale uncertainty (``(N_US * sigma_alpha_US)^2 + (N_DS * sigma_alpha_DS)^2``).
    """
    t_arr = np.atleast_1d(np.asarray(target_counts, dtype=np.float64)).ravel()
    us_arr = np.atleast_1d(np.asarray(us_sideband_counts, dtype=np.float64)).ravel()
    ds_arr = np.atleast_1d(np.asarray(ds_sideband_counts, dtype=np.float64)).ravel()
    if not (t_arr.size == us_arr.size == ds_arr.size):
        raise ValueError(
            f"target_counts ({t_arr.size}), us_sideband_counts ({us_arr.size}), "
            f"and ds_sideband_counts ({ds_arr.size}) must have identical lengths."
        )
    if t_arr.size == 0:
        raise ValueError("Input count arrays must be non-empty.")

    alpha_us = float(us_scale)
    alpha_ds = float(ds_scale)
    sig_us = float(us_scale_err)
    sig_ds = float(ds_scale_err)
    if alpha_us < 0.0 or alpha_ds < 0.0 or sig_us < 0.0 or sig_ds < 0.0:
        raise ValueError("Sideband scale factors and uncertainties must be non-negative.")

    t_w2 = (
        np.maximum(t_arr, 0.0)
        if target_sumw2 is None
        else np.atleast_1d(np.asarray(target_sumw2, dtype=np.float64)).ravel()
    )
    us_w2 = (
        np.maximum(us_arr, 0.0)
        if us_sumw2 is None
        else np.atleast_1d(np.asarray(us_sumw2, dtype=np.float64)).ravel()
    )
    ds_w2 = (
        np.maximum(ds_arr, 0.0)
        if ds_sumw2 is None
        else np.atleast_1d(np.asarray(ds_sumw2, dtype=np.float64)).ravel()
    )
    if not (t_w2.size == t_arr.size and us_w2.size == t_arr.size and ds_w2.size == t_arr.size):
        raise ValueError("sumw2 arrays must match target_counts length.")

    us_bg = alpha_us * us_arr
    ds_bg = alpha_ds * ds_arr
    total_bg = us_bg + ds_bg
    net = t_arr - total_bg

    var_stat = np.maximum(t_w2, 0.0) + (alpha_us ** 2) * np.maximum(us_w2, 0.0) + (alpha_ds ** 2) * np.maximum(ds_w2, 0.0)
    var_scale = (us_arr * sig_us) ** 2 + (ds_arr * sig_ds) ** 2
    var_tot = var_stat + var_scale

    stat_unc = np.sqrt(var_stat)
    scale_unc = np.sqrt(var_scale)
    tot_unc = np.sqrt(var_tot)

    raw_sum = float(np.sum(t_arr))
    bg_sum = float(np.sum(total_bg))
    net_sum = float(np.sum(net))

    return {
        "region": region_name,
        "n_bins": int(t_arr.size),
        "us_scale": alpha_us,
        "ds_scale": alpha_ds,
        "us_scale_err": sig_us,
        "ds_scale_err": sig_ds,
        "raw_target_counts": [float(v) for v in t_arr.tolist()],
        "us_background_contribution": [float(v) for v in us_bg.tolist()],
        "ds_background_contribution": [float(v) for v in ds_bg.tolist()],
        "background_counts": [float(v) for v in total_bg.tolist()],
        "net_counts": [float(v) for v in net.tolist()],
        "stat_uncertainty": [float(v) for v in stat_unc.tolist()],
        "scale_uncertainty": [float(v) for v in scale_unc.tolist()],
        "total_uncertainty": [float(v) for v in tot_unc.tolist()],
        "total_raw": raw_sum,
        "total_background": bg_sum,
        "total_net": net_sum,
        "total_stat_uncertainty": float(math.sqrt(float(np.sum(var_stat)))),
        "total_scale_uncertainty": float(math.sqrt(float(np.sum(var_scale)))),
        "total_uncertainty_sum": float(math.sqrt(float(np.sum(var_tot)))),
        "background_fraction": float(bg_sum / raw_sum) if raw_sum > 0.0 else 0.0,
    }


def compute_mc_plastic_sideband_scales(
    vx: Union[Sequence[float], np.ndarray[Any, Any]],
    vy: Union[Sequence[float], np.ndarray[Any, Any]],
    vz: Union[Sequence[float], np.ndarray[Any, Any]],
    mc_target_z: Union[Sequence[int], Sequence[float], np.ndarray[Any, Any]],
    region: Union[str, TargetRegion],
    *,
    weights: Optional[Union[Sequence[float], np.ndarray[Any, Any]]] = None,
    plastic_z_codes: Sequence[int] = (1, 6),
    true_vtx_z: Optional[Union[Sequence[float], np.ndarray[Any, Any]]] = None,
    apothem_mm: Optional[float] = None,
    seam_buffer_mm: Optional[float] = None,
    apply_transverse_sector: bool = True,
) -> Dict[str, Any]:
    """Compute MC-calibrated US/DS CH plastic sideband scale factors for a passive target.

    Replaces naive fixed ``0.5 / 0.5`` sideband subtraction (which subtracts an entire
    thick scintillator sideband module from thin passive foils) with true MC-derived
    CH bleed-through normalization::

        us_scale = 0.5 * (N_CH_in_target / max(N_CH_in_US, 1))
        ds_scale = 0.5 * (N_CH_in_target / max(N_CH_in_DS, 1))

    with exact ratio uncertainty propagation (``us_scale_err``, ``ds_scale_err``) and
    safe fallback to ``0.5 +/- 0.5`` when MC sideband counts are zero.

    When ``true_vtx_z`` is provided for Carbon targets (where ``Z=6`` is also the
    target signal), only ``Z in plastic_z_codes`` events whose true vertex lies
    outside ``[z_min_mm, z_max_mm]`` (true plastic bleed-through) are counted in
    ``N_CH_in_target``.
    """
    x_arr, y_arr, z_arr = _prepare_xyz_arrays(vx, vy, vz)
    tz_arr = np.asarray(mc_target_z, dtype=np.float64).ravel()
    n_ev = int(x_arr.size)
    if tz_arr.size != n_ev:
        raise ValueError(f"mc_target_z length ({tz_arr.size}) must match vertex length ({n_ev}).")

    w_arr = (
        np.ones(n_ev, dtype=np.float64)
        if weights is None
        else np.asarray(weights, dtype=np.float64).ravel()
    )
    if w_arr.size != n_ev or not bool(np.isfinite(w_arr).all()):
        raise ValueError("weights must be finite and match vertex length.")

    spec = resolve_target_region(region)
    t_mask = target_region_mask(
        x_arr, y_arr, z_arr, spec, apothem_mm=apothem_mm, seam_buffer_mm=seam_buffer_mm
    )
    us_mask, ds_mask = plastic_sideband_masks(
        x_arr,
        y_arr,
        z_arr,
        spec,
        apothem_mm=apothem_mm,
        seam_buffer_mm=seam_buffer_mm,
        apply_transverse_sector=apply_transverse_sector,
    )

    z_codes = tuple(int(z) for z in plastic_z_codes)
    tz_int = np.where(np.isfinite(tz_arr), np.rint(tz_arr).astype(np.int64), -1)
    is_plastic = np.isin(tz_int, z_codes)

    w2_arr = w_arr * w_arr
    t_ch_mask = t_mask & is_plastic
    if true_vtx_z is not None and 6 in spec.allowed_target_zs:
        tvz_arr = np.asarray(true_vtx_z, dtype=np.float64).ravel()
        if tvz_arr.size != n_ev:
            raise ValueError(f"true_vtx_z length ({tvz_arr.size}) must match vertex length ({n_ev}).")
        is_bleed = np.isfinite(tvz_arr) & ((tvz_arr < spec.z_min_mm) | (tvz_arr > spec.z_max_mm))
        t_ch_mask = t_ch_mask & is_bleed
    us_ch_mask = us_mask & is_plastic
    ds_ch_mask = ds_mask & is_plastic

    n_total_target = float(np.sum(w_arr[t_mask])) if bool(np.any(t_mask)) else 0.0
    n_ch_target = float(np.sum(w_arr[t_ch_mask])) if bool(np.any(t_ch_mask)) else 0.0
    n_ch_us = float(np.sum(w_arr[us_ch_mask])) if bool(np.any(us_ch_mask)) else 0.0
    n_ch_ds = float(np.sum(w_arr[ds_ch_mask])) if bool(np.any(ds_ch_mask)) else 0.0

    w2_ch_target = float(np.sum(w2_arr[t_ch_mask])) if bool(np.any(t_ch_mask)) else 0.0
    w2_ch_us = float(np.sum(w2_arr[us_ch_mask])) if bool(np.any(us_ch_mask)) else 0.0
    w2_ch_ds = float(np.sum(w2_arr[ds_ch_mask])) if bool(np.any(ds_ch_mask)) else 0.0

    us_fallback = n_ch_us <= 0.0
    ds_fallback = n_ch_ds <= 0.0

    if us_fallback:
        us_scale = 0.5
        us_scale_err = 0.5
    else:
        denom_us = max(n_ch_us, 1.0)
        us_scale = 0.5 * (n_ch_target / denom_us)
        var_us = (0.25 * w2_ch_target / (denom_us * denom_us)) + (
            0.25 * (n_ch_target * n_ch_target) * w2_ch_us / (denom_us ** 4)
        )
        us_scale_err = float(math.sqrt(max(var_us, 0.0)))

    if ds_fallback:
        ds_scale = 0.5
        ds_scale_err = 0.5
    else:
        denom_ds = max(n_ch_ds, 1.0)
        ds_scale = 0.5 * (n_ch_target / denom_ds)
        var_ds = (0.25 * w2_ch_target / (denom_ds * denom_ds)) + (
            0.25 * (n_ch_target * n_ch_target) * w2_ch_ds / (denom_ds ** 4)
        )
        ds_scale_err = float(math.sqrt(max(var_ds, 0.0)))

    return {
        "region": spec.name,
        "plastic_z_codes": list(z_codes),
        "us_scale": float(us_scale),
        "ds_scale": float(ds_scale),
        "us_scale_err": float(us_scale_err),
        "ds_scale_err": float(ds_scale_err),
        "n_ch_in_target": float(n_ch_target),
        "n_ch_in_us": float(n_ch_us),
        "n_ch_in_ds": float(n_ch_ds),
        "n_total_in_target": float(n_total_target),
        "us_fallback_used": bool(us_fallback),
        "ds_fallback_used": bool(ds_fallback),
    }


def classify_detector_region(vx: float, vy: float, vz: float) -> str:
    """Classify a single vertex ``(vx, vy, vz)`` in mm into a canonical MINERvA region.

    Matches the C++ ``classify_detector_region`` implementation in
    ``cpp/root6_minerva_harvester/minerva_multiplicity_harvester.cpp``.
    """
    if not (math.isfinite(vx) and math.isfinite(vy) and math.isfinite(vz)):
        return "OutOfFiducial"
    s3 = _SQRT3_HALF
    ap = max(abs(vx), abs(0.5 * vx + s3 * vy), abs(0.5 * vx - s3 * vy))
    if ap > MINERVA_APOTHEM_MM:
        return "OutOfFiducial"

    if MINERVA_TRACKER_Z_MIN_MM <= vz <= MINERVA_TRACKER_Z_MAX_MM:
        return "Tracker_CH"
    u150 = -s3 * vx + 0.5 * vy
    u30 = s3 * vx + 0.5 * vy
    u60 = 0.5 * vx + s3 * vy
    if 4450.0 <= vz <= 4520.0:
        if abs(u150 - MINERVA_TARGET125_SEAM_OFFSET_MM) < MINERVA_SEAM_BUFFER_MM:
            return "OutOfFiducial"
        return "Target1_Pb" if u150 > MINERVA_TARGET125_SEAM_OFFSET_MM else "Target1_Fe"
    if 4670.0 <= vz <= 4740.0:
        if abs(u30 - MINERVA_TARGET125_SEAM_OFFSET_MM) < MINERVA_SEAM_BUFFER_MM:
            return "OutOfFiducial"
        return "Target2_Pb" if u30 > MINERVA_TARGET125_SEAM_OFFSET_MM else "Target2_Fe"
    if 4890.0 <= vz <= 4990.0:
        if abs(u60) < MINERVA_SEAM_BUFFER_MM:
            return "OutOfFiducial"
        if u60 > 0.0:
            return "Target3_C"
        if abs(vx) < MINERVA_SEAM_BUFFER_MM:
            return "OutOfFiducial"
        return "Target3_Pb" if vx > 0.0 else "Target3_Fe"
    if 5170.0 <= vz <= 5420.0:
        return "WaterTarget_H2O"
    if 5610.0 <= vz <= 5680.0:
        return "Target4_Pb"
    if 5745.0 <= vz <= 5815.0:
        if abs(u150 - MINERVA_TARGET125_SEAM_OFFSET_MM) < MINERVA_SEAM_BUFFER_MM:
            return "OutOfFiducial"
        return "Target5_Pb" if u150 > MINERVA_TARGET125_SEAM_OFFSET_MM else "Target5_Fe"

    for z_lo, z_hi in _PLASTIC_SIDEBAND_US_WINDOWS:
        if z_lo <= vz < z_hi:
            return "PlasticSideband_US"
    for z_lo, z_hi in _PLASTIC_SIDEBAND_DS_WINDOWS:
        if z_lo < vz < z_hi:
            return "PlasticSideband_DS"
    return "OutOfFiducial"


def classify_detector_regions(
    vx: Union[Sequence[float], np.ndarray[Any, Any]],
    vy: Union[Sequence[float], np.ndarray[Any, Any]],
    vz: Union[Sequence[float], np.ndarray[Any, Any]],
) -> np.ndarray[Any, Any]:
    """Vectorized classification of ``(vx, vy, vz)`` into canonical MINERvA region labels."""
    x_arr, y_arr, z_arr = _prepare_xyz_arrays(vx, vy, vz)
    labels = np.full(x_arr.shape, "OutOfFiducial", dtype=object)
    if x_arr.size == 0:
        return labels

    for cname, spec_key in _CANONICAL_TO_SPEC_KEY.items():
        m = target_region_mask(x_arr, y_arr, z_arr, spec_key)
        labels[m] = cname
    return labels


def region_passes_mode(region_name: str, mode: str) -> bool:
    """Return True when a canonical region name passes ``mode`` (tracker_ch | nuclear_targets | all)."""
    if mode not in ("tracker_ch", "nuclear_targets", "all"):
        raise ValueError("region mode must be 'tracker_ch', 'nuclear_targets', or 'all'.")
    if region_name == "OutOfFiducial":
        return False
    if mode == "tracker_ch":
        return region_name == "Tracker_CH"
    if mode == "nuclear_targets":
        return region_name != "Tracker_CH"
    return True


def regions_pass_mode(
    vx: Union[Sequence[float], np.ndarray[Any, Any]],
    vy: Union[Sequence[float], np.ndarray[Any, Any]],
    vz: Union[Sequence[float], np.ndarray[Any, Any]],
    mode: str = "tracker_ch",
) -> np.ndarray[Any, Any]:
    """Vectorized shared event-loop region filter for ``tracker_ch``, ``nuclear_targets``, or ``all``."""
    if mode not in ("tracker_ch", "nuclear_targets", "all"):
        raise ValueError("region mode must be 'tracker_ch', 'nuclear_targets', or 'all'.")
    x_arr, y_arr, z_arr = _prepare_xyz_arrays(vx, vy, vz)
    if x_arr.size == 0:
        return np.zeros(0, dtype=bool)
    if mode == "tracker_ch":
        return target_region_mask(x_arr, y_arr, z_arr, "tracker_ch")

    reg_labels = classify_detector_regions(x_arr, y_arr, z_arr)
    if mode == "nuclear_targets":
        return np.asarray((reg_labels != "OutOfFiducial") & (reg_labels != "Tracker_CH"), dtype=bool)
    return np.asarray(reg_labels != "OutOfFiducial", dtype=bool)


def compute_target_bleed_through(
    vx: Union[Sequence[float], np.ndarray[Any, Any]],
    vy: Union[Sequence[float], np.ndarray[Any, Any]],
    vz: Union[Sequence[float], np.ndarray[Any, Any]],
    mc_target_z: Union[Sequence[int], Sequence[float], np.ndarray[Any, Any]],
    *,
    true_vtx_x: Optional[Union[Sequence[float], np.ndarray[Any, Any]]] = None,
    true_vtx_y: Optional[Union[Sequence[float], np.ndarray[Any, Any]]] = None,
    true_vtx_z: Optional[Union[Sequence[float], np.ndarray[Any, Any]]] = None,
    weights: Optional[Union[Sequence[float], np.ndarray[Any, Any]]] = None,
    regions: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Build ``reco_region x true_region`` migration matrix and ``mc_targetZ`` bleed-through diagnostics.

    Parameters
    ----------
    vx, vy, vz:
        Reconstructed interaction vertex coordinates (mm).
    mc_target_z:
        True target nucleus atomic number ``mc_targetZ`` (``1=H, 6=C, 8=O, 26=Fe, 82=Pb``).
    true_vtx_x, true_vtx_y, true_vtx_z:
        Optional true MC interaction vertex coordinates (mm). When provided, ``true_region``
        is classified directly from ``(true_vtx_x, true_vtx_y, true_vtx_z)``; when omitted,
        CH plastic bleed-through and wrong-target Z mismatches are diagnosed directly from
        ``mc_targetZ`` against each reconstructed region's expected material.
    weights:
        Optional MC event weights.
    regions:
        Optional subset of canonical region names to include in the migration matrix.
    """
    x_arr, y_arr, z_arr = _prepare_xyz_arrays(vx, vy, vz)
    tz_arr = np.asarray(mc_target_z, dtype=np.float64).ravel()
    n_ev = int(x_arr.size)
    if tz_arr.size != n_ev:
        raise ValueError(f"mc_target_z length ({tz_arr.size}) must match vertex length ({n_ev}).")

    w_arr = np.ones(n_ev, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64).ravel()
    if w_arr.size != n_ev or not bool(np.isfinite(w_arr).all()):
        raise ValueError("weights must be finite and match vertex length.")

    has_true_vtx = true_vtx_x is not None and true_vtx_y is not None and true_vtx_z is not None
    if (true_vtx_x is not None or true_vtx_y is not None or true_vtx_z is not None) and not has_true_vtx:
        raise ValueError("Provide all three of true_vtx_x, true_vtx_y, true_vtx_z, or none.")

    region_order: Tuple[str, ...] = (
        tuple(regions) if regions is not None else CANONICAL_DETECTOR_REGIONS
    )
    reg_to_idx: Dict[str, int] = {name: i for i, name in enumerate(region_order)}
    n_reg = len(region_order)

    reco_labels = classify_detector_regions(x_arr, y_arr, z_arr)
    if has_true_vtx:
        assert true_vtx_x is not None and true_vtx_y is not None and true_vtx_z is not None
        true_labels = classify_detector_regions(true_vtx_x, true_vtx_y, true_vtx_z)
    else:
        true_labels = reco_labels.copy()

    migration = np.zeros((n_reg, n_reg), dtype=np.float64)
    z_keys = (1, 6, 8, 26, 82)
    per_region_diagnostics: Dict[str, Dict[str, Any]] = {}

    # Pre-compute integer target Z array safely
    tz_int = np.where(np.isfinite(tz_arr), np.rint(tz_arr).astype(np.int64), -1)

    for r_idx, r_name in enumerate(region_order):
        r_mask = reco_labels == r_name
        total_w = float(np.sum(w_arr[r_mask])) if bool(np.any(r_mask)) else 0.0

        z_counts: Dict[str, float] = {
            f"{MINERVA_TARGET_Z_NAMES[zv]}_Z{zv}": float(np.sum(w_arr[r_mask & (tz_int == zv)]))
            for zv in z_keys
        }
        other_z_mask = r_mask & (~np.isin(tz_int, z_keys))
        z_counts["Other"] = float(np.sum(w_arr[other_z_mask]))

        spec_key = _CANONICAL_TO_SPEC_KEY.get(r_name)
        allowed_zs: Tuple[int, ...] = (
            MINERVA_TARGET_REGIONS[spec_key].allowed_target_zs if spec_key is not None else ()
        )

        # Fill migration matrix row r_idx across true_region columns
        if has_true_vtx:
            for c_idx, t_name in enumerate(region_order):
                cell_w = float(np.sum(w_arr[r_mask & (true_labels == t_name)]))
                migration[r_idx, c_idx] = cell_w
            correct_region_w = float(np.sum(w_arr[r_mask & (true_labels == r_name)]))
            ch_bleed_mask = r_mask & np.isin(true_labels, ["PlasticSideband_US", "PlasticSideband_DS", "Tracker_CH"])
            if r_name in ("Tracker_CH", "PlasticSideband_US", "PlasticSideband_DS"):
                ch_bleed_w = 0.0
            else:
                ch_bleed_w = float(np.sum(w_arr[ch_bleed_mask]))
            wrong_target_mask = (
                r_mask
                & (true_labels != r_name)
                & (~np.isin(true_labels, ["PlasticSideband_US", "PlasticSideband_DS", "Tracker_CH", "OutOfFiducial"]))
            )
            wrong_target_w = float(np.sum(w_arr[wrong_target_mask]))
        else:
            # Infer migration diagonally for matched Z and into PlasticSideband/wrong-target when mismatched
            if allowed_zs:
                matched_z = r_mask & np.isin(tz_int, allowed_zs)
                correct_region_w = float(np.sum(w_arr[matched_z]))
                migration[r_idx, r_idx] = correct_region_w
                if r_name not in ("Tracker_CH", "PlasticSideband_US", "PlasticSideband_DS", "OutOfFiducial"):
                    ch_mism = r_mask & (~np.isin(tz_int, allowed_zs)) & np.isin(tz_int, (1, 6))
                    ch_bleed_w = float(np.sum(w_arr[ch_mism]))
                    if "PlasticSideband_US" in reg_to_idx:
                        migration[r_idx, reg_to_idx["PlasticSideband_US"]] += 0.5 * ch_bleed_w
                    if "PlasticSideband_DS" in reg_to_idx:
                        migration[r_idx, reg_to_idx["PlasticSideband_DS"]] += 0.5 * ch_bleed_w
                    wrong_mism = r_mask & (~np.isin(tz_int, allowed_zs)) & (~np.isin(tz_int, (1, 6)))
                    wrong_target_w = float(np.sum(w_arr[wrong_mism]))
                    # Attribute wrong-target Z to OutOfFiducial/generic when true vertex unavailable
                    if "OutOfFiducial" in reg_to_idx:
                        migration[r_idx, reg_to_idx["OutOfFiducial"]] += wrong_target_w
                else:
                    ch_bleed_w = 0.0
                    wrong_target_w = float(np.sum(w_arr[r_mask & (~np.isin(tz_int, allowed_zs))]))
                    if "OutOfFiducial" in reg_to_idx:
                        migration[r_idx, reg_to_idx["OutOfFiducial"]] += wrong_target_w
            else:
                migration[r_idx, r_idx] = total_w
                correct_region_w = total_w
                ch_bleed_w = 0.0
                wrong_target_w = 0.0

        # Material purity directly from mc_targetZ
        if allowed_zs and total_w > 0.0:
            z_matched_w = float(np.sum(w_arr[r_mask & np.isin(tz_int, allowed_zs)]))
            material_purity = z_matched_w / total_w
        else:
            material_purity = 1.0 if (r_name == "OutOfFiducial" and total_w > 0.0) else 0.0

        region_purity = (correct_region_w / total_w) if total_w > 0.0 else 0.0
        ch_bleed_frac = (ch_bleed_w / total_w) if total_w > 0.0 else 0.0
        wrong_target_frac = (wrong_target_w / total_w) if total_w > 0.0 else 0.0

        per_region_diagnostics[r_name] = {
            "total_weighted_events": total_w,
            "allowed_target_zs": [int(z) for z in allowed_zs],
            "region_purity": float(region_purity),
            "material_z_purity": float(material_purity),
            "ch_bleed_through_events": float(ch_bleed_w),
            "ch_bleed_through_fraction": float(ch_bleed_frac),
            "wrong_target_events": float(wrong_target_w),
            "wrong_target_fraction": float(wrong_target_frac),
            "mc_target_z_counts": z_counts,
        }

    row_sums = np.sum(migration, axis=1, keepdims=True)
    purity_matrix = np.where(row_sums > 0.0, migration / np.where(row_sums > 0.0, row_sums, 1.0), 0.0)

    return {
        "n_events": n_ev,
        "true_vertex_used": bool(has_true_vtx),
        "region_order": list(region_order),
        "migration_matrix_reco_x_true": migration.tolist(),
        "purity_matrix_row_normalized": purity_matrix.tolist(),
        "per_region": per_region_diagnostics,
    }


__all__ = [
    "MINERVA_APOTHEM_MM",
    "MINERVA_SEAM_BUFFER_MM",
    "MINERVA_TARGET125_SEAM_OFFSET_MM",
    "MINERVA_TRACKER_Z_MIN_MM",
    "MINERVA_TRACKER_Z_MAX_MM",
    "MINERVA_UPSTREAM_Z_MIN_MM",
    "CANONICAL_DETECTOR_REGIONS",
    "MINERVA_TARGET_Z_NAMES",
    "TargetRegion",
    "MINERVA_TARGET_REGIONS",
    "resolve_target_region",
    "compute_hexagonal_apothem",
    "target_region_mask",
    "plastic_sideband_masks",
    "subtract_plastic_sideband",
    "compute_mc_plastic_sideband_scales",
    "classify_detector_region",
    "classify_detector_regions",
    "region_passes_mode",
    "regions_pass_mode",
    "compute_target_bleed_through",
]
