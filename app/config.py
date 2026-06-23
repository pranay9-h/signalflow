"""
Central configuration.

Every "magic number" used by the forecasting and optimization engines lives here
with an explanatory comment, so reviewers can see the reasoning and tune the model
without hunting through the codebase.
"""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
BASE_DIR: Path = Path(__file__).resolve().parent.parent
ARTIFACT_DIR: Path = BASE_DIR / "artifacts"
ARTIFACT_DIR.mkdir(exist_ok=True)

MODEL_PATH: Path = ARTIFACT_DIR / "impact_forecaster.joblib"
FEEDBACK_LOG: Path = ARTIFACT_DIR / "feedback_log.jsonl"

RANDOM_SEED: int = 42

# --------------------------------------------------------------------------- #
# Categorical vocabularies (fixed so train/inference encodings always align)
# --------------------------------------------------------------------------- #
EVENT_TYPES: tuple[str, ...] = ("planned", "unplanned")

EVENT_CAUSES: tuple[str, ...] = (
    "vehicle_breakdown",
    "pot_holes",
    "accident",
    "waterlogging",
    "protest_rally",
    "vip_movement",
    "concert_match",
    "festival_procession",
    "construction",
    "signal_failure",
)

PRIORITIES: tuple[str, ...] = ("Low", "Medium", "High", "Critical")

# Severity weight per cause — drives baseline impact before ML refinement.
CAUSE_SEVERITY: dict[str, float] = {
    "vehicle_breakdown": 0.35,
    "pot_holes": 0.25,
    "accident": 0.70,
    "waterlogging": 0.65,
    "protest_rally": 0.80,
    "vip_movement": 0.55,
    "concert_match": 0.85,
    "festival_procession": 0.75,
    "construction": 0.40,
    "signal_failure": 0.60,
}

PRIORITY_WEIGHT: dict[str, float] = {"Low": 1.0, "Medium": 1.6, "High": 2.4, "Critical": 3.5}

VEH_TYPES: tuple[str, ...] = ("two_wheeler", "car", "bus", "truck", "auto", "na")

# Corridors carry far more throughput than non-corridor roads → higher impact.
CORRIDORS: tuple[str, ...] = (
    "Tumkur Road",
    "Hosur Road",
    "Old Madras Road",
    "Bellary Road",
    "Mysore Road",
    "Outer Ring Road",
    "Non-corridor",
)

CORRIDOR_FLOW_MULTIPLIER: dict[str, float] = {
    "Tumkur Road": 1.45,
    "Hosur Road": 1.50,
    "Old Madras Road": 1.30,
    "Bellary Road": 1.40,
    "Mysore Road": 1.35,
    "Outer Ring Road": 1.60,
    "Non-corridor": 0.80,
}

ZONES: tuple[str, ...] = ("North", "South", "East", "West", "Central")

# --------------------------------------------------------------------------- #
# Traffic-engineering constants for the resource sizing model
# --------------------------------------------------------------------------- #
# Vehicles per hour a single officer can manually regulate at one approach.
OFFICER_THROUGHPUT_VPH: float = 400.0

# Typical per-junction approach flow on a busy corridor (veh/hour).
BASELINE_JUNCTION_FLOW_VPH: float = 1800.0

# Barricades needed to physically seal one approach road of a closed segment.
BARRICADES_PER_APPROACH: int = 4

# Safety buffer barricades added to any closure.
BARRICADE_BUFFER: int = 3

# Impact index below this is treated as "negligible" (no dedicated deployment).
IMPACT_DEPLOY_THRESHOLD: float = 12.0

# Hard cap so a single event cannot request the entire city force.
MAX_OFFICERS_PER_EVENT: int = 60
MAX_BARRICADES_PER_EVENT: int = 120

# Default city-wide officer budget used by the global allocation LP.
DEFAULT_OFFICER_BUDGET: int = 250

# Peak commute windows (24h). Events overlapping these get an impact uplift.
MORNING_PEAK: tuple[int, int] = (8, 11)
EVENING_PEAK: tuple[int, int] = (17, 21)
PEAK_IMPACT_UPLIFT: float = 1.25

# --------------------------------------------------------------------------- #
# Feedback / continuous-learning constants
# --------------------------------------------------------------------------- #
# Exponential weight for the online calibration update (0..1, higher = faster).
CALIBRATION_LR: float = 0.30

# Number of newly-labelled outcomes that triggers a supervised retrain.
RETRAIN_THRESHOLD: int = 25

# Reward shaping weights: reward = -(ALPHA * congestion_residual + BETA * cost)
RL_ALPHA: float = 1.0      # penalty per unit of leftover congestion
RL_BETA: float = 0.15      # penalty per officer-hour deployed (resource cost)
