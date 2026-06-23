"""
Mock data generator.

Produces:
  * a schema-faithful event table (matches the DATASET SCHEMA REFERENCE),
  * a ground-truth `impact_index` from a noisy physical model (so the ML model has
    a real signal to learn — not random noise),
  * a synthetic road graph (networkx) keyed to the corridors/junctions in the data,
  * synthetic post-event outcomes for exercising the feedback loop.

Bengaluru-flavoured place names are used purely for realism; nothing here calls a
network. Everything is deterministic under `config.RANDOM_SEED`.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from app import config

# A small set of named junctions per corridor, used for the road graph + events.
JUNCTIONS: dict[str, list[str]] = {
    "Tumkur Road": ["Yeshwanthpur", "Goraguntepalya", "Peenya", "Jalahalli Cross"],
    "Hosur Road": ["Silk Board", "BTM Layout", "Madiwala", "Electronic City Toll"],
    "Old Madras Road": ["Tin Factory", "KR Puram", "Baiyappanahalli", "Indiranagar"],
    "Bellary Road": ["Hebbal Flyover", "Mekhri Circle", "Esteem Mall", "Sahakar Nagar"],
    "Mysore Road": ["Nayandahalli", "Deepanjali Nagar", "RR Nagar", "Bidadi"],
    "Outer Ring Road": ["Marathahalli", "Bellandur", "Iblur", "KR Puram"],
    "Non-corridor": ["SM Circle", "Shivaji Nagar", "Frazer Town", "Cox Town"],
}

POLICE_STATIONS = ["Yeshwanthpur PS", "Madiwala PS", "KR Puram PS", "Hebbal PS",
                   "RR Nagar PS", "Marathahalli PS", "Commercial St PS"]

DESCRIPTIONS = [
    "s m circle in coming man track", "Bmtc bus off-road", "lorry breakdown blocking lane",
    "waterlogging under flyover", "tree fall on carriageway", "signal not working at junction",
    "procession passing through", "match crowd dispersal", "pothole causing slowdown",
    "vip convoy movement",
]


def _rng() -> np.random.Generator:
    return np.random.default_rng(config.RANDOM_SEED)


def build_road_graph() -> nx.Graph:
    """Connect junctions along each corridor; share nodes that appear in two corridors."""
    g = nx.Graph()
    rng = _rng()
    for corridor, nodes in JUNCTIONS.items():
        base = config.CORRIDOR_FLOW_MULTIPLIER.get(corridor, 0.8)
        for a, b in zip(nodes[:-1], nodes[1:]):
            # Travel time inversely related to throughput; add jitter.
            time_min = float(np.clip(rng.normal(6.0 / base, 1.0), 2.0, 20.0))
            g.add_edge(a, b, corridor=corridor, time_min=round(time_min, 1))
    # A few cross-links so diversions actually exist.
    cross = [("KR Puram", "Tin Factory"), ("Marathahalli", "Bellandur"),
             ("Hebbal Flyover", "Mekhri Circle"), ("Silk Board", "BTM Layout")]
    for a, b in cross:
        if not g.has_edge(a, b):
            g.add_edge(a, b, corridor="link", time_min=round(float(rng.uniform(3, 8)), 1))
    return g


def _ground_truth_impact(row: dict[str, Any], rng: np.random.Generator) -> float:
    """Physical-ish model the ML must recover: severity x priority x corridor x peak."""
    sev = config.CAUSE_SEVERITY.get(row["event_cause"], 0.4)
    prio = config.PRIORITY_WEIGHT.get(row["priority"], 1.0)
    corr = config.CORRIDOR_FLOW_MULTIPLIER.get(row["corridor"], 0.8)
    closure = 1.4 if row["requires_road_closure"] else 1.0
    hour = row["start_datetime"].hour
    peak = config.PEAK_IMPACT_UPLIFT if (8 <= hour < 11 or 17 <= hour < 21) else 1.0
    base = 22.0 * sev * (prio ** 0.6) * corr * closure * peak
    noise = rng.normal(0, 4.0)
    return float(np.clip(base + noise, 0.0, 100.0))


def generate_events(n: int = 500, seed: int | None = None) -> pd.DataFrame:
    """Return a DataFrame with all schema columns plus a hidden `impact_index` label."""
    rng = np.random.default_rng(seed if seed is not None else config.RANDOM_SEED)
    rows: list[dict[str, Any]] = []
    start_base = datetime(2025, 1, 1, 0, 0, 0)

    for i in range(n):
        corridor = rng.choice(config.CORRIDORS)
        junction = rng.choice(JUNCTIONS[corridor])
        event_type = rng.choice(config.EVENT_TYPES, p=[0.35, 0.65])
        if event_type == "planned":
            cause = rng.choice(["concert_match", "festival_procession", "vip_movement",
                                "construction", "protest_rally"])
        else:
            cause = rng.choice(["vehicle_breakdown", "pot_holes", "accident",
                                "waterlogging", "signal_failure"])
        priority = rng.choice(config.PRIORITIES, p=[0.4, 0.3, 0.2, 0.1])
        closure = bool(rng.random() < (0.55 if priority in ("High", "Critical") else 0.15))

        start = start_base + timedelta(
            days=int(rng.integers(0, 120)), hours=int(rng.integers(0, 24)),
            minutes=int(rng.integers(0, 60)),
        )
        duration_h = float(np.clip(rng.exponential(2.0), 0.25, 12.0))
        end = start + timedelta(hours=duration_h)

        row: dict[str, Any] = {
            "id": 100000 + i,
            "client_id": int(rng.integers(1, 9)),
            "kgid": f"KG{int(rng.integers(10000, 99999))}",
            "event_type": str(event_type),
            "event_cause": str(cause),
            "priority": str(priority),
            "requires_road_closure": closure,
            "latitude": round(float(12.85 + rng.random() * 0.35), 6),
            "longitude": round(float(77.45 + rng.random() * 0.40), 6),
            "corridor": str(corridor),
            "zone": str(rng.choice(config.ZONES)),
            "junction": str(junction),
            "police_station": str(rng.choice(POLICE_STATIONS)),
            "start_datetime": start,
            "end_datetime": end,
            "created_date": start - timedelta(minutes=int(rng.integers(2, 30))),
            "closed_datetime": end + timedelta(minutes=int(rng.integers(0, 20))),
            "description": str(rng.choice(DESCRIPTIONS)),
            "veh_type": str(rng.choice(config.VEH_TYPES)),
        }
        row["impact_index"] = _ground_truth_impact(row, rng)
        rows.append(row)

    df = pd.DataFrame(rows)
    return df


def generate_outcomes(
    events: pd.DataFrame, predictions: dict[Any, float], seed: int | None = None
) -> pd.DataFrame:
    """
    Synthesize what 'actually happened' for the feedback loop: actual impact is the
    hidden ground truth plus realisation noise; actual officers deviate from the
    recommendation to create a learnable gap.
    """
    rng = np.random.default_rng((seed or config.RANDOM_SEED) + 7)
    out_rows: list[dict[str, Any]] = []
    for _, ev in events.iterrows():
        true_impact = float(ev["impact_index"]) + float(rng.normal(0, 3.0))
        true_impact = float(np.clip(true_impact, 0.0, 100.0))
        rec = predictions.get(ev["id"], true_impact)
        # Field reality: a corridor where we tend to over-deploy.
        bias = 1.15 if ev["corridor"] == "Outer Ring Road" else 1.0
        actual_officers = max(0, int(round(rec * 0.10 * bias + rng.normal(0, 1.5))))
        clearance = float(np.clip(true_impact * 0.9 + rng.normal(0, 8), 5, 240))
        out_rows.append({
            "id": ev["id"],
            "actual_impact": round(true_impact, 2),
            "actual_officers": actual_officers,
            "clearance_time_min": round(clearance, 1),
        })
    return pd.DataFrame(out_rows)


def event_to_dict(row: pd.Series) -> dict[str, Any]:
    """Convert a DataFrame row to the plain dict the engine expects (datetimes->str)."""
    d = row.to_dict()
    for k in ("start_datetime", "end_datetime", "created_date", "closed_datetime"):
        if k in d and hasattr(d[k], "strftime"):
            d[k] = d[k].strftime("%Y-%m-%d %H:%M:%S")
    d.pop("impact_index", None)  # never leak the label into inference features
    return d
